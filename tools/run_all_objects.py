#!/usr/bin/env python3
"""Run the object notebook using settings from the run table.

Each row chooses a recording, output label, processing window and prompt time/pixel.
Apply the row to the settings cell, execute the notebook and print selected results.

Example: python3 tools/run_all_objects.py pour_02 Use --notebook
notebooks/object_pipeline_local.ipynb to work in a separate copy. The default rewrites
the main notebook. The current Jupyter path expects the environment named in
docs/running.md. Cached intermediates can be reused; see docs/status.md before changing
settings.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NB = REPO / "notebooks" / "object_pipeline.ipynb"
RUNS = REPO / "tools" / "object_runs.csv"
JUPYTER = Path(sys.executable).with_name("jupyter")
if not JUPYTER.is_file():
    JUPYTER = shutil.which("jupyter")

# Select notebook report lines to print after each run. Other cell outputs remain saved in
# the executed notebook.
REPORT = re.compile(
    r"mask at the prompt|mask size|mask area looks wrong|mask held its size|"
    r"frames backwards and|forwards from the prompt|backwards from the prompt|"
    r"usable stretch|first at frame|frames with a 3D position|points per frame|"
    r"frame span|accumulated cloud")


def configure(nb, recording, label, start_s, px, py, duration, prompt_s):
    """Update the notebook's settings assignments while preserving its explanatory
    comments.
    """
    d = json.loads(nb.read_text())
    hits = 0
    for c in d["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        # Find the single settings cell by checking for its configuration assignments.
        if not all(re.search(p, s) for p in (r'RECORDING\s*=\s*"', r"START_S\s*=\s*[0-9.]",
                                             r"PROMPT\s*=\s*\[")):
            continue
        # Update prompt time, recording, label, window and pixel assignments in that
        # settings cell.
        s = re.sub(r"PROMPT_S\s*=\s*[0-9.]+", f"PROMPT_S = {prompt_s}", s)
        s = re.sub(r'RECORDING\s*=\s*"[^"]*"', f'RECORDING  = "{recording}"', s)
        s = re.sub(r'LABEL\s*=\s*"[^"]*"', f'LABEL      = "{label}"', s)
        s = re.sub(r"START_S\s*=\s*[0-9.]+", f"START_S    = {start_s}", s)
        s = re.sub(r"DURATION_S = [0-9.]+", f"DURATION_S = {duration}", s)
        s = re.sub(r"PROMPT\s*=\s*\[[^\]]*\]", f"PROMPT = [{px}, {py}]", s)
        c["source"] = s.splitlines(keepends=True)
        hits += 1
    # Stop unless exactly one settings cell was found, before writing the modified notebook.
    if hits != 1:
        sys.exit(f"expected one configuration cell in the notebook, found {hits}")
    nb.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")


def run_one(row, nb):
    # Use the recording name for outputs when label is empty.
    label = row.get("label") or row["recording"]
    # Use four seconds when the duration field is missing.
    duration = row.get("duration_s") or "4.0"
    # For older rows without prompt_s, use start_s as the prompt-frame time.
    prompt_s = row.get("prompt_s") or row["start_s"]
    if not JUPYTER:
        raise RuntimeError("Install Jupyter in the active Python environment first")
    configure(nb, row["recording"], label, row["start_s"], row["prompt_x"], row["prompt_y"],
              duration, prompt_s)
    print(f"\n=== {label}  window {row['start_s']} s for {duration} s  "
          f"prompt [{row['prompt_x']}, {row['prompt_y']}] at {prompt_s} s ===", flush=True)
    t0 = time.time()
    # Execute and save the selected notebook in place. Without --notebook, this modifies the
    # main notebook's settings and outputs.
    r = subprocess.run([
        str(JUPYTER), "nbconvert", "--to", "notebook", "--execute", "--inplace",
        "--ExecutePreprocessor.timeout=3600", str(nb),
    ], cwd=nb.parent, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        print(f"=== {label} FAILED after {time.time() - t0:.0f} s ===", flush=True)
        return False

    # Read report lines from the executed notebook so the printed results reflect its saved
    # output.
    d = json.loads(nb.read_text())
    for c in d["cells"]:
        for o in c.get("outputs", []):
            for line in "".join(o.get("text", [])).splitlines():
                if REPORT.search(line):
                    print(f"  {line}", flush=True)
    print(f"=== {label} done in {time.time() - t0:.0f} s ===", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*", help="recordings to run; default is all of them")
    ap.add_argument("--runs", default=RUNS, type=Path,
                    help="a different list of runs, same columns as tools/object_runs.csv")
    ap.add_argument("--notebook", type=Path,
                    help="execute this copy of the notebook, leaving the committed one alone")
    a = ap.parse_args()

    # Resolve the notebook path before running it from its own directory.
    nb = (a.notebook.resolve() if a.notebook else NB)
    if a.notebook and not nb.exists():
        # Create a working notebook copy if requested. Put it beside the original so its
        # parent still identifies the repository.
        nb.write_text(NB.read_text())
        print(f"copied the notebook to {nb.name}")

    rows = list(csv.DictReader(Path(a.runs).open()))
    if a.only:
        rows = [r for r in rows if (r.get("label") or r["recording"]) in a.only]
        missing = set(a.only) - {(r.get("label") or r["recording"]) for r in rows}
        if missing:
            sys.exit(f"not in {Path(a.runs).name}: {', '.join(sorted(missing))}")
    if not rows:
        sys.exit("nothing to run")

    failed = [(r.get("label") or r["recording"]) for r in rows if not run_one(r, nb)]
    print(f"\nran {len(rows) - len(failed)} of {len(rows)}")
    if failed:
        print(f"failed: {', '.join(failed)}")
        return 1
    print("Camera measurements saved. Next: python tools/run_project.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
