#!/usr/bin/env python3
"""Propose processing windows from the saved hand-shape holding intervals.

The default trims each hold. --action adds time before and after it. --phase selects a
percentage of it. --write updates existing rows in tools/object_runs.csv.

Example: python3 tools/auto_window.py --action

Review proposals against the footage before writing them. A prompt carries its own
prompt_s; after a window change, check that the prompt remains valid inside it.
"""

from project_paths import SUMMARIES

import argparse
import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = SUMMARIES
RUNS = REPO / "tools" / "object_runs.csv"

# In the default mode, remove 0.6 seconds at each end of a proposed hold.
TRIM_S = 0.6

# In action mode, add 1.5 seconds before and after the proposed hold so pickup and release
# can fall inside the processing window.
MARGIN_S = 1.5

# Keep proposals lasting at least two seconds.
MIN_WINDOW_S = 2.0


def recording_seconds():
    """Read recording durations from the Markdown inventory to bound the proposed windows."""
    man = REPO / "docs" / "recordings.md"
    out = {}
    for line in man.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*`([a-z0-9_]+)_\d{8}_\d{6}\.vrs`\s*\|[^|]*\|\s*([\d.]+) s", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def proposals(phase=None, action=False):
    """Return proposed start and end times for each separable hand-shape hold.

    Use action to add a margin, phase to choose a percentage or the default to trim both
    ends. All times are seconds from the first colour frame.
    """
    src = OUT / "grasp_intervals.csv"
    if not src.exists():
        raise SystemExit("run tools/grasp_intervals.py first")
    lengths = recording_seconds()
    out = {}
    for r in csv.DictReader(src.open()):
        # Skip recordings whose hand-shape score did not produce a separated holding
        # interval.
        if r["separable"] != "yes" or not r["held_from_s"]:
            continue
        if action:
            # Extend the interval and keep it inside the recording's time bounds.
            a = max(0.0, float(r["held_from_s"]) - MARGIN_S)
            b = min(lengths.get(r["recording"], float("inf")),
                    float(r["held_to_s"]) + MARGIN_S)
        elif phase is None:
            a = float(r["held_from_s"]) + TRIM_S
            b = float(r["held_to_s"]) - TRIM_S
        else:
            # Select the requested percentage of the estimated hold. For example, 21 to 84
            # uses its middle portion.
            held_from = float(r["held_from_s"])
            held_s = float(r["held_s"])
            a = held_from + phase[0] / 100 * held_s
            b = held_from + phase[1] / 100 * held_s
        if b - a >= MIN_WINDOW_S:
            out[r["recording"]] = (a, b)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true",
                    help="write the proposals into tools/object_runs.csv")
    ap.add_argument("--phase", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                    help="take this share of each grip, for eg. --phase 21 84")
    ap.add_argument("--action", action="store_true",
                    help="open the window before the touch and shut it after the release")
    a = ap.parse_args()

    prop = proposals(a.phase, a.action)
    if a.phase:
        print(f"Every window is {a.phase[0]:.0f} to {a.phase[1]:.0f} per cent of its own grip.\n")
    if a.action:
        print(f"Every window opens {MARGIN_S} s before the hand closed and shuts {MARGIN_S} s")
        print("after it opened, so the touch and the release both sit inside it.\n")
    rows = list(csv.DictReader(RUNS.open()))

    print(f"{'recording':<10} {'chosen by hand':>16} {'proposed':>18} {'length':>7}  overlap")
    kept = 0
    for r in rows:
        name = r.get("label") or r["recording"]
        if name not in prop:
            continue
        p0, p1 = prop[name]
        h0, h1 = float(r["start_s"]), float(r["start_s"]) + 4.0
        # Measure overlap with the existing comparison interval. That interval is set to
        # four seconds above, even when the registry duration differs.
        over = max(0.0, min(p1, h1) - max(p0, h0)) / (h1 - h0)
        kept += over
        print(f"{name:<10} {f'{h0:5.2f} to {h1:5.2f}':>16} {f'{p0:5.2f} to {p1:5.2f}':>18} "
              f"{p1 - p0:6.1f} s  {over:4.0%}")
    print(f"\nproposals cover {kept / len(prop):.0%} of the windows chosen by hand, "
          f"across {len(prop)} recordings")

    if not a.write:
        print("\nNothing written. Pass --write to put these into tools/object_runs.csv.")
        if a.action:
            print("The prompts are kept, since prompt_s carries the second each one belongs to.")
        else:
            print("Then re-run tools/find_prompt.py for each one, because the prompt has to")
            print("sit in the window's first frame and that frame moves.")
        return

    fields = list(rows[0])
    if "duration_s" not in fields:
        fields.insert(fields.index("start_s") + 1, "duration_s")
    # For older rows without prompt_s, preserve the old start time as the prompt's own time
    # before moving the window.
    if "prompt_s" not in fields:
        fields.insert(fields.index("prompt_x"), "prompt_s")
        for r in rows:
            r["prompt_s"] = r["start_s"]
    for r in rows:
        name = r.get("label") or r["recording"]
        r.setdefault("duration_s", "4.0")
        if name in prop:
            r["start_s"] = f"{prop[name][0]:.2f}"
            r["duration_s"] = f"{prop[name][1] - prop[name][0]:.2f}"
    with RUNS.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(prop)} windows into {RUNS.name}.")
    if a.action:
        print("The prompts are kept, because prompt_s now carries the second each one")
        print("belongs to and the window no longer has to open on that frame.")
    else:
        print("The prompts are now stale, because each one has to sit in its window's")
        print("first frame and that frame has moved.")


if __name__ == "__main__":
    main()
