#!/usr/bin/env python3
"""Check the documents against the repository they actually describe.

Documents go stale quietly. A tool gets renamed, a figure stops being written, a flag is
dropped. The only sign is somebody following the instructions and finding nothing there.
This reads every document and checks four things that can be checked mechanically.

    python3 tools/check_documents.py

What it checks. Every `tools/<name>.py` a document names exists. Every tool in `tools/` is
listed in the table in `docs/running.md`, so nothing in the repository is undocumented.
Every `outputs/<file>` a document names exists, leaving out the ones written with a
`<name>` placeholder. Every kind of committed output is named in a document, so nothing
lands in `outputs/` that a reader cannot look up. And every flag a document shows beside a
tool appears in that tool's own `--help`.

What it cannot check. Whether a number in a document matches what the tool prints. That
still needs somebody to run the tool and read it, which is why the numbers in
`docs/status.md` each name the tool they came from.
"""
import re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOCS = [REPO/"README.md"] + sorted((REPO/"docs").glob("*.md"))
problems = []

text = {p: p.read_text() for p in DOCS}
alltext = "\n".join(text.values())

# 1. every tools/<name>.py mentioned in a document must exist
for p, t in text.items():
    for m in set(re.findall(r"tools/([a-z_0-9]+\.py)", t)):
        if not (REPO/"tools"/m).exists():
            problems.append(f"{p.name}: names tools/{m} which does not exist")

# 2. every tool in tools/ should be reachable from running.md's table
table = text[REPO/"docs"/"running.md"]
for f in sorted((REPO/"tools").glob("*.py")):
    if f.name.startswith("_"):
        continue
    if f.name not in table:
        problems.append(f"docs/running.md: does not list tools/{f.name}")

# 3. every outputs/<file> mentioned must exist, allowing the <name> placeholder
for p, t in text.items():
    for m in set(re.findall(r"outputs/([A-Za-z0-9_.<>]+)", t)):
        if "<" in m or m.endswith("/"):
            continue
        if not (REPO/"outputs"/m).exists():
            problems.append(f"{p.name}: names outputs/{m} which does not exist")

# 4. every kind of committed output must be named in a document. A file nobody can look up
#    is a file nobody will trust, and the per recording ones all carry a name of the same
#    shape, so they collapse to one entry each.
committed = subprocess.run(["git", "ls-files", "outputs/"], cwd=REPO,
                           capture_output=True, text=True).stdout.splitlines()
kinds = set()
for f in committed:
    base = Path(f).name
    base = re.sub(r"^object_.+?_(?=(trajectory|clouds|pose|cloud|model|view))",
                  "object_<name>_", base)
    base = re.sub(r"^(contact_vs_pilot)_.+?\.csv$", r"\1_<name>.csv", base)
    kinds.add(base)
for k in sorted(kinds):
    stem = k.replace("object_<name>_", "").replace("_<name>", "").rsplit(".", 1)[0]
    if stem not in alltext and k not in alltext:
        problems.append(f"no document names the committed output outputs/{k}")

# 5. every flag a document shows must appear in that tool's --help
# The tools are asked for their own help with whatever interpreter is running us,
# so this works inside the virtual environment and outside it alike.
VENV = sys.executable
helps = {}
for m in sorted(set(re.findall(r"tools/([a-z_0-9]+\.py)((?:\s+--?[a-z-]+)*)", alltext))):
    name, flags = m
    if not flags.strip():
        continue
    if name not in helps:
        r = subprocess.run([VENV, str(REPO/"tools"/name), "--help"],
                           capture_output=True, text=True, cwd=REPO)
        helps[name] = r.stdout
    for flag in re.findall(r"--[a-z-]+", flags):
        if flag not in helps[name]:
            problems.append(f"documents show `tools/{name} {flag}` which --help does not offer")

print(f"checked {len(DOCS)} documents and {len(list((REPO/'tools').glob('*.py')))} tools")
if problems:
    print(f"\n{len(problems)} problem(s):")
    for x in sorted(set(problems)):
        print("  -", x)
else:
    print("\nno problems found")

sys.exit(1 if problems else 0)
