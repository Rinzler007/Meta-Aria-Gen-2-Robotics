#!/usr/bin/env python3
"""Choose the window for each recording from the grip detection, with no hand picking.

The pipeline works on a window of a recording. Picking that window by eye leaves three
takes of one task cut at three different points in the
action. `tools/grasp_intervals.py` already finds when the hand takes hold and when it lets
go, so the window can come straight from that: the whole hold, trimmed slightly at each
end because the hand is still closing at the start and already opening at the finish.

    python3 tools/auto_window.py                   # compare against the hand picked windows
    python3 tools/auto_window.py --phase 21 84     # the same share of every grip
    python3 tools/auto_window.py --write           # write the proposals into object_runs.csv

`--phase` cuts every take at the same point inside its own grip, which roughly halves the
disagreement between three takes. `docs/status.md` has the numbers and the cost.

One thing it cannot do for you. The prompt is a pixel on the object in the window's first
frame, so moving a window invalidates its prompt. `tools/find_prompt.py` has to run again
for any recording whose window changes.
"""

import argparse
import csv
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RUNS = REPO / "tools" / "object_runs.csv"

# The hand is still closing at the start of a hold and already opening at the end, so the
# object sits awkwardly in those frames. Trimming both ends keeps the settled middle.
TRIM_S = 0.6

# In action mode we go the other way and open the window early, because the moment your
# hand touches the object is the moment the pose has to start from. Trimming inwards put
# that moment just outside the window, about six tenths of a second outside it on every one
# of the twelve. A second and a half of run up puts it comfortably inside with room to spare
# for the grip detection being a little early or late.
MARGIN_S = 1.5

# Shorter than this is not a demonstration of anything.
MIN_WINDOW_S = 2.0


def recording_seconds():
    """How long each recording is, read out of the committed manifest.

    We need this so an action window cannot run off the end of a recording. The manifest is
    committed, so this works on a fresh clone with no recordings on disk at all.
    """
    man = REPO / "docs" / "recordings.md"
    out = {}
    for line in man.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*`([a-z0-9_]+)_\d{8}_\d{6}\.vrs`\s*\|[^|]*\|\s*([\d.]+) s", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def proposals(phase=None, action=False):
    """One window per recording, taken from where the hand was holding something.

    Without `phase` we take the whole hold and trim a little off each end, which is the
    original behaviour. With it we take that share of the hold instead, for eg. 21 to 84
    per cent of it, so the same stretch of the action is tracked in every take.

    Why does the trim go away in phase mode ? The phase bounds already sit well inside the
    hold, so trimming on top of them would move the cut and the three takes would no longer
    line up, which is the whole thing we are trying to achieve.

    With `action` we do the opposite of trimming. The window opens MARGIN_S before the hand
    closed and shuts MARGIN_S after it opened, so the touch and the release both sit inside
    what we track. That is what lets the pose start at the touch, which is a moment with a
    meaning, in place of wherever somebody happened to cut the window.
    """
    src = OUT / "grasp_intervals.csv"
    if not src.exists():
        raise SystemExit("run tools/grasp_intervals.py first")
    lengths = recording_seconds()
    out = {}
    for r in csv.DictReader(src.open()):
        # A recording whose grip could not be separated tells us nothing about when the
        # hand closed, so there is no honest window to propose for it.
        if r["separable"] != "yes" or not r["held_from_s"]:
            continue
        if action:
            # Outwards, clipped so we never ask for a frame the recording does not have.
            a = max(0.0, float(r["held_from_s"]) - MARGIN_S)
            b = min(lengths.get(r["recording"], float("inf")),
                    float(r["held_to_s"]) + MARGIN_S)
        elif phase is None:
            a = float(r["held_from_s"]) + TRIM_S
            b = float(r["held_to_s"]) - TRIM_S
        else:
            # The hold runs from `held_from_s` for `held_s` seconds, so a share of the
            # hold is just that fraction of the way along it. Both ends come from the same
            # grip, which is what makes two different takes comparable.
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
        # How much of the window already in the registry falls inside the one proposed
        # here. A high figure means the two ways of choosing agree.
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
    # The prompt carries its own second, so moving the window no longer throws it away.
    # Before
    # we touch start_s we copy it into prompt_s, because today's start_s is exactly the
    # moment each prompt was read off a frame and checked by eye.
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
