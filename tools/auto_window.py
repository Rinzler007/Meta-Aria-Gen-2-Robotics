#!/usr/bin/env python3
"""Choose the window for each recording from the grip detection, with no hand picking.

The pipeline works on a window of a recording. Until now a person watched each clip and
chose four seconds of it. That is one of the two manual steps left. It is the one that
stops the three takes of a task being comparable, since four seconds picked for one take
need not sit at the same point in the task as four seconds picked for the next.

`tools/grasp_intervals.py` now finds when the hand takes hold of something and when it
lets go, across all twelve recordings. The demonstration is what happens between those two
moments, so the window can come straight from them.

What it proposes. The whole hold, trimmed slightly at each end. The trim is there because
the hand is still closing at the start of a hold and already opening at the end, so the
object is poorly placed in those frames.

    python3 tools/auto_window.py                   # compare against the hand picked windows
    python3 tools/auto_window.py --phase 21 84     # the same share of every grip
    python3 tools/auto_window.py --write          # write the proposals into object_runs.csv

Why the phase mode exists. `tools/repeatability.py --phase 21 84` showed that cutting every
take to the same share of its own grip roughly halves the disagreement between three takes,
taking the box diagonal's worst case from 66 per cent to 42. That slicing happens after the
fact, on trajectories the pipeline had already produced. This flag is the same arithmetic
moved to the front, so the pipeline can track the phase aligned stretch itself.

One thing it cannot do for you. The prompt is a pixel coordinate on the object in the
window's first frame, so moving a window invalidates its prompt. `tools/find_prompt.py`
has to run again for any recording whose window changes. Somebody still has to look at the
contact sheet. Automating the window does not automate the coordinate.
"""

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RUNS = REPO / "tools" / "object_runs.csv"

# The hand is still closing at the start of a hold and already opening at the end, so the
# object sits awkwardly in those frames. Trimming both ends keeps the settled middle.
TRIM_S = 0.6

# Shorter than this is not a demonstration of anything.
MIN_WINDOW_S = 2.0


def proposals(phase=None):
    """One window per recording, taken from where the hand was holding something.

    Without `phase` we take the whole hold and trim a little off each end, which is the
    original behaviour. With it we take that share of the hold instead, for eg. 21 to 84
    per cent of it, so the same stretch of the action is tracked in every take.

    Why does the trim go away in phase mode ? The phase bounds already sit well inside the
    hold, so trimming on top of them would move the cut and the three takes would no longer
    line up, which is the whole thing we are trying to achieve.
    """
    src = OUT / "grasp_intervals.csv"
    if not src.exists():
        raise SystemExit("run tools/grasp_intervals.py first")
    out = {}
    for r in csv.DictReader(src.open()):
        # A recording whose grip could not be separated tells us nothing about when the
        # hand closed, so there is no honest window to propose for it.
        if r["separable"] != "yes" or not r["held_from_s"]:
            continue
        if phase is None:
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
    a = ap.parse_args()

    prop = proposals(a.phase)
    if a.phase:
        print(f"Every window is {a.phase[0]:.0f} to {a.phase[1]:.0f} per cent of its own grip.\n")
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
        print("\nNothing written. Pass --write to put these into tools/object_runs.csv, then")
        print("re-run tools/find_prompt.py for each one, because the prompt moves with the window.")
        return

    fields = list(rows[0])
    if "duration_s" not in fields:
        fields.insert(fields.index("start_s") + 1, "duration_s")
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
    print(f"\nwrote {len(prop)} window starts into {RUNS.name}. The prompts are now stale.")


if __name__ == "__main__":
    main()
