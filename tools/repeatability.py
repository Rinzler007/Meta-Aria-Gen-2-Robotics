#!/usr/bin/env python3
"""Do the three takes of a task produce the same measurement ?

This is the question the recordings were made to answer. Each task was performed three
times, so a number that means anything should come out roughly the same on all three. A
number that swings wildly across takes is telling you about the method, not about the task.

    python3 tools/repeatability.py

It reads the trajectory and pose files and writes `outputs/repeatability.csv`. Objects
tracked as a second thing from one recording, for eg. `scoop_01_bowl`, are left out, since
they are not takes of a task.

**The answer is that no measure holds.** Seven are tried here and the best of them, how
long the demonstration lasted, still swings 43 per cent across three takes of a task. Net
displacement is the worst at 130 per cent, because somebody who picks a spoon up and puts
it back has moved it nowhere, so the number collapses towards zero and its spread blows up.

**The measure is not the main problem. The windows are.** Three takes of grip agree to
3 per cent on the box diagonal, so when the windows line up the measurement is steady. The
two tasks whose windows start furthest apart inside their grip, scoop at 13 points and pick
at 10, are the two with the worst box diagonal spread at 66 and 40 per cent. The window
start is chosen by where a usable prompt point exists, which has nothing to do with the
phase of the task, so three takes can be cut at a stir, a lift and a carry.

That is not the whole story either. The three pours start within 1 point of each other and
still spread 14 per cent, so some of this is the person genuinely pouring differently each
time. Separating real variation from method noise needs takes cut at the same phase, which
is what this measurement says to build next.
"""

import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"


def turn_degrees(R):
    """How far a rotation turns, whatever axis it turns about."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def measures(label):
    """Seven ways of saying how big a demonstration was, from the files the pipeline wrote."""
    traj = OUT / f"object_{label}_trajectory.csv"
    pose = OUT / f"object_{label}_pose.csv"
    if not traj.exists() or not pose.exists():
        return None
    tr = list(csv.DictReader(traj.open()))
    po = list(csv.DictReader(pose.open()))

    t = np.array([float(r["time_s"]) for r in tr])
    w = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])] for r in tr])
    deg = np.array([float(r["turned_deg"]) for r in po])
    R = np.stack([np.array([float(r[f"m{i}{j}"]) for i in range(3) for j in range(3)]
                           ).reshape(3, 3) for r in po])
    # Every small turn between neighbouring frames, added up. This is to the maximum turn
    # what path length is to net displacement, so it counts a turn that goes and comes back.
    wobble = sum(turn_degrees(R[k - 1].T @ R[k]) for k in range(1, len(R)))

    return {
        "duration_s": t[-1] - t[0],
        "net_cm": float(np.linalg.norm(w[-1] - w[0]) * 100),
        "box_cm": float(np.linalg.norm(w.max(0) - w.min(0)) * 100),
        "path_cm": float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() * 100),
        "height_cm": float((w[:, 2].max() - w[:, 2].min()) * 100),
        "max_turn_deg": float(deg.max()),
        "total_turn_deg": float(wobble),
    }


def window_alignment():
    """Where each window starts inside the grip it was cut from, as a share of that grip.

    Why as a share and not in seconds. A grip that lasts four seconds and one that lasts
    fifteen are not comparable in seconds. What matters is whether three takes were cut at
    the same point in the action.
    """
    g_file = OUT / "grasp_intervals.csv"
    if not g_file.exists():
        return {}
    g = {r["recording"]: r for r in csv.DictReader(g_file.open())}
    out = {}
    for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open()):
        name = r["recording"]
        if name not in g or not g[name]["held_s"]:
            continue
        held_from, held_s = float(g[name]["held_from_s"]), float(g[name]["held_s"])
        if held_s <= 0:
            continue
        out[r.get("label") or name] = (float(r["start_s"]) - held_from) / held_s * 100
    return out


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()

    by_task = collections.defaultdict(dict)
    for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open()):
        label = r.get("label") or r["recording"]
        # A label with a third part is a second object from one recording, never a take.
        if label.count("_") > 1:
            continue
        m = measures(label)
        if m:
            by_task[label.split("_")[0]][label] = m
    if not by_task:
        sys.exit("no runs found, try tools/run_all_objects.py first")

    tasks = list(by_task)
    names = list(next(iter(by_task[tasks[0]].values())))

    print("How far apart the three takes land, as a percentage of their own average.")
    print("Lower is better. 0 would mean three identical takes.\n")
    print(f"{'measure':<16}" + "".join(f"{t:>9}" for t in tasks) + f"{'worst':>9}")
    rows = []
    for n in names:
        spreads = []
        for task in tasks:
            v = np.array([m[n] for m in by_task[task].values()])
            spreads.append((v.max() - v.min()) / abs(v.mean()) * 100)
        print(f"{n:<16}" + "".join(f"{s:8.0f}%" for s in spreads) + f"{max(spreads):8.0f}%")
        rows.append({"measure": n,
                     **{t: round(s, 1) for t, s in zip(tasks, spreads)},
                     "worst_pct": round(max(spreads), 1)})

    align = window_alignment()
    if align:
        print("\nWhere each window starts inside the grip it was cut from, as a share of")
        print("that grip. Three takes cut at the same point would read the same here.\n")
        for task in tasks:
            f = [align[l] for l in by_task[task] if l in align]
            if len(f) == len(by_task[task]):
                print(f"  {task:<6} " + ", ".join(f"{x:.0f}%" for x in f) +
                      f"   spread {max(f) - min(f):.0f} points")

    print("\nNo measure holds across takes. The best is still tens of per cent out, and")
    print("the tasks whose windows start furthest apart are the ones that agree worst.")
    print("Cutting three takes at the same phase is what this says to build next.")

    dest = OUT / "repeatability.csv"
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
