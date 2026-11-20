#!/usr/bin/env python3
"""Compare movement measures across the three takes of each task.

Read saved trajectory and pose files, calculate movement and turning measures and report
their spread within each task. Physical differences between demonstrations also
contribute to that spread.

Run: python3 tools/repeatability.py Use --phase 21 84 to select part of each hand-shape
hold or --figure for a comparison plot. Full-window and phase reports have separate
output CSVs. Carry turning uses its own pose-based interval. See docs/status.md for
interpretation.
"""

from project_paths import artifact, SUMMARIES

import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np
from shared import carry_stretch, turn_degrees

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = SUMMARIES


def measures(label, phase=None, grips=None):
    """Calculate position and turning measures for one demonstration.

    Phase limits select trajectory samples and their nearest poses. Carry turning is
    calculated separately from the full pose file.
    """
    traj = artifact(label, "trajectory.csv")
    pose = artifact(label, "pose.csv")
    if not traj.exists() or not pose.exists():
        return None
    tr = list(csv.DictReader(traj.open()))
    po = list(csv.DictReader(pose.open()))

    t = np.array([float(r["time_s"]) for r in tr])
    keep = np.ones(len(t), bool)
    if phase and grips and label in grips:
        held_from, held_s = grips[label]
        keep = ((t >= held_from + phase[0] / 100 * held_s) &
                (t <= held_from + phase[1] / 100 * held_s))
        # Skip a requested phase containing fewer than ten successful trajectory samples.
        if keep.sum() < 10:
            return None
    t = t[keep]

    w = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                  for r in tr])[keep]
    # Match each selected trajectory time to the nearest pose time. This lookup has no
    # maximum time-gap check.
    pt = np.array([float(r["time_s"]) for r in po])
    sel = [int(np.argmin(np.abs(pt - x))) for x in t]
    deg = np.array([float(po[i]["turned_deg"]) for i in sel])
    R = np.stack([np.array([float(po[i][f"m{a}{b}"]) for a in range(3) for b in range(3)]
                           ).reshape(3, 3) for i in sel])
    # Add the rotation angle between successive selected samples to estimate accumulated
    # turning.
    wobble = sum(turn_degrees(R[k - 1].T @ R[k]) for k in range(1, len(R)))

    # Compute carry turning from the full pose file's selected carry interval. This part
    # does not use the trajectory's phase selection.
    ppos = np.array([[float(r[f"room_m{i}3"]) for i in range(3)] for r in po])
    pR = np.stack([np.array([float(r[f"m{a}{b}"]) for a in range(3) for b in range(3)]
                            ).reshape(3, 3) for r in po])
    carry = carry_stretch(np.linalg.norm(ppos - ppos[0], axis=1) * 100)
    carry_turn = float("nan")
    if carry is not None:
        ca, cb = carry
        carry_turn = max(turn_degrees(pR[ca].T @ pR[k]) for k in range(ca, cb + 1))

    return {
        "duration_s": t[-1] - t[0],
        "net_cm": float(np.linalg.norm(w[-1] - w[0]) * 100),
        "box_cm": float(np.linalg.norm(w.max(0) - w.min(0)) * 100),
        "path_cm": float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() * 100),
        "height_cm": float((w[:, 2].max() - w[:, 2].min()) * 100),
        "max_turn_deg": float(deg.max() - deg.min()),
        "carry_turn_deg": carry_turn,
        "total_turn_deg": float(wobble),
    }


def grips():
    """Read hand-shape hold start times and durations from grasp_intervals.csv."""
    f = OUT / "grasp_intervals.csv"
    if not f.exists():
        return {}
    out = {}
    for r in csv.DictReader(f.open()):
        if r["held_s"] and float(r["held_s"]) > 0:
            out[r["recording"]] = (float(r["held_from_s"]), float(r["held_s"]))
    return out


def window_alignment():
    """Express each processing-window start as a percentage of its estimated hand-shape
    hold.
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


def task_values(name, phase, g):
    """Collect the requested movement measure for each selected take, grouped by task."""
    by_task = collections.defaultdict(dict)
    for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open()):
        label = r.get("label") or r["recording"]
        # Exclude labels representing additional objects from the same recording when
        # comparing takes.
        if label.count("_") > 1:
            continue
        m = measures(label, phase, g)
        if m:
            by_task[label.split("_")[0]][label] = m[name]
    return by_task


def draw(phase, name="box_cm"):
    """Plot the takes using full windows beside the phase-selected comparison.

    Nearby dots indicate similar measures. Differences can reflect action variation,
    window selection and measurement error.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    whole = task_values(name, None, {})
    aligned = task_values(name, phase, grips())
    tasks = list(whole)
    colours = {"scoop": "#2C5F2D", "pour": "#065A82", "pick": "#B85042", "grip": "#6D2E46"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    titles = ("the whole window each run tracked",
              f"cut to {phase[0]:.0f} to {phase[1]:.0f} per cent of each grip")
    for ax, data, title in zip(axes, (whole, aligned), titles):
        worst = 0
        for i, task in enumerate(tasks):
            v = np.array(list(data[task].values()))
            spread = (v.max() - v.min()) / abs(v.mean()) * 100
            worst = max(worst, spread)
            ax.plot([v.min(), v.max()], [i, i], color="#CCCCCC", lw=2, zorder=1)
            ax.scatter(v, [i] * len(v), s=70, color=colours.get(task, "#444444"), zorder=2)
            # Write the calculated percentage spread beside its task row.
            ax.text(v.max() + 1.5, i, f"{spread:.0f}% apart", va="center", fontsize=9,
                    color="#555555")
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels(tasks)
        ax.set_xlabel("the box the object stayed inside, diagonal in cm")
        ax.set_title(f"{title}\nworst {worst:.0f} per cent", fontsize=11)
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(0, 80)
    fig.suptitle("Three takes of one task. Dots on top of each other would be three takes "
                 "that agree.", fontsize=13)
    dest = OUT / "repeatability.png"
    # Save the comparison figure before closing it.
    fig.tight_layout()
    fig.savefig(dest, dpi=110)
    plt.close(fig)
    print(f"wrote {dest.relative_to(REPO)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                    help="cut every take to the same share of its grip, for eg. 21 84")
    ap.add_argument("--figure", action="store_true",
                    help="draw the three takes of each task both ways, into outputs/")
    args = ap.parse_args()

    # Calculate both full-window and phase-selected values for the comparison figure.
    if args.figure:
        return draw(args.phase or (21.0, 84.0))
    g = grips() if args.phase else {}

    by_task = collections.defaultdict(dict)
    for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open()):
        label = r.get("label") or r["recording"]
        # Keep additional objects out of the three-take comparison.
        if label.count("_") > 1:
            continue
        m = measures(label, args.phase, g)
        if m:
            by_task[label.split("_")[0]][label] = m
    if not by_task:
        sys.exit("no runs found, try tools/run_all_objects.py first")

    tasks = list(by_task)
    names = list(next(iter(by_task[tasks[0]].values())))

    if args.phase:
        print(f"Every take cut to {args.phase[0]:.0f} to {args.phase[1]:.0f} per cent of its own grip.")
    else:
        print("Every take over the whole window the pipeline tracked.")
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

    best = min(rows, key=lambda r: r["worst_pct"])
    print(f"\nThe steadiest measure here is {best['measure']}, worst {best['worst_pct']:.0f} per cent.")
    if not args.phase:
        print("Try --phase 21 84, which cuts every take at the same point in its grip.")

    # Write full-window and phase-selected reports to separate filenames.
    dest = OUT / ("repeatability_phase.csv" if args.phase else "repeatability.csv")
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
