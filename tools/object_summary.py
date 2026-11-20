#!/usr/bin/env python3
"""Summarise the saved trajectories in a table and figure.

Run: python3 tools/object_summary.py

Read positions and surface-point counts from committed outputs. Include the optional
glasses-movement report if present. The command writes outputs/summaries/object_summary.csv and
its figure. Raw recordings are not required.
"""

from project_paths import artifact, saved_labels, label_for, SUMMARIES

import csv
import re
from pathlib import Path

import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shared import our_labels

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = SUMMARIES

# Give each task a consistent colour and display order.
TASKS = ["scoop", "pour", "pick", "grip"]
COLOURS = {"scoop": "#2C5F2D", "pour": "#065A82", "pick": "#B85042", "grip": "#6D2E46"}


def measures(p):
    """Calculate saved-frame counts, surface-point counts and movement measures for one
    trajectory.
    """
    rows = list(csv.DictReader(p.open()))
    dev = np.array([[float(r["device_x"]), float(r["device_y"]), float(r["device_z"])] for r in rows])
    wld = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])] for r in rows])
    pts = np.array([int(r["n_points"]) for r in rows])

    def reduce(a):
        # Measure the straight-line distance between the first and last saved positions.
        net = np.linalg.norm(a[-1] - a[0]) * 100
        # Add distances between successive saved positions to calculate path length.
        # Position noise can increase this total.
        path = np.linalg.norm(np.diff(a, axis=0), axis=1).sum() * 100
        # Measure the diagonal of the box enclosing all saved positions. Outliers can
        # enlarge it.
        diag = np.linalg.norm(a.max(axis=0) - a.min(axis=0)) * 100
        return net, path, diag

    net_d, path_d, diag_d = reduce(dev)
    net_w, path_w, diag_w = reduce(wld)
    return dict(
        frames=len(rows), points=int(pts.sum()), points_min=int(pts.min()), points_max=int(pts.max()),
        net_dev_cm=net_d, net_room_cm=net_w,
        path_dev_cm=path_d, path_room_cm=path_w,
        diag_dev_cm=diag_d, diag_room_cm=diag_w,
    )



def main():
    mine = our_labels()
    files = [f for f in sorted((artifact(label, "trajectory.csv") for label in saved_labels("trajectory.csv")))
             if label_for(f) in mine]
    if not files:
        raise SystemExit("no object trajectories in outputs/")

    # Include the saved glasses-movement report when it is available.
    head = {}
    hm = OUT / "object_head_motion.csv"
    if hm.exists():
        head = {r["recording"]: r for r in csv.DictReader(hm.open())}

    rows = []
    for p in files:
        name = label_for(p)
        # Infer the task from the label prefix. Additional objects such as scoop_01_bowl are
        # shown but excluded from the three-take comparison.
        task = name.split("_")[0]
        r = dict(recording=name, task=task, **measures(p))
        h = head.get(name)
        # Keep the head-motion columns in the output schema even when their values are
        # unavailable.
        r["head_net_cm"] = float(h["head_net_cm"]) if h else ""
        r["head_path_cm"] = float(h["head_path_cm"]) if h else ""
        rows.append(r)
    # Sort results by the configured task order and then by label.
    rows.sort(key=lambda r: (TASKS.index(r["task"]) if r["task"] in TASKS else 99, r["recording"]))

    csv_path = OUT / "object_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Plot device-coordinate and room-coordinate movement measures side by side.
    fig, axes = plt.subplots(1, 2, figsize=(17, 0.3 * len(rows) + 2.4))
    y = np.arange(len(rows))[::-1]

    for ax, (key_d, key_w, title) in zip(axes, [
        ("net_dev_cm", "net_room_cm", "Net displacement, start to finish"),
        ("diag_dev_cm", "diag_room_cm", "Diagonal of the box the object stayed inside"),
    ]):
        for i, r in zip(y, rows):
            c = COLOURS.get(r["task"], "#36454F")
            ax.plot([r[key_d], r[key_w]], [i, i], color="#BBBBBB", lw=2, zorder=1)
            ax.scatter(r[key_d], i, s=46, color=c, zorder=2)
            ax.scatter(r[key_w], i, s=46, color=c, zorder=2, facecolors="none", linewidths=1.8)
        ax.set_yticks(y)
        ax.set_yticklabels([r["recording"] for r in rows], fontsize=9)
        ax.set_xlabel("centimetres")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", color="#EEEEEE")
        ax.set_axisbelow(True)

    # Use filled markers for device-coordinate results and hollow markers for room-
    # coordinate results.
    axes[0].scatter([], [], s=46, color="#36454F", label="relative to the glasses")
    axes[0].scatter([], [], s=46, facecolors="none", edgecolors="#36454F", linewidths=1.8,
                    label="relative to the room")
    axes[0].legend(loc="lower right", fontsize=9, frameon=False)

    fig.suptitle("Object trajectories across the October recordings", fontsize=13)
    fig.tight_layout()
    png = OUT / "object_summary.png"
    fig.savefig(png, dpi=150)

    # Print a readable summary as well as writing the CSV and figure.
    print(f"{'recording':<12} {'frames':>6} {'points':>9} {'net dev':>8} {'net room':>9} "
          f"{'diag dev':>9} {'diag room':>10} {'ratio':>6} {'head':>6}")
    for r in rows:
        # Show the ratio of room to device net displacement beside the glasses displacement
        # for context.
        ratio = r["net_room_cm"] / r["net_dev_cm"] if r["net_dev_cm"] else float("nan")
        h = f"{r['head_net_cm']:.1f}" if r["head_net_cm"] != "" else "-"
        print(f"{r['recording']:<12} {r['frames']:>6} {r['points']:>9,} "
              f"{r['net_dev_cm']:>7.1f}  {r['net_room_cm']:>8.1f} "
              f"{r['diag_dev_cm']:>8.1f}  {r['diag_room_cm']:>9.1f} "
              f"{ratio:>6.2f} {h:>6}")

    # Report variation between repeated takes. This describes agreement between
    # demonstrations, which can also differ physically.
    print()
    for task in TASKS:
        # Exclude extra objects from the same recording when grouping the selected takes.
        t = [r for r in rows if r["task"] == task and r["recording"].count("_") == 1]
        if len(t) < 2:
            continue
        v = np.array([r["net_room_cm"] for r in t])
        print(f"{task:<6} net displacement in the room frame: "
              f"{', '.join(f'{x:.1f}' for x in v)} cm, "
              f"mean {v.mean():.1f}, spread {(v.max() - v.min()) / v.mean() * 100:.0f}%")

    if any(r["head_net_cm"] != "" for r in rows):
        hn = np.array([r["head_net_cm"] for r in rows if r["head_net_cm"] != ""])
        print(f"\nThe head moved {hn.min():.1f} to {hn.max():.1f} cm during these windows. That is why the")
        print("ratio column swings while the wrist ratio does not. Your hand and your head are")
        print("attached to each other, so the head follows the hand and the difference between")
        print("them stays small. An object on a table is under no such obligation, so head")
        print("movement enters the glasses frame measurement on its own and the room frame")
        print("correction can as easily shrink the movement as grow it.")

    print(f"\nwrote {csv_path.relative_to(REPO)} and {png.relative_to(REPO)}")


if __name__ == "__main__":
    main()
