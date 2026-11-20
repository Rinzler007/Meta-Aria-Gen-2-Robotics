#!/usr/bin/env python3
"""Draw one surface snapshot, the attempted combined cloud and two trajectory plots.

Example: python3 tools/render_object_cloud.py pick_02 pour_01 Use --row to place the
four panels across one row.

A snapshot dot is a retained stereo surface location. Dark hexagons in the combined
panel contain more projected points. The path and height plots use saved trajectory
positions. The combined cloud has the alignment limitation described in docs/status.md.

This reads saved poses and clouds, calls the model builder directly and uses raw
recordings to obtain wearer-facing display axes when available.
"""

from project_paths import artifact, saved_labels, label_for, SUMMARIES

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
# Save plots directly to image files when running from a terminal.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
OUT = SUMMARIES
sys.path.insert(0, str(REPO / "tools"))

import object_model as om

# Use coordinate index 2, z, as up in the recording's gravity-aligned room frame.
UP = 2

# Keep the two horizontal coordinate indices in a consistent order.
FLAT = [i for i in range(3) if i != UP]
AXIS = "xyz"


def window_of(label):
    """Find the recording and window start associated with this output label."""
    for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open()):
        if (r.get("label") or r["recording"]) == label:
            return r["recording"], float(r["start_s"])
    return None, None


def frame_to_show(clouds, keys):
    """Choose the successful frame containing the most surface points for the snapshot
    panel.
    """
    sizes = [len(clouds[k]) for k in keys]
    return keys[int(np.argmax(sizes))], max(sizes)


def render(label, dest, row=False):
    """Save the four-panel figure and return the measurements printed in the report."""
    npz = artifact(label, "clouds.npz")
    traj_csv = artifact(label, "trajectory.csv")
    if not npz.exists() or not traj_csv.exists():
        return None

    built = om.build(label)
    if built is None:
        return None
    model = built[0]

    z = np.load(npz)
    keys = sorted(k for k in z.files if k.startswith("frame_"))
    best_key, best_n = frame_to_show(z, keys)

    rows = list(csv.DictReader(traj_csv.open()))
    t_s = np.array([float(r["time_s"]) for r in rows])
    path = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                     for r in rows])

    # Build fixed wearer-facing axes from this recording and window start for the path and
    # single-frame surface plot.
    from view_frame import view_rotation
    recording, start_s = window_of(label)
    V, _gap = (view_rotation(recording, start_s) if recording else (None, None))
    if V is not None:
        path = path @ V.T
        # Use the same display directions for the room-coordinate path and snapshot. The
        # attempted pooled cloud is displayed separately.
        names = ("across the body", "away from the body", "up")
    else:
        names = ("x", "y", "z")

    # Convert metres to centimetres. Centre the snapshot and pooled cloud on their own
    # centres; draw the path relative to its starting position.
    one = (z[best_key] - z[best_key].mean(axis=0)) * 100
    if V is not None:
        one = one @ V.T
    obj = (model - np.median(model, axis=0)) * 100
    way = (path - path[0]) * 100

    # Use a two-by-two layout by default or four panels in a row with --row.
    if row:
        fig, axes = plt.subplots(1, 4, figsize=(22, 5.0))
    else:
        fig, grid = plt.subplots(2, 2, figsize=(13, 10.5))
        axes = grid.ravel()

    # Panel 1: retained surface locations from one successful frame.
    ax = axes[0]
    ax.scatter(one[:, FLAT[0]], one[:, UP], s=3, color="#36454F", alpha=0.55)
    ax.set_aspect("equal")
    ax.set_title(f"one frame\n{best_n:,} points, the side the cameras saw", fontsize=11)
    ax.set_xlabel(f"{names[FLAT[0]]} (cm)")
    ax.set_ylabel("height (cm)")
    ax.grid(alpha=0.25)

    # Panel 2: the attempted combination of surface snapshots across time.
    ax = axes[1]
    # Set the combined-cloud view using the 1st and 99th coordinate percentiles, with a
    # small margin.
    lo, hi = np.percentile(obj, [1, 99], axis=0)
    pad = 0.12 * max(hi - lo)
    xlim = (lo[FLAT[0]] - pad, hi[FLAT[0]] + pad)
    ylim = (lo[UP] - pad, hi[UP] + pad)
    # Count projected points in small hexagons. Higher counts appear darker on a logarithmic
    # scale.
    hb = ax.hexbin(obj[:, FLAT[0]], obj[:, UP], gridsize=70, cmap="magma_r",
                   bins="log", extent=(*xlim, *ylim), mincnt=1)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    width = float(np.linalg.norm(hi - lo))
    ax.set_title(f"the object, every frame pooled\n{len(model):,} points, "
                 f"{width:.0f} cm across the middle 98 per cent", fontsize=11)
    ax.set_xlabel(f"{AXIS[FLAT[0]]} (cm)")
    ax.set_ylabel(f"{AXIS[UP]}, height (cm)")
    cbd = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cbd.set_label("points per cell")
    ax.grid(alpha=0.2)

    # Panel 3: the estimated route viewed from above.
    ax = axes[2]
    sc = ax.scatter(way[:, FLAT[0]], way[:, FLAT[1]], c=t_s - t_s[0], cmap="viridis", s=14)
    ax.plot(way[:, FLAT[0]], way[:, FLAT[1]], color="#999999", lw=1, zorder=0)
    # Mark the first position with a circle and the last with a cross.
    ax.plot(way[0, FLAT[0]], way[0, FLAT[1]], "o", ms=11, mfc="none", mec="black", mew=2)
    ax.plot(way[-1, FLAT[0]], way[-1, FLAT[1]], "X", ms=12, color="black")
    ax.set_aspect("equal")
    # Use a square plotting area with equal distance scales so the route's shape stays
    # readable.
    mid = (way[:, FLAT].max(axis=0) + way[:, FLAT].min(axis=0)) / 2
    half = float(np.ptp(way[:, FLAT], axis=0).max()) / 2 * 1.15 + 1.0
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    travelled = float(np.linalg.norm(way[-1] - way[0]))
    ax.set_title(f"the path from above\nfinished {travelled:.0f} cm from where it started",
                 fontsize=11)
    ax.set_xlabel(f"{names[FLAT[0]]} (cm)")
    ax.set_ylabel(f"{names[FLAT[1]]} (cm)")
    ax.grid(alpha=0.25)

    # Panel 4: estimated height relative to the starting position over elapsed time.
    ax = axes[3]
    ax.plot(t_s - t_s[0], way[:, UP], color="#B85042", lw=2)
    rise = float(way[:, UP].max() - way[:, UP].min())
    ax.set_title(f"the height against time\nrose and fell {rise:.0f} cm", fontsize=11)
    ax.set_xlabel("seconds from the start of the window")
    ax.set_ylabel("height (cm)")
    ax.grid(alpha=0.25)

    cb = fig.colorbar(sc, ax=axes[2], fraction=0.045, pad=0.02)
    cb.set_label("seconds")

    # Choose the caption matching the selected panel arrangement.
    where = "the object, then where it went" if row else "top row is the object, bottom row is where it went"
    fig.suptitle(f"{label}:  {where}", fontsize=13, y=0.99)
    fig.tight_layout()
    # Save the figure before closing it.
    fig.savefig(dest, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {"frames": len(keys), "best_frame_points": best_n, "model_points": len(model),
            "object_cm": width, "travelled_cm": travelled, "rise_cm": rise}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to draw; default is all of them")
    ap.add_argument("--row", action="store_true",
                    help="one row, which is the shape a slide has room for. The default is a grid")
    args = ap.parse_args()

    found = sorted((artifact(label, "clouds.npz") for label in saved_labels()))
    mine = {r.get("label") or r["recording"]
            for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open())}

    drawn = 0
    print(f"{'object':<16} {'frames':>7} {'best frame':>11} {'model':>9} "
          f"{'object':>8} {'travelled':>10} {'rise':>7}")
    for npz in found:
        label = label_for(npz)
        if args.only and label not in args.only:
            continue
        # By default, render only labels listed in this project's run table. Explicit labels
        # can select other saved results.
        if not args.only and label not in mine:
            continue
        dest = artifact(label, "cloud_row.png" if args.row else "cloud.png")
        got = render(label, dest, row=args.row)
        if got is None:
            print(f"{label:<16} needs tools/object_pose.py to have run, skipped")
            continue
        drawn += 1
        print(f"{label:<16} {got['frames']:>7} {got['best_frame_points']:>10,} "
              f"{got['model_points']:>8,} {got['object_cm']:>7.0f}cm "
              f"{got['travelled_cm']:>9.0f}cm {got['rise_cm']:>6.0f}cm")

    print(f"\ndrew {drawn} figures into outputs/")
    print("One frame is what the cameras saw at an instant. The object is every frame pooled")
    print("into the object's own frame. The path and the height are the trajectory, drawn on")
    print("their own so the shape of the object cannot be mistaken for the shape of the path.")
    return 0 if drawn else 1


if __name__ == "__main__":
    sys.exit(main())
