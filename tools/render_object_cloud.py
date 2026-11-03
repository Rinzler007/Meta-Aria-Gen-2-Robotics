#!/usr/bin/env python3
"""Draw the two deliverables for one recording, so each can be read on its own.

The shape of the object and the path it took get a panel each. A hundred and
twenty copies of a soup tin laid along its path make a smear in which the object and the
path are both invisible. This draws them apart.

    python3 tools/render_object_cloud.py                  # every recording, a two by two grid
    python3 tools/render_object_cloud.py pick_02 pour_01  # just these
    python3 tools/render_object_cloud.py --row            # the same four panels in one row

The top row is the object and the bottom row is where it went.

**One frame** is the surface both cameras could see at a single instant. It is thin and
one sided, since depth comes from matching what the two forward cameras each saw.

**The object** is every frame carried back into the object's own frame, where the object
stands still and the path falls away. It is drawn as a density, because a hundred thousand
dots at any readable size paint a solid block. The dark core is the object and the pale halo
is stereo noise.

**The path from above** and **the height against time** are the trajectory, drawn with no
surface points at all. The start is a circle and the finish is a cross.

The path is drawn in the wearer's own axes, so x runs across the body and y runs away from
them in every recording. The odometry picks its horizontal directions from wherever the
session began, which made the same carry across a table point a different way in each
picture and left three takes of one task impossible to compare. `tools/view_frame.py`
works the turn out. It is a turn about the vertical, so every distance and the height are
exactly what they were.

It needs `tools/object_pose.py` and `tools/object_model.py` to have run, since the object's
own frame is what the pose defines.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
# A file backend, chosen before pyplot loads, because this runs in a terminal with no
# window for a figure to appear in.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
sys.path.insert(0, str(REPO / "tools"))

import object_model as om

# Which axis of the room frame points upwards ? We checked. Nobody assumed. The spoon is
# lifted out of a bowl during these hundred frames and z is the axis that rises steadily
# with it, gaining 9.1 cm between the first frames and the last while the other two wander
# without going anywhere in particular.
UP = 2

# The two axes that are not up, kept in this order so every panel agrees with every other.
FLAT = [i for i in range(3) if i != UP]
AXIS = "xyz"


def window_of(label):
    """The recording a label was cut from and the second its window opened.

    The view frame is built from where the wearer was facing at that second, so these are
    the two facts we have to carry over from tools/object_runs.csv. One recording can hold
    two objects, for eg. the spoon being carried and the bowl it is carried to, which is
    why the label and not the recording is what we match on.
    """
    for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open()):
        if (r.get("label") or r["recording"]) == label:
            return r["recording"], float(r["start_s"])
    return None, None


def frame_to_show(clouds, keys):
    """Which single frame to draw as the example of what one frame gives you.

    The fullest one. A frame where stereo found almost nothing would be honest about the
    worst case and useless as an illustration of what the method does. This panel is here
    to show the shape of the problem. Finding its floor is a different question.
    """
    sizes = [len(clouds[k]) for k in keys]
    return keys[int(np.argmax(sizes))], max(sizes)


def render(label, dest, row=False):
    """Draw the four panels for one object run. Returns what was measured, for printing."""
    npz = OUT / f"object_{label}_clouds.npz"
    traj_csv = OUT / f"object_{label}_trajectory.csv"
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

    # Face the wearer, so that two takes of one task can be laid side by side. Imported here
    # and not at the top, because view_frame loads the Aria libraries and we only want that
    # cost when there is a path to turn.
    from view_frame import view_rotation
    recording, start_s = window_of(label)
    V, _gap = (view_rotation(recording, start_s) if recording else (None, None))
    if V is not None:
        path = path @ V.T
        # The single frame of surface is in room coordinates too, so it comes along. The
        # pooled model does not, since that one already lives in the object's own frame.
        names = ("across the body", "away from the body", "up")
    else:
        names = ("x", "y", "z")

    # Everything is drawn in centimetres about its own middle. The room frame's origin sits
    # wherever the recording happened to start, so raw coordinates run to metres and tell a
    # reader nothing. Taking the middle out leaves the shape and the distance travelled,
    # which are the two things worth reading off a picture.
    one = (z[best_key] - z[best_key].mean(axis=0)) * 100
    if V is not None:
        one = one @ V.T
    obj = (model - np.median(model, axis=0)) * 100
    way = (path - path[0]) * 100

    # Two by two to read on a screen. A slide leaves a wide strip under the text and
    # nothing else, so that case gets one row instead.
    if row:
        fig, axes = plt.subplots(1, 4, figsize=(22, 5.0))
    else:
        fig, grid = plt.subplots(2, 2, figsize=(13, 10.5))
        axes = grid.ravel()

    # --- one frame -------------------------------------------------------------------
    ax = axes[0]
    ax.scatter(one[:, FLAT[0]], one[:, UP], s=3, color="#36454F", alpha=0.55)
    ax.set_aspect("equal")
    ax.set_title(f"one frame\n{best_n:,} points, the side the cameras saw", fontsize=11)
    ax.set_xlabel(f"{names[FLAT[0]]} (cm)")
    ax.set_ylabel("height (cm)")
    ax.grid(alpha=0.25)

    # --- the object ------------------------------------------------------------------
    ax = axes[1]
    # The middle 98 per cent sets the limits. A handful of points a long way out would
    # otherwise shrink the object to a dot in the corner of its own panel, which is what
    # depth noise does to every one of these clouds.
    lo, hi = np.percentile(obj, [1, 99], axis=0)
    pad = 0.12 * max(hi - lo)
    xlim = (lo[FLAT[0]] - pad, hi[FLAT[0]] + pad)
    ylim = (lo[UP] - pad, hi[UP] + pad)
    # A logarithmic count scale, because the core holds hundreds of times more points than
    # the halo. On a linear scale the halo disappears entirely and the picture stops being
    # honest about how much noise is in the cloud.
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

    # --- the path from above ----------------------------------------------------------
    ax = axes[2]
    sc = ax.scatter(way[:, FLAT[0]], way[:, FLAT[1]], c=t_s - t_s[0], cmap="viridis", s=14)
    ax.plot(way[:, FLAT[0]], way[:, FLAT[1]], color="#999999", lw=1, zorder=0)
    # Start and finish marked, because a coloured line alone leaves a reader guessing which
    # end it began at.
    ax.plot(way[0, FLAT[0]], way[0, FLAT[1]], "o", ms=11, mfc="none", mec="black", mew=2)
    ax.plot(way[-1, FLAT[0]], way[-1, FLAT[1]], "X", ms=12, color="black")
    ax.set_aspect("equal")
    # A square window around the path, wide enough for whichever direction it ran furthest
    # in. The two axes keep the same centimetre, so the shape of the path is still true.
    # Without this a carry that goes thirty centimetres one way and five the other is drawn
    # as a thin strip across the bottom of its own panel, which is exactly what a carry
    # across a table looks like once the axes are named after the wearer.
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

    # --- the height against time -------------------------------------------------------
    ax = axes[3]
    ax.plot(t_s - t_s[0], way[:, UP], color="#B85042", lw=2)
    rise = float(way[:, UP].max() - way[:, UP].min())
    ax.set_title(f"the height against time\nrose and fell {rise:.0f} cm", fontsize=11)
    ax.set_xlabel("seconds from the start of the window")
    ax.set_ylabel("height (cm)")
    ax.grid(alpha=0.25)

    cb = fig.colorbar(sc, ax=axes[2], fraction=0.045, pad=0.02)
    cb.set_label("seconds")

    # The caption has to describe the layout it is actually drawn in.
    where = "the object, then where it went" if row else "top row is the object, bottom row is where it went"
    fig.suptitle(f"{label}:  {where}", fontsize=13, y=0.99)
    fig.tight_layout()
    # Saved before anything can close the figure. Calling show() first closes it and a
    # savefig afterwards writes a blank white image, which has caught this project out.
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

    found = sorted(OUT.glob("object_*_clouds.npz"))
    mine = {r.get("label") or r["recording"]
            for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open())}

    drawn = 0
    print(f"{'object':<16} {'frames':>7} {'best frame':>11} {'model':>9} "
          f"{'object':>8} {'travelled':>10} {'rise':>7}")
    for npz in found:
        label = re.sub(r"^object_|_clouds\.npz$", "", npz.name)
        if args.only and label not in args.only:
            continue
        # Runs of the pipeline on somebody else's recording live in this folder too, put
        # there so the grip detection could be scored outside our lab. They are not our
        # demonstrations, so they stay out of our figures unless they are asked for by name.
        if not args.only and label not in mine:
            continue
        dest = OUT / (f"object_{label}_cloud_row.png" if args.row
                      else f"object_{label}_cloud.png")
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
