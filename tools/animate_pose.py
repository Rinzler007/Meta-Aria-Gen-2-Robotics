#!/usr/bin/env python3
"""Show the SE(3) pose as a moving picture, with the recording playing beside it.

Why this exists. Everything drawn so far plots a number worked out from the pose, for eg.
the turn angle against time. None of it draws the pose. A pose is a place together with an
orientation. The way to draw one is to put the object's own set of axes at that place and
let them tip over as the object tips.

    python3 tools/animate_pose.py pour_02            # one mp4
    python3 tools/animate_pose.py                    # every recording
    python3 tools/animate_pose.py pour_02 --still    # a strip of six moments, for a slide

What you get. A video with two panels. On the left is the recording itself, so you can see
the real jug. On the right are three arrows drawn at the object's position in the room,
turning exactly as the matrix in the pose file says. The faint line is the whole path and
the solid part is how far it has come. Anybody can watch the jug tip on the left and watch
the arrows tip on the right at the same moment, which is the check that the numbers mean
what we say they mean.

What the three arrows are. They are the three columns of R, which is the object's own x, y
and z directions seen from the room. Red is the object's x, green its y and blue its z.

One honest point about where the arrows start. We never know which way an object is facing
when a recording opens, since nothing tells us what counts as the front of a spoon. The
pose file says how far the object has turned since the first frame, so the arrows start
lined up with the room's own axes and every turn after that is measured. The turning is
real. The starting orientation is a choice.

Writing a video needs the recording, so this does not run on a fresh clone. The mp4s land
in `videos/` beside the exports from `tools/export_video.py`.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
# A file backend, chosen before pyplot loads, because this runs in a terminal with no
# window for a figure to appear in.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
VIDEOS = REPO / "videos"
RUNS = REPO / "tools" / "object_runs.csv"

# How long the arrows are drawn, in centimetres. This is a drawing choice and carries no
# measurement. Long enough to read against a path tens of centimetres across, short enough
# that three of them do not fill the panel.
ARROW_CM = 7.0

# Red, green and blue for the object's x, y and z. The convention is old and universal, so
# a reader who has seen a coordinate frame before needs no legend.
AXIS_COLOURS = ("#D62728", "#2CA02C", "#1F77B4")

# Frames per second in the written video. The recording runs at 30 and a pose is written
# for each one, so this plays at real speed.
FPS = 30

# How wide a camera frame is kept in the still version, in pixels. The panel it lands in is
# about 400 px across, so this leaves room to spare and takes the file from well over a
# megabyte down to a couple of hundred kilobytes.
STILL_FRAME_PX = 800


def load(label, recording):
    """Pose, trajectory and the recording, lined up frame by frame."""
    pose_f = OUT / f"object_{label}_pose.csv"
    traj_f = OUT / f"object_{label}_trajectory.csv"
    if not pose_f.exists() or not traj_f.exists():
        return None
    vrs = sorted(RECORDINGS.glob(f"{recording}_*.vrs"))
    if not vrs:
        return None

    pose = list(csv.DictReader(pose_f.open()))
    traj = list(csv.DictReader(traj_f.open()))

    pt = np.array([float(r["time_s"]) for r in pose])
    # The rotation since the window's first frame, as a 3 by 3, one per row of the file.
    pR = np.stack([np.array([float(r[f"m{i}{j}"]) for i in range(3) for j in range(3)]
                            ).reshape(3, 3) for r in pose])
    deg = np.array([float(r["turned_deg"]) for r in pose])

    tt = np.array([float(r["time_s"]) for r in traj])
    # Where the object actually is in the room. The pose file carries displacement since
    # the first frame, so the position has to come from here.
    tx = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                   for r in traj])

    # The two files are written by different tools at the same rate, so each trajectory
    # frame takes the pose nearest it in time. Matching by row number would drift if either
    # file ever dropped a frame.
    idx = np.array([int(np.argmin(np.abs(pt - t))) for t in tt])
    return vrs[0], tt, tx, pR[idx], deg[idx]


def draw_frame(ax3d, tx, pR, k, lims):
    """One moment: the path so far, with the object's three axes where it is now."""
    ax3d.clear()
    cm = tx * 100

    # The whole path in grey, so the shape of the demonstration is visible from the start.
    ax3d.plot(cm[:, 0], cm[:, 1], cm[:, 2], color="#CCCCCC", lw=1.2)
    # The part already travelled, drawn over the top.
    ax3d.plot(cm[:k + 1, 0], cm[:k + 1, 1], cm[:k + 1, 2], color="#555555", lw=2.0)

    here = cm[k]
    # The three columns of R are the object's own x, y and z directions, written in the
    # room's coordinates. Drawing them is drawing the orientation.
    for col, colour in zip(range(3), AXIS_COLOURS):
        d = pR[k][:, col] * ARROW_CM
        ax3d.plot([here[0], here[0] + d[0]], [here[1], here[1] + d[1]],
                  [here[2], here[2] + d[2]], color=colour, lw=3.0)
    ax3d.scatter(*here, color="black", s=22)

    ax3d.set_xlim(lims[0]); ax3d.set_ylim(lims[1]); ax3d.set_zlim(lims[2])
    ax3d.set_xlabel("x (cm)", fontsize=9)
    ax3d.set_ylabel("y (cm)", fontsize=9)
    ax3d.set_zlabel("z (cm)", fontsize=9)
    ax3d.tick_params(labelsize=7)


def equal_limits(tx):
    """Limits that give all three axes the same scale, with the path centred.

    Why bother ? Because a 3D box with different scales on different axes shears every
    rotation it draws. The arrows would come out at angles the object never turned through,
    which would make this picture a lie.
    """
    cm = tx * 100
    centre = (cm.max(axis=0) + cm.min(axis=0)) / 2
    # Room for the path and for an arrow sticking out of either end of it.
    half = max(np.ptp(cm, axis=0).max() / 2, ARROW_CM) + ARROW_CM * 1.4
    return [(c - half, c + half) for c in centre]


def animate(label, recording, dest):
    got = load(label, recording)
    if got is None:
        return None
    vrs, tt, tx, pR, deg = got

    provider = data_provider.create_vrs_data_provider(str(vrs))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    first_ns = provider.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns

    fig = plt.figure(figsize=(13, 5.4))
    ax_img = fig.add_axes([0.01, 0.06, 0.46, 0.88])
    ax_img.axis("off")
    ax_3d = fig.add_subplot(1, 2, 2, projection="3d")
    ax_3d.set_position([0.52, 0.04, 0.45, 0.92])

    lims = equal_limits(tx)
    # The first frame is read once to size the image panel. Every later frame replaces the
    # data in place, which is far quicker than drawing a new image each time.
    f0 = provider.get_image_data_by_time_ns(
        rgb, first_ns + int(tt[0] * 1e9), TimeDomain.DEVICE_TIME,
        TimeQueryOptions.CLOSEST)[0].to_numpy_array()
    im = ax_img.imshow(f0)
    title = fig.suptitle("", fontsize=13)

    def step(k):
        frame = provider.get_image_data_by_time_ns(
            rgb, first_ns + int(tt[k] * 1e9), TimeDomain.DEVICE_TIME,
            TimeQueryOptions.CLOSEST)[0].to_numpy_array()
        im.set_data(frame)
        draw_frame(ax_3d, tx, pR, k, lims)
        title.set_text(f"{label}    {tt[k] - tt[0]:5.2f} s    turned {deg[k]:5.1f} degrees")
        return ()

    VIDEOS.mkdir(exist_ok=True)
    writer = animation.FFMpegWriter(fps=FPS, bitrate=2600)
    anim = animation.FuncAnimation(fig, step, frames=len(tt), blit=False)
    anim.save(str(dest), writer=writer, dpi=110)
    plt.close(fig)
    return {"frames": len(tt), "seconds": float(tt[-1] - tt[0]), "max_deg": float(deg.max())}


def still(label, recording, dest, n=6):
    """The same thing as one picture, for a slide or an email that cannot carry a video."""
    got = load(label, recording)
    if got is None:
        return None
    vrs, tt, tx, pR, deg = got
    provider = data_provider.create_vrs_data_provider(str(vrs))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    first_ns = provider.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns

    picks = np.linspace(0, len(tt) - 1, n).round().astype(int)
    lims = equal_limits(tx)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 6.4))
    for col, k in enumerate(picks):
        frame = provider.get_image_data_by_time_ns(
            rgb, first_ns + int(tt[k] * 1e9), TimeDomain.DEVICE_TIME,
            TimeQueryOptions.CLOSEST)[0].to_numpy_array()
        # The camera frame is 2016 px across and the panel it goes into is about 400. Every
        # pixel beyond that is stored in the file and never seen, so the frame is thinned
        # first. Taking every nth row and column is enough here, since the picture is
        # already being shrunk and no detail survives the shrinking either way.
        step = max(1, frame.shape[1] // STILL_FRAME_PX)
        axes[0, col].imshow(frame[::step, ::step])
        axes[0, col].axis("off")
        axes[0, col].set_title(f"{tt[k] - tt[0]:.2f} s", fontsize=10)

        axes[1, col].remove()
        ax3d = fig.add_subplot(2, n, n + col + 1, projection="3d")
        draw_frame(ax3d, tx, pR, k, lims)
        ax3d.set_title(f"turned {deg[k]:.0f} deg", fontsize=10)
        ax3d.set_xlabel(""); ax3d.set_ylabel(""); ax3d.set_zlabel("")
        ax3d.tick_params(labelsize=5)

    fig.suptitle(f"{label}:  the recording above, the object's SE(3) pose below. "
                 f"Red, green and blue are the object's own x, y and z.", fontsize=12)
    fig.tight_layout()
    fig.savefig(dest, dpi=95, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # Saved as RGBA by default. Nothing in it is transparent, so dropping the alpha channel
    # takes a quarter off the file for a picture that looks identical.
    Image.open(dest).convert("RGB").save(dest, optimize=True)
    return {"frames": len(tt), "moments": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to draw; default is all of them")
    ap.add_argument("--still", action="store_true",
                    help="write one picture of a few moments to outputs/, no video")
    ap.add_argument("--moments", type=int, default=6, metavar="N",
                    help="how many moments the still picture holds, default 6. Fewer means "
                         "each one is drawn larger, which is what a slide needs")
    args = ap.parse_args()

    runs = list(csv.DictReader(RUNS.open()))
    done = 0
    for r in runs:
        label = r.get("label") or r["recording"]
        if args.only and label not in args.only:
            continue
        if args.still:
            # A picture of six moments and a picture of three are different pictures, so
            # the count goes in the name. Otherwise a run for a slide would quietly
            # overwrite the one the documents point at.
            tail = "" if args.moments == 6 else f"_{args.moments}"
            dest = OUT / f"object_{label}_pose_moments{tail}.png"
            got = still(label, r["recording"], dest, args.moments)
        else:
            dest = VIDEOS / f"{label}_pose.mp4"
            got = animate(label, r["recording"], dest)
        if got is None:
            print(f"{label:<16} needs the recording and the pose file, skipped")
            continue
        done += 1
        size = f"{dest.stat().st_size / 1e6:.1f} MB"
        print(f"{label:<16} {got['frames']:>4} frames  {size:>8}  {dest.relative_to(REPO)}")

    print(f"\nwrote {done} file(s)")
    if not args.still:
        print("The recording plays on the left. On the right, three arrows sit at the")
        print("object's place in the room and turn exactly as the pose file says.")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
