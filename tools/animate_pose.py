#!/usr/bin/env python3
"""The pose as a moving picture, with the recording playing beside it.

Every other figure draws one number worked out from the pose. This draws the pose itself.
Three arrows sit where the object is in the room and tip over exactly as the object tips.
Watch the jug tip on the left and the arrows tip on the right. That is the check that the
numbers mean what we say they mean.

    python3 tools/animate_pose.py pour_02            # one mp4
    python3 tools/animate_pose.py                    # every recording
    python3 tools/animate_pose.py pour_02 --still    # six moments as one picture
    python3 tools/animate_pose.py --smooth 9         # a calmer line
    python3 tools/animate_pose.py --room             # the glasses' own axes

**The three arrows are the hand.** Red runs back along your arm towards your elbow, green
comes straight out of the back of your hand and blue points the way your thumb points.
They are drawn at the object, because while the hand holds the object the two turn
together.

**They do not start square to the room.** On the first frame they show how the hand was
really holding the object. A robot arm has to be told that before a turn of 94 degrees
means anything.

By default the box faces the way the wearer was facing, so the axes can be called right,
forward and up. That is a turn about the vertical, so no distance and no angle changes.
See `tools/view_frame.py`.

The mp4s land in `videos/` and all thirteen are committed. Making a new one needs the
recording, which is not in the repository.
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

# How long the drawing waits after the measured touch. It stops the same distance before
# the measured release. This changes the picture only. The csv files are untouched.
#
# Why it is here. Reaching for something is not yet holding it. The gap between the two
# runs about six frames at each end. Without this wait a viewer sees the line wake up while
# the fingers are still open. The pose file keeps the measured touch, because that is the
# measurement. The picture starts a fifth of a second later, because that is when a person
# would say the object had been picked up. Set it to 0.0 to draw exactly what was measured.
GRIP_SETTLE_S = 0.2

# How wide a camera frame is kept in the still version, in pixels. The panel it lands in is
# about 400 px across, so this leaves room to spare and takes the file from well over a
# megabyte down to a couple of hundred kilobytes.
STILL_FRAME_PX = 800


def load(label, recording, start_s=None, room=False, window=0):
    """The pose, the path and the recording, lined up frame by frame.

    Unless `room` is asked for, both are turned about the vertical into the wearer's own
    frame, so the axes can be called right, forward and up. That turn leaves every angle
    alone, which is why the angle column still matches what is drawn.
    """
    pose_f = OUT / f"object_{label}_pose.csv"
    traj_f = OUT / f"object_{label}_trajectory.csv"
    if not pose_f.exists() or not traj_f.exists():
        return None
    vrs = sorted(RECORDINGS.glob(f"{recording}_*.vrs"))
    if not vrs:
        return None

    pose = list(csv.DictReader(pose_f.open()))
    traj = list(csv.DictReader(traj_f.open()))

    # Did this object ever move ? tools/touch_release.py decides. One that never did
    # should draw a flat line. The wobble it would otherwise show is our own measurement
    # error, which belongs in the csv and not in a picture of what the object did.
    resting = False
    tr = OUT / "touch_release.csv"
    if tr.exists():
        for r in csv.DictReader(tr.open()):
            if r["label"] == label and r.get("resting") == "yes":
                resting = True

    pt = np.array([float(r["time_s"]) for r in pose])
    # Which way the object is facing in the room, one per row of the file. We use these
    # columns and not the other set, because the other set is measured from the touch and
    # would start the arrows square to the room on every recording however the hand was
    # really held. The angle printed over the picture still comes from the other set,
    # since that is the honest answer to how far it has turned since you picked it up.
    pR = np.stack([np.array([float(r[f"room_m{i}{j}"]) for i in range(3) for j in range(3)]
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
    R = pR[idx]

    # The pose file covers the held stretch only, so a trajectory frame outside it has no
    # pose. The search above would hand it the nearest one anyway and draw the arrows
    # before the hand had even arrived. This marks the frames that really have a pose.
    held = np.array([abs(pt[j] - t) <= 0.05 for j, t in zip(idx, tt)])

    if resting:
        # One place for every frame, which is what a thing that never moved deserves.
        tx = np.repeat(np.median(tx, axis=0)[None, :], len(tx), axis=0)

    if not room and start_s is not None:
        from view_frame import view_rotation, smooth
        V, _gap = view_rotation(recording, start_s)
        if V is not None:
            # Measured from where the object started. The odometry's origin is wherever the
            # session happened to begin, so a reader of the box wants the distance travelled
            # from the opening frame and not the distance from that.
            tx = (tx - tx[0]) @ V.T
            # Each frame's direction written in the new axes. This is a room direction
            # being renamed, so it needs one multiply on the left and no more.
            R = np.einsum("ij,kjl->kil", V, R)
    if window and not resting:
        from view_frame import smooth
        tx = smooth(tx, window)
    return vrs[0], tt, tx, R, deg[idx], held, resting


def draw_frame(ax3d, tx, pR, k, lims, names):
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
    ax3d.set_xlabel(names[0], fontsize=9)
    ax3d.set_ylabel(names[1], fontsize=9)
    ax3d.set_zlabel(names[2], fontsize=9)
    ax3d.tick_params(labelsize=7)
    # We look along the way the wearer was facing, from slightly above and slightly to one
    # side. Right on the screen is then right in the room, so an arm sweeping across the
    # video sweeps the same way across the box. Looking straight down that direction would
    # make forward point into the screen and vanish. Forward is where the object mostly
    # travels in two of our recordings. Fifteen degrees off is enough to bring it
    # back.
    ax3d.view_init(elev=20, azim=-75)


def settled(hi, tt):
    """Pull the held stretch in at both ends by GRIP_SETTLE_S, for the drawing only.

    Hands off anything too short to survive it, since a stretch of half a second trimmed by
    a fifth at each end stops being a demonstration of anything.
    """
    if GRIP_SETTLE_S <= 0 or not len(hi):
        return hi
    a, b = tt[hi[0]] + GRIP_SETTLE_S, tt[hi[-1]] - GRIP_SETTLE_S
    if b - a < 1.0:
        return hi
    keep = hi[(tt[hi] >= a) & (tt[hi] <= b)]
    return keep if len(keep) >= 5 else hi


def draw_empty(ax3d, lims, names, note):
    """The same box with no line in it, for the moments before the hand reaches the object.

    The box is drawn at full size from the start so that nothing jumps when the line
    appears. A viewer watching the reach should see the stage set and waiting.
    """
    ax3d.clear()
    (x0, x1), (y0, y1), (z0, z1) = lims
    ax3d.set_xlim(x0, x1); ax3d.set_ylim(y0, y1); ax3d.set_zlim(z0, z1)
    ax3d.set_xlabel(names[0]); ax3d.set_ylabel(names[1]); ax3d.set_zlabel(names[2])
    ax3d.text2D(0.5, 0.5, note, transform=ax3d.transAxes, ha="center", va="center",
                fontsize=11, color="#888888")


def equal_limits(tx):
    """Limits that give all three axes the same scale, with the path in the middle.

    If the three axes carried different scales, every turn drawn in the box would come out
    squashed. The arrows would sit at angles the object never turned through.
    """
    cm = tx * 100
    centre = (cm.max(axis=0) + cm.min(axis=0)) / 2
    # Room for the path and for an arrow sticking out of either end of it.
    half = max(np.ptp(cm, axis=0).max() / 2, ARROW_CM) + ARROW_CM * 1.4
    return [(c - half, c + half) for c in centre]


# The axes are called x, y and z either way, because that is what anybody expects on a
# graph. What changes is where they point. In the wearer's frame x is to their right, y is
# away from them and z is up, in every recording. In the glasses' own frame only z means
# anything. The line under each picture says which of the two you are looking at.
AXIS_NAMES = ("x (cm)", "y (cm)", "z (cm)")


def animate(label, recording, dest, start_s=None, room=False, window=0):
    got = load(label, recording, start_s, room, window)
    if got is None:
        return None
    vrs, tt, tx, pR, deg, held, resting = got
    names = AXIS_NAMES

    provider = data_provider.create_vrs_data_provider(str(vrs))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    first_ns = provider.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns

    # The video runs from the very first frame, so you watch yourself walk up and reach.
    # The line stays asleep until your hand closes and stops when you let go, because that
    # is the only stretch where the pose means anything. Playing a video needs no tracking,
    # which is why it can start at zero while we only track the action.
    hi = settled(np.nonzero(held)[0], tt)
    if not len(hi):
        return None
    t_touch, t_release = float(tt[hi[0]]), float(tt[hi[-1]])
    times = np.arange(0.0, t_release + 1.0 / FPS, 1.0 / FPS)
    # Which tracked frame each moment of the video is nearest to, plus whether that moment
    # falls inside the held stretch at all.
    near = np.array([int(np.argmin(np.abs(tt - t))) for t in times])
    live = np.array([bool(held[j]) and abs(tt[j] - t) <= 0.05 for j, t in zip(near, times)])

    fig = plt.figure(figsize=(13, 5.4))
    ax_img = fig.add_axes([0.01, 0.06, 0.46, 0.88])
    ax_img.axis("off")
    ax_3d = fig.add_subplot(1, 2, 2, projection="3d")
    ax_3d.set_position([0.52, 0.04, 0.45, 0.92])

    # The box is sized on the held stretch, since that is the demonstration. Sizing it on
    # the whole window would leave the line crammed into one corner of it.
    lims = equal_limits(tx[hi])
    # The first frame is read once to size the image panel. Every later frame replaces the
    # data in place, which is far quicker than drawing a new image each time.
    f0 = provider.get_image_data_by_time_ns(
        rgb, first_ns, TimeDomain.DEVICE_TIME,
        TimeQueryOptions.CLOSEST)[0].to_numpy_array()
    im = ax_img.imshow(f0)
    title = fig.suptitle("", fontsize=12)
    frame_note = ("x is to the wearer's right, y is away from them, z is up" if not room
                  else "x, y and z are the odometry's own axes")

    def step(k):
        frame = provider.get_image_data_by_time_ns(
            rgb, first_ns + int(times[k] * 1e9), TimeDomain.DEVICE_TIME,
            TimeQueryOptions.CLOSEST)[0].to_numpy_array()
        im.set_data(frame)
        if live[k]:
            # Where this moment sits inside the held stretch, so the line grows from the
            # touch, with the start of the video left out of it.
            j = min(int(np.searchsorted(hi, near[k])), len(hi) - 1)
            draw_frame(ax_3d, tx[hi], pR[hi], j, lims, names)
            title.set_text(f"{label}    {times[k] - t_touch:5.2f} s since the touch    "
                           f"turned {deg[hi][j]:5.1f} degrees\n{frame_note}")
        else:
            draw_empty(ax_3d, lims, names, "waiting for the hand")
            title.set_text(f"{label}    {times[k]:5.2f} s    reaching for the object, the "
                           f"pose starts at {t_touch:.2f} s\n{frame_note}")
        return ()

    VIDEOS.mkdir(exist_ok=True)
    writer = animation.FFMpegWriter(fps=FPS, bitrate=2600)
    anim = animation.FuncAnimation(fig, step, frames=len(times), blit=False)
    anim.save(str(dest), writer=writer, dpi=110)
    plt.close(fig)
    return {"frames": len(times), "seconds": float(times[-1]), "touch_s": t_touch,
            "release_s": t_release, "held_s": float(t_release - t_touch),
            "max_deg": float(deg[hi].max()), "resting": resting}


def still(label, recording, dest, n=6, start_s=None, room=False, window=0):
    """The same thing as one picture, for a slide or an email that cannot carry a video."""
    got = load(label, recording, start_s, room, window)
    if got is None:
        return None
    vrs, tt, tx, pR, deg, held, resting = got
    names = AXIS_NAMES
    # The still shows the demonstration, so its moments are picked from the held stretch
    # only. A moment from before the touch would draw axes that mean nothing.
    hi = settled(np.nonzero(held)[0], tt)
    if not len(hi):
        return None
    tt, tx, pR, deg = tt[hi], tx[hi], pR[hi], deg[hi]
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
        # The camera frame is 2016 pixels across and the panel it goes into is about 400,
        # so every extra pixel is stored and never seen. Keeping every nth row and column
        # is enough, because nothing finer survives the shrinking anyway.
        step = max(1, frame.shape[1] // STILL_FRAME_PX)
        axes[0, col].imshow(frame[::step, ::step])
        axes[0, col].axis("off")
        axes[0, col].set_title(f"{tt[k] - tt[0]:.2f} s", fontsize=10)

        axes[1, col].remove()
        ax3d = fig.add_subplot(2, n, n + col + 1, projection="3d")
        draw_frame(ax3d, tx, pR, k, lims, names)
        ax3d.set_title(f"turned {deg[k]:.0f} deg", fontsize=10)
        # The units would collide at this size, so the still keeps the letters alone.
        ax3d.set_xlabel("x", fontsize=8); ax3d.set_ylabel("y", fontsize=8)
        ax3d.set_zlabel("z", fontsize=8)
        ax3d.tick_params(labelsize=5)

    axes_note = ("x is to the wearer's right, y is away from them, z is up"
                 if not room else "x, y and z are the odometry's own axes, "
                                  "whose horizontal pair points wherever the session began")
    fig.suptitle(f"{label}:  the recording above, the object's SE(3) pose below. Red, green "
                 f"and blue are the object's own x, y and z.\n{axes_note}", fontsize=11)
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
    ap.add_argument("--room", action="store_true",
                    help="draw in the odometry's own axes, whose horizontal directions mean "
                         "a different thing in every recording")
    ap.add_argument("--smooth", type=int, default=0, metavar="N",
                    help="calm the line by fitting a quadratic through each N frames, for "
                         "eg. 9. It does not make the position more accurate")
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
            got = still(label, r["recording"], dest, args.moments,
                        float(r["start_s"]), args.room, args.smooth)
        else:
            dest = VIDEOS / f"{label}_pose.mp4"
            got = animate(label, r["recording"], dest,
                          float(r["start_s"]), args.room, args.smooth)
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
    if not args.room:
        print("The box is turned about the vertical to face the way the wearer was facing,")
        print("so right on the screen is right in the room. tools/view_frame.py explains it.")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
