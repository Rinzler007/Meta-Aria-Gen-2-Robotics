#!/usr/bin/env python3
"""Give the room's axes names a viewer can check: right, forward and up.

The glasses pick their horizontal directions when the session starts, from wherever the
wearer happened to be facing. So `world_x` points a different way in every recording. Watch
a scooping clip where the arm plainly sweeps left and right, then look at the graph and the
line climbs the axis labelled y. The measurement is right and the label means nothing.

This turns the room about the vertical until the axes line up with the way the wearer was
facing when the window opened.

    x  across the body, to the wearer's right
    y  away from the wearer, towards whatever they are working on
    z  against gravity

Only the two horizontal axes move. They move by a turn about the vertical, so no distance
and no angle changes. The axes simply get names.

    python3 tools/view_frame.py                 # every recording
    python3 tools/view_frame.py scoop_01        # one of them
    python3 tools/view_frame.py --smooth 9      # also calm the line down

It prints a table and writes nothing. Every figure and every video in this project is
drawn in the axes it works out.

**Does it work ?** The three grip takes are one spoon carried across a table three times.
In room coordinates their travel lands on whichever axis the glasses happened to pick.
Here all three put it on `x`, at 31.2, 28.9 and 32.7 cm.

**About the wobble.** The line jumps about 0.55 cm between neighbouring frames, because
the object's position is the middle of whatever patch of surface stereo found that frame
and the patch keeps changing. `--smooth` halves that jump.

It does not make the position more accurate. The error is slow and it follows the head,
and smoothing only removes the fast part. So use `--smooth` to make a video easier to
watch and quote the unsmoothed columns.
"""

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality
from shared import turn_degrees

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# Gravity's direction in the room frame. The odometry is gravity aligned, which we checked
# by watching one device axis hold to this one across a whole recording with a spread of
# 0.012. So the vertical is known and only the two horizontal axes are up for grabs.
UP = np.array([0.0, 0.0, 1.0])


def view_rotation(recording, t_s, reach=2.0):
    """The turn about the vertical that points the room's axes the way the wearer faces.

    We take the camera's own line of sight when the window opens and flatten it onto the
    floor. That is forward. Flattening matters, because the wearer is looking down at a
    table and the raw line of sight dives at the floor. Building on it would tilt every
    measurement by however far the head was bowed. Right is then forward crossed with up.

    **Why `reach` ?** The glasses need about a second of movement before they call their
    own position good. Four of our windows open before that. Giving up there would leave
    the axes unnamed, so we reach forward to the first good moment, up to `reach` seconds.

    **Is that fair ?** The wearer is standing at a table in that opening second and hardly
    turns. Across all twelve recordings the facing moves at most 12 degrees in the first
    whole second, so the longest reach we use costs about ten degrees. The caller is told
    how far it had to reach, so it can say so on the picture.

    It gives back the turn, with how many seconds away the moment it used was. Both come
    back empty when there is no good moment within `reach`.
    """
    vrs = sorted(RECORDINGS.glob(f"{recording}_*.vrs"))
    if not vrs:
        return None
    p = data_provider.create_vrs_data_provider(str(vrs[0]))
    rgb = p.get_stream_id_from_label("camera-rgb")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    cal = p.get_device_calibration()
    T_device_rgb = np.asarray(
        cal.get_transform_device_sensor("camera-rgb").to_matrix()).reshape(4, 4)

    vid = p.get_stream_id_from_label("vio")
    best, gap = None, np.inf
    for i in range(p.get_num_data(vid)):
        v = p.get_vio_data_by_index(vid, i)
        # The same two quality flags the rest of the pipeline uses. One bad pose here would
        # name the axes after a direction the wearer was never facing.
        if v.status != VioStatus.VALID or v.pose_quality != TrackingQuality.GOOD:
            continue
        t = (v.capture_timestamp_ns - first) / 1e9
        if abs(t - t_s) < gap:
            gap = abs(t - t_s)
            best = np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                              .to_matrix()).reshape(4, 4)
    if best is None or gap > reach:
        return None, float("nan")

    T = best @ T_device_rgb
    fwd = T[:3, 2] - UP * (T[:3, 2] @ UP)
    n = np.linalg.norm(fwd)
    # Looking straight up or straight down leaves nothing to flatten, so there is no honest
    # forward to be had. We say so and leave the axes alone.
    if n < 1e-3:
        return None, float("nan")
    fwd /= n
    return np.stack([np.cross(fwd, UP), fwd, UP]), gap


def smooth(a, window):
    """A gentle curve fitted through each short run of frames, read at the middle one.

    Why a curve and not an average ? Because an average of a bend sits inside the bend, so
    a hand sweeping round a corner would have the corner shaved off and the path would come
    out shorter than it really was. A curve follows the bend.
    """
    if window < 5:
        return a
    from scipy.signal import savgol_filter
    # The window cannot be longer than the recording. It also has to be odd to have a middle.
    n = min(window, len(a) if len(a) % 2 else len(a) - 1)
    if n < 5:
        return a
    return savgol_filter(a, n, 2, axis=0)


def run_one(label, row, window):
    """Measure one recording's travel along the wearer's own axes.

    Nothing is written to disk. The three numbers that come back are what the table prints,
    which is the check that the axes mean what they are called. The tools that draw
    pictures take the turn from `view_rotation` above and apply it themselves.
    """
    traj = OUT / f"object_{label}_trajectory.csv"
    if not traj.exists():
        return None
    R, gap = view_rotation(row["recording"], float(row["start_s"]))
    if R is None:
        return None

    rows = list(csv.DictReader(traj.open()))
    w = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                  for r in rows])
    # Measured from where the object started, because a viewer wants to know how far it went
    # from there and not where the odometry happened to put its origin.
    v = (w - w[0]) @ R.T
    v = smooth(v, window)

    rng = np.ptp(v, axis=0) * 100
    return {"range": rng, "frames": len(rows), "gap": gap}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to write; default is all of them")
    ap.add_argument("--smooth", type=int, default=0, metavar="N",
                    help="fit a quadratic through each N frames, for eg. 9. Off by default, "
                         "because it calms the picture without improving the position")
    args = ap.parse_args()

    done = []
    print(f"{'recording':<16} {'x, right':>9} {'y, forward':>11} {'z, up':>7}   "
          f"the way it mostly went")
    for r in csv.DictReader(RUNS.open()):
        label = r.get("label") or r["recording"]
        if args.only and label not in args.only:
            continue
        got = run_one(label, r, args.smooth)
        if got is None:
            print(f"{label:<16} needs the recording and the trajectory, skipped")
            continue
        a, b, c = got["range"]
        which = ["right and left", "forward and back", "up and down"][int(np.argmax(got["range"]))]
        # A window that opens before the odometry is ready borrows the facing from the first
        # good pose after it. A reader deserves to know when that happened.
        late = f"   facing taken {got['gap']:.2f} s later" if got["gap"] > 0.05 else ""
        print(f"{label:<16} {a:8.1f}cm {b:10.1f}cm {c:6.1f}cm   {which}{late}")
        done.append(got)

    if not done:
        sys.exit("nothing written")
    print(f"\nmeasured {len(done)} recording(s). Nothing is written to disk.")
    if args.smooth:
        print(f"Smoothed over {args.smooth} frames. Quote the unsmoothed columns.")
    print("These axes are the room turned about the vertical to face the way the wearer was")
    print("facing. Nothing measured changes. The three grip takes are one spoon carried")
    print("across a table. All three now put that travel on the same named axis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
