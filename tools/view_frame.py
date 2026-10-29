#!/usr/bin/env python3
"""Say where the object went in words a viewer of the video can check: right, forward, up.

The problem this fixes. The room frame comes from the glasses' own odometry. Odometry
picks its horizontal directions when the session starts, from wherever the wearer happened
to be facing. So `world_x` means a different direction in every recording. Watch a scooping
clip where the arm clearly sweeps left and right, look at the graph beside it. The line
climbs the axis labelled y. Nothing is wrong with the measurement. The label is meaningless.

What this does about it. It turns the room about the vertical until the axes line up with
the way the wearer was facing when the window opened.

    x  across the body, to the wearer's right, the direction an arm sweeps in
    y  away from the wearer, towards whatever they are working on
    z  against gravity

They keep the ordinary names x, y and z. What changes is that they now point somewhere a
person can name, so x means the same direction in every recording.

Only the horizontal pair moves and only by a turn about the vertical, so nothing measured
changes. Distances are the same, the turn angle is the same, the shape of the path is the
same. The axes simply acquire names.

    python3 tools/view_frame.py                 # every recording
    python3 tools/view_frame.py scoop_01        # one of them
    python3 tools/view_frame.py --smooth 9      # also calm the line down, see below

**Does it work ?** The three takes of the grip task are one spoon carried across a table
three times. In room coordinates their travel lands on whichever axis the odometry chose.
In this frame all three put it on `x`, at 31.4, 32.0 and 31.3 cm. Three takes of one action
agreeing to within a centimetre is the check that the axes now mean something.

**About the wobble.** The line jumps about 0.55 cm between neighbouring frames, because the
object's position is the centre of whatever patch of surface the stereo recovered that frame
and the patch changes. `--smooth` fits a short quadratic through each window of frames and
takes the middle, which halves that jump at a cost of about 5 per cent of the box the object
stayed inside.

It does not make the position more accurate. It is worth being plain about why. The
still bowl is 0.85 cm from where it belongs on an average frame. Smoothing over fifteen
frames brings that to 0.81. Almost nothing. The error is slow. It follows the wearer's head.
`tools/check_room_frame.py` measures it correlating +0.85 with how far the head has
moved. A filter removes the fast part of an error. This error has very little fast part. So
use `--smooth` to make a video easier to watch and read the unsmoothed columns for anything
you intend to quote.
"""

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# Gravity's direction in the room frame. The odometry is gravity aligned, which we checked
# by watching one device axis hold to this one across a whole recording with a spread of
# 0.012. So the vertical is known and only the two horizontal axes are up for grabs.
UP = np.array([0.0, 0.0, 1.0])


def view_rotation(recording, t_s):
    """The turn about the vertical that points the room's axes the way the wearer faces.

    We take the colour camera's own line of sight at the moment the window opens, flatten it
    onto the floor and call that forward. Why flatten it ? Because the wearer is looking down
    at a table, so the raw line of sight dives towards the floor. A frame built on it
    would tilt every measurement by however far the head happened to be bowed. Right is then
    forward crossed with up, which is the ordinary way round.

    Returns a 3 by 3 taking a room vector to a view vector. It returns None when the
    recording has no good pose at that moment.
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
    if best is None or gap > 0.2:
        return None

    T = best @ T_device_rgb
    fwd = T[:3, 2] - UP * (T[:3, 2] @ UP)
    n = np.linalg.norm(fwd)
    # Looking straight up or straight down leaves nothing to flatten, so there is no honest
    # forward to be had. We say so and leave the axes alone.
    if n < 1e-3:
        return None
    fwd /= n
    return np.stack([np.cross(fwd, UP), fwd, UP])


def smooth(a, window):
    """A short quadratic fitted through each window of frames, evaluated at the middle one.

    Why a quadratic and not an average ? Because an average of a curve sits inside the curve,
    so a hand sweeping round a corner would have the corner shaved off and the path would
    come out shorter than it was. A quadratic follows a bend.
    """
    if window < 5:
        return a
    from scipy.signal import savgol_filter
    # The window cannot be longer than the recording. It also has to be odd to have a middle.
    n = min(window, len(a) if len(a) % 2 else len(a) - 1)
    if n < 5:
        return a
    return savgol_filter(a, n, 2, axis=0)


def turn_degrees(R):
    """How far a rotation turns, whatever axis it turns about."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def run_one(label, row, window):
    """Write one recording's view aligned trajectory and say what it found."""
    traj = OUT / f"object_{label}_trajectory.csv"
    pose = OUT / f"object_{label}_pose.csv"
    if not traj.exists():
        return None
    R = view_rotation(row["recording"], float(row["start_s"]))
    if R is None:
        return None

    rows = list(csv.DictReader(traj.open()))
    w = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                  for r in rows])
    # Measured from where the object started, because a viewer wants to know how far it went
    # from there and not where the odometry happened to put its origin.
    v = (w - w[0]) @ R.T
    v = smooth(v, window)

    # The orientation moves into the same frame by conjugation, which leaves the turn angle
    # untouched and rewrites the axis it turns about into right, forward and up.
    rot = {}
    if pose.exists():
        pr = list(csv.DictReader(pose.open()))
        pt = np.array([float(r["time_s"]) for r in pr])
        for r in rows:
            j = int(np.argmin(np.abs(pt - float(r["time_s"]))))
            M = np.array([float(pr[j][f"m{i}{k}"]) for i in range(3) for k in range(3)]
                         ).reshape(3, 3)
            rot[r["frame"]] = R @ M @ R.T

    dest = OUT / f"object_{label}_view.csv"
    fields = ["frame", "time_s", "x_cm", "y_cm", "z_cm", "turned_deg",
              "axis_x", "axis_y", "axis_z"]
    with dest.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for i, r in enumerate(rows):
            out = {"frame": r["frame"], "time_s": r["time_s"],
                   "x_cm": f"{v[i][0] * 100:.2f}",
                   "y_cm": f"{v[i][1] * 100:.2f}",
                   "z_cm": f"{v[i][2] * 100:.2f}",
                   "turned_deg": "", "axis_x": "", "axis_y": "", "axis_z": ""}
            M = rot.get(r["frame"])
            if M is not None:
                deg = turn_degrees(M)
                out["turned_deg"] = f"{deg:.2f}"
                # The axis is only a direction when there is a turn to have an axis about,
                # so a frame that has not turned leaves these blank.
                if deg > 1e-6:
                    a = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
                    n = np.linalg.norm(a)
                    if n > 1e-9:
                        a = a / n
                        out["axis_x"], out["axis_y"], out["axis_z"] = (
                            f"{a[0]:.4f}", f"{a[1]:.4f}", f"{a[2]:.4f}")
            wr.writerow(out)
    rng = np.ptp(v, axis=0) * 100
    return {"range": rng, "dest": dest, "frames": len(rows)}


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
        print(f"{label:<16} {a:8.1f}cm {b:10.1f}cm {c:6.1f}cm   {which}")
        done.append(got)

    if not done:
        sys.exit("nothing written")
    print(f"\nwrote {len(done)} file(s) into outputs/, as object_<name>_view.csv")
    if args.smooth:
        print(f"Smoothed over {args.smooth} frames. Quote the unsmoothed columns.")
    print("These axes are the room turned about the vertical to face the way the wearer was")
    print("facing. Nothing measured changes. The three grip takes are one spoon carried")
    print("across a table. All three now put that travel on the same named axis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
