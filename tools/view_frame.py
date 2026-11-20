#!/usr/bin/env python3
"""Define fixed display axes across the wearer, away from them and up.

Project the camera's facing direction near the window start onto the horizontal plane.
This defines forward; right is perpendicular to forward and up. The resulting display
axes stay fixed through the action.

Example: python3 tools/view_frame.py scoop_01 Use --smooth 9 to inspect smoothed
position ranges. This tool prints a report and writes no results. Its helpers are also
used by the drawing tools. Smoothing changes the displayed estimates and does not
establish better physical accuracy.
"""

from project_paths import artifact, SUMMARIES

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
OUT = SUMMARIES
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# Use positive room z as up. Only the horizontal directions are changed for display.
UP = np.array([0.0, 0.0, 1.0])


def view_rotation(recording, t_s, reach=2.0):
    """Return a room-to-display rotation and the time gap to the selected glasses pose.

    Use the nearest accepted VIO pose within reach seconds of t_s. Combine it with
    camera mounting calibration, project camera forward onto the floor and build
    right/forward/up directions. Return an unavailable result when the data cannot
    define those axes.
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
        # Keep accepted VIO samples with good pose quality when choosing the display
        # orientation.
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
    # If the camera points almost vertically, its horizontal projection cannot define a
    # reliable forward direction.
    if n < 1e-3:
        return None, float("nan")
    fwd /= n
    return np.stack([np.cross(fwd, UP), fwd, UP]), gap


def smooth(a, window):
    """Smooth each position coordinate with a local quadratic Savitzky-Golay filter.

    Use an odd window fitting the sample count. This can make a display easier to follow
    but can also change curves and movement measures.
    """
    if window < 5:
        return a
    from scipy.signal import savgol_filter
    # Use an odd smoothing window that fits inside the available samples.
    n = min(window, len(a) if len(a) % 2 else len(a) - 1)
    if n < 5:
        return a
    return savgol_filter(a, n, 2, axis=0)


def run_one(label, row, window):
    """Calculate one trajectory's ranges along the display axes and return them for
    printing.
    """
    traj = artifact(label, "trajectory.csv")
    if not traj.exists():
        return None
    R, gap = view_rotation(row["recording"], float(row["start_s"]))
    if R is None:
        return None

    rows = list(csv.DictReader(traj.open()))
    w = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                  for r in rows])
    # Subtract the first object position and express displacement in the fixed display axes.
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
        # Report when the closest accepted pose is more than 0.05 seconds from the requested
        # display reference time.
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
