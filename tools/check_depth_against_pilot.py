#!/usr/bin/env python3
"""Check our stereo depth against Meta's depth ground truth.

Why this matters. Depth is what everything else sits on. Until now it had been checked
against four points, the hand positions the glasses work out on their own chip, where three
agreed within 8 mm. Four points is thin for the foundation of the whole pipeline.

Meta's Aria Gen 2 Pilot Dataset ships a depth map for every frame of `cook_0`, the same
recording we already run the tracker on. This compares our reconstruction of the avocado
against their depth at the same pixels.

    python3 tools/check_depth_against_pilot.py

It needs `reference/pilot_cook_0_depth/` and the pipeline already run on `cook0_avocado`,
which `docs/status.md` explains how to set up. It writes `outputs/depth_vs_pilot.csv`.

**No camera pose is used anywhere in this.** Their world frame and ours disagree by 13 cm
over five seconds, because their poses are globally optimised while ours come from the
on-device VIO. That is far too much to measure a centimetre with. So the comparison happens
inside the camera frame: our points go back to the device frame using the same transform
the pipeline used to leave it, which cancels exactly, then into the camera with the fixed
calibration. Nothing time varying enters.

**Their depth is range along the ray. It is not depth along z.** That is not written down
anywhere we could find. It shows up as an error that grows with distance from the centre of
the image, reaching 9 cm at the edge against 0.4 cm in the middle, which is exactly the
`sqrt(1 + (r/f)^2)` you would expect. Comparing our range against theirs flattens it.

What it finds. Our depth agrees with theirs to a median of about 3.5 cm over 53,842 points
in 120 frames. Read that against the 0.69 cm in `docs/status.md`, which is a different
thing. That one is how much a still object wobbles. This one is accuracy against an
independent source.

Two reasons to read 3.5 cm as an upper bound on the error. The
avocado is small, held and moving, which is the hardest thing in the frame for either
method. And our mask takes in some pixels at the object's edge, where the true depth jumps
to whatever is behind it.
"""

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"

# Their depth frames and ours both run at 30 Hz, so a pair further apart than this in time
# is not the same instant and is dropped.
MATCH_S = 0.02

# The camera their depth is rendered for. Their pinhole has its principal point within a
# pixel of this one's. An undistortion to a linear model keeps the camera's own axes, so
# the transform from the device is the one in the recording's calibration.
CAMERA = "slam-front-left"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", default="cook0_avocado", help="the pipeline run to check")
    ap.add_argument("--depth", default="reference/pilot_cook_0_depth",
                    help="folder holding their depth pngs and the camera json")
    ap.add_argument("--recording", default="reference/pilot_cook_0/cook_0.vrs")
    args = ap.parse_args()

    depth_dir = REPO / args.depth
    cam_json = depth_dir / "pinhole_camera_parameters.json"
    traj = OUT / f"object_{args.label}_trajectory.csv"
    clouds = OUT / f"object_{args.label}_clouds.npz"
    for f in (cam_json, traj, clouds):
        if not f.exists():
            sys.exit(f"missing {f.relative_to(REPO)}")

    provider = data_provider.create_vrs_data_provider(str(REPO / args.recording))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    first_ns = provider.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    cal = provider.get_device_calibration()
    # Device to camera. Inverted once here, since every point needs it.
    T_cam_dev = np.linalg.inv(
        np.asarray(cal.get_transform_device_sensor(CAMERA).to_matrix()).reshape(4, 4))

    # The same VIO poses the pipeline used. They are applied in reverse here, so any error
    # in them cancels and the comparison does not depend on them being right.
    vid = provider.get_stream_id_from_label("vio")
    vt, vM = [], []
    for i in range(provider.get_num_data(vid)):
        v = provider.get_vio_data_by_index(vid, i)
        if v.status != VioStatus.VALID:
            continue
        vt.append((v.capture_timestamp_ns - first_ns) / 1e9)
        vM.append(np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                             .to_matrix()).reshape(4, 4))
    vt, vM = np.array(vt), np.stack(vM)

    meta = json.loads(cam_json.read_text())
    fu, fv, u0, v0 = meta[0]["camera"]["Parameters"]
    have = sorted(int(Path(f).stem.split("_")[-1])
                  for f in glob.glob(str(depth_dir / "depth_*.png")))
    their_t = np.array([(meta[i]["frameTimestampNs"] - first_ns) / 1e9 for i in have])

    rows = list(csv.DictReader(traj.open()))
    z = np.load(clouds)

    per_frame, all_err, all_rad = [], [], []
    for k, r in enumerate(rows):
        t = float(r["time_s"])
        di = int(np.argmin(np.abs(their_t - t)))
        if abs(their_t[di] - t) > MATCH_S:
            continue
        pts = z.get(f"frame_{k:03d}")
        if pts is None or len(pts) < 20:
            continue

        M = vM[int(np.argmin(np.abs(vt - t)))]
        # Room back to device, then device to camera. The first undoes exactly what the
        # pipeline did, so the VIO pose cancels.
        dev = (pts - M[:3, 3]) @ M[:3, :3]
        cam = dev @ T_cam_dev[:3, :3].T + T_cam_dev[:3, 3]
        cam = cam[cam[:, 2] > 0.05]
        if len(cam) < 20:
            continue

        u = fu * cam[:, 0] / cam[:, 2] + u0
        v = fv * cam[:, 1] / cam[:, 2] + v0
        on = (u >= 0) & (u < 512) & (v >= 0) & (v < 512)
        if on.sum() < 20:
            continue

        png = np.array(Image.open(depth_dir / f"depth_{have[di]:08d}.png"))
        theirs = png[v[on].astype(int), u[on].astype(int)].astype(float) / 1000.0
        good = theirs > 0
        if good.sum() < 20:
            continue

        # Range along the ray on both sides, for the reason in the docstring.
        ours = np.linalg.norm(cam[on][good], axis=1)
        theirs = theirs[good]
        err = ours - theirs
        all_err.append(err)
        all_rad.append(np.hypot(u[on][good] - u0, v[on][good] - v0))
        per_frame.append({"time_s": round(t, 3), "points": int(good.sum()),
                          "median_err_cm": round(float(np.median(err)) * 100, 2)})

    if not per_frame:
        sys.exit("no frame could be compared")

    err = np.concatenate(all_err)
    rad = np.concatenate(all_rad)
    print(f"{len(per_frame)} frames compared, {len(err):,} points\n")
    print(f"our depth minus theirs, over every point")
    print(f"  median        {np.median(err) * 100:+6.2f} cm")
    print(f"  middle 80%    {np.percentile(err, 10) * 100:+6.2f} to "
          f"{np.percentile(err, 90) * 100:+6.2f} cm")
    print()
    print("against distance from the centre of the image, which is the check that the")
    print("comparison itself is sound. A pattern here would mean the geometry is wrong.")
    for lo, hi in ((0, 120), (120, 180), (180, 260)):
        m = (rad >= lo) & (rad < hi)
        if m.sum() > 200:
            print(f"  {lo:3d} to {hi:3d} px: {np.median(err[m]) * 100:+6.2f} cm   "
                  f"n = {m.sum():,}")

    dest = OUT / "depth_vs_pilot.csv"
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_frame[0]))
        w.writeheader()
        w.writerows(per_frame)
    print(f"\nwrote {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
