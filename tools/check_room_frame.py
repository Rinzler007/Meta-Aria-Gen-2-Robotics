#!/usr/bin/env python3
"""How much of the head's movement does the room conversion actually remove ?

The glasses report where an object is relative to a camera on your head. Turn your head and
a cup that never moved changes its reported position. The pipeline chains that with the
odometry the glasses run on their own chip, which should take the head back out.

This measures whether it does, using the one object whose right answer is known. The red
bowl in `scoop_01` is never touched, so every centimetre it appears to move is error.

    python3 tools/check_room_frame.py
    python3 tools/check_room_frame.py --label scoop_01_bowl

**The conversion works and it is not complete.** Seen from the glasses the bowl wanders
2.82 cm on average and fills a 13.9 cm box. In room coordinates that falls to 0.85 cm and
6.1 cm, so most of the head is gone. The typical frame, which is the median, is out by
0.69 cm, and that is the error bar this project quotes on every object position. What is
left still follows the head, correlating +0.85 with how far the head has moved. A
conversion that had removed the head entirely would leave something that does not care
where the head is.

**What is left is a real position error, not a trick of the averaging.** The object's
position is the centre of whatever points stereo recovered that frame. A different part of
the bowl is visible from each angle, so that centre moves even when nothing else does.
That could have explained all of it. It does not. Sliding one frame's surface onto the next
one's, which ignores the centre entirely, still finds 0.22 cm of the 0.29 cm jump between
neighbouring frames. Seventy eight per cent of it is the bowl genuinely appearing to move.

Timing is not the cause either. The odometry arrives at 10 Hz and the high frequency stream
at 750 Hz. Swapping one for the other changed nothing.

So that 0.69 cm error bar is not pure noise. Part of it is driven by the head, which means
it will not average away and it will be worse in a recording where somebody moves about
more.
"""

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"


def kabsch(a, b):
    """The rotation and shift that best lays points `a` onto points `b`."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    # A negative determinant would be a reflection, which no real movement can be.
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", default="scoop_01_bowl",
                    help="a tracked object that never moves, so its right answer is known")
    ap.add_argument("--recording", default="scoop_01")
    args = ap.parse_args()

    traj = OUT / f"object_{args.label}_trajectory.csv"
    clouds = OUT / f"object_{args.label}_clouds.npz"
    if not traj.exists() or not clouds.exists():
        sys.exit(f"missing outputs for {args.label}")
    vrs = sorted(glob.glob(str(REPO / "recordings" / f"{args.recording}_*.vrs")))
    if not vrs:
        sys.exit(f"no recording matching {args.recording}_*.vrs")

    rows = list(csv.DictReader(traj.open()))
    t = np.array([float(r["time_s"]) for r in rows])
    dev = np.array([[float(r["device_x"]), float(r["device_y"]), float(r["device_z"])]
                    for r in rows])
    room = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                     for r in rows])

    p = data_provider.create_vrs_data_provider(vrs[0])
    rgb = p.get_stream_id_from_label("camera-rgb")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    vid = p.get_stream_id_from_label("vio")
    vt, vM = [], []
    for i in range(p.get_num_data(vid)):
        v = p.get_vio_data_by_index(vid, i)
        if v.status != VioStatus.VALID:
            continue
        vt.append((v.capture_timestamp_ns - first) / 1e9)
        vM.append(np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                             .to_matrix()).reshape(4, 4))
    vt, vM = np.array(vt), np.stack(vM)
    head = vM[[int(np.argmin(np.abs(vt - x))) for x in t]][:, :3, 3]

    # How far the bowl appears to sit from its own median position, frame by frame. The
    # median of that is the typical frame and the mean is pulled about by the worst ones,
    # so both are worth seeing. The documents quote the median as the error bar.
    off = lambda a: np.linalg.norm(a - np.median(a, 0), axis=1) * 100
    wander = lambda a: off(a).mean()
    typical = lambda a: float(np.median(off(a)))
    box = lambda a: float(np.linalg.norm(a.max(0) - a.min(0)) * 100)

    print(f"{args.label}, {len(t)} frames. It never moves, so every number here is error.\n")
    print(f"{'':<24} {'typical frame':>14} {'average':>9} {'box':>9}")
    print(f"{'seen from the glasses':<24} {typical(dev):12.2f}cm {wander(dev):8.2f}cm {box(dev):8.1f}cm")
    print(f"{'in room coordinates':<24} {typical(room):12.2f}cm {wander(room):8.2f}cm {box(room):8.1f}cm")
    print(f"\nthe room conversion removes {(1 - wander(room)/wander(dev)) * 100:.0f} per cent of it.")

    err = np.linalg.norm(room - np.median(room, 0), axis=1)
    moved = np.linalg.norm(head - np.median(head, 0), axis=1)
    print(f"\nwhat is left still follows the head: correlation {correlation(err, moved):+.2f}")
    print("a conversion that had removed the head would leave something near zero here.")

    # Is the leftover a real position error ? It could be the centre of a different patch.
    z = np.load(clouds)
    keys = sorted(k for k in z.files if k.startswith("frame_"))
    cent, surf = [], []
    for a, b in zip(keys[:-1], keys[1:]):
        pa, pb = z[a], z[b]
        if len(pa) < 100 or len(pb) < 100:
            continue
        cent.append(np.linalg.norm(pb.mean(0) - pa.mean(0)) * 100)
        tree, cur = cKDTree(pa), pb.copy()
        for _ in range(10):
            d, j = tree.query(cur)
            m = d < 0.02
            if m.sum() < 50:
                break
            R, tt = kabsch(cur[m], pa[j[m]])
            cur = cur @ R.T + tt
        surf.append(np.linalg.norm(cur.mean(0) - pb.mean(0)) * 100)

    if cent:
        c, s = float(np.median(cent)), float(np.median(surf))
        print(f"\nbetween neighbouring frames the centre jumps {c:.2f} cm.")
        print(f"sliding one surface onto the next, which ignores the centre, finds {s:.2f} cm.")
        print(f"so {s / c * 100:.0f} per cent of it is the object genuinely appearing to move,")
        print("and the rest is the centre of a different patch of it each frame.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
