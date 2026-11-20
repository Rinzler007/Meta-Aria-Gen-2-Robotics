#!/usr/bin/env python3
"""Attempt to combine surface snapshots from several times into one object cloud.

Each snapshot contains visible surface points in room coordinates. The builder centres
each group and applies the relative pose rotation before stacking the groups. Its
current coordinate-basis mismatch is documented in docs/status.md.

Example: python3 tools/object_model.py pour_01 The command saves a model NPZ only when
its trimmed spread is smaller than the original stack. Treat it as an alignment
diagnostic.
"""

from project_paths import artifact, saved_labels, label_for, SUMMARIES

import argparse
import csv
import re
from pathlib import Path

import sys

import numpy as np
from shared import width_cm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = SUMMARIES


def load_pose(name):
    """Read relative rotations and translations from a saved pose table.

    The m columns are measured from the first retained pose. Their translations use the
    initial reference axes; room_m holds the room-coordinate version.
    """
    f = artifact(name, "pose.csv")
    if not f.exists():
        return None
    t, R, p = [], [], []
    for row in csv.DictReader(f.open()):
        m = np.array([float(row[f"m{i}{j}"]) for i in range(3) for j in range(4)]).reshape(3, 4)
        t.append(float(row["time_s"]))
        R.append(m[:, :3])
        p.append(m[:, 3])
    return np.array(t), np.stack(R), np.stack(p)


def build(name):
    """Return the attempted combined cloud and pose arrays or None if required inputs do
    not match.
    """
    npz = artifact(name, "clouds.npz")
    traj = artifact(name, "trajectory.csv")
    got = load_pose(name)
    if not npz.exists() or not traj.exists() or got is None:
        return None
    pt, pR, pp = got

    rows = list(csv.DictReader(traj.open()))
    ct = np.array([float(r["time_s"]) for r in rows])
    # Read object centres from the trajectory's room columns, in the same coordinates as the
    # surface points.
    centre = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                       for r in rows])
    z = np.load(npz)
    keys = sorted(k for k in z.files if k.startswith("frame_"))
    if len(keys) != len(ct):
        # Require one successful-frame cloud per trajectory row before pairing them in
        # order.
        return None

    pooled = []
    for i, (k, tc) in enumerate(zip(keys, ct)):
        pts = z[k]
        if len(pts) < 5:
            continue
        j = int(np.argmin(np.abs(pt - tc)))
        if abs(pt[j] - tc) > 0.05:
            continue
        # Subtract each frame's room-coordinate centre, then apply the saved relative
        # rotation. This attempts to remove movement and turning. The rotation uses initial-
        # wrist axes while the point offsets use room axes, so the coordinate bases need
        # review. See docs/status.md.
        pooled.append((pts - centre[i]) @ pR[j])
    if not pooled:
        return None
    return np.vstack(pooled), pt, pR, pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()

    runs = sorted((artifact(label, "clouds.npz") for label in saved_labels()))
    done = 0
    print(f"{'object':<14} {'frames':>7} {'points':>10} {'stack':>8} {'model':>8}  shrink")
    for npz in runs:
        name = label_for(npz)
        if a.only and name not in a.only:
            continue
        built = build(name)
        if built is None:
            continue
        pooled, pt, pR, pp = built

        z = np.load(npz)
        keys = [k for k in z.files if k.startswith("frame_")]
        stack = np.vstack([z[k] for k in keys])
        # Compare the original stacked cloud and the attempted aligned cloud using the same
        # trimmed bounding-box diagonal.
        d_stack = width_cm(stack)
        d_model = width_cm(pooled)

        # Write a model archive only if its measured spread is smaller than the stacked
        # cloud. A smaller spread alone does not establish the correct shape.
        better = d_model < d_stack
        if better:
            np.savez_compressed(artifact(name, "model.npz"),
                                model=pooled.astype(np.float32),
                                pose_time_s=pt, pose_rotation=pR, pose_position=pp)
            done += 1
        print(f"{name:<14} {len(keys):>7} {len(pooled):>10,} {d_stack:7.1f}cm {d_model:7.1f}cm  "
              f"{(1 - d_model / d_stack) * 100:4.0f}%  {'written' if better else 'discarded'}")

    print(f"\nwrote {done} of {len(runs)} models into outputs/")
    print("Stack is how wide the per frame clouds are laid along the path. Model is how wide")
    print("they are once the pose is taken out, across the middle 98 per cent. A model wider")
    print("than its stack means the pose scattered the points, so it is discarded.")


if __name__ == "__main__":
    main()
