#!/usr/bin/env python3
"""Merge each frame's surface into one model of the object.

Each frame holds the side of the object the cameras could see at that instant. Stack those
along the path the object travelled and you get a smear, with the shape of the thing and
the route it took tangled together. One frame gives you the shape with hardly any points.
The stack gives you plenty of points and the wrong shape.

Pulling them apart needs the object's pose in each frame. With it, every frame's points can
be carried back into the object's own frame, where the object stands still and the path
falls away. Pooled there they describe one object seen from many angles.

    python3 tools/object_model.py
    python3 tools/object_model.py pour_01

A spoon comes out 14 to 21 cm across, a soup tin 14 to 16 and a jug 47 to 52, from stacks
that ran 37 to 79 cm. So for a carried object most of what the stack held was the journey.
The red bowl barely shrinks, because it never moved, so its stack was already the object.

The jugs are the weak case, because a jug turns most while being carried and is therefore
most exposed to a rough rotation.

This builds the model, measures it against the stack and keeps it only where it is really
narrower. A model that comes out wider is thrown away.
"""

import argparse
import csv
import re
from pathlib import Path

import sys

import numpy as np
from shared import width_cm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = REPO / "outputs"


def load_pose(name):
    """The turn and the movement for every frame, read from the pose file.

    That file measures every row from the first frame, so its movement column is how far
    the object has gone since the window opened. It is not where the object is in the room.
    The comment in `build` explains why that difference matters.
    """
    f = OUT / f"object_{name}_pose.csv"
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
    """Pool every frame's points into the object's own frame."""
    npz = OUT / f"object_{name}_clouds.npz"
    traj = OUT / f"object_{name}_trajectory.csv"
    got = load_pose(name)
    if not npz.exists() or not traj.exists() or got is None:
        return None
    pt, pR, pp = got

    rows = list(csv.DictReader(traj.open()))
    ct = np.array([float(r["time_s"]) for r in rows])
    # Where the object actually is in the room, frame by frame. This is the centre the
    # points have to be taken about before the rotation is undone and it has to come from
    # here because the pose file carries displacement since the touch instead.
    centre = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                       for r in rows])
    z = np.load(npz)
    keys = sorted(k for k in z.files if k.startswith("frame_"))
    if len(keys) != len(ct):
        # The trajectory only carries frames where points were found, so the clouds and the
        # rows line up one to one by construction. A mismatch means something else is wrong.
        return None

    pooled = []
    for i, (k, tc) in enumerate(zip(keys, ct)):
        pts = z[k]
        if len(pts) < 5:
            continue
        j = int(np.argmin(np.abs(pt - tc)))
        if abs(pt[j] - tc) > 0.05:
            continue
        # Undo this frame's pose. Centre the points on where the object was standing,
        # then turn them back by however far it had turned. What is left is the object
        # sitting still in its own frame.
        #
        # The centre must be the object's position in the room. The pose file's own
        # translation is how far it has moved since the start, which is only a few
        # centimetres. Using that would leave the points sitting two thirds of a metre
        # from the room's origin. The turn would then swing them around on that long arm
        # and spread a jug into a cloud a metre wide.
        pooled.append((pts - centre[i]) @ pR[j])
    if not pooled:
        return None
    return np.vstack(pooled), pt, pR, pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()

    runs = sorted(OUT.glob("object_*_clouds.npz"))
    done = 0
    print(f"{'object':<14} {'frames':>7} {'points':>10} {'stack':>8} {'model':>8}  shrink")
    for npz in runs:
        name = re.sub(r"^object_|_clouds\.npz$", "", npz.name)
        if a.only and name not in a.only:
            continue
        built = build(name)
        if built is None:
            continue
        pooled, pt, pR, pp = built

        z = np.load(npz)
        keys = [k for k in z.files if k.startswith("frame_")]
        stack = np.vstack([z[k] for k in keys])
        # How wide the smear is against how wide the object is. A big drop means the
        # stack was mostly travel. Both are measured the same way, trimming the outer 1
        # per cent at each end. Measuring them differently would show a drop even where
        # the pose had done nothing at all.
        d_stack = width_cm(stack)
        d_model = width_cm(pooled)

        # A model wider than the stack it came from has been scattered by the pose.
        # It was never assembled by it, so it is measured and discarded. Nothing is written out.
        better = d_model < d_stack
        if better:
            np.savez_compressed(OUT / f"object_{name}_model.npz",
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
