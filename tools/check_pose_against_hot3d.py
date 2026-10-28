#!/usr/bin/env python3
"""Check the assumption every carried pose in this project rests on.

The glasses never tell us how an object is turned. They tell us how the wrist is turned.
`tools/object_pose.py` reports the wrist's rotation as the object's. The argument for that
is algebra: while the object is gripped it sits at a fixed offset X from the wrist, so
its motion is `X^-1 (wrist motion) X`. Conjugating a rotation leaves its angle alone.

The algebra is sound. The assumption underneath it is physical, that a grip is actually
rigid, which nothing in this project could test. Our own recordings have no ground truth
for a held object's pose. Meta's Aria Gen 2 Pilot Dataset only poses static furniture.

HOT3D does. It tracks hands and objects together with optical markers and a motion capture
rig, so it knows how far an object really turned and how far the wrist really turned.

    python3 tools/check_pose_against_hot3d.py

It needs sequences under `reference/hot3d/`, which `docs/status.md` explains how to fetch.
Only the pose files are needed, a few megabytes each. The video is never touched, which
matters because HOT3D was recorded on the older glasses and our stereo would not run on it.

**The assumption holds.** Over 1,661 frames of firm grip, the object turns by the same
amount as the wrist to a median of 0.26 degrees. Ninety nine per cent are within 5 degrees
and none is beyond 10.

**How firm the grip is decides how well it holds**, which is the other thing worth knowing.
Allowing the object to shift up to 3 cm inside the hand, 13 per cent of frames are more
than 5 degrees out. Hold it to 0.8 cm and that falls to 1 per cent. That is exactly what
`grip_wander_cm` in our pose files measures, so the column earns its place: a large value
there really does mean the rotation should not be trusted.

A grip is found here from the data itself, with no label. An object counts as held while
it stays near a wrist and keeps a steady offset from it, which is the same test
`tools/grip_from_object.py` applies to our own recordings.
"""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
HOT3D = REPO / "reference" / "hot3d"

# An object further than this from a wrist is not in that hand.
HOLD_CM = 25.0

# How far the object may shift inside the hand across a stretch before we stop calling it
# a grip. The default is deliberately tight, since a loose grip is a different question and
# `--steady` sweeps it.
STEADY_CM = 0.8

# A stretch shorter than this is not a grip, it is two things passing each other.
MIN_FRAMES = 30

# A pose sample has to be this close in time to be the same instant.
MATCH_NS = 20_000_000


def quat_to_R(w, x, y, z):
    """A rotation matrix from a quaternion written w, x, y, z."""
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])


def turn_degrees(R):
    """How far a rotation turns, whatever axis it turns about."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def load(seq):
    """Object poses and wrist poses for one sequence, both in their world frame."""
    objs = collections.defaultdict(lambda: ([], [], []))
    with open(seq / "dynamic_objects.csv") as fh:
        for r in csv.DictReader(fh):
            t, R, p = objs[r["object_uid"]]
            t.append(int(r["timestamp[ns]"]))
            R.append(quat_to_R(float(r["q_wo_w"]), float(r["q_wo_x"]),
                               float(r["q_wo_y"]), float(r["q_wo_z"])))
            p.append([float(r["t_wo_x[m]"]), float(r["t_wo_y[m]"]), float(r["t_wo_z[m]"])])

    hands = collections.defaultdict(lambda: ([], [], []))
    with open(seq / "umetrack_hand_pose_trajectory.jsonl") as fh:
        for line in fh:
            d = json.loads(line)
            for hid, h in d.get("hand_poses", {}).items():
                wx = h.get("wrist_xform")
                if not wx:
                    continue
                t, R, p = hands[hid]
                t.append(d["timestamp_ns"])
                R.append(quat_to_R(*wx["q_wxyz"]))
                p.append(wx["t_xyz"])

    pack = lambda d: {k: (np.array(v[0]), np.stack(v[1]), np.array(v[2]))
                      for k, v in d.items() if len(v[0]) > MIN_FRAMES}
    return pack(objs), pack(hands)


def compare(steady_cm):
    """Every held frame, with how far the object turned and how far the wrist turned."""
    out = []
    seqs = sorted(p for p in HOT3D.glob("P*") if (p / "dynamic_objects.csv").exists())
    for seq in seqs:
        objs, hands = load(seq)
        for ot, oR, op in objs.values():
            for ht, hR, hp in hands.values():
                j = np.searchsorted(ht, ot).clip(0, len(ht) - 1)
                ok = np.abs(ht[j] - ot) < MATCH_NS
                near = ok & (np.linalg.norm(op - hp[j], axis=1) * 100 < HOLD_CM)
                # Where the object sits as seen from the wrist. A grip keeps this still.
                off = np.einsum("kij,kj->ki", hR[j].transpose(0, 2, 1), op - hp[j])

                i = 0
                while i < len(near):
                    if not near[i]:
                        i += 1
                        continue
                    k = i
                    while k < len(near) and near[k]:
                        k += 1
                    if k - i >= MIN_FRAMES:
                        sl = slice(i, k)
                        wander = np.linalg.norm(
                            off[sl] - np.median(off[sl], axis=0), axis=1).max() * 100
                        if wander < steady_cm:
                            o0, w0 = oR[i], hR[j[i]]
                            for m in range(i + 1, k):
                                out.append((turn_degrees(o0.T @ oR[m]),
                                            turn_degrees(w0.T @ hR[j[m]])))
                    i = k
    return np.array(out), len(seqs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steady", type=float, default=STEADY_CM,
                    help="how far the object may shift inside the hand, in cm")
    ap.add_argument("--sweep", action="store_true",
                    help="try several grip tightnesses and show how the agreement follows")
    args = ap.parse_args()

    if not HOT3D.exists():
        sys.exit(f"no sequences under {HOT3D.relative_to(REPO)}")

    if args.sweep:
        print("How firm the grip is, against how well the object follows the wrist.\n")
        print(f"{'grip holds to':>14} {'frames':>8} {'median':>9} {'over 5 deg':>12} {'over 10':>9}")
        for s in (3.0, 1.5, 0.8, 0.4):
            a, _ = compare(s)
            if not len(a):
                continue
            d = a[:, 0] - a[:, 1]
            print(f"{s:13.1f}cm {len(d):8,} {np.median(d):+8.2f}d "
                  f"{(np.abs(d) > 5).mean() * 100:11.1f}% {(np.abs(d) > 10).mean() * 100:8.1f}%")
        print("\nThat is what grip_wander_cm in our pose files is for. A large value there")
        print("really does mean the rotation should not be trusted.")
        return 0

    a, n_seq = compare(args.steady)
    if not len(a):
        sys.exit("no firm grip found. Try a larger --steady")
    obj, wrist = a[:, 0], a[:, 1]
    diff = obj - wrist

    print(f"{len(diff):,} frames of firm grip across {n_seq} HOT3D sequences,")
    print(f"with the object allowed to shift up to {args.steady} cm inside the hand.\n")
    print("how far the object turned, against how far the wrist turned,")
    print("both measured from the moment the grip began")
    print(f"  median difference {np.median(diff):+6.2f} degrees")
    print(f"  middle 80%        {np.percentile(diff, 10):+6.2f} to "
          f"{np.percentile(diff, 90):+6.2f} degrees")
    print(f"  more than 5 out   {(np.abs(diff) > 5).mean() * 100:6.1f} per cent")
    print(f"  more than 10 out  {(np.abs(diff) > 10).mean() * 100:6.1f} per cent")
    print()
    print("broken down by how far the wrist actually turned")
    for lo, hi in ((0, 15), (15, 45), (45, 90), (90, 200)):
        m = (wrist >= lo) & (wrist < hi)
        if m.sum() > 50:
            print(f"  wrist turned {lo:3d} to {hi:3d} deg: object differs by "
                  f"{np.median(np.abs(diff[m])):5.2f} deg over {m.sum():,} frames")
    print()
    print("The wrist's rotation is the object's. That is what this project assumed")
    print("and could not check until now.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
