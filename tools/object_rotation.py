#!/usr/bin/env python3
"""Work out how far the object turned from its own shape, with no wrist involved.

Why this is worth trying. Everything the pipeline reports about orientation comes from the
wrist, because the glasses never say which way an object is facing. HOT3D showed that
substitution is sound to a quarter of a degree while the grip is firm. It says nothing
about an object nobody is holding. A rotation read off the object itself would need no
grip at all.

How it works. The pipeline already recovers a patch of the object's surface every frame.
Lay this frame's patch onto the shape built from the frames before it. The turn that lines
them up is the turn the object made. Add the lined up patch to the shape and carry on.
The shape grows as more of the object comes into view.

    python3 tools/object_rotation.py scoop_01
    python3 tools/object_rotation.py                 # every recording

**The chicken and egg this gets around.** `tools/object_model.py` builds its model using the
wrist's rotation, so that model cannot be used to test the wrist. Here nothing is seeded
from the wrist at any point. Each frame starts its search from the previous frame's answer,
which is a fair guess at thirty frames a second. The first frame is simply declared to be
the object's own frame.

**How we know whether it worked.** The wrist is now a measured reference and no longer
an assumption, so we compare against it. Agreement means the shape carries the rotation and we
no longer need a hand in the picture. Disagreement means the shape does not carry it, which
for a smooth or a symmetric object is exactly what you would expect.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RUNS = REPO / "tools" / "object_runs.csv"

# How many points of each frame take part in the fit. A frame holds a few hundred to a few
# thousand and the fit does not improve past this, so the rest only cost time.
MAX_FRAME_PTS = 1500

# How many points the growing shape is allowed to hold. Past this it is thinned at random,
# which keeps the search cheap and leaves the shape evenly covered.
MAX_MODEL_PTS = 30000

# How close two points have to be to be treated as the same bit of surface. Our depth is
# good to a few centimetres, so pairing anything further apart than this is pairing noise.
PAIR_CM = 3.0

# Rounds of lining up per frame. The turn between neighbouring frames is small, so the fit
# settles quickly and the later rounds only move it by fractions of a degree.
ROUNDS = 12

# A frame holding fewer points than this says too little about a surface to be fitted, so
# it keeps the previous frame's answer and waits for a better one.
MIN_PTS = 60

# The most an object is allowed to turn between one frame and the next, in degrees. At
# thirty frames a second this is 450 degrees a second, which is faster than a hand turns
# anything it is carrying. A fit that asks for more has not found the object in a new
# position. It has slid the patch onto a different part of the shape, which is the failure
# this whole approach is prone to. Once it happens the shape itself is spoiled.
MAX_STEP_DEG = 15.0


def turn_degrees(R):
    """How far a rotation turns, whatever axis it turns about."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def kabsch_rotation(a, b):
    """The rotation that best lays the directions `a` onto the directions `b`.

    Both sets are already measured from their own centre, so there is no shift to find and
    this returns a rotation alone. Why force it to be a rotation ? Because the nearest
    matrix to a cloud of pairings can be a reflection. No real object turns inside out.
    """
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def fit_frame(points, tree, model, guess):
    """The turn that lays this frame's patch onto the shape, starting from `guess`."""
    R = guess.copy()
    for _ in range(ROUNDS):
        # Carry the patch into the shape's frame using the answer so far, then ask which
        # bit of the shape each point has landed nearest.
        moved = points @ R
        d, j = tree.query(moved)
        keep = d < PAIR_CM / 100.0
        # Too few pairs and the fit is being driven by a handful of points, which can swing
        # it a long way. Better to keep the guess than to take an answer built on nothing.
        if keep.sum() < 30:
            return R, int(keep.sum()), float("nan")
        step = kabsch_rotation(moved[keep], model[j[keep]])
        R = R @ step.T
    # How far this frame's answer sits from the one before it. A jump past the limit is a
    # slip, so we keep the previous answer and say the frame was refused.
    moved_on = turn_degrees(guess.T @ R)
    if moved_on > MAX_STEP_DEG:
        return guess, 0, float("nan")
    moved = points @ R
    d, _ = tree.query(moved)
    return R, int((d < PAIR_CM / 100.0).sum()), float(np.median(d) * 100)


def run_one(label):
    """One recording: the turn per frame from the shape, beside the turn from the wrist."""
    clouds = OUT / f"object_{label}_clouds.npz"
    traj = OUT / f"object_{label}_trajectory.csv"
    pose = OUT / f"object_{label}_pose.csv"
    if not (clouds.exists() and traj.exists() and pose.exists()):
        return None

    rows = list(csv.DictReader(traj.open()))
    centre = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                       for r in rows])
    t = np.array([float(r["time_s"]) for r in rows])

    pr = list(csv.DictReader(pose.open()))
    pt = np.array([float(r["time_s"]) for r in pr])
    wrist_deg = np.array([float(r["turned_deg"]) for r in pr])

    z = np.load(clouds)
    keys = sorted(k for k in z.files if k.startswith("frame_"))
    rng = np.random.default_rng(0)

    model = None
    R = np.eye(3)
    ours, resid, pairs = [], [], []
    refused = 0
    for i, k in enumerate(keys):
        p = z[k]
        if len(p) < MIN_PTS:
            ours.append(turn_degrees(R)); resid.append(float("nan")); pairs.append(0)
            continue
        # The object's surface measured from the object's own middle, so what is left
        # between one frame and the next is the turning.
        p = p - centre[i]
        if len(p) > MAX_FRAME_PTS:
            p = p[rng.choice(len(p), MAX_FRAME_PTS, replace=False)]
        if model is None:
            # The first frame defines the object's own frame. There is nothing to line it
            # up against and nothing to measure yet.
            model = p.copy()
            ours.append(0.0); resid.append(0.0); pairs.append(len(p))
            continue
        tree = cKDTree(model)
        R, n, med = fit_frame(p, tree, model, R)
        ours.append(turn_degrees(R)); resid.append(med); pairs.append(n)
        # A refused frame is left out of the shape as well. Folding in a patch we do not
        # believe is how one bad fit poisons every fit after it.
        if n == 0:
            refused += 1
            continue
        # The patch, carried into the object's frame, becomes part of the shape.
        model = np.vstack([model, p @ R])
        if len(model) > MAX_MODEL_PTS:
            model = model[rng.choice(len(model), MAX_MODEL_PTS, replace=False)]

    ours = np.array(ours)
    # Each frame takes the wrist reading nearest it in time, since the two files are
    # written by different tools at different rates.
    w = wrist_deg[[int(np.argmin(np.abs(pt - x))) for x in t]]
    good = ~np.isnan(ours)
    return {"label": label, "frames": int(good.sum()),
            "ours_max": float(np.nanmax(ours)), "wrist_max": float(w.max()),
            "gap_median": float(np.nanmedian(np.abs(ours[good] - w[good]))),
            "gap_worst": float(np.nanmax(np.abs(ours[good] - w[good]))),
            "resid_median": float(np.nanmedian(resid)),
            "pairs_median": float(np.median(pairs)),
            "refused": refused}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to run; default is all of them")
    args = ap.parse_args()

    print(f"{'recording':<16}{'frames':>7}{'turn, shape':>13}{'turn, wrist':>13}"
          f"{'gap, median':>13}{'gap, worst':>12}{'refused':>9}")
    rows = []
    for r in csv.DictReader(RUNS.open()):
        label = r.get("label") or r["recording"]
        if args.only and label not in args.only:
            continue
        got = run_one(label)
        if got is None:
            print(f"{label:<16} needs the cloud, the trajectory and the pose, skipped")
            continue
        rows.append(got)
        print(f"{label:<16}{got['frames']:>7}{got['ours_max']:>12.1f}d"
              f"{got['wrist_max']:>12.1f}d{got['gap_median']:>12.1f}d"
              f"{got['gap_worst']:>11.1f}d{got['refused']:>9}")

    if not rows:
        sys.exit("nothing to run")
    dest = OUT / "object_rotation.csv"
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {dest.relative_to(REPO)}")
    print("The turn from the shape owes nothing to the hand. The turn from the wrist is the")
    print("one HOT3D measured as right to a quarter of a degree, so it is what we check")
    print("against. A small gap means the shape carries the rotation on its own.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
