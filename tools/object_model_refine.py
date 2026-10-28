#!/usr/bin/env python3
"""Build one 3D model of a carried object, correcting the rotation the wrist gives.

`tools/object_model.py` pools every frame's points into the object's own frame using the
wrist's rotation. That works. What it leaves behind is the rotation error. The object slides
1.5 to 5 cm inside the grip across a window, which at the 15 cm between wrist and object is
around 20 degrees. That is far too rough to lay two views of a jug on top of each other.
The jugs are where it shows.

This fits every frame to the same growing model. The wrist pose puts a frame roughly in
place, a fit corrects it against everything gathered so far, then the corrected points join
the model. Nothing is multiplied together, so an error in one frame stays in that frame.

Why not fit each frame to the one before it. That was tried and it drifts, for the reason
in `tools/object_pose.py`. A hundred fits in a row are a random walk.

    python3 tools/object_model_refine.py
    python3 tools/object_model_refine.py pour_01 pick_02
    python3 tools/object_model_refine.py --passes 6     # see the note below

It prints three widths so they can be read against each other: the stack, the model using
the wrist alone and the model after correction. A width is measured across the middle 98
per cent, so one stray point cannot set it. The model is written to
`outputs/object_<label>_model_refined.npz` only when it is narrower than both.

What it found. The correction earns its place on the objects that turn and changes little
on the ones that do not. All three jugs come in to about 45 cm. The spoons and the tins
move a centimetre or two either way, which says the wrist rotation was already good enough
for them. Nine of the thirteen windows end up narrower than both and are written out.

**Fitting every frame more than once makes it worse.** The obvious next step is to re-fit
each frame to the finished model and repeat, so that the early frames stop being fitted to
a model that barely exists yet. Run `--passes 6` and it is worse on eight of the thirteen
objects. `pour_03` goes from 44.0 cm to 51.8. A model that is already blurred gives every
frame somewhere comfortable to slide to. Each pass blurs it further. The single
forward pass has an accidental discipline: the first frames anchor the model before it can
spread.

One warning on the residuals. A frame sits a median of 0.7 to 3.3 mm from the model it was
fitted to, far tighter than the model is wide. A fit can settle snugly in the wrong place
on a smooth surface, so a small residual is no evidence the frame landed correctly. Read
the width.


"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = REPO / "outputs"

import object_model as om

# How many rounds of fitting each frame gets. The wrist already puts the frame within about
# twenty degrees, so this is a correction and not a search and a handful of rounds is
# enough for one. More rounds mostly give a smooth surface more chances to slide.
ICP_ROUNDS = 15

# A pair further apart than this is not the same bit of surface seen twice. It is one
# frame's point and some unrelated part of the model and letting it vote drags the fit
# towards whatever else is nearby. Three centimetres is wide enough to close a twenty
# degree error on an object the size of a jug and tight enough to reject the far side.
PAIR_CM = 3.0

# How many points the model is allowed to carry. Every frame adds a few hundred and the
# nearest neighbour search is what costs time, so the model is thinned as it grows. The
# thinning is random, which keeps the surface evenly covered. Keeping the newest points
# would quietly turn the model back into the last few frames.
MAX_MODEL = 20000

# A frame with fewer points than this says nothing about rotation. Fitting it would be
# fitting noise, so its points are placed by the wrist alone and it does not vote.
MIN_POINTS = 30

# How many times every frame is fitted. One, because more makes it worse, which is measured
# and explained in the docstring. `--passes` is kept so that result can be reproduced.
PASSES = 1


def kabsch(a, b):
    """The rotation and translation that best carries points `a` onto points `b`.

    This is the closed form least squares answer and it is worth saying why the last step is
    there. The singular value decomposition gives the best orthogonal matrix and an
    orthogonal matrix can be a reflection as well as a rotation. A reflection would fit a
    mirrored copy of the object onto itself and score beautifully while being physically
    impossible, so when the determinant comes out negative we flip the smallest singular
    direction, which is the cheapest correction that lands back on a true rotation.
    """
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _S, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def fit_to_model(pts, tree, model):
    """Correct one frame's placement against the model gathered so far.

    Returns the rotation and translation to apply and the median distance left over, which
    is how we tell a fit that found the surface from one that gave up.
    """
    R_total = np.eye(3)
    t_total = np.zeros(3)
    current = pts
    residual = np.inf
    for _ in range(ICP_ROUNDS):
        dist, idx = tree.query(current)
        keep = dist < PAIR_CM / 100.0
        # Too few surviving pairs and there is nothing to fit. We stop and hand back
        # whatever correction we had reached, which may be none at all.
        if keep.sum() < MIN_POINTS:
            break
        R, t = kabsch(current[keep], model[idx[keep]])
        current = current @ R.T + t
        # The corrections compose, so the caller gets one rotation and one translation.
        # A list of fifteen small ones would be the same answer in a harder shape.
        R_total = R @ R_total
        t_total = R @ t_total + t
        residual = float(np.median(dist[keep]))
    return R_total, t_total, residual


def refine(name, passes=PASSES):
    """Pool the frames into the object frame, correcting each one against the model.

    The first pass goes through the frames in order, fitting each to everything gathered so
    far. That leaves the early frames fitted to almost nothing, since the model barely
    exists when they arrive. Every pass after it re-fits every frame to the finished model
    from the pass before, so each frame finally sees the whole object.
    """
    built = om.build(name)
    if built is None:
        return None
    wrist_pooled, pt, pR, pp = built

    z = np.load(OUT / f"object_{name}_clouds.npz")
    rows = list(csv.DictReader((OUT / f"object_{name}_trajectory.csv").open()))
    ct = np.array([float(r["time_s"]) for r in rows])
    # Where the object stands in the room each frame. The pose file's translation is the
    # displacement since the window opened and cannot be used for this, which is the same
    # point `tools/object_model.py` makes where it pools its frames.
    centre = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                       for r in rows])
    keys = sorted(k for k in z.files if k.startswith("frame_"))

    # The wrist's answer for every frame, which is where each would sit with no correction.
    guesses = []
    for i, (k, tc) in enumerate(zip(keys, ct)):
        pts = z[k]
        if len(pts) < 5:
            continue
        j = int(np.argmin(np.abs(pt - tc)))
        if abs(pt[j] - tc) > 0.05:
            continue
        guesses.append((pts - centre[i]) @ pR[j])
    if not guesses:
        return None

    rng = np.random.default_rng(0)

    def thin(m):
        """Keep the model to a workable size, choosing at random so every view survives."""
        if len(m) <= MAX_MODEL:
            return m
        return m[rng.choice(len(m), MAX_MODEL, replace=False)]

    # Pass one, in order. The first frame defines the object's frame and has nothing to be
    # wrong about, since every later frame is placed relative to it.
    model = guesses[0]
    residuals, corrected = [], 0
    for g in guesses[1:]:
        if len(g) < MIN_POINTS:
            model = thin(np.vstack([model, g]))
            continue
        R, t, res = fit_to_model(g, cKDTree(model), model)
        residuals.append(res)
        corrected += 1
        model = thin(np.vstack([model, g @ R.T + t]))

    # The later passes. Each frame is fitted to the whole model from the pass before, then
    # the model is rebuilt from the results. The first frame is fitted too, so nothing is
    # pinned to whatever the window happened to open on.
    widths = [width_cm(model)]
    for _ in range(max(0, passes - 1)):
        tree, ref = cKDTree(model), model
        placed, residuals = [], []
        for g in guesses:
            if len(g) < MIN_POINTS:
                placed.append(g)
                continue
            R, t, res = fit_to_model(g, tree, ref)
            residuals.append(res)
            placed.append(g @ R.T + t)
        model = thin(np.vstack(placed))
        widths.append(width_cm(model))
        # Once a pass stops changing the width there is nothing left for another to find.
        if abs(widths[-1] - widths[-2]) < 0.1:
            break

    return wrist_pooled, model, residuals, corrected, widths


def width_cm(pts):
    """How wide a cloud is across the middle 98 per cent, as a diagonal in centimetres.

    Why the middle 98 and not all of it ? Because a single reconstructed point a metre off
    the object would set the number on its own and the question here is how big the object
    came out and not how far the worst stray point landed.
    """
    lo, hi = np.percentile(pts, [1, 99], axis=0)
    return float(np.linalg.norm(hi - lo) * 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to run; default is all of them")
    ap.add_argument("--passes", type=int, default=PASSES,
                    help="how many times to fit every frame. More than one makes it worse")
    args = ap.parse_args()

    found = sorted(OUT.glob("object_*_clouds.npz"))
    written = 0
    scored = 0
    print(f"{'object':<16} {'stack':>8} {'wrist':>8} {'1 pass':>8} {'fitted':>8} "
          f"{'passes':>7} {'residual':>9}  result")
    for npz in found:
        name = re.sub(r"^object_|_clouds\.npz$", "", npz.name)
        if args.only and name not in args.only:
            continue
        got = refine(name, args.passes)
        if got is None:
            continue
        wrist_pooled, model, residuals, corrected, widths = got
        scored += 1

        z = np.load(npz)
        stack = np.vstack([z[k] for k in z.files if k.startswith("frame_")])
        d_stack = width_cm(stack)
        d_wrist = width_cm(wrist_pooled)
        d_model = width_cm(model)
        res_mm = float(np.median(residuals)) * 1000 if residuals else float("nan")

        # Narrower than the stack means the pose separated the shape from the path.
        # Narrower than the wrist's own answer means the correction earned its place. Both
        # have to hold or the file is not written.
        better = d_model < d_stack and d_model < d_wrist
        if better:
            np.savez_compressed(OUT / f"object_{name}_model_refined.npz",
                                model=model.astype(np.float32))
            written += 1
        print(f"{name:<16} {d_stack:7.1f}cm {d_wrist:7.1f}cm {widths[0]:7.1f}cm "
              f"{d_model:7.1f}cm {len(widths):6d}  {res_mm:8.1f}mm  "
              f"{'written' if better else 'discarded'}")

    print(f"\nwrote {written} of {scored} models into outputs/")
    print("Stack holds the object and its journey together. Wrist is the pooled cloud using")
    print("the wrist rotation alone. Fitted is the same after each frame is corrected against")
    print("the growing model. Residual is the median distance left between a frame and the")
    print("model it was fitted to, so a small residual with a wide model means the fit found")
    print("somewhere to sit that was not the right place.")


if __name__ == "__main__":
    main()
