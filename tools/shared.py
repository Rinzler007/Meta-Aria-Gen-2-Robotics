#!/usr/bin/env python3
"""Small helpers that more than one tool needs.

They live here so there is only one copy of each. Two copies of the same sum go wrong in
different ways. Then two tools quietly disagree.

This file is imported. It is never run on its own.
"""

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def turn_degrees(R):
    """How far a rotation turns, in degrees.

    It does not matter which way the turn goes. This only says how much.
    """
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def kabsch(a, b):
    """The turn and the shift that best move the points `a` onto the points `b`.

    The last step matters. The maths can hand back a mirror image, which fits beautifully
    and is impossible in real life. A negative determinant is how we spot that, and
    flipping one direction is the smallest fix that gives a real turn again.
    """
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _S, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def width_cm(pts):
    """How wide a cloud of points is, in centimetres, corner to corner.

    The widest 1 per cent at each end is left out. One stray point a metre away would
    otherwise decide the whole answer. What we want to know is how big the object is.
    """
    lo, hi = np.percentile(pts, [1, 99], axis=0)
    return float(np.linalg.norm(hi - lo) * 100)


def our_labels():
    """The names of our own objects, read from tools/object_runs.csv.

    Tools use this to know which results are ours. Listing the files in `outputs/` would
    pick up anything else that landed there.
    """
    runs = REPO / "tools" / "object_runs.csv"
    return {r.get("label") or r["recording"] for r in csv.DictReader(runs.open())}


# How far the object must leave its starting spot before we call it a carry. Five
# centimetres is three and a half times our 1.47 cm error, so an object sitting still
# cannot cross it by accident.
CARRY_CM = 5.0


def carry_stretch(from_start_cm, away_cm=CARRY_CM):
    """Which rows are the carry, meaning the object has left where it was picked up.

    A demonstration has two parts. You pick the spoon up and you may stir with it for a
    few seconds. Then you carry it somewhere. Your wrist turns during both, so counting
    from the moment you picked it up mixes the stirring into the answer. This finds the
    carry on its own.

    `from_start_cm` is one number per row, how far the object is from where it started.
    We take the first row past the line and the last row past it, so a carry that comes
    back home still counts as one carry.

    It gives back two row numbers. It gives back None when the object never went
    anywhere.
    """
    far = np.nonzero(np.asarray(from_start_cm) > away_cm)[0]
    if len(far) < 2:
        return None
    return int(far[0]), int(far[-1])
