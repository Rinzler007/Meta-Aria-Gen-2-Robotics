#!/usr/bin/env python3
"""Share small numerical helpers between the reporting and drawing tools.

These functions calculate turning angles, point alignment, cloud spread, project labels
and a displacement-based carry interval. Other tools import them.
"""

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def turn_degrees(R):
    """Return the shortest angle represented by a rotation, from 0 to 180 degrees.

    Add its three diagonal entries to obtain the trace, apply the rotation-angle formula
    and convert radians to degrees. Clip the arccos input to its valid range.
    """
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def kabsch(a, b):
    """Find the rigid rotation and translation best aligning corresponding point arrays a
    and b.

    Subtract their centres and use singular-value decomposition to fit a rotation.
    Correct the determinant if the result would be a reflection, then recover
    translation.
    """
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _S, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def width_cm(pts):
    """Measure the XYZ bounding-box diagonal between the 1st and 99th coordinate
    percentiles.

    Inputs are in metres and the returned spread is centimetres. This describes the
    cloud's extent; it has not been validated as physical object size.
    """
    lo, hi = np.percentile(pts, [1, 99], axis=0)
    return float(np.linalg.norm(hi - lo) * 100)


def our_labels():
    """Read this project's output labels from tools/object_runs.csv."""
    runs = REPO / "tools" / "object_runs.csv"
    return {r.get("label") or r["recording"] for r in csv.DictReader(runs.open())}


# Select a carry once displacement from the reference exceeds 5 cm. This is a heuristic
# threshold; position scatter can affect the selection.
CARRY_CM = 5.0


def carry_stretch(from_start_cm, away_cm=CARRY_CM):
    """Return the first and last rows whose reference displacement exceeds the carry
    threshold.

    The input contains distances in centimetres. At least two rows must cross the
    threshold; otherwise return None. The interval can include a later return towards
    the starting position.
    """
    far = np.nonzero(np.asarray(from_start_cm) > away_cm)[0]
    if len(far) < 2:
        return None
    return int(far[0]), int(far[-1])
