#!/usr/bin/env python3
"""Share small numerical helpers between the reporting and drawing tools.

These functions calculate turning angles and align corresponding point arrays.
The pose builder and stationary-bowl diagnostic import them.
"""

import numpy as np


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
