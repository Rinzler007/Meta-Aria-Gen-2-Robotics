#!/usr/bin/env python3
"""The handful of helpers more than one tool needs, kept in one place.

Why this file exists. Six small functions had grown copies across the tools, `turn_degrees`
in five of them. Copies of a formula are the worst kind of duplication, because a correction
to one leaves the others quietly wrong and the tools go on agreeing with themselves while
disagreeing with each other. There is one of each now.

Why it is this short. Everything else in `tools/` is meant to be read on its own, with the
reasoning for that particular job beside the code that does it. Only the pieces that are
genuinely the same calculation belong here. A shared file that collected anything merely
similar would make every tool a tour of two files.

Nothing here is run directly. Each tool imports what it needs.
"""

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def turn_degrees(R):
    """How far a rotation turns, whatever axis it turns about.

    The trace of a rotation is 1 + 2 cos(theta), which is why the angle falls out of three
    numbers down the diagonal and the axis never has to be worked out to get it.
    """
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def kabsch(a, b):
    """The rotation and shift that best carry points `a` onto points `b`.

    This is the closed form least squares answer. The last step is worth explaining. The
    singular value decomposition gives the best orthogonal matrix. An orthogonal matrix can
    be a reflection as well as a rotation. A reflection would lay a mirrored copy of the
    object onto itself and score beautifully while being physically impossible, so when the
    determinant comes out negative we flip the smallest singular direction, which is the
    cheapest correction that lands back on a true rotation.
    """
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _S, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def width_cm(pts):
    """How wide a cloud is across the middle 98 per cent, as a diagonal in centimetres.

    Why the middle 98 and not all of it ? Because one reconstructed point a metre off the
    object would set the number on its own. What we want to know is how big the object came
    out. How far the worst stray point landed is a different question.
    """
    lo, hi = np.percentile(pts, [1, 99], axis=0)
    return float(np.linalg.norm(hi - lo) * 100)


def load_masks(path, H, W):
    """The cached outlines for one window, unpacked back into one boolean image per frame.

    They are stored as packed bits, since a full resolution mask per frame would otherwise
    run to hundreds of megabytes for a single recording.
    """
    z = np.load(path)
    return [np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in sorted(z.files)]


def our_labels():
    """The labels this project's own recordings produce, read from tools/object_runs.csv.

    Why filter at all ? Because `outputs/` also holds runs of the pipeline on somebody
    else's recording, which `tools/pilot_runs.csv` sets up so the grip detection can be
    scored against outside labels. Those are not our demonstrations and they have no
    business in a table reporting what our twelve recordings did. A tool that globbed the
    folder would quietly fold them in.
    """
    runs = REPO / "tools" / "object_runs.csv"
    return {r.get("label") or r["recording"] for r in csv.DictReader(runs.open())}


def decode_mask(entry):
    """One of Meta's labelled masks, turned from run length encoding back into pixels.

    `pycocotools` is imported here and not at the top, because only the tools that read
    their Pilot Dataset need it and a missing install should stop those alone.
    """
    from pycocotools import mask as cocomask
    seg = dict(entry["segmentation"])
    if isinstance(seg["counts"], str):
        seg["counts"] = seg["counts"].encode()
    return cocomask.decode(seg)
