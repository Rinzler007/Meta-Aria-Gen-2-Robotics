#!/usr/bin/env python3
"""Is our outline actually on the object, judged against somebody else's labels ?

Everything else we score measures a consequence of the outline being right. This measures
the outline itself. Meta's `hand_object_interaction` file carries a mask of the object a
hand is touching, frame by frame, so for every frame where they marked one we can ask how
much of our outline sits on theirs.

    python3 tools/score_masks.py cook0_avocado reference/pilot_cook_0

It scores the outlines the pipeline cached and, when `tools/retrack.py` has been run, the
re-pointed ones beside them. That comparison is the whole reason this exists.

The measure is overlap over union: the pixels both outlines agree on, divided by the pixels
either of them claims. One means the two outlines are identical. Nought means they share no
pixel at all. Why not simply ask whether they overlap ? Because an outline that has
swallowed the table overlaps the avocado perfectly while being useless. Union in the
denominator is what punishes that.

**It has to be the same object all the way through.** Their labels mark every object a hand
is touching and they carry no identity from one frame to the next, so a knife picked up
after the avocado is put down is labelled just as the avocado was. Scoring each frame
against whichever labelled object we happen to match would reward us for quietly switching
object, which is the exact fault we are trying to measure. So we build a track first: the
labelled object nearest our opening frame, where a person placed the prompt by eye. Then in
each later frame we take the labelled object that best overlaps the one chosen before.

**And it stops when their labels stop.** Because they only mark what a hand is touching, an
object that is put down disappears from them completely. There is then no truth to score
against, so the track ends there and the frames after it are left out. This is a real limit
on what `cook_0` can tell us. It can say whether we held on to an object while somebody was
holding it. It cannot say whether we held on to it after they let go, which is the half of
the window where our tracker actually fails.
"""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as cocomask

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "cache"
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"

CONTACT_CATEGORY = 3
# Their labels arrive about ten times a second and our frames thirty, so a frame takes the
# label nearest it. Beyond this there is no label for that moment at all.
MATCH_S = 0.05

# How much a labelled object has to look like the one we were following for us to believe
# it is the same object. Below this we stop, because their labels only mark objects a hand
# is touching, so an object that is put down simply vanishes from them.
MIN_CHAIN = 0.10


def decode(entry):
    """Their masks are run length encoded, which `pycocotools` turns back into pixels."""
    seg = dict(entry["segmentation"])
    if isinstance(seg["counts"], str):
        seg["counts"] = seg["counts"].encode()
    return cocomask.decode(seg)


def load_masks(path, H, W):
    z = np.load(path)
    return [np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in sorted(z.files)]


def iou(a, b):
    """Pixels both outlines agree on, over pixels either of them claims."""
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def stretch(entry, H, W):
    """One of their masks, blown up to our frame size.

    Nearest neighbour is right here, since both sides are yes or no per pixel and smoothing
    a mask would invent pixels that belong to neither object.
    """
    m = decode(entry).astype(bool)
    yi = (np.arange(H) * m.shape[0] // H).clip(0, m.shape[0] - 1)
    xi = (np.arange(W) * m.shape[1] // W).clip(0, m.shape[1] - 1)
    return m[np.ix_(yi, xi)]


def truth_track(theirs_by_time, times, seed, H, W):
    """Follow one labelled object through the window, so we score against a single thing.

    The first frame is seeded by whichever labelled object our own opening outline matches,
    because that outline came from a coordinate a person placed on the object by eye. Every
    frame after that takes the labelled object overlapping the previous one most, which
    keeps hold of the avocado while a knife comes and goes around it.
    """
    track, prev = {}, None
    for k, t in enumerate(times):
        near = [tt for tt in theirs_by_time if abs(tt - t) <= MATCH_S]
        if not near:
            continue
        entries = theirs_by_time[min(near, key=lambda tt: abs(tt - t))]
        masks = [stretch(e, H, W) for e in entries]
        if not masks:
            continue
        ref = prev if prev is not None else seed
        best = max(masks, key=lambda m: iou(m, ref))
        # The moment nothing in the picture is recognisably what we were following, the
        # object has left their labels and there is no truth here any more. We stop. The
        # alternative is to take the nearest other object, which is how a knife picked up
        # beside a put down avocado quietly becomes the thing we are scored against.
        if iou(best, ref) < MIN_CHAIN:
            break
        track[k] = best
        prev = best
    return track


def score(ours, track):
    """Our outline against the one labelled object, frame by frame."""
    return [(k, iou(ours[k], m)) for k, m in track.items() if k < len(ours)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label")
    ap.add_argument("folder", help="their sequence folder")
    ap.add_argument("--runs", default="tools/pilot_runs.csv")
    ap.add_argument("--figure", action="store_true",
                    help="draw the frame where the two outlines part company, into outputs/")
    args = ap.parse_args()

    rows = {r.get("label") or r["recording"]: r
            for r in csv.DictReader((REPO / args.runs).open())}
    if args.label not in rows:
        sys.exit(f"{args.label} is not in {args.runs}")
    row = rows[args.label]
    start_s = float(row["start_s"])
    duration_s = float(row.get("duration_s") or 4.0)
    tag = f"{args.label}_{int(start_s * 10)}_{int(duration_s * 10)}"

    frames_dir = CACHE / f"frames_{tag}"
    if not frames_dir.exists():
        sys.exit(f"no exported frames at {frames_dir.relative_to(REPO)}")
    import cv2
    sample = cv2.imread(str(sorted(frames_dir.glob("*.jpg"))[0]))
    H, W = sample.shape[:2]

    from projectaria_tools.core import data_provider
    vrs = sorted(RECORDINGS.glob(f"{row['recording']}_*.vrs"))
    if not vrs:
        sys.exit(f"no recording matching {row['recording']}_*.vrs")
    p = data_provider.create_vrs_data_provider(str(vrs[0]))
    rgb = p.get_stream_id_from_label("camera-rgb")
    first_ns = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns

    labels = json.loads((Path(args.folder) / "hand_object_interaction" /
                         "hand_object_interaction_results.json").read_text())
    theirs = collections.defaultdict(list)
    for e in labels:
        if e["category_id"] == CONTACT_CATEGORY:
            theirs[(int(e["image_id"]) * 1_000_000 - first_ns) / 1e9].append(e)

    # The pipeline exported one frame every thirtieth of a second from the window's start,
    # so a frame number converts straight back into a moment of the recording.
    n_frames = len(sorted(frames_dir.glob("*.jpg")))
    times = [start_s + k / 30.0 for k in range(n_frames)]

    runs = [("the pipeline's outlines", CACHE / f"masks_{tag}.npz")]
    retrack = CACHE / f"masks_{tag}_retrack.npz"
    if retrack.exists():
        runs.append(("after re-pointing", retrack))

    # The track is seeded from the pipeline's opening frame, whose prompt a person placed on
    # the object by eye. Both runs are then scored against that same one object.
    base = load_masks(CACHE / f"masks_{tag}.npz", H, W)
    track = truth_track(theirs, times, base[0], H, W)
    print(f"{args.label}, following one labelled object across {len(track)} frames\n")
    print(f"{'':26}{'frames':>8}{'median':>9}{'mean':>8}{'on it':>8}{'lost':>7}")
    results = {}
    for name, path in runs:
        if not path.exists():
            continue
        s = score(load_masks(path, H, W), track)
        if not s:
            print(f"{name:<26} nothing lined up with a label")
            continue
        v = np.array([x for _, x in s])
        results[name] = (s, v)
        # Half the pixels shared is a comfortably correct outline. A twentieth is an outline
        # that has wandered onto something else and is clipping the object by accident.
        print(f"{name:<26}{len(v):>8}{np.median(v):>9.2f}{v.mean():>8.2f}"
              f"{(v > 0.5).mean():>7.0%}{(v < 0.05).mean():>7.0%}")

    if len(results) == 2:
        (sa, a), (sb, b) = results.values()
        print(f"\nre-pointing moves the median overlap from {np.median(a):.2f} to "
              f"{np.median(b):.2f}")
        print(f"frames where the outline was lost: {(a < 0.05).sum()} to {(b < 0.05).sum()}")
    print("\nOverlap over union. One is a perfect match. Under a twentieth means the")
    print("outline is somewhere else and only clipping the object by accident.")

    if args.figure:
        draw(args.label, tag, track, H, W)
    return 0


def draw(label, tag, track, H, W):
    """One frame where the outline is right beside one where it has gone to another object.

    A sentence saying the tracker followed the hand onto the knife takes a paragraph to
    land. The same thing drawn takes a second, which is why this picture exists.
    """
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = sorted((CACHE / f"frames_{tag}").glob("*.jpg"))
    ours = load_masks(CACHE / f"masks_{tag}_retrack.npz", H, W)
    # The first frame of the window, where a person placed the prompt by eye, against a
    # frame from after their labels run out, which is where the tracker goes wrong.
    early = min(track) if track else 0
    late = min(len(ours), len(frames)) - 30
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, k, title in ((axes[0], early, "at the start: on the object"),
                         (axes[1], late, "later: the object has been put down")):
        img = cv2.cvtColor(cv2.imread(str(frames[k])), cv2.COLOR_BGR2RGB)
        ys, xs = np.where(ours[k])
        if len(ys) == 0:
            continue
        cy, cx, r = int(ys.mean()), int(xs.mean()), 430
        y0, y1 = max(0, cy - r), min(H, cy + r)
        x0, x1 = max(0, cx - r), min(W, cx + r)
        ax.imshow(img[y0:y1, x0:x1])
        ax.contour(ours[k][y0:y1, x0:x1], levels=[0.5], colors="#D62728", linewidths=3.0)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle("Red is the outline our tracker is following, in Meta's kitchen recording",
                 fontsize=13)
    dest = OUT / "tracker_follows_the_hand.png"
    # Saved before anything shows it, since showing a figure closes it and a savefig after
    # that writes a blank white image.
    fig.tight_layout()
    fig.savefig(dest, dpi=110)
    plt.close(fig)
    print(f"\nwrote {dest.relative_to(REPO)}")


if __name__ == "__main__":
    sys.exit(main())
