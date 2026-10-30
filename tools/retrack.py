#!/usr/bin/env python3
"""Re-point the outline at the object when the tracker starts to lose it.

The fault this goes after. SAM 2 is given one pixel on the object in the first frame and
follows it from there. When it slips, nothing puts it back. On Meta's kitchen recording it
slides off the avocado part way through. Everything measured after that is a distance
to whatever the outline landed on. `docs/status.md` calls this the one fault behind most of
what is still open, because it is why contact detection over-calls and why every run has to
be checked by eye.

What this does. It watches the outline's area the way the pipeline already does. At the
first frame where the area says the outline is no longer on the object, it works out where
the object should be from the hand and the eyes, points SAM 2 at that spot and carries on
from there. If it slips again the same thing happens again, up to a limit.

    python3 tools/retrack.py cook0_avocado --runs tools/pilot_runs.csv
    python3 tools/retrack.py scoop_01

It reads the frames the pipeline already exported into `cache/frames_<tag>/` and writes the
new outlines beside the old ones as `cache/masks_<tag>_retrack.npz`. Nothing committed is
touched, so the old result stays there to compare against.

Why the area is what we watch. It is the one signal already in the pipeline and it is
cheap. It catches an outline collapsing onto a highlight and an outline swallowing the
table. It cannot catch an outline sliding from a spoon onto a bowl of the same size, so
this is a partial fix and not a complete one.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "cache"
MODELS = REPO / "models"
RECORDINGS = REPO / "recordings"
sys.path.insert(0, str(REPO / "tools"))

# The same thresholds the pipeline's own drift check uses, repeated from
# tools/grip_from_object.py so the two cannot drift apart silently.
DRIFT_HIGH, DRIFT_LOW = 2.5, 0.5
DRIFT_BASELINE = 10

# How many times we are willing to re-point in one window. Each one costs a pass of SAM 2
# over what is left of the window. A window needing more than a few is one
# where the tracker never had the object in the first place.
MAX_REPOINTS = 4

# A re-point needs some window left to be worth doing. Fewer frames than this and we let
# the run finish as it is.
MIN_TAIL = 15


def tag_for(label, start_s, duration_s):
    """The cache name the pipeline built, so we read the frames it already exported.

    Caches made before the window length joined the name are called after the start alone,
    so we accept either. Returning the one that is actually on disk means a recording run
    before that change can still be worked on.
    """
    full = f"{label}_{int(start_s * 10)}_{int(duration_s * 10)}"
    if (CACHE / f"masks_{full}.npz").exists():
        return full
    return f"{label}_{int(start_s * 10)}"


def load_masks(path, H, W):
    z = np.load(path)
    return [np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in sorted(z.files)]


def first_drift(sizes, start=0):
    """The first frame at or after `start` where the area says the outline has left.

    The baseline is the opening frames of this stretch, because those are the ones whose
    prompt we just placed and therefore the only ones we have any right to trust.
    """
    if len(sizes) - start < DRIFT_BASELINE:
        return None
    base = np.median(sizes[start:start + DRIFT_BASELINE])
    if base <= 0:
        return None
    for k in range(start + DRIFT_BASELINE, len(sizes)):
        if sizes[k] > DRIFT_HIGH * base or sizes[k] < DRIFT_LOW * base:
            return k
    return None


def segment_video(frames_dir, from_frame, dest):
    """Write the frames from `from_frame` onward into their own mp4 for SAM 2 to follow."""
    import cv2
    files = sorted(frames_dir.glob("*.jpg"))[from_frame:]
    if not files:
        return 0
    sample = cv2.imread(str(files[0]))
    h, w = sample.shape[:2]
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for f in files:
        writer.write(cv2.imread(str(f)))
    writer.release()
    return len(files)


def track(video, point, H, W):
    """Follow `point` through `video`, one mask per frame, in the frames' own order."""
    from ultralytics.models.sam import SAM2VideoPredictor
    overrides = dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                     model=str(MODELS / "sam2_b.pt"), save=False, verbose=False)
    # A fresh predictor each time, because the class keeps its state across frames and a
    # previous segment's state is exactly what we are trying to get away from.
    predictor = SAM2VideoPredictor(overrides=overrides)
    out = []
    for r in predictor(source=str(video), points=[list(point)], labels=[1]):
        # A frame where SAM finds nothing gets an empty mask. Dropping it would shift every
        # frame after it and the list has to stay index aligned with the frames.
        out.append(np.zeros((H, W), bool) if (r.masks is None or len(r.masks) == 0)
                   else r.masks.data[0].cpu().numpy() > 0.5)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label")
    ap.add_argument("--runs", default="tools/object_runs.csv",
                    help="the registry the window comes from")
    ap.add_argument("--max-repoints", type=int, default=MAX_REPOINTS)
    args = ap.parse_args()

    rows = {r.get("label") or r["recording"]: r
            for r in csv.DictReader((REPO / args.runs).open())}
    if args.label not in rows:
        sys.exit(f"{args.label} is not in {args.runs}")
    row = rows[args.label]
    start_s = float(row["start_s"])
    duration_s = float(row.get("duration_s") or 4.0)

    tag = tag_for(args.label, start_s, duration_s)
    frames_dir = CACHE / f"frames_{tag}"
    old_cache = CACHE / f"masks_{tag}.npz"
    if not frames_dir.exists() or not old_cache.exists():
        sys.exit(f"run the pipeline on {args.label} first, so the frames and masks exist")

    import cv2
    sample = cv2.imread(str(sorted(frames_dir.glob("*.jpg"))[0]))
    H, W = sample.shape[:2]
    masks = load_masks(old_cache, H, W)
    n_frames = len(sorted(frames_dir.glob("*.jpg")))
    print(f"{args.label}: {n_frames} frames, {len(masks)} outlines from the pipeline\n")

    vrs = sorted(RECORDINGS.glob(f"{row['recording']}_*.vrs"))
    if not vrs:
        sys.exit(f"no recording matching {row['recording']}_*.vrs")

    from propose_prompt import propose, refine_point

    out = list(masks)
    segment_start = 0
    repoints = []
    for _ in range(args.max_repoints):
        sizes = np.array([int(m.sum()) for m in out])
        k = first_drift(sizes, segment_start)
        if k is None:
            break
        if len(out) - k < MIN_TAIL:
            print(f"  outline slips at frame {k}, too near the end to be worth re-pointing")
            break
        # The frames were exported one every thirtieth of a second from the window's start,
        # so a frame number converts straight into a moment of the recording.
        t_s = start_s + k / 30.0
        got = propose(vrs[0], t_s)
        if got is None:
            print(f"  outline slips at frame {k}, no hand or eyes there to re-point from")
            break
        px, side, used = got
        px, area = refine_point(vrs[0], t_s, px)

        seg = CACHE / f"{tag}_retrack_{k}.mp4"
        n = segment_video(frames_dir, k, seg)
        print(f"  outline slips at frame {k} ({t_s:.2f} s). Re-pointing at "
              f"[{px[0]:.0f}, {px[1]:.0f}] from the {side} {used}, {n} frames to go.")
        new = track(seg, px, H, W)
        seg.unlink(missing_ok=True)
        if not new:
            print("  SAM returned nothing for that segment, leaving the rest as it was")
            break
        out = out[:k] + new[: len(out) - k]
        repoints.append({"frame": k, "time_s": round(t_s, 2),
                         "x": int(px[0]), "y": int(px[1]), "hand": side, "rule": used})
        segment_start = k

    dest = CACHE / f"masks_{tag}_retrack.npz"
    np.savez_compressed(dest, **{f"m{i:04d}": np.packbits(m) for i, m in enumerate(out)})

    before = np.array([int(m.sum()) for m in masks])
    after = np.array([int(m.sum()) for m in out])
    print(f"\n{'':22}{'before':>12}{'after':>12}")
    print(f"{'outline area, median':<22}{int(np.median(before)):>12,}{int(np.median(after)):>12,}")
    print(f"{'smallest':<22}{before.min():>12,}{after.min():>12,}")
    print(f"{'frames under half':<22}"
          f"{int((before < np.median(before[:DRIFT_BASELINE]) * DRIFT_LOW).sum()):>12}"
          f"{int((after < np.median(after[:DRIFT_BASELINE]) * DRIFT_LOW).sum()):>12}")
    print(f"\nre-pointed {len(repoints)} time(s). Wrote {dest.relative_to(REPO)}")
    print("Nothing the pipeline committed has changed. Score it with")
    print(f"    python3 tools/score_masks.py {args.label} <their sequence folder>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
