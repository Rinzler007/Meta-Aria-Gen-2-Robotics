#!/usr/bin/env python3
"""Draw frames from an object pipeline run with the tracked mask outlined over them.

The notebook checks the mask for drift on area alone. Area catches the two loud failures,
a mask collapsing to nothing and a mask swallowing the table and it is blind to the quiet
one. A mask that slides off a spoon and onto a bowl of similar size keeps its area while
tracking the wrong thing entirely and SAM's own confidence stays at 1.00 throughout.

Looking at the frames is the only check for that, so this makes looking cost one command.

    python3 tools/check_tracking.py pour_01
    python3 tools/check_tracking.py pour_01 --frames 0 30 60 119
    python3 tools/check_tracking.py grip_02 --frames 0 60 --zoom --out outputs/outline_shrinks.png

`--zoom` crops each panel around the outline and writes two panels side by side, which is
the shape a slide wants. The default sheet is for working. This is for showing somebody.

It reads the cached masks and the exported frames, so it needs a run that has already
happened. It never recomputes anything.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v3 as iio

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "cache"


def find_tag(recording):
    """Cache names carry the window, so one recording can have more than one run behind it."""
    # A re-pointed run is written beside the original under its own name. It is a second
    # version of the same window, so it must never be mistaken for the window itself.
    hits = [p for p in sorted(CACHE.glob(f"masks_{recording}_*.npz"))
            if not p.stem.endswith("_retrack")]
    if not hits:
        raise SystemExit(f"no cached masks for {recording}. Run the notebook on it first.")
    # The most recent run is the one the committed outputs came from, so that is the one
    # worth looking at when there is a choice.
    newest = max(hits, key=lambda p: p.stat().st_mtime)
    return re.sub(r"^masks_|\.npz$", "", newest.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--frames", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--zoom", action="store_true",
                    help="crop each panel around the outline, for a slide")
    ap.add_argument("--retrack-at", type=int, default=None, metavar="N",
                    help="add a panel showing frame N as tools/retrack.py left it, so the "
                         "original outline and the re-pointed one sit side by side")
    a = ap.parse_args()

    tag = find_tag(a.recording)
    z = np.load(CACHE / f"masks_{tag}.npz")
    keys = sorted(z.files)
    frames = sorted((CACHE / f"frames_{tag}").glob("*.jpg"))
    if not frames:
        raise SystemExit(f"no exported frames in cache/frames_{tag}")
    H, W = iio.imread(frames[0]).shape[:2]

    # Without a list we spread eight frames over the window, weighted towards the opening
    # frames. A prompt sitting on the wrong object shows itself there first.
    picks = a.frames or [0, 8, 16, 30, 60, 90, 110, len(keys) - 1]
    picks = [p for p in picks if 0 <= p < len(keys)]

    # A panel drawn from the re-pointed run, so one picture can carry the whole story: the
    # outline where it started, where it drifted to, then where re-pointing sent it.
    extra = None
    if a.retrack_at is not None:
        rt = CACHE / f"masks_{tag}_retrack.npz"
        if not rt.exists():
            raise SystemExit(f"no {rt.name}. Run tools/retrack.py on this recording first.")
        rz = np.load(rt)
        rk = sorted(rz.files)
        if not 0 <= a.retrack_at < len(rk):
            raise SystemExit(f"frame {a.retrack_at} is outside the re-pointed run")
        extra = (a.retrack_at, np.unpackbits(rz[rk[a.retrack_at]]))

    n_panels = len(picks) + (1 if extra else 0)
    cols = n_panels if a.zoom else 4
    rows = (n_panels + cols - 1) // cols
    size = (5.4, 5.0) if a.zoom else (4, 3.5)
    fig, axes = plt.subplots(rows, cols, figsize=(size[0] * cols, size[1] * rows))
    for ax, k in zip(np.atleast_1d(axes).ravel(), picks):
        m = np.unpackbits(z[keys[k]])[:H * W].reshape(H, W).astype(bool)
        img = iio.imread(frames[k])
        box = slice(None), slice(None)
        if a.zoom and m.any():
            # Crop around the outline so a small one fills the panel. The same crop is used
            # on every panel of a zoomed sheet, taken from the first, so the two pictures
            # are at the same scale and a shrinking outline really looks like it shrank.
            ys, xs = np.where(np.unpackbits(z[keys[picks[0]]])[:H * W].reshape(H, W).astype(bool))
            cy, cx, r = int(ys.mean()), int(xs.mean()), 360
            box = (slice(max(0, cy - r), min(H, cy + r)),
                   slice(max(0, cx - r), min(W, cx + r)))
        ax.imshow(img[box])
        ax.contour(m[box], levels=[0.5], colors="#D62728" if a.zoom else "lime",
                   linewidths=3.0 if a.zoom else 1.3)
        ax.set_title(f"frame {k}   {int(m.sum()):,} px", fontsize=12 if a.zoom else 9)
        ax.axis("off")
    if extra is not None:
        k, packed = extra
        m = packed[:H * W].reshape(H, W).astype(bool)
        ax = np.atleast_1d(axes).ravel()[len(picks)]
        ax.imshow(iio.imread(frames[k])[box])
        ax.contour(m[box], levels=[0.5], colors="#D62728" if a.zoom else "lime",
                   linewidths=3.0 if a.zoom else 1.3)
        ax.set_title(f"frame {k} after we point it back   {int(m.sum()):,} px",
                     fontsize=12 if a.zoom else 9)
        ax.axis("off")

    # Any axes left over from an uneven grid would otherwise show an empty white box.
    for ax in np.atleast_1d(axes).ravel()[n_panels:]:
        ax.axis("off")

    title = (f"{a.recording}: the red outline is what the tracker is following"
             if a.zoom else tag)
    fig.suptitle(title, fontsize=13 if a.zoom else 12)
    fig.tight_layout()
    out = Path(a.out) if a.out else CACHE / f"tracking_{tag}.png"
    fig.savefig(out, dpi=90)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
