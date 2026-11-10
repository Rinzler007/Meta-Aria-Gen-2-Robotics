#!/usr/bin/env python3
"""Suggest pixels that could initialise SAM 2 on the intended object.

Choose moving moments, try pixels near the hand and rank their single-frame masks. A
person must inspect the resulting contact sheet and choose a prompt.

Example: python3 tools/find_prompt.py pour_01 --from 2 --to 20 --expect 8000 40000

The video tracker can behave differently from the single-frame predictor. After running
the pipeline, inspect its propagated outlines with check_tracking.py.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import (
    TimeDomain, TimeQueryOptions)


# Accept candidate mask areas within this default pixel-count band. --expect can set a
# different band for the object.
DEFAULT_EXPECT = (2500, 12000)


def acting_hand(provider):
    """Estimate the acting hand from accumulated wrist movement."""
    sid = provider.get_stream_id_from_label("handtracking")
    travel = {}
    for side in ("left", "right"):
        pts = []
        for i in range(provider.get_num_data(sid)):
            s = provider.get_hand_pose_data_by_index(sid, i)
            h = s.left_hand if side == "left" else s.right_hand
            if h is not None:
                pts.append(np.asarray(h.get_wrist_position_device()).reshape(-1)[:3])
        if pts:
            a = np.array(pts)
            travel[side] = np.linalg.norm(np.diff(a, axis=0), axis=1).sum()
    return max(travel, key=travel.get) if travel else None


def moving_moments(provider, side, t_from, t_to, n, hold=0.4):
    """Choose separated moments with sustained hand movement for prompt candidates.

    For each moment, use the lowest speed nearby as its score. These are candidate
    frames to inspect; movement alone does not establish a clear object view.
    """
    hid = provider.get_stream_id_from_label("handtracking")
    rgb = provider.get_stream_id_from_label("camera-rgb")
    t0 = provider.get_first_time_ns(rgb, TimeDomain.DEVICE_TIME)

    ts, pos = [], []
    for i in range(provider.get_num_data(hid)):
        s = provider.get_hand_pose_data_by_index(hid, i)
        h = s.left_hand if side == "left" else s.right_hand
        if h is None:
            continue
        ts.append(s.tracking_timestamp.total_seconds() * 1e9)
        pos.append(np.asarray(h.get_wrist_position_device()).reshape(-1)[:3])
    ts, pos = np.array(ts), np.array(pos)
    rel = (ts - t0) / 1e9

    dt = np.diff(ts) / 1e9
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.maximum(dt, 1e-6)
    mid = rel[1:]

    keep = (mid >= t_from) & (mid <= t_to)
    mid, speed = mid[keep], speed[keep]
    if len(mid) == 0:
        return []

    # Score a moment using the lowest hand speed in its surrounding interval. This favours
    # sustained movement over brief speed peaks.
    sustained = np.empty_like(speed)
    for i, m in enumerate(mid):
        w = (mid >= m - hold) & (mid <= m + hold)
        sustained[i] = speed[w].min() if w.any() else 0.0

    # Separate chosen moments in time so the candidate sheet covers different parts of the
    # action.
    order = np.argsort(sustained)[::-1]
    chosen = []
    for i in order:
        if all(abs(mid[i] - c) > 0.8 for c in chosen):
            chosen.append(float(mid[i]))
        if len(chosen) == n:
            break
    return sorted(chosen)


def hand_pixels(provider, side, t_ns):
    """Project the recorded hand landmarks into the colour camera's pixel coordinates."""
    hid = provider.get_stream_id_from_label("handtracking")
    cal = provider.get_device_calibration()
    rgb_c = cal.get_camera_calib("camera-rgb")
    T = rgb_c.get_transform_device_camera()
    R = np.asarray(T.rotation().to_matrix())
    t = np.asarray(T.translation()).reshape(-1)

    h = provider.get_interpolated_hand_pose_data(hid, t_ns, TimeDomain.DEVICE_TIME)
    if h is None:
        return None, None
    sd = h.left_hand if side == "left" else h.right_hand
    if sd is None:
        return None, None

    lm = np.asarray(sd.landmark_positions_device).reshape(-1, 3)
    px = []
    for q in (lm - t) @ R:
        if q[2] <= 0:
            continue
        p = rgb_c.project(q)
        if p is not None:
            px.append([float(p[0]), float(p[1])])
    if not px:
        return None, None
    # Use landmark 5 as the wrist and landmark 20 as the palm for this tracker layout.
    wrist = (lm[5] - t) @ R
    wp = rgb_c.project(wrist) if wrist[2] > 0 else None
    return np.array(px), (np.array([float(wp[0]), float(wp[1])]) if wp is not None else None)


def candidate_points(px, wrist_px, w, h, step=45, reach=170):
    """Create a grid of candidate pixels over and beyond the projected hand region."""
    lo, hi = px.min(axis=0), px.max(axis=0)
    if wrist_px is not None:
        centre = px.mean(axis=0)
        d = centre - wrist_px
        n = np.linalg.norm(d)
        if n > 1:
            # Extend the candidate region away from the wrist along the hand's direction.
            lo = np.minimum(lo, lo + d / n * reach)
            hi = np.maximum(hi, hi + d / n * reach)
    xs = np.arange(lo[0], hi[0] + 1, step)
    ys = np.arange(lo[1], hi[1] + 1, step)
    pts = [(int(x), int(y)) for y in ys for x in xs
           if 5 <= x < w - 5 and 5 <= y < h - 5]
    return pts


def score(mask, pt, w, h, expect):
    """Score a candidate mask by area and compactness. Return None for a rejected mask."""
    n = int(mask.sum())
    if n < expect[0] or n > expect[1]:
        return None
    ys, xs = np.nonzero(mask)
    # Reject masks touching the image boundary as a candidate-selection rule. This can also
    # exclude a genuine partially visible object.
    if xs.min() <= 2 or ys.min() <= 2 or xs.max() >= w - 3 or ys.max() >= h - 3:
        return None
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    fill = n / float(bw * bh)
    # Reject masks occupying less than 18 percent of their bounding rectangle.
    if fill < 0.18:
        return None
    # Prefer mask areas near the centre of the requested size range.
    target = (expect[0] + expect[1]) / 2.0
    return abs(np.log(n / target)) + 0.5 * (1.0 - fill)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--from", dest="t_from", type=float, default=1.0)
    ap.add_argument("--to", dest="t_to", type=float, default=None)
    ap.add_argument("--moments", type=int, default=7, help="how many moments to try")
    ap.add_argument("--expect", type=int, nargs=2, default=list(DEFAULT_EXPECT),
                    metavar=("MIN", "MAX"), help="plausible mask size in pixels")
    ap.add_argument("--out", default=None, help="where to write the contact sheet")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    found = sorted((repo / "recordings").glob(f"{args.recording}_*.vrs"))
    if not found:
        print(f"no recording matching {args.recording}", file=sys.stderr)
        return 1

    from ultralytics import SAM
    provider = data_provider.create_vrs_data_provider(str(found[0]))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    t0 = provider.get_first_time_ns(rgb, TimeDomain.DEVICE_TIME)
    t1 = provider.get_last_time_ns(rgb, TimeDomain.DEVICE_TIME)
    dur = (t1 - t0) / 1e9
    t_to = args.t_to if args.t_to is not None else dur - 1.0

    side = acting_hand(provider)
    print(f"{found[0].name}, {dur:.1f} s, acting hand is the {side}")

    moments = moving_moments(provider, side, args.t_from, t_to, args.moments)
    print(f"trying {len(moments)} moments: " + ", ".join(f"{m:.1f}" for m in moments))

    sam = SAM(str(repo / "models" / "sam2_b.pt"))
    results, tried = [], 0
    for t_s in moments:
        t_ns = t0 + int(t_s * 1e9)
        img = provider.get_image_data_by_time_ns(
            rgb, t_ns, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0].to_numpy_array()
        h, w = img.shape[:2]
        px, wrist_px = hand_pixels(provider, side, t_ns)
        if px is None:
            continue
        for (u, v) in candidate_points(px, wrist_px, w, h):
            tried += 1
            r = sam(img, points=[[u, v]], labels=[1], verbose=False)[0]
            if r.masks is None or len(r.masks) == 0:
                continue
            m = r.masks.data[0].cpu().numpy() > 0.5
            sc = score(m, (u, v), w, h, args.expect)
            if sc is not None:
                results.append((sc, t_s, u, v, int(m.sum()), img, m))

    print(f"tried {tried} points, {len(results)} plausible")
    if not results:
        print("nothing in range. Widen --expect or change the time window.")
        return 1

    # Keep distinct candidates rather than several pixels producing almost the same mask.
    results.sort(key=lambda r: r[0])
    kept = []
    for r in results:
        if all(not (abs(r[1] - k[1]) < 0.3 and abs(r[4] - k[4]) / max(k[4], 1) < 0.15)
               for k in kept):
            kept.append(r)
        if len(kept) == 12:
            break

    print(f"\n{'rank':>4} {'t':>6} {'point':>14} {'pixels':>9}")
    for i, (sc, t_s, u, v, n, _, _) in enumerate(kept, 1):
        print(f"{i:>4} {t_s:6.2f} {f'({u}, {v})':>14} {n:9,}")

    out = Path(args.out) if args.out else repo / "cache" / f"prompt_{args.recording}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = 4
    rows = (len(kept) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (sc, t_s, u, v, n, img, m) in zip(axes.flat, kept):
        ys, xs = np.nonzero(m)
        cx, cy = int(xs.mean()), int(ys.mean())
        x0, x1 = max(0, cx - 240), min(img.shape[1], cx + 240)
        y0, y1 = max(0, cy - 180), min(img.shape[0], cy + 180)
        ax.imshow(img[y0:y1, x0:x1], extent=[x0, x1, y1, y0])
        ax.contour(np.arange(x0, x1), np.arange(y0, y1), m[y0:y1, x0:x1],
                   levels=[0.5], colors="lime", linewidths=2)
        ax.plot(u, v, "x", color="red", markersize=12, markeredgewidth=2.5)
        ax.set_title(f"t={t_s:.2f}  ({u}, {v})  {n:,} px", fontsize=11)
        ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=70, bbox_inches="tight")
    print(f"\ncontact sheet: {out}")
    print("Pick one, then set RECORDING, START_S and PROMPT in object_pipeline.ipynb.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
