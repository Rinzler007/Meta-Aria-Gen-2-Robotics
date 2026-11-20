#!/usr/bin/env python3
"""Propose holding intervals from the recorded hand's shape.

The score uses the spread of 21 hand landmarks. An open hand usually scores lower than a
hand curled around an object. Smooth the score, separate two levels and keep sustained
intervals. This supplies action-window proposals that need visual checking.

Example: python3 tools/grasp_intervals.py scoop_01 pour_02 Results go in
outputs/summaries/grasp_intervals.csv and its accompanying plot. Object-based touch/release is
estimated later by touch_release.py.
"""

from project_paths import SUMMARIES

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from projectaria_tools.core import data_provider

REPO = Path(__file__).resolve().parent.parent
OUT = SUMMARIES
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# Smooth the hand-shape score over nine samples, about 0.3 seconds at 30 Hz.
SMOOTH = 9

# Require this minimum gap between the estimated score levels. This threshold is a rule used
# for the project's recordings.
MIN_GAP = 0.04

# Keep detected intervals lasting at least half a second.
MIN_HOLD_S = 0.5


def spread_series(vrs):
    """Return the selected hand's times, raw hand-shape scores and smoothed scores."""
    p = data_provider.create_vrs_data_provider(str(vrs))
    hid = p.get_stream_id_from_label("handtracking")
    rgb = p.get_stream_id_from_label("camera-rgb")
    # Measure hand times from the first colour frame so they share the project's time
    # origin.
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns

    found = {}
    for side in ("left", "right"):
        ts, sp, cen = [], [], []
        for i in range(p.get_num_data(hid)):
            s = p.get_hand_pose_data_by_index(hid, i)
            h = s.left_hand if side == "left" else s.right_hand
            if h is None:
                continue
            lm = np.asarray(h.landmark_positions_device).reshape(-1, 3)
            if len(lm) < 21:
                continue
            ts.append((s.tracking_timestamp.total_seconds() * 1e9 - first) / 1e9)
            c = lm - lm.mean(axis=0)
            # Measure landmark spread along three principal directions. The smallest share
            # of the total is the hand-shape score: usually lower for an open hand and
            # higher for a curled hand.
            ev = np.sort(np.linalg.eigvalsh(c.T @ c / len(c)))
            sp.append(float(ev[0] / ev.sum()))
            cen.append(lm.mean(axis=0))
        if len(ts) > 10:
            found[side] = (np.array(ts), np.array(sp), np.array(cen))
    if not found:
        return None
    # Choose the detected hand with the greatest accumulated landmark-centre movement.
    side = max(found, key=lambda s: np.linalg.norm(np.diff(found[s][2], axis=0), axis=1).sum())
    ts, sp, _ = found[side]
    k = SMOOTH
    sm = np.convolve(sp, np.ones(k) / k, mode="same")
    # Replace edge values affected by the moving average's zero padding.
    sm[:k] = sm[k]
    sm[-k:] = sm[-k - 1]
    return side, ts, sp, sm


def two_levels(sm, bins=64):
    """Find a histogram threshold separating two score levels and return their means."""
    h, edges = np.histogram(sm, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w = h / h.sum()
    best, cut = -1.0, float(np.median(sm))
    for i in range(1, bins):
        w0, w1 = w[:i].sum(), w[i:].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0 = (w[:i] * mids[:i]).sum() / w0
        m1 = (w[i:] * mids[i:]).sum() / w1
        # Choose the threshold that best separates the score histogram into two groups,
        # using Otsu's between-group variance.
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, cut = between, mids[i]
    return float(cut), float(sm[sm < cut].mean()), float(sm[sm >= cut].mean())


def intervals(ts, sm, cut, gap, held_above=True):
    """Find sustained intervals using separate thresholds to enter and leave a proposed
    hold.
    """
    # Use separate entry and exit thresholds so small score changes do not repeatedly split
    # one interval.
    sign = 1.0 if held_above else -1.0
    enter = sign * (cut + 0.1 * gap)
    leave = sign * (cut - 0.1 * gap)
    held, out, start = False, [], None
    for t, v in zip(ts, sm * sign):
        if not held and v > enter:
            held, start = True, t
        elif held and v < leave:
            held = False
            if t - start >= MIN_HOLD_S:
                out.append((start, t))
    if held and ts[-1] - start >= MIN_HOLD_S:
        out.append((start, ts[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()

    chosen = {}
    names = a.only or [r.get("label") or r["recording"] for r in csv.DictReader(RUNS.open())]

    rows, panels = [], []
    for name in names:
        vrs = sorted(RECORDINGS.glob(f"{name}_*.vrs"))
        if not vrs:
            print(f"{name}: no recording, skipped")
            continue
        got = spread_series(vrs[0])
        if got is None:
            print(f"{name}: no hand tracked, skipped")
            continue
        side, ts, sp, sm = got
        cut, lo, hi = two_levels(sm)
        gap = hi - lo
        ok = gap >= MIN_GAP
        ivs = intervals(ts, sm, cut, gap) if ok else []
        # Use the longest detected interval as the main proposed hold.
        best = max(ivs, key=lambda iv: iv[1] - iv[0]) if ivs else None

        t0 = chosen.get(name)
        covered = ""
        if best and t0 is not None:
            # Compare the detected interval with a four-second interval beginning at the
            # configured start. This comparison does not read duration_s.
            overlap = max(0.0, min(best[1], t0 + 4.0) - max(best[0], t0))
            covered = f"{overlap / 4.0:.0%}"

        rows.append(dict(recording=name, hand=side, flat_low=round(lo, 4), flat_high=round(hi, 4),
                         gap=round(gap, 4), separable="yes" if ok else "no",
                         n_intervals=len(ivs),
                         held_from_s=round(best[0], 2) if best else "",
                         held_to_s=round(best[1], 2) if best else "",
                         held_s=round(best[1] - best[0], 2) if best else "",
                         covers_chosen_window=covered))
        panels.append((name, side, ts, sp, sm, cut, gap, ivs, t0, ok))
        print(f"{name:<10} {side:<5} flatness {lo:.3f} to {hi:.3f}, gap {gap:.3f}  "
              + (f"held {best[0]:5.2f} to {best[1]:5.2f} s ({best[1]-best[0]:4.1f} s), "
                 f"covers {covered} of the window chosen by eye" if best
                 else "levels too close to call, no intervals reported"))

    if not rows:
        raise SystemExit("nothing to report")

    with (OUT / "grasp_intervals.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Arrange the hand-shape plots in a wide grid.
    cols = 6 if len(panels) > 6 else len(panels)
    nrows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.3 * cols, 2.7 * nrows), sharey=True)
    for ax, (name, side, ts, sp, sm, cut, gap, ivs, t0, ok) in zip(np.atleast_1d(axes).ravel(), panels):
        ax.plot(ts, sp, lw=0.6, color="#CCCCCC")
        ax.plot(ts, sm, lw=1.6, color="#065A82")
        ax.axhline(cut, color="#B85042", ls="--", lw=1)
        for s, e in ivs:
            ax.axvspan(s, e, color="#2C5F2D", alpha=0.18)
        if t0 is not None:
            # Mark the configured start and four seconds later for comparison with the
            # detected hold.
            ax.axvline(t0, color="#36454F", lw=1.2)
            ax.axvline(t0 + 4.0, color="#36454F", lw=1.2)
        ax.set_title(f"{name} ({side}) gap {gap:.3f}" + ("" if ok else ", too close to call"),
                     fontsize=10)
        ax.grid(alpha=0.25)
    for ax in np.atleast_1d(axes).ravel()[len(panels):]:
        ax.axis("off")
    for ax in np.atleast_2d(axes)[:, 0]:
        ax.set_ylabel("how flat the hand is")
    for ax in np.atleast_2d(axes)[-1, :]:
        ax.set_xlabel("time (s)")
    fig.suptitle("How flat the hand is, from its 21 landmarks. An open hand is nearly flat "
                 "and a hand wrapped around an object is not.\n"
                 "Shaded green is where the hand reads as holding something. The two upright "
                 "lines are the window chosen by eye.", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "grasp_intervals.png", dpi=140)
    print(f"\nwrote {(OUT / 'grasp_intervals.csv').relative_to(REPO)} and "
          f"{(OUT / 'grasp_intervals.png').relative_to(REPO)}")


if __name__ == "__main__":
    main()
