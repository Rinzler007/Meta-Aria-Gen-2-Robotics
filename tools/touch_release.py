#!/usr/bin/env python3
"""Estimate pickup and release from object positions and recorded hand measurements.

Express the object's centre relative to the wrist and measure how much that offset
varies locally. Combine it with hand proximity or object movement, bridge qualifying
gaps and select a proposed hold. Surface coverage near the hand can adjust its ends
slightly.

Example: python3 tools/touch_release.py pour_02 grip_01

This needs raw recordings and saved object clouds/trajectories. It writes
outputs/summaries/touch_release.csv. The pose builder uses these times as a reference when
available. The estimates use heuristic thresholds and should be checked against the
video.
"""

from project_paths import artifact, SUMMARIES
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grip_from_object import (SMOOTH, hand_points_in_room, nearest_distances,
                              room_from_device, smooth_median, travel_span)
# Read wrist poses using the same helper as the pose builder so the coordinate conversion is
# shared.
from object_pose import wrist_poses

REPO = Path(__file__).resolve().parent.parent
OUT = SUMMARIES
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# Classify trimmed position span below 10 cm as stationary, using the same threshold as
# object_pose.py. This only tests centre movement.
STATIC_CM = 10.0

# Count recovered object points within 3 cm of any hand landmark. A percentage above
# WRAP_PCT can adjust the ends of a proposed hold.
WRAP_CM = 0.03
WRAP_PCT = 1.0

# Limit each wrapping-based endpoint adjustment to 0.3 seconds.
WRAP_NUDGE_S = 0.3

# Measure local position spread over a half-second interval around each sample.
LOCK_WIN_S = 0.5

# Accept local object-in-wrist box spread below 18 cm as one part of the held-frame rule.
# This threshold is a project heuristic.
LOCK_CM = 18.0

# Also require the hand to be within 10 cm of the surface or local object movement to exceed
# 3 cm.
NEAR_CM = 10.0
MOVE_CM = 3.0

# Bridge short internal gaps of up to half a second. Longer mostly missing intervals have an
# additional offset-consistency check.
BRIDGE_S = 0.5

# Keep proposed holds lasting at least 0.4 seconds.
LOCK_MIN_S = 0.4


def rolling_spread(values, half):
    """Measure a local XYZ bounding-box diagonal around each row, in centimetres.

    Use valid samples only and leave NaN where too few are available. Callers apply it
    to room centres and object-in-wrist offsets.
    """
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        # Take samples around the current row, shortening the interval at the edges.
        w = values[max(0, i - half): i + half + 1]
        # Exclude missing position readings from this local spread calculation.
        w = w[~np.isnan(w).any(axis=1)]
        # Require enough valid samples to calculate a bounding-box diagonal. Otherwise leave
        # the result as NaN.
        if len(w) >= half:
            out[i] = np.linalg.norm(w.max(axis=0) - w.min(axis=0)) * 100
    return out


def bridge(ok, seen, offsets, bridge_frames):
    """Fill qualifying internal gaps in the held-sample flags.

    Bridge short gaps directly. For longer mostly missing gaps, also require similar
    observed offsets on either side. This assumes continuity and needs visual
    validation.
    """
    n = len(ok)
    i = 0
    while i < n:
        # Advance past samples already classified as held.
        if ok[i]:
            i += 1
            continue
        # Find the end of the current run of unclassified or unheld samples.
        j = i
        while j < n and not ok[j]:
            j += 1
        # Bridge only internal gaps with samples on both sides.
        if 0 < i < j < n:
            # Check whether the gap is short enough for the short-gap bridging rule.
            short = (j - i) <= bridge_frames
            # Check whether more than half the gap's measurements are missing.
            blind = (~seen[i:j]).sum() > 0.5 * (j - i)
            # Find the nearest observed offsets before and after the gap.
            a = i - 1
            while a >= 0 and not seen[a]:
                a -= 1
            b = j
            while b < n and not seen[b]:
                b += 1
            # Compare the object-in-wrist offsets across the gap. Similar offsets permit
            # bridging a mostly missing interval under this rule.
            same = (a >= 0 and b < n
                    and float(np.linalg.norm(offsets[a] - offsets[b]) * 100) < LOCK_CM)
            if short or (blind and same):
                ok[i:j] = True
        i = j
    return ok


def find(label, recording):
    """Estimate one object's hold interval and return its times, trajectory frame indices
    and diagnostics.
    """
    traj = artifact(label, "trajectory.csv")
    clouds_path = artifact(label, "clouds.npz")
    if not traj.exists() or not clouds_path.exists():
        return None
    vrs = sorted(RECORDINGS.glob(f"{recording}_*.vrs"))
    if not vrs:
        return None

    rows = list(csv.DictReader(traj.open()))
    if len(rows) < 10:
        return None
    frames = np.array([int(r["frame"]) for r in rows])
    ts = np.array([float(r["time_s"]) for r in rows])
    centres = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                        if r["world_x"] else [np.nan] * 3 for r in rows])

    # Use the trimmed room-position span for the stationary classification. It measures
    # extent rather than accumulated travel.
    span = travel_span(centres)
    resting = span == span and span < STATIC_CM

    provider, first_ns, vio_ts, vio_mats = room_from_device(str(vrs[0]))
    hands = hand_points_in_room(provider, first_ns, vio_ts, vio_mats)
    clouds = np.load(clouds_path)
    raw, _ = nearest_distances(clouds, ts, hands)
    d = smooth_median(raw, SMOOTH)

    # Estimate the percentage of recovered object points lying near a hand landmark at each
    # time.
    hand_t = np.array([h[0] for h in hands])
    wrap = np.full(len(ts), np.nan)
    for k, t in enumerate(ts):
        pts = clouds.get(f"frame_{k:03d}")
        if pts is None or len(pts) < 20 or not len(hand_t):
            continue
        j = int(np.argmin(np.abs(hand_t - t)))
        if abs(hand_t[j] - t) > 0.05:
            continue
        lm = np.vstack([v[0] for v in hands[j][1].values()])
        gap = np.linalg.norm(pts[:, None, :] - lm[None, :, :], axis=2).min(axis=1)
        wrap[k] = (gap < WRAP_CM).mean() * 100
    wrap = smooth_median(wrap, SMOOTH)

    # Match each object-position time to a nearby right-wrist pose using the shared reader's
    # default hand.
    wt, wrists = wrist_poses(vrs[0], float(ts[0]), float(ts[-1]))
    wt = np.asarray(wt, dtype=float)
    offsets = np.full((len(ts), 3), np.nan)
    for k, t in enumerate(ts):
        if not len(wt) or np.isnan(centres[k]).any():
            continue
        j = int(np.argmin(np.abs(wt - t)))
        if abs(wt[j] - t) > 0.05:
            continue
        Tw = wrists[j]
        # Subtract the wrist position and apply its rotation transpose to describe the
        # object centre relative to the wrist.
        offsets[k] = Tw[:3, :3].T @ (centres[k] - Tw[:3, 3])

    half = int(round(LOCK_WIN_S * 30 / 2))
    lock = rolling_spread(offsets, half)
    moved = rolling_spread(centres, half)

    # Combine local offset spread with the closeness-or-motion guard to propose held
    # samples. These threshold decisions need visual checking.
    ok = (lock < LOCK_CM) & ((d < NEAR_CM) | (moved > MOVE_CM))
    seen = ~np.isnan(offsets).any(axis=1)
    ok = bridge(ok, seen, offsets, int(round(BRIDGE_S * 30)))

    # Convert consecutive held flags into start/end times and discard short intervals.
    held, start = [], None
    for k, v in enumerate(ok):
        if v and start is None:
            start = k
        if not v and start is not None:
            held.append((float(ts[start]), float(ts[k - 1])))
            start = None
    if start is not None:
        held.append((float(ts[start]), float(ts[-1])))
    held = [(a, b) for a, b in held if b - a >= LOCK_MIN_S]

    # Use nearby surface coverage only to trim an existing interval's ends. Cap the change
    # so missing surface near a thin handle cannot remove most of a hold.
    round_it = np.where(np.isnan(wrap), 0.0, wrap)
    cap = int(round(WRAP_NUDGE_S * 30))
    trimmed = []
    for a, b in held:
        ia = int(np.argmin(np.abs(ts - a)))
        ib = int(np.argmin(np.abs(ts - b)))
        inside = np.nonzero(round_it[ia:ib + 1] > WRAP_PCT)[0]
        if not len(inside):
            # Keep the interval unchanged when no sample meets the wrapping percentage rule.
            trimmed.append((a, b))
            continue
        # Trim each end towards the first or last wrapping sample, up to the configured cap.
        ja = ia + min(int(inside[0]), cap)
        jb = ib - min(int(ib - ia - inside[-1]), cap)
        trimmed.append((float(ts[ja]), float(ts[jb])))
    held = trimmed
    row = {"label": label, "recording": recording,
           "window_from_s": round(float(ts[0]), 3), "window_to_s": round(float(ts[-1]), 3),
           "frames": len(rows), "travelled_cm": round(span, 1) if span == span else "",
           "resting": "yes" if resting else "no", "stretches": len(held)}
    if resting or not held:
        # Leave touch/release fields empty for a stationary classification or when no held
        # interval was found.
        row.update(touch_s="", touch_frame="", release_s="", release_frame="", holding_s="")
        return row

    # Select the candidate interval with the greatest object-position extent. This favours
    # movement over a long quiet interval.
    def carried(ab):
        ia = int(np.argmin(np.abs(ts - ab[0])))
        ib = int(np.argmin(np.abs(ts - ab[1])))
        part = centres[ia:ib + 1]
        part = part[~np.isnan(part).any(axis=1)]
        return 0.0 if len(part) < 2 else float(
            np.linalg.norm(part.max(axis=0) - part.min(axis=0)) * 100)

    a, b = max(held, key=carried)
    # Convert the selected times back to the nearest trajectory frame indices.
    tf = int(frames[int(np.argmin(np.abs(ts - a)))])
    rf = int(frames[int(np.argmin(np.abs(ts - b)))])
    row.update(touch_s=round(float(a), 3), touch_frame=tf,
               release_s=round(float(b), 3), release_frame=rf,
               holding_s=round(float(b - a), 2))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to do; default is all of them")
    a = ap.parse_args()

    runs = list(csv.DictReader(RUNS.open()))
    out = []
    for r in runs:
        label = r.get("label") or r["recording"]
        if a.only and label not in a.only:
            continue
        got = find(label, r["recording"])
        if got:
            out.append(got)

    if not out:
        raise SystemExit("nothing to do. Has the pipeline been run on these windows ?")

    print(f"{'label':<15} {'window':>14} {'touch':>8} {'release':>9} {'holding':>8} "
          f"{'travelled':>10}")
    for r in out:
        win = f"{r['window_from_s']:.1f} to {r['window_to_s']:.1f}"
        if r["resting"] == "yes":
            print(f"{r['label']:<15} {win:>14} {'small camera-position spread':>38}")
            continue
        print(f"{r['label']:<15} {win:>14} {r['touch_s']:8.2f} {r['release_s']:9.2f} "
              f"{r['holding_s']:7.2f}s {r['travelled_cm']:9.1f}cm")

    dest = OUT / "touch_release.csv"
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {dest.relative_to(REPO)}")
    print("These are interval proposals. Review the footage before copying times into object_runs.csv.")
    print("The final pose builder uses that explicit run table rather than this contact report.")


if __name__ == "__main__":
    main()
