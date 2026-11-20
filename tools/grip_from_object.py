#!/usr/bin/env python3
"""Estimate hand-to-object contact from their recovered 3D points.

For each frame, find the shortest distance between a hand landmark and an object surface
point. Smooth the distance and use thresholds to propose contact intervals.

Example: python3 tools/grip_from_object.py pour_01 grip_02

This writes outputs/summaries/grip_from_object.csv. Contact can include touching an object that
stays on the table. Missing surface points, especially on thin spoons, can make
distances misleading. The wrist-offset wander is a separate diagnostic; it does not
decide contact here.
"""

from project_paths import artifact, SUMMARIES

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality

REPO = Path(__file__).resolve().parent.parent
OUT = SUMMARIES
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"
CACHE = REPO / "cache"

# Use 4 cm as the hand-to-recovered-surface contact threshold. Surface gaps and tracking
# errors affect this estimate.
CONTACT_CM = 4.0

# Smooth distances with a nine-sample running median.
SMOOTH = 9

# Enter contact below 3 cm and leave above 5 cm so small changes near 4 cm do not switch
# state repeatedly.
MARGIN_CM = 1.0

# Keep contact intervals lasting at least 0.3 seconds.
MIN_HOLD_S = 0.3

# Measure object-in-wrist spread over one second for the diagnostic wander column.
WANDER_S = 1.0

# Flag mask areas above 2.5 times or below 0.5 times this tool's baseline. The notebook uses
# the same factors with a different baseline interval.
DRIFT_HIGH, DRIFT_LOW = 2.5, 0.5

# Use the first ten mask frames as this tool's area baseline. The notebook instead uses
# frames near the prompt.
DRIFT_BASELINE = 10


def room_from_device(vrs):
    """Read accepted VIO times and device-to-room transforms once for later nearest-time
    matching.
    """
    p = data_provider.create_vrs_data_provider(str(vrs))
    vid = p.get_stream_id_from_label("vio")
    rgb = p.get_stream_id_from_label("camera-rgb")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    ts, mats = [], []
    for i in range(p.get_num_data(vid)):
        v = p.get_vio_data_by_index(vid, i)
        # Keep VIO samples only when both status and pose quality pass the checks.
        if v.status != VioStatus.VALID or v.pose_quality != TrackingQuality.GOOD:
            continue
        ts.append((v.capture_timestamp_ns - first) / 1e9)
        mats.append(np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                               .to_matrix()).reshape(4, 4))
    return p, first, np.array(ts), (np.stack(mats) if mats else np.zeros((0, 4, 4)))


def hand_points_in_room(provider, first_ns, vio_ts, vio_mats):
    """Convert detected hand landmarks and wrist poses into room coordinates.

    Return entries at hand-sample times, using a nearby accepted glasses pose. This
    gives the hand and object points a common coordinate frame for distance
    calculations.
    """
    hid = provider.get_stream_id_from_label("handtracking")
    out = []
    for i in range(provider.get_num_data(hid)):
        s = provider.get_hand_pose_data_by_index(hid, i)
        t = (s.tracking_timestamp.total_seconds() * 1e9 - first_ns) / 1e9
        if len(vio_ts) == 0:
            continue
        j = int(np.argmin(np.abs(vio_ts - t)))
        # Skip hand samples without an accepted glasses pose within 0.05 seconds.
        if abs(vio_ts[j] - t) > 0.05:
            continue
        T = vio_mats[j]
        sides = {}
        for side in ("left", "right"):
            hand = s.right_hand if side == "right" else s.left_hand
            if hand is None:
                continue
            lm = np.asarray(hand.landmark_positions_device).reshape(-1, 3)
            if len(lm) != 21:
                continue
            # Express hand landmarks and wrist transforms in the same room coordinates as
            # the object points.
            wrist = T @ np.asarray(hand.transform_device_wrist.to_matrix()).reshape(4, 4)
            sides[side] = (lm @ T[:3, :3].T + T[:3, 3], wrist)
        if sides:
            out.append((t, sides))
    return out


def wrist_frame_offsets(traj_t, centres, hands, side):
    """Express each object centre in the selected wrist's coordinates.

    A steady grip is compatible with a stable offset. Other cases, such as a still hand
    beside a still object, can also give a stable offset.
    """
    hand_t = np.array([h[0] for h in hands])
    out = np.full((len(traj_t), 3), np.nan)
    for k, t in enumerate(traj_t):
        if np.isnan(centres[k]).any() or len(hand_t) == 0:
            continue
        j = int(np.argmin(np.abs(hand_t - t)))
        if abs(hand_t[j] - t) > 0.05 or side not in hands[j][1]:
            continue
        T = hands[j][1][side][1]
        # Subtract the wrist position and undo its rotation to express the object centre
        # relative to the wrist.
        out[k] = T[:3, :3].T @ (centres[k] - T[:3, 3])
    return out


def wander_cm(traj_t, offsets, window_s):
    """Measure median distance from the median object-in-wrist offset in a local time
    window.

    Report centimetres. This local statistic uses a different interval from
    object_pose.py's whole-held-interval wander.
    """
    out = np.full(len(traj_t), np.nan)
    half = window_s / 2
    for k, t in enumerate(traj_t):
        sel = offsets[(traj_t >= t - half) & (traj_t <= t + half)]
        sel = sel[~np.isnan(sel).any(axis=1)]
        if len(sel) < 3:
            continue
        out[k] = float(np.median(np.linalg.norm(sel - np.median(sel, axis=0), axis=1)) * 100)
    return out


def nearest_distances(clouds, traj_t, hands):
    """Find the nearer hand's shortest distance to the recovered object surface at each
    frame.

    Return distances in centimetres and the associated hand labels, using nearby hand
    times.
    """
    hand_t = np.array([h[0] for h in hands])
    dist, which = [], []
    for k, t in enumerate(traj_t):
        pts = clouds.get(f"frame_{k:03d}")
        if pts is None or len(pts) == 0 or len(hand_t) == 0:
            dist.append(np.nan); which.append(""); continue
        j = int(np.argmin(np.abs(hand_t - t)))
        if abs(hand_t[j] - t) > 0.05:
            dist.append(np.nan); which.append(""); continue
        tree = cKDTree(pts)
        best, best_side = np.inf, ""
        for side, (lm, _wrist) in hands[j][1].items():
            d = tree.query(lm)[0].min()
            if d < best:
                best, best_side = d, side
        dist.append(best * 100.0)
        which.append(best_side)
    return np.array(dist), which


def smooth_median(x, n):
    """Apply a running median while leaving missing input samples missing."""
    out = np.full(len(x), np.nan)
    half = n // 2
    for i in range(len(x)):
        w = x[max(0, i - half): i + half + 1]
        w = w[~np.isnan(w)]
        if len(w):
            out[i] = np.median(w)
    return out


def travel_span(points):
    """Measure the diagonal of the position box between its 5th and 95th percentiles.

    Return centimetres and exclude missing samples. This is a trimmed spatial extent; it
    differs from the distance accumulated along the path.
    """
    # Remove missing XYZ readings before calculating percentiles.
    seen = points[~np.isnan(points).any(axis=1)]
    # Return NaN when no valid position is available.
    if not len(seen):
        return float("nan")
    # Return the diagonal of the 5th-to-95th percentile position box in centimetres.
    return float(np.linalg.norm(np.percentile(seen, 95, axis=0)
                                - np.percentile(seen, 5, axis=0)) * 100)


def stretches(ts, d):
    """Convert the smoothed distance signal into contact intervals.

    Touching a stationary object can satisfy this rule. Intervals use separate entry and
    exit thresholds and a minimum duration.
    """
    # Use separate distance thresholds to start and end a contact interval.
    enter, leave = CONTACT_CM - MARGIN_CM, CONTACT_CM + MARGIN_CM
    held, start, out = False, None, []
    for t, v in zip(ts, d):
        if np.isnan(v):
            continue
        if not held and v < enter:
            held, start = True, t
        elif held and v > leave:
            held = False
            if t - start >= MIN_HOLD_S:
                out.append((start, t))
    if held and ts[-1] - start >= MIN_HOLD_S:
        out.append((start, ts[-1]))
    return out


def drift_frame(label, start_s, duration_s):
    """Return the first mask-area warning from the matching cache, if available.

    The check is optional because an object moving away can shrink its mask while
    tracking remains correct. Inspect the frames before interpreting a warning as
    tracker failure.
    """
    tag = f"{label}_{int(start_s * 10)}_{int(duration_s * 10)}"
    cache = CACHE / f"masks_{tag}.npz"
    if not cache.exists():
        # Try the older cache filename format that used only the start time.
        cache = CACHE / f"masks_{label}_{int(start_s * 10)}.npz"
    if not cache.exists():
        return None
    z = np.load(cache)
    sizes = np.array([int(np.unpackbits(z[k]).sum()) for k in sorted(z.files)])
    if len(sizes) < DRIFT_BASELINE:
        return None
    base = np.median(sizes[:DRIFT_BASELINE])
    bad = np.nonzero((sizes > DRIFT_HIGH * base) | (sizes < DRIFT_LOW * base))[0]
    return int(bad[0]) if len(bad) else None


def run_one(label, recording, start_s=None, duration_s=None, stop_at_drift=False):
    traj = artifact(label, "trajectory.csv")
    clouds_path = artifact(label, "clouds.npz")
    if not traj.exists() or not clouds_path.exists():
        return None
    vrs = sorted(RECORDINGS.glob(f"{recording}_*.vrs"))
    if not vrs:
        return None

    rows = list(csv.DictReader(traj.open()))

    # Optionally stop the distance analysis where this tool's mask-area check first flags
    # drift.
    stopped = None
    if stop_at_drift and start_s is not None:
        d = drift_frame(label, start_s, duration_s)
        if d is not None and d >= 5:
            stopped = d
            rows = rows[:d]
    if len(rows) < 5:
        return None

    traj_t = np.array([float(r["time_s"]) for r in rows])
    centres = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                        if r["world_x"] else [np.nan] * 3 for r in rows])
    clouds = np.load(clouds_path)

    provider, first_ns, vio_ts, vio_mats = room_from_device(vrs[0])
    hands = hand_points_in_room(provider, first_ns, vio_ts, vio_mats)
    raw, which = nearest_distances(clouds, traj_t, hands)
    d = smooth_median(raw, SMOOTH)

    # Choose the hand most often nearest during detected contact. Use the right wrist if no
    # such samples identify a hand.
    sides = [w for w, v in zip(which, d) if w and not np.isnan(v) and v < CONTACT_CM]
    hand = max(set(sides), key=sides.count) if sides else "right"

    offsets = wrist_frame_offsets(traj_t, centres, hands, hand)
    wander = wander_cm(traj_t, offsets, WANDER_S)

    held = stretches(traj_t, d)
    covered = sum(b - a for a, b in held)
    span = traj_t[-1] - traj_t[0]
    seen = d[~np.isnan(d)]
    seen_w = wander[~np.isnan(wander)]
    inside = float((seen < CONTACT_CM).mean() * 100) if len(seen) else float("nan")

    return {
        "label": label,
        "frames": len(seen),
        "median_cm": round(float(np.median(seen)), 2) if len(seen) else "",
        "closest_cm": round(float(seen.min()), 2) if len(seen) else "",
        "furthest_cm": round(float(seen.max()), 2) if len(seen) else "",
        "frames_in_contact_pct": round(inside, 1),
        "median_wander_cm": round(float(np.median(seen_w)), 2) if len(seen_w) else "",
        "stretches": len(held),
        "longest_s": round(max((b - a for a, b in held), default=0.0), 2),
        "covered_pct": round(covered / span * 100, 1) if span else "",
        "stopped_at_frame": stopped if stopped is not None else "",
        "hand": hand,
    }


def sweep(picked):
    """Print wrist-offset wander for several time-window lengths to inspect its
    sensitivity.
    """
    lengths = (1.0, 2.0, 3.0, 4.0, 6.0)
    print(f"{'object':<16} " + " ".join(f"{l:>5.0f}s" for l in lengths))
    for label, recording in picked:
        traj = artifact(label, "trajectory.csv")
        vrs = sorted(RECORDINGS.glob(f"{recording}_*.vrs"))
        if not traj.exists() or not vrs:
            continue
        rows = list(csv.DictReader(traj.open()))
        t = np.array([float(r["time_s"]) for r in rows])
        centres = np.array([[float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
                            for r in rows])
        provider, first_ns, vio_ts, vio_mats = room_from_device(vrs[0])
        hands = hand_points_in_room(provider, first_ns, vio_ts, vio_mats)
        offsets = wrist_frame_offsets(t, centres, hands, "right")
        cells = []
        for length in lengths:
            w = wander_cm(t, offsets, length)
            w = w[~np.isnan(w)]
            cells.append(f"{np.median(w):5.2f}" if len(w) else "    .")
        print(f"{label:<16} " + " ".join(cells))
    print()
    print("scoop_01_bowl never moves. If the offset told holding from touching it would be")
    print("the highest row at some length. It is one of the lowest at every length, so the")
    print("test is the wrong way round and no window length repairs it.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to run; default is all of them")
    ap.add_argument("--stop-at-drift", action="store_true",
                    help="stop each window where the mask area check first fires. Right on "
                         "Meta's recording, wrong on most of ours")
    ap.add_argument("--wander-sweep", action="store_true",
                    help="measure the wrist offset wander at several window lengths and stop")
    args = ap.parse_args()

    runs = list(csv.DictReader(RUNS.open()))
    picked, starts, durations = [], {}, {}
    for r in runs:
        label = r.get("label") or r["recording"]
        if args.only and label not in args.only:
            continue
        picked.append((label, r["recording"]))
        starts[label] = float(r["start_s"])
        durations[label] = float(r.get("duration_s") or 4.0)
    if not picked:
        sys.exit("nothing to run")

    if args.wander_sweep:
        sweep(picked)
        return

    results = []
    for label, recording in picked:
        row = run_one(label, recording, starts.get(label), durations.get(label),
                      args.stop_at_drift)
        if row is None:
            print(f"{label:<16} no object cloud, skipped")
            continue
        results.append(row)
        print(f"{row['label']:<16} nearest {row['median_cm']:>5} cm   "
              f"wander {row['median_wander_cm']:>5} cm   "
              f"in contact {row['frames_in_contact_pct']:>5}% of frames   "
              f"{'cut at ' + str(row['stopped_at_frame']) if row['stopped_at_frame'] != '' else 'whole window':<14} "
              f"{row['stretches']} stretch(es), longest {row['longest_s']:>5} s   {row['hand']}")

    if not results:
        sys.exit("no recordings had an object cloud")

    dest = OUT / "grip_from_object.csv"
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    one = sum(1 for r in results if r["stretches"] == 1)
    print(f"\n{one} of {len(results)} windows give a single stretch of contact")
    print(f"wrote {dest.relative_to(REPO)}")


if __name__ == "__main__":
    main()
