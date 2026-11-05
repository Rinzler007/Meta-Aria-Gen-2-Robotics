#!/usr/bin/env python3
"""Find when the hand is touching the object, by measuring the distance between them.

The object's points are already in room coordinates. The hand tracker gives 21 points per
hand. The distance from the nearest hand point to the nearest object point says whether the
hand has reached the object. Under four centimetres counts as contact.

**Why a distance.** Four centimetres means the same thing in every recording. A rule built
on the shape of the hand has to be tuned inside the recording it is used on.

    python3 tools/grip_from_object.py                 # every recording with a cloud
    python3 tools/grip_from_object.py pour_01 grip_02
    python3 tools/grip_from_object.py --wander-sweep  # see the note below

It writes `outputs/grip_from_object.csv`, one row per recording.

**What it finds.** The six windows where the object is carried the whole time come out at
97 to 100 per cent of frames in contact, in one unbroken stretch.

**Two limits.** It needs the object cloud, so it can only speak about an object the
pipeline is already tracking. And it is only as good as that cloud. Where stereo recovers
one end of a spoon while the hand grips the other, the nearest object point is the length
of the spoon away. The three scoop windows are exactly that.

**About the wander column.** It measures how far the object drifts inside the hand. It
sounds like it should tell holding from merely touching. It does not, so it takes no part
in the decision. Over one second a hand barely moves, so a hand resting beside a bowl holds
as steady an offset as a hand carrying it. `--wander-sweep` shows the same at every window
length. It does rise when a grip really breaks, so read it as a check on a grip you already
believe in.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"
CACHE = REPO / "cache"

# How close a finger has to come before we call it contact. Four centimetres sounds
# generous for touching something. It is not. The object's own position is worth about
# 0.7 cm at the median and 4.6 cm at its worst. The hand points carry their own error. And
# the nearest object point is only the nearest one stereo managed to find, which on a thin
# spoon handle can be a centimetre off the real surface.
CONTACT_CM = 4.0

# The signal is sampled per frame and a single frame where a finger strays is not a release.
# A median over this many frames, which is about a third of a second at 30 fps, removes
# those without blunting a real release.
SMOOTH = 9

# Hysteresis. We start calling it held when the distance drops a centimetre below the cut
# and stop when it rises a centimetre above, so a distance sitting exactly on the cut cannot
# flip the answer every frame.
MARGIN_CM = 1.0

# A stretch shorter than this is not somebody picking something up. It is the detection
# flickering and on their kitchen recording the old method produced 85 of them.
MIN_HOLD_S = 0.3

# The stretch of time the wander is measured over. One second is a few arm movements. The
# wander is reported and takes no part in the decision, for the reason given above.
WANDER_S = 1.0

# The pipeline's own drift check. A mask grown past this many times its opening size is no
# longer describing the object it started on. Neither is one shrunk below the reciprocal. These are the
# numbers the notebook uses, repeated here so the two agree.
DRIFT_HIGH, DRIFT_LOW = 2.5, 0.5

# How many opening frames set the baseline the drift check compares against. The prompt was
# checked by eye on those, so they are the only ones we have any right to trust.
DRIFT_BASELINE = 10


def room_from_device(vrs):
    """Every VIO pose in the recording, as times and 4 by 4 matrices taking device to room.

    We read all of them once and interpolate later by nearest sample, because opening the
    recording and walking its streams is the slow part and the window is small.
    """
    p = data_provider.create_vrs_data_provider(str(vrs))
    vid = p.get_stream_id_from_label("vio")
    rgb = p.get_stream_id_from_label("camera-rgb")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    ts, mats = [], []
    for i in range(p.get_num_data(vid)):
        v = p.get_vio_data_by_index(vid, i)
        # The same two quality flags the pipeline applies everywhere else. One bad pose
        # would throw the hand across the room and invent a release that never happened.
        if v.status != VioStatus.VALID or v.pose_quality != TrackingQuality.GOOD:
            continue
        ts.append((v.capture_timestamp_ns - first) / 1e9)
        mats.append(np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                               .to_matrix()).reshape(4, 4))
    return p, first, np.array(ts), (np.stack(mats) if mats else np.zeros((0, 4, 4)))


def hand_points_in_room(provider, first_ns, vio_ts, vio_mats):
    """The hand points moved into room coordinates, one entry per hand sample.

    The tracker gives them measured from the glasses, which ride on your head. A point that
    never moves relative to your face would sit perfectly still in that frame while you
    walk across the room. The object lives in room coordinates, so the hand has to be
    brought to it before any distance between them means anything.
    """
    hid = provider.get_stream_id_from_label("handtracking")
    out = []
    for i in range(provider.get_num_data(hid)):
        s = provider.get_hand_pose_data_by_index(hid, i)
        t = (s.tracking_timestamp.total_seconds() * 1e9 - first_ns) / 1e9
        if len(vio_ts) == 0:
            continue
        j = int(np.argmin(np.abs(vio_ts - t)))
        # Further than this from any good VIO pose and we do not know where the head was,
        # so the frame is dropped. Placing it by a stale pose would invent a movement.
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
            # Turn the hand points to face the way the room does, then carry them to
            # where the head was standing. The wrist pose comes along too, because the
            # rest of this file needs to know where the object sits from the wrist's
            # point of view.
            wrist = T @ np.asarray(hand.transform_device_wrist.to_matrix()).reshape(4, 4)
            sides[side] = (lm @ T[:3, :3].T + T[:3, 3], wrist)
        if sides:
            out.append((t, sides))
    return out


def wrist_frame_offsets(traj_t, centres, hands, side):
    """Where the object sits from the wrist's point of view, one row per frame.

    Why from the wrist ? Because a held object does not move relative to the hand holding
    it. Carry a jug across the kitchen and it travels two metres in the room, while from
    the wrist's point of view it has not moved at all. So a reading that stays put here is
    a grip. A reading that sweeps about is a hand moving next to something that stayed
    where it was.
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
        # Going from the room into the wrist's frame means undoing the wrist pose. Take
        # the shift off, then undo the turn. That is the same as inverting the matrix and
        # it costs almost nothing.
        out[k] = T[:3, :3].T @ (centres[k] - T[:3, 3])
    return out


def wander_cm(traj_t, offsets, window_s):
    """How far the object moves inside the hand, over a short stretch around each frame.

    It is the middle distance from the middle reading. `tools/object_pose.py` writes out
    the same quantity, so a number here can be compared with one there.

    Why the middle and not the largest ? Because the object's position is the centre of
    whatever points stereo found that frame. When the object turns and one face goes out of
    view, that centre jumps. Taking the largest made a firmly held jug read 10 cm on
    the strength of a handful of frames like that.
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
    """For every frame, how close the nearer hand came to the object, in centimetres.

    The search is built over the object's points and asked about each of the 21 hand
    points. That way round is much cheaper, because a frame holds hundreds of object points
    and only 21 hand points.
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
    """A running middle value that leaves gaps alone.

    A running average would let one bad frame drag its neighbours with it. The middle value
    ignores that frame completely, which is the whole point.
    """
    out = np.full(len(x), np.nan)
    half = n // 2
    for i in range(len(x)):
        w = x[max(0, i - half): i + half + 1]
        w = w[~np.isnan(w)]
        if len(w):
            out[i] = np.median(w)
    return out


def travel_span(points):
    """How far an object travelled in the room, so that one bad frame cannot decide it.

    Why not just take the biggest and smallest and subtract ? Because a single frame where
    the cloud collapsed onto the table moves that on its own. We watch every object from
    the first frame of the recording, before the hand has arrived. Those early frames are
    exactly where a thin cloud wanders. The red bowl never moves at all, yet measured
    that way it reads 14.9 cm, which is enough to call it a carried object.

    So the worst one frame in twenty at each end is thrown away. The bowl then falls back
    to 5.8 cm while the quietest carried object still reads 25.8 cm, so the two sit far
    apart.
    """
    # Drop the frames with no position at all, because a nan would poison the percentiles.
    seen = points[~np.isnan(points).any(axis=1)]
    # Nothing to measure ? Then say so with a nan and let the caller decide what that means.
    if not len(seen):
        return float("nan")
    # The percentile box, in centimetres, which is the unit every threshold here is written in.
    return float(np.linalg.norm(np.percentile(seen, 95, axis=0)
                                - np.percentile(seen, 5, axis=0)) * 100)


def stretches(ts, d):
    """Stretches where the hand was in contact with the object.

    Contact is what this measures and contact is all it claims. A hand reaching into a bowl
    that never leaves the table passes this test. That is right for contact and wrong for
    holding.
    """
    # Entering needs to be clearly inside the threshold and leaving clearly outside it, so
    # a distance hovering on the cut cannot flip the state from frame to frame.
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
    """The first frame where the outline stopped describing the object, if there is one.

    Why it belongs here. Contact is measured against the object the tracker is following.
    Once the outline slides onto a hand or a bowl, the distance is still worked out
    faithfully while no longer being about the object. Everything after that is noise
    dressed up as a measurement.

    It is off by default, because on our own recordings it fires when the tracker has not
    failed at all. How big an outline looks depends on distance as much as on what it is
    around, so a tin carried away from the camera halves its outline while being tracked
    perfectly. `pick_01` is that case.

    It reads the cached outlines, so it gives back None on a copy that has never run the
    pipeline. The caller then measures the whole window.
    """
    tag = f"{label}_{int(start_s * 10)}_{int(duration_s * 10)}"
    cache = CACHE / f"masks_{tag}.npz"
    if not cache.exists():
        # Caches made before the window length joined the tag are named after the start.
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
    traj = OUT / f"object_{label}_trajectory.csv"
    clouds_path = OUT / f"object_{label}_clouds.npz"
    if not traj.exists() or not clouds_path.exists():
        return None
    vrs = sorted(RECORDINGS.glob(f"{recording}_*.vrs"))
    if not vrs:
        return None

    rows = list(csv.DictReader(traj.open()))

    # Stop where the tracker stopped describing the object. Everything after that is the
    # distance to whatever the mask drifted onto.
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

    # Which hand to measure the offset from. We take whichever one came nearest most often,
    # because asking the far hand how steadily it holds the object is meaningless.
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
    """Print how much the object drifts inside the hand, at several window lengths.

    This settles one question and the answer is no. If holding showed up as a steadier grip
    than touching, there would be some window length where the still red bowl reads clearly
    higher than the objects that were carried. There is not.
    """
    lengths = (1.0, 2.0, 3.0, 4.0, 6.0)
    print(f"{'object':<16} " + " ".join(f"{l:>5.0f}s" for l in lengths))
    for label, recording in picked:
        traj = OUT / f"object_{label}_trajectory.csv"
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
