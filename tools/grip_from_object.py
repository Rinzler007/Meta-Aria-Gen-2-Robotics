#!/usr/bin/env python3
"""Find when the hand is touching the object, by measuring the distance between them.

The object's points are already in room coordinates and the hand tracker gives 21 landmarks
per hand. The distance from the nearest landmark to the nearest object point says whether
the hand reaches the object. Below four centimetres counts as contact.

Why a distance. Reading the shape of the hand performs at chance on somebody else's
recording. Four centimetres means the same thing in our lab and
in anybody's kitchen, where a threshold on hand shape has to be found inside the recording
it is used on.

    python3 tools/grip_from_object.py                 # every recording with an object cloud
    python3 tools/grip_from_object.py pour_01 grip_02
    python3 tools/grip_from_object.py --wander-sweep  # see the note below

It writes `outputs/grip_from_object.csv`, one row per recording.

**What it finds.** The six windows where the object is carried throughout come out at 97 to
100 per cent of frames in contact, in a single stretch. Against Meta's labels it agrees
67.2 per cent of the time, which `tools/check_contact_against_pilot.py` runs.

**Two limits.** It needs the object cloud, so it only speaks about an object the pipeline is
already tracking, so something else has to choose which. It is also only as good as the
reconstruction: where stereo recovers one end of a spoon while the hand grips the other,
the nearest object point is the length of the spoon away. The three scoop windows are that
case.

**A note on the wander column.** It measures how far the object drifts in the wrist's own
frame, which ought to tell holding from merely touching. It does not, so it takes no part in
the decision. Over a second a hand barely moves, so a hand resting beside a bowl holds as
fixed an offset as a hand carrying it. `--wander-sweep` shows the same at every window
length from one second to six. It does still rise when a grip actually breaks, so read it as
a check on a grip you already believe in.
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

# How close the nearest finger has to come to the nearest object point before we call it
# contact. Four centimetres sounds generous for touching something. It is not, once you
# count what goes into the measurement: the object's own position is worth about 0.7 cm at
# the median and 4.6 cm at its worst, the landmark positions carry their own error and the
# nearest object point is only the nearest one stereo managed to reconstruct, which on a
# thin spoon handle can be a centimetre off the real surface.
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
    """Hand landmarks moved into room coordinates, one entry per hand sample.

    The landmarks come out of the tracker in the device frame, which rides on your head, so
    a landmark that never moves relative to your face sits still in that frame while you
    walk across the room. The object cloud lives in room coordinates, so the hand has to
    come to it before any distance between the two means anything.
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
            # The rotation turns the landmarks to face the way the room does and the
            # translation carries them to where the head was standing.
            # The wrist pose comes along for the ride, because the second half of the test
            # needs to know where the object sits as seen from the wrist and the same two
            # transforms produce it.
            wrist = T @ np.asarray(hand.transform_device_wrist.to_matrix()).reshape(4, 4)
            sides[side] = (lm @ T[:3, :3].T + T[:3, 3], wrist)
        if sides:
            out.append((t, sides))
    return out


def wrist_frame_offsets(traj_t, centres, hands, side):
    """Where the object sits as seen from the wrist, one row per frame of the object.

    Why from the wrist and not from the room ? Because a gripped object is motionless in
    the wrist's frame by definition. Carry a jug across the kitchen and in room coordinates
    it travels two metres, while seen from the wrist holding it the jug has not moved at
    all. So a reading that stays put here is a grip and a reading that sweeps about is a
    hand moving next to something that stayed where it was.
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
        # Going from the room into the wrist frame means undoing the wrist pose. For a
        # rigid transform the inverse is the transpose of the rotation applied to the
        # position with the translation taken off first, which costs nothing to compute
        # and avoids inverting a matrix four hundred times.
        out[k] = T[:3, :3].T @ (centres[k] - T[:3, 3])
    return out


def wander_cm(traj_t, offsets, window_s):
    """How far the object moves in the wrist's frame over a short stretch around each frame.

    The measure is the median distance from the middle reading, which is the same quantity
    `tools/object_pose.py` writes out as grip wander, so a number here can be compared with
    one there. Why the median and not the largest ? Because the object's position comes from
    the centre of whatever points stereo managed to reconstruct that frame and when the
    object turns and one face goes out of view that centre jumps. Taking the largest
    distance made a firmly held jug read 10 cm on the strength of a handful of frames like
    that. The median ignores them and still rises when the grip really goes.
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
    """For every frame of the object, how close the nearer hand came, in centimetres.

    Building a tree over the object's points and asking it for each of 21 landmarks is much
    cheaper than the other way round, since a frame holds hundreds of object points and only
    21 landmarks and we want the single smallest distance either way.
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
    """A running median that leaves gaps alone.

    A running mean would let one frame where the object cloud collapsed pull its neighbours
    with it. A median ignores that frame entirely, which is what we want from something
    whose job is to survive the occasional bad frame.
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
    """How far an object wandered in the room, measured so one bad frame cannot decide it.

    Why not simply take the largest corner of the box the points fill ? Because that measure
    is the max minus the min and a single frame where the cloud collapsed onto the table
    moves it on its own. We now watch every object from the first frame of the recording,
    which is before the hand has arrived and those early frames are exactly where a thin
    cloud wanders. For eg. the red bowl never moves at all, yet its full box reads 14.9 cm
    over the long window, which is enough to call a stationary bowl a carried object.

    So we take the box between the 5th and the 95th percentile on each axis, which throws
    away the worst one frame in twenty at both ends. On the same data the bowl falls back to
    5.8 cm while the quietest carried object still reads 25.8 cm, so the two groups sit far
    apart and the threshold has room on both sides.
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
    that never leaves the table passes this test, which is correct for contact and wrong for
    holding. Their labels mean contact too, so the two can be compared directly.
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
    """The first frame where the mask stopped describing the object, if there is one.

    Why this belongs here. Contact is measured against the object the tracker is following.
    Once the mask slides onto a hand or a bowl, the distance is still computed faithfully
    and it is no longer about the object, so everything after that point is noise dressed
    as a measurement.

    On Meta's kitchen recording this fires at 64.67 s and their labels stop marking contact
    at 64.57 s, a tenth of a second apart. Honouring it takes the agreement from 67.2 per
    cent to 85.4.

    It is off by default, because on our own recordings it fires without the tracker having
    failed. Apparent area depends on distance as much as on identity, so a tin carried away
    from the camera halves its mask while being tracked perfectly. `pick_01` is that case
    and `tools/object_runs.csv` says so. Cutting there throws away most of every window.

    It reads the cached masks, so it returns None on a clone that has never run the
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
    """Print the wrist offset wander at several window lengths, for every window.

    This exists to settle one question and it answers it in the negative. If holding showed
    up as a steadier offset than touching, there would be some length of window where the
    static red bowl reads clearly higher than the objects that were carried. There is not.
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
