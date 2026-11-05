#!/usr/bin/env python3
"""Find the frame the hand closes on the object and the frame it lets go.

**Why this matters.** Every pose is measured from somewhere. Whatever frame you pick
becomes the zero. Picking by eye makes three takes of one task look like they all started
square to the room, when they really started as much as 140 degrees apart.

The moment that means something is the moment the hand closes. That is when the hand and
the object become locked together, which is the only reason we may read the object's
rotation off the wrist. Before the touch the wrist says nothing about the object. After the
release it says nothing again.

**How we find it.** Two things have to be true before a frame counts as held.

The first is the real test. While you hold something, it sits still inside your hand. So we
work out where the object is from the wrist's point of view and watch how much that reading
moves about over half a second. While you reach for a jug it swings about by 22 to 42 cm,
because your hand is travelling and the jug is not. The instant your fingers close it drops
to between 3 and 16 cm and stays there.

The second rules out a silly case. A hand lying still on the table beside an object lying
still on the table also looks locked together, because neither of them is moving. So a
frame only counts if the hand is within 10 cm of the object. It also counts if the object
moved more than 3 cm in that same half second.

**Why not just measure how close the hand is ?** Because it fails on spoons. It also
fails quietly. A spoon reconstructs thinly, so the one point actually inside your fingers is
usually missing and the distance never drops low enough. On grip_01 the frames show the
spoon held from 2.2 s to 13.4 s while the distance test reported 11.22 s to 12.45 s.

    python3 tools/touch_release.py
    python3 tools/touch_release.py pour_02 grip_01

It writes `outputs/touch_release.csv`. It needs the recordings, because the hand landmarks
live inside them.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grip_from_object import (SMOOTH, hand_points_in_room, nearest_distances,
                              room_from_device, smooth_median, travel_span)
# One copy of the wrist reader, shared with tools/object_pose.py, so the frame we measure the
# grip in here is exactly the frame the pose is later written in.
from object_pose import wrist_poses

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# An object that wanders less than this across the whole window was never carried anywhere,
# so there is no touch and no release to find. The same figure as STATIC_CM in
# tools/object_pose.py, because the two have to agree about what counts as resting.
STATIC_CM = 10.0

# Near is not the same as held. Reaching for a jug puts your fingertips a couple of
# centimetres away long before they close.
#
# Wrapping asks a better question. Being near something puts one sliver of it close to you.
# Holding it puts a good part of its surface close to you, because your hand goes round it.
# So we count how much of the object sits within WRAP_CM of a hand point.
#
# It buys very little. On pour_02 it moves the touch by two frames. Doing better needs
# something that can actually sense a grip.
WRAP_CM = 0.03
WRAP_PCT = 1.0

# The furthest wrapping may pull either end of a stretch. See the note where it is applied.
WRAP_NUDGE_S = 0.3

# How long a stretch of frames we judge the lock over. Half a second is long enough that the
# jitter on a single frame cannot decide it and short enough to catch the instant the grip
# forms, which takes about a fifth of a second.
LOCK_WIN_S = 0.5

# The object's place in the wrist's frame may wander this much over that half second and
# still count as held. The gap between held and not held is wide: 3 to 16 cm while a grip
# holds against 22 to 42 cm while the hand reaches, so this line sits in open ground.
LOCK_CM = 18.0

# The two guards against a still hand beside a still object. Either the hand is this close
# or the object moved this far over the same half second.
NEAR_CM = 10.0
MOVE_CM = 3.0

# A grip does not blink out for a few frames. If the lock drops for less than this and comes
# straight back, that is a wobble in the measurement and the grip was never broken.
BRIDGE_S = 0.5

# Shorter than this is not a demonstration, it is a brush against something.
LOCK_MIN_S = 0.4


def rolling_spread(values, half):
    """How much a reading moved about, inside a short window of frames around each frame.

    We ask it twice. Of the object's place inside the hand, where a small answer means the
    grip is holding. And of the object's place in the room, where a small answer means it
    is going nowhere. Both come back as the size of the box the readings fill, in
    centimetres.
    """
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        # The window is centred on this frame and it is allowed to run short at the two ends.
        w = values[max(0, i - half): i + half + 1]
        # Frames with no reading at all are simply absent from the window.
        w = w[~np.isnan(w).any(axis=1)]
        # Are we looking at almost nothing ? Then we have no opinion about this frame, so we
        # leave the nan in place and let the caller treat it as a frame we could not judge.
        if len(w) >= half:
            out[i] = np.linalg.norm(w.max(axis=0) - w.min(axis=0)) * 100
    return out


def bridge(ok, seen, offsets, bridge_frames):
    """Join up stretches that a hiccup in the measurement broke apart.

    Two kinds of hiccup. A short gap under half a second, which is a wobble. A real grip
    does not blink. And a longer gap where the tracker lost the object altogether. grip_03b
    has 1.86 seconds of that.

    Having no measurement is not the same as a measurement saying the object was put down.
    So we look across the gap and ask whether the object came back in the same place inside
    the hand. If it did, the grip was never broken.
    """
    n = len(ok)
    i = 0
    while i < n:
        # Walking along the frames we already believe. Nothing to do until one fails.
        if ok[i]:
            i += 1
            continue
        # Here is a run of failures. How far does it go ?
        j = i
        while j < n and not ok[j]:
            j += 1
        # A run that touches either end of the window has nothing to be joined to, so it stays.
        if 0 < i < j < n:
            # Short enough to be a wobble ?
            short = (j - i) <= bridge_frames
            # Or is it mostly frames where we measured nothing at all ?
            blind = (~seen[i:j]).sum() > 0.5 * (j - i)
            # The nearest frame on each side that we did measure, which is what we compare.
            a = i - 1
            while a >= 0 and not seen[a]:
                a -= 1
            b = j
            while b < n and not seen[b]:
                b += 1
            # Did the object come back in the same place inside the hand ? That is the test
            # that makes bridging a blind stretch safe.
            same = (a >= 0 and b < n
                    and float(np.linalg.norm(offsets[a] - offsets[b]) * 100) < LOCK_CM)
            if short or (blind and same):
                ok[i:j] = True
        i = j
    return ok


def find(label, recording):
    """The touch and the release for one object, as a frame of its window and a second."""
    traj = OUT / f"object_{label}_trajectory.csv"
    clouds_path = OUT / f"object_{label}_clouds.npz"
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

    # How far the object travelled in the room. One that stayed put gets no interval at
    # all. The worst frame in twenty at each end is thrown away, because a single bad
    # frame is enough to make a bowl look like it was carried.
    span = travel_span(centres)
    resting = span == span and span < STATIC_CM

    provider, first_ns, vio_ts, vio_mats = room_from_device(str(vrs[0]))
    hands = hand_points_in_room(provider, first_ns, vio_ts, vio_mats)
    clouds = np.load(clouds_path)
    raw, _ = nearest_distances(clouds, ts, hands)
    d = smooth_median(raw, SMOOTH)

    # How much of the object the hand has gone round, frame by frame.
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

    # Where is the object sitting inside the hand, frame by frame ? The wrist and the
    # object come back on their own clocks, so each object frame takes the wrist sample
    # closest to it in time.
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
        # The object's place expressed in the wrist's own frame. Rotating by the transpose
        # undoes the wrist's rotation, so what is left is where the object sits relative to
        # the hand, with the hand's own turning taken out of it.
        offsets[k] = Tw[:3, :3].T @ (centres[k] - Tw[:3, 3])

    half = int(round(LOCK_WIN_S * 30 / 2))
    lock = rolling_spread(offsets, half)
    moved = rolling_spread(centres, half)

    # A frame is held when the object is sitting still in the hand and when we are not
    # looking at the silly case of a still hand beside a still object.
    ok = (lock < LOCK_CM) & ((d < NEAR_CM) | (moved > MOVE_CM))
    seen = ~np.isnan(offsets).any(axis=1)
    ok = bridge(ok, seen, offsets, int(round(BRIDGE_S * 30)))

    # Turn the run of true frames into stretches of seconds.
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

    # Wrapping tidies up the two ends. It never chooses the stretch and it never moves an
    # end by much.
    #
    # Both of those limits are there for a reason. A spoon reconstructs thinly, often the
    # far end of it while the hand holds the near end, so very little of its surface sits
    # near the hand even during a good carry. Letting wrapping decide turned a 2.63 s
    # stretch on scoop_01 into a 1.87 s one somewhere else entirely. Letting it trim
    # freely pulled scoop_02's release in by more than three seconds while the frames
    # plainly show the spoon still in the hand.
    #
    # So each end may move by WRAP_NUDGE_S at most.
    round_it = np.where(np.isnan(wrap), 0.0, wrap)
    cap = int(round(WRAP_NUDGE_S * 30))
    trimmed = []
    for a, b in held:
        ia = int(np.argmin(np.abs(ts - a)))
        ib = int(np.argmin(np.abs(ts - b)))
        inside = np.nonzero(round_it[ia:ib + 1] > WRAP_PCT)[0]
        if not len(inside):
            # Nothing in this stretch ever reads as wrapped, which is the thin spoon case.
            # Wrapping has nothing to say here, so the stretch is left exactly as it was.
            trimmed.append((a, b))
            continue
        # Each end moves inwards to the first frame that reads as wrapped or by the cap,
        # whichever is the smaller move.
        ja = ia + min(int(inside[0]), cap)
        jb = ib - min(int(ib - ia - inside[-1]), cap)
        trimmed.append((float(ts[ja]), float(ts[jb])))
    held = trimmed
    row = {"label": label, "recording": recording,
           "window_from_s": round(float(ts[0]), 3), "window_to_s": round(float(ts[-1]), 3),
           "frames": len(rows), "travelled_cm": round(span, 1) if span == span else "",
           "resting": "yes" if resting else "no", "stretches": len(held)}
    if resting or not held:
        # Nothing to anchor on. A resting object keeps one fixed pose, which is what
        # tools/object_pose.py already does for it.
        row.update(touch_s="", touch_frame="", release_s="", release_frame="", holding_s="")
        return row

    # Which stretch is the demonstration ? The one that carried the object furthest.
    #
    # Taking the longest stretch is wrong. A hand resting on the table beside a spoon can
    # look locked for ages without either of them going anywhere. That quiet stretch can
    # easily outlast the carry we care about.
    def carried(ab):
        ia = int(np.argmin(np.abs(ts - ab[0])))
        ib = int(np.argmin(np.abs(ts - ab[1])))
        part = centres[ia:ib + 1]
        part = part[~np.isnan(part).any(axis=1)]
        return 0.0 if len(part) < 2 else float(
            np.linalg.norm(part.max(axis=0) - part.min(axis=0)) * 100)

    a, b = max(held, key=carried)
    # Back to a frame of the window, by taking the frame whose time is nearest.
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
            print(f"{r['label']:<15} {win:>14} {'resting, one fixed pose':>38}")
            continue
        print(f"{r['label']:<15} {win:>14} {r['touch_s']:8.2f} {r['release_s']:9.2f} "
              f"{r['holding_s']:7.2f}s {r['travelled_cm']:9.1f}cm")

    dest = OUT / "touch_release.csv"
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {dest.relative_to(REPO)}")
    print("tools/object_pose.py reads this and puts the identity matrix on the touch frame,")
    print("so every pose is measured from the moment the hand closed on the object.")


if __name__ == "__main__":
    main()
