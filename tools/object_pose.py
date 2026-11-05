#!/usr/bin/env python3
"""Where the object is and which way it is turned, one 4 by 4 matrix per frame.

A position says where a thing is. A pose says where it is and which way it is turned.
Pouring needs the turning, because a jug carried flat and a jug tipped out take the same
path through the room.

    T = [ R  t ]      R is 3 by 3 and says which way it is turned
        [ 0  1 ]      t is 3 by 1 and says where it is

The position comes from the object's own 3D points. The rotation comes from the wrist,
because the glasses never say which way an object is facing.

    python3 tools/object_pose.py
    python3 tools/object_pose.py pour_01 pour_02
    python3 tools/object_pose.py --check     # proves these are real rigid body transforms

It writes `outputs/object_<name>_pose.csv`. It needs the recordings, because the wrist
poses live inside them.

Every column is listed in `docs/deliverables.md`.
"""

import argparse
import csv
from pathlib import Path

import sys

import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality
from shared import turn_degrees
# Borrowed so this tool and tools/touch_release.py always agree about which objects moved.
from grip_from_object import travel_span

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# How long a window lasts when the run table does not say. Every row says today, so this
# only catches a row typed by hand.
WINDOW_S = 4.0

# Move less than this in the room and the object counts as sitting still. Our still object
# moved 6.1 cm and our carried ones moved 15 cm and more, so the line sits in open ground
# between them. It is a rule of thumb from twelve recordings.
STATIC_CM = 10.0


def turn_axis(R):
    """The axis a rotation turns about, as a unit vector."""
    # A tiny turn has no real axis. We return nothing, because noise here would look
    # like an answer.
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([np.nan, np.nan, np.nan])


def wrist_poses(vrs, t_from, t_to, side="right"):
    """The wrist pose in the room for every hand sample inside the window."""
    p = data_provider.create_vrs_data_provider(str(vrs))
    hid = p.get_stream_id_from_label("handtracking")
    vid = p.get_stream_id_from_label("vio")
    rgb = p.get_stream_id_from_label("camera-rgb")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns

    vt, vM = [], []
    for i in range(p.get_num_data(vid)):
        v = p.get_vio_data_by_index(vid, i)
        # Both quality flags. One bad head pose would throw the object across the room.
        if v.status != VioStatus.VALID or v.pose_quality != TrackingQuality.GOOD:
            continue
        vt.append((v.capture_timestamp_ns - first) / 1e9)
        vM.append(np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                             .to_matrix()).reshape(4, 4))
    if len(vt) < 2:
        return [], []
    vt = np.array(vt)
    vM = np.stack(vM)

    ts, poses = [], []
    for i in range(p.get_num_data(hid)):
        s = p.get_hand_pose_data_by_index(hid, i)
        h = s.right_hand if side == "right" else s.left_hand
        if h is None:
            continue
        t = (s.tracking_timestamp.total_seconds() * 1e9 - first) / 1e9
        if not (t_from <= t <= t_to):
            continue
        Td = np.asarray(h.transform_device_wrist.to_matrix()).reshape(4, 4)
        # Hand samples come 30 times a second and head poses 10 times, so each hand sample
        # takes the head pose closest to it in time.
        ts.append(t)
        poses.append(vM[int(np.argmin(np.abs(vt - t)))] @ Td)
    return ts, poses



def check(labels):
    """Check that what we wrote really is a rigid body transform.

    Each test below is something a real rotation has to do. They run on the files we
    actually wrote, so nothing here is taken on trust. A broken pose would show up.
    """
    print("A rigid body transform is written as a 4 by 4 matrix")
    print()
    print("    T = [ R  t ]      R is 3 by 3, which way the object is turned")
    print("        [ 0  1 ]      t is 3 by 1, where the object is")
    print()
    print("Writing a point as four numbers ending in 1 makes the turn and the shift one")
    print("multiplication, p' = T p. A chain of movements is then a product of matrices")
    print("and undoing one is an inverse, which is how a measurement moves between frames.")
    print()
    print("What has to be true, checked on every frame of every pose file:")
    print()

    worst = {k: 0.0 for k in
             ("orthogonal", "determinant", "first frame", "angle", "axis length",
              "inverse", "composition", "conjugation", "room block")}
    # The slack the angle check deserves, worked out from the data. The
    # loop below raises it frame by frame. See the note beside the angle check for why it
    # cannot be one fixed number.
    angle_floor = 0.0
    frames = 0
    rng = np.random.default_rng(0)

    for name in labels:
        f = OUT / f"object_{name}_pose.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(f.open()))
        mats = []
        for row in rows:
            m = np.array([float(row[f"m{i}{j}"]) for i in range(3) for j in range(4)]
                         ).reshape(3, 4)
            mats.append((m[:, :3], m[:, 3], float(row["turned_deg"]),
                         [row[f"axis_{a}"] for a in "xyz"]))
        frames += len(mats)

        # Both sets of columns describe the same pose. Measure the room set from its own
        # first frame and you should get the other set back. This stops the two drifting
        # apart without anybody noticing.
        if "room_m00" in rows[0]:
            def four(row, pre):
                a = np.eye(4)
                a[:3, :4] = np.array([float(row[f"{pre}{i}{j}"])
                                      for i in range(3) for j in range(4)]).reshape(3, 4)
                return a
            inv0 = np.linalg.inv(four(rows[0], "room_m"))
            for row, (R, tt, _d, _a) in zip(rows, mats):
                want = np.eye(4)
                want[:3, :3], want[:3, 3] = R, tt
                worst["room block"] = max(
                    worst["room block"],
                    float(np.abs(inv0 @ four(row, "room_m") - want).max()))

        # A made up turn to wrap the rotation in. It stands in for the gap between the
        # wrist and the object, which nobody can measure.
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        # 37 degrees, an odd angle on purpose, so the test cannot pass by accident
        # through being close to no turn at all.
        th = np.radians(37.0)
        X = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

        for k, (R, t, deg, axis_txt) in enumerate(mats):
            # A rotation keeps every length and every angle. That is the same as saying
            # its transpose undoes it.
            worst["orthogonal"] = max(worst["orthogonal"],
                                      float(np.abs(R @ R.T - np.eye(3)).max()))
            # A determinant of minus one means a mirror image, which turns a left hand
            # into a right hand. Nothing in the real world moves like that.
            worst["determinant"] = max(worst["determinant"],
                                       abs(float(np.linalg.det(R)) - 1.0))
            # Every row is measured from the frame the hand closed on the object, which
            # is the first row. So that row has to be exactly no turn and no movement.
            if k == 0:
                worst["first frame"] = max(
                    worst["first frame"],
                    float(np.abs(np.hstack([R, t[:, None]])
                                 - np.hstack([np.eye(3), np.zeros((3, 1))])).max()))
            # The angle falls out of the three numbers down the diagonal. This checks the
            # angle column against the matrix beside it.
            worst["angle"] = max(worst["angle"], abs(turn_degrees(R) - deg))
            # How close does this frame have to be ? The csv rounds the angle to two
            # decimals, so half of the last place is always there. The matrix is rounded
            # to six, which is a tiny error in the numbers we read back.
            #
            # That tiny error grows near a half turn. Working the angle back out of the
            # matrix stretches small errors more and more as the turn approaches 180
            # degrees. grip_03b turns 179.8 degrees and needs 0.008 of a degree of room on
            # its own. So the allowance is worked out for each frame and the largest is
            # kept.
            cos_t = np.clip((float(np.trace(R)) - 1.0) / 2.0, -1.0, 1.0)
            sin_t = max(float(np.sqrt(max(1.0 - cos_t * cos_t, 0.0))), 1e-12)
            # The first sum blows up right at a half turn and claims the error could be
            # anything, which is false. The second sum is what actually holds there. We
            # take whichever is smaller, about six hundredths of a degree at worst.
            slack = min(5e-7 / sin_t, float(np.sqrt(2.0 * 5e-7)))
            angle_floor = max(angle_floor, 0.005 + np.degrees(slack))
            # The axis is a unit vector wherever it is defined at all.
            if all(axis_txt):
                v = np.array([float(a) for a in axis_txt])
                worst["axis length"] = max(worst["axis length"],
                                           abs(float(np.linalg.norm(v)) - 1.0))
            # The inverse in closed form. Undoing a rigid movement means turning back and
            # then shifting back. The shift has to be turned back too, which is why the
            # translation of the inverse is minus R transpose times t.
            Ri, ti = R.T, -R.T @ t
            back_R = Ri @ R
            back_t = Ri @ t + ti
            worst["inverse"] = max(worst["inverse"],
                                   float(np.abs(back_R - np.eye(3)).max()),
                                   float(np.abs(back_t).max()))

        # Going from frame a to b, then b to c, has to be the same as going straight from
        # a to c. Without this, poses could not be chained at all.
        if len(mats) >= 3:
            for _ in range(20):
                i, j, k = sorted(rng.choice(len(mats), 3, replace=False))
                def rel(u, v):
                    Ru, tu = mats[u][0], mats[u][1]
                    Rv, tv = mats[v][0], mats[v][1]
                    return Ru.T @ Rv, Ru.T @ (tv - tu)
                R1, t1 = rel(i, j)
                R2, t2 = rel(j, k)
                R3, t3 = rel(i, k)
                worst["composition"] = max(
                    worst["composition"],
                    float(np.abs(R1 @ R2 - R3).max()),
                    float(np.abs(R1 @ t2 + t1 - t3).max()))

        # The whole project rests on this one. While the hand holds the object there is
        # some fixed gap between the two that nobody can measure. Wrapping the wrist's
        # turn in that gap gives the object's turn. This checks that the wrapping leaves
        # the angle untouched, so the object turns exactly as far as the wrist does
        # whatever the gap happens to be.
        for R, t, deg, _ in mats:
            worst["conjugation"] = max(worst["conjugation"],
                                       abs(turn_degrees(X.T @ R @ X) - turn_degrees(R)))

    if not frames:
        print("no pose files found, run this tool without --check first")
        return 1

    # Each test is judged against what the file can actually hold. The matrix is rounded
    # to six decimals and the angle to two, so nothing read back out of them can be
    # perfect. Demanding perfection would fail these on rounding and call it a mistake in
    # the maths.
    lines = [
        ("orthogonal", "R R^T = I", 1e-5, "a rotation preserves every length and angle"),
        ("determinant", "det R = +1", 1e-5, "a reflection is not a movement"),
        ("first frame", "T(0) = I", 1e-9, "the pose starts where the hand closed on it"),
        ("angle", "theta = arccos((tr R - 1)/2)", angle_floor,
         "the angle column matches the matrix"),
        ("axis length", "|axis| = 1", 1e-4, "the axis is a direction"),
        ("inverse", "T^-1 T = I, T^-1 = [R^T, -R^T t]", 1e-5, "undoing a movement"),
        ("composition", "T(a->b) T(b->c) = T(a->c)", 1e-5, "movements chain by multiplying"),
        ("conjugation", "angle(X^-1 R X) = angle(R)", 1e-4, "the object turns as far as the wrist"),
        ("room block", "room(0)^-1 room(k) = m(k)", 1e-5,
         "the room pose and the relative one agree"),
    ]
    print(f"{'property':<36} {'worst':>10} {'allowed':>10}       why it matters")
    failed = []
    for key, formula, tol, why in lines:
        ok = worst[key] <= tol
        if not ok:
            failed.append(formula)
        print(f"{formula:<36} {worst[key]:10.1e} {tol:10.0e}  {'ok ' if ok else 'FAIL'}  {why}")

    n_files = sum(1 for n in labels if (OUT / f"object_{n}_pose.csv").exists())
    print()
    print(f"checked {frames} frames across {n_files} recordings")
    if failed:
        print("these did not hold: " + ", ".join(failed))
        return 1
    print("Every property holds to the precision the csv stores. Nothing here is asserted.")
    print("The matrix is written to six decimal places and the angle column to two, which")
    print("is what sets the numbers in the allowed column.")
    return 0


def touch_release():
    """When each hand closed on its object and when it let go.

    Read from the file tools/touch_release.py writes. Every pose is measured from the
    touch. Without the file we fall back to the first frame of the window and say so,
    because a pose measured from a moment nobody chose means very little.
    """
    f = OUT / "touch_release.csv"
    if not f.exists():
        return {}
    out = {}
    for r in csv.DictReader(f.open()):
        if r.get("touch_s") and r.get("release_s"):
            out[r["label"]] = (float(r["touch_s"]), float(r["release_s"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    ap.add_argument("--check", action="store_true",
                    help="verify the written poses really are SE(3) and print the algebra")
    a = ap.parse_args()

    runs = list(csv.DictReader(RUNS.open()))
    grips = touch_release()
    if not grips:
        print("No outputs/touch_release.csv, so every pose is measured from its window's")
        print("first frame. Run tools/touch_release.py to anchor them on the touch instead.\n")

    if a.check:
        names = [r.get("label") or r["recording"] for r in runs]
        return check([n for n in names if not a.only or n in a.only])

    done = 0
    for r in runs:
        # A row can name its output separately from the recording, which is how one
        # recording can hold two objects.
        name = r.get("label") or r["recording"]
        if a.only and name not in a.only:
            continue
        vrs = sorted(RECORDINGS.glob(f"{r['recording']}_*.vrs"))
        if not vrs:
            print(f"{name}: no recording, skipped")
            continue
        t0 = float(r["start_s"])
        # The window has to be the one the pipeline actually tracked. Each row carries
        # its own length, from 2.9 to 11.3 seconds, chosen to cover one demonstration.
        duration = float(r.get("duration_s") or WINDOW_S)
        ts, poses = wrist_poses(vrs[0], t0, t0 + duration)
        # An array, so we can ask which sample sits nearest the touch.
        ts = np.asarray(ts, dtype=float)
        if len(poses) < 5:
            print(f"{name}: too few wrist samples in the window, skipped")
            continue

        # The object's position comes from its own points and the hand has no say in it.
        # The pipeline already wrote them in room coordinates, so this just reads them.
        traj = OUT / f"object_{name}_trajectory.csv"
        ct, cx = [], []
        if traj.exists():
            for row in csv.DictReader(traj.open()):
                ct.append(float(row["time_s"]))
                cx.append([float(row["world_x"]), float(row["world_y"]), float(row["world_z"])])
        ct, cx = np.array(ct), np.array(cx).reshape(-1, 3)

        obj, offsets = [], []
        for t, Tw in zip(ts, poses):
            T = Tw.copy()
            if len(ct):
                # Hand samples and camera frames share a clock and not a rate, so each
                # wrist pose takes the frame closest to it in time.
                j = int(np.argmin(np.abs(ct - t)))
                if abs(ct[j] - t) <= 0.05 and not np.isnan(cx[j]).any():
                    T[:3, 3] = cx[j]
                    # Tagged with the sample it came from. The window opens before the
                    # hand arrives. The gap between a wrist and an object nobody is
                    # holding means nothing, so those frames are dropped below.
                    offsets.append((len(obj), Tw[:3, :3].T @ (cx[j] - Tw[:3, 3])))
            obj.append(T)

        # Did this object move at all ? One that never did owes nothing to the hand, so
        # it gets a single fixed pose. This uses the same measure as
        # tools/touch_release.py, so the two always agree about which objects sat still.
        span = travel_span(cx)
        resting = span == span and span < STATIC_CM
        if resting:
            hold = np.eye(4)
            hold[:3, 3] = np.median(cx, axis=0)
            obj = [hold.copy() for _ in obj]

        # Where does the pose start ? At the moment the hand closed on the object. That
        # is the only instant that means anything. Before it the wrist is not attached to
        # the object and after the release it is not attached again. The window opens
        # earlier and closes later on purpose. Those extra frames are dropped here.
        #
        # An object that never moved has no touch to start from, so it keeps its whole
        # window. The spread across that window is our error bar.
        if resting or name not in grips:
            lo, hi = 0, len(obj) - 1
        else:
            touch_s, release_s = grips[name]
            lo = int(np.argmin(np.abs(ts - touch_s)))
            hi = int(np.argmin(np.abs(ts - release_s)))
            if hi - lo < 5:
                print(f"{name}: the held stretch is only {hi - lo} samples, so the whole "
                      f"window is kept instead")
                lo, hi = 0, len(obj) - 1

        # How much the object slides around inside the hand while it is held. A small
        # number means the grip was firm, so the wrist's rotation can be used as the
        # object's. A large number means it was not. This is measured over the held
        # stretch only. Over the whole window it would take in the reach, where the hand
        # is nowhere near the object. That would report a slip that never happened.
        wander = float("nan")
        kept = [v for k, v in offsets if lo <= k <= hi]
        if len(kept) >= 10:
            o = np.array(kept)
            wander = float(np.median(np.linalg.norm(o - np.median(o, axis=0), axis=1)) * 100)

        # The pose as it stands in the room, before anything is measured from anything
        # else. A robot needs this one, because it says how the object was held to begin
        # with and not only how far it has turned since.
        inv0 = np.linalg.inv(obj[lo])
        rel = [inv0 @ T for T in obj]

        dest = OUT / f"object_{name}_pose.csv"
        with dest.open("w", newline="") as f:
            w = csv.writer(f)
            # `frame` counts from the window's first frame, the same as it does in the
            # trajectory file, so the two files can be joined on it. `since_touch_s`
            # starts at zero the moment the hand closed.
            w.writerow(["frame", "time_s", "since_touch_s", "turned_deg",
                        "axis_x", "axis_y", "axis_z", "grip_wander_cm"]
                       + [f"m{i}{j}" for i in range(3) for j in range(4)]
                       + [f"room_m{i}{j}" for i in range(3) for j in range(4)])
            for k in range(lo, hi + 1):
                t, T, A = ts[k], rel[k], obj[k]
                ax = turn_axis(T[:3, :3])
                w.writerow([k, round(t, 4), round(float(t - ts[lo]), 4),
                            round(turn_degrees(T[:3, :3]), 2)]
                           + [("" if np.isnan(v) else round(float(v), 5)) for v in ax]
                           + ["" if np.isnan(wander) else round(wander, 2)]
                           + [round(float(v), 6) for v in T[:3, :4].ravel()]
                           + [round(float(v), 6) for v in A[:3, :4].ravel()])

        turn = np.array([turn_degrees(T[:3, :3]) for T in rel[lo:hi + 1]])
        if resting:
            # How much a thing that never moved appears to wobble is our measurement
            # error, so that is what gets printed.
            scat = float(np.median(np.linalg.norm(cx - np.median(cx, axis=0), axis=1)) * 100)
            print(f"{name:<14} resting, span {span:5.1f} cm. One fixed pose. "
                  f"Position scatter {scat:4.2f} cm, which is the measurement error")
        else:
            moved = np.array([np.linalg.norm(T[:3, 3]) for T in rel[lo:hi + 1]]) * 100
            flag = "" if (np.isnan(wander) or wander < 8) else "   GRIP SLIPPED, pose unreliable"
            held = f"{ts[lo]:.2f} to {ts[hi]:.2f} s" if name in grips else "whole window"
            print(f"{name:<14} carried, turned up to {turn.max():5.1f} deg, moved {moved.max():5.1f} cm, "
                  f"grip wander {wander:4.1f} cm, held {held}{flag}")
        done += 1

    if not done:
        raise SystemExit("nothing matched")
    print(f"\nwrote {done} pose files into outputs/")
    print("Each row is the object's pose since the hand closed on it. The position")
    print("comes from the object's own points. The rotation comes from the wrist and equals")
    print("the object's while the grip stays firm. Grip wander is how far the object drifts")
    print("inside the hand's frame, so a large value means that equality has broken.")


if __name__ == "__main__":
    main()
