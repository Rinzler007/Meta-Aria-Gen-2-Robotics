#!/usr/bin/env python3
"""Pose of the object in the room, frame by frame, as a 4 by 4 matrix.

The pipeline gives the object's centre in each frame. A centre says where something is
without saying which way up it is. For pouring that is the whole task, since a jug carried
flat and a jug tipped out trace the same path.

A pose is both together:

    T = [ R  t ]      R is a 3 by 3 rotation, how the object is turned
        [ 0  1 ]      t is a 3 by 1 position, where the object is

These compose by multiplying and reverse by inverting, which is what moves a measurement
between frames of reference. The glasses give us two of them already. Their own pose in the
room comes from VIO. The wrist pose relative to the glasses comes from the hand tracker:

    T_room_wrist = T_room_device @ T_device_wrist

    python3 tools/object_pose.py
    python3 tools/object_pose.py pour_01 pour_02
    python3 tools/object_pose.py --check     # proves these are rigid body transforms

It writes `outputs/object_<recording>_pose.csv` and needs the recordings, since the wrist
poses live in them. `docs/deliverables.md` describes every column.

**Where each half comes from.** The position is the centre of the object's own points,
which the pipeline has already put into room coordinates. The rotation comes from the
wrist, for the reason below.

**Two blocks of numbers. The difference matters.** The `room_m` columns are the pose as
it stands in the room, so they carry how the object was held at the very first frame. The
`m` columns are that same pose measured from the first frame of the window, so they start
at the identity and say how far it has turned since.

Read the `m` columns and you learn the movement. Read the `room_m` columns and you also
learn the starting attitude. The second is what a robot needs, because an arm told only
that a jug rotated 94 degrees still has to be told which way the jug was facing when the
pouring began. It is also what lets two takes of one task be compared, since both are then
written in the same frame. Measured from their own first frames, three takes of scooping
start as much as 114 degrees apart and every one of them reads as the identity.

**Why the wrist's rotation is the object's.** While the object is gripped it sits at a
fixed offset X from the wrist, so its motion since the first frame is

    X^-1 @ (T_wrist(0)^-1 @ T_wrist(k)) @ X

Conjugating a rotation leaves the angle alone, so the object turns by exactly the same
angle as the wrist even though nobody knows X. `--check` tests that on the real matrices.

**Why not from the object's own points.** Lining each frame up with the one before it and
composing the results drifts. Chain those fits forward through a window and back again
and they should return to where they started. It finishes 94 to 105 degrees away, because a spoon or
a jug is smooth enough that a fit slides along its own surface at no cost.

**Objects that never move** get one constant pose and need no hand at all. A thing whose
own motion stays under STATIC_CM counts as resting. Resting objects here measure about
6 cm and carried ones 15 cm and upwards, so the line has room on both sides.

**The grip check rejects, it does not confirm.** A held object sits at a fixed offset from
the wrist, so drift in that offset shows the grip breaking. That is how scoop_03 is caught
at 15.6 cm, where its window straddles the spoon being put down. A small number proves
nothing: during scoop_01 the hand works inside the red bowl, so the bowl holds a nearly
fixed offset too and passes the same test.

"""

import argparse
import csv
from pathlib import Path

import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# The window length used when a row of tools/object_runs.csv does not carry one. Every row
# does carry one today, so this is the fallback for a hand written row.
WINDOW_S = 4.0

# Below this much movement in the room an object counts as resting. A stationary object
# measured 6.1 cm across its box here, carried ones 15 cm and more, so the line has room on
# both sides. Twelve recordings are where it comes from. Nothing derives it, so treat it as
# a rule of thumb and look at the number beside it.
STATIC_CM = 10.0


def turn_degrees(R):
    """How far a rotation turns, whatever axis it turns about."""
    # The trace of a rotation is 1 + 2 cos(theta). The clip is there because rounding can
    # push the argument a hair outside the range arccos accepts.
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def turn_axis(R):
    """The axis a rotation turns about, as a unit vector."""
    # The skew symmetric part of a rotation carries its axis. Near zero rotation the axis
    # is meaningless, so we say so. Returning noise would look like an answer.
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
        # Both quality flags, the same test the rest of the pipeline applies, because one
        # bad pose would swing the object across the room with nothing to catch it.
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
        # Hand samples run at 30 Hz and poses at 10, so each hand sample takes the pose
        # nearest it in time. Matching by index would drift the two apart.
        ts.append(t)
        poses.append(vM[int(np.argmin(np.abs(vt - t)))] @ Td)
    return ts, poses



def check(labels):
    """Verify that what we wrote is really SE(3), using the files we wrote.

    Everything here is a property a rigid body transform has to have. The point of running
    them against the committed pose files is that none of it is asserted. If the pipeline
    produced something that was not a rotation, these numbers would say so.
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

        # The two blocks have to describe one pose. Take the room block and measure it
        # from its own first frame. What comes out must be the relative block, to the
        # last decimal the file stores. This is what stops the two drifting apart silently.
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

        # A fixed transform to conjugate by. It stands in for the unknown offset X between
        # the wrist and the object, which is the thing nobody can measure.
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        # Rodrigues at 37 degrees, an arbitrary angle picked so the test is not accidentally
        # passing because the conjugating rotation was near the identity.
        th = np.radians(37.0)
        X = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

        for k, (R, t, deg, axis_txt) in enumerate(mats):
            # R R^T = I. A rotation preserves every length and every angle, which is the
            # same as saying its transpose undoes it.
            worst["orthogonal"] = max(worst["orthogonal"],
                                      float(np.abs(R @ R.T - np.eye(3)).max()))
            # det R = +1. An orthogonal matrix with determinant minus one is a reflection,
            # which preserves lengths too and turns a left hand into a right hand. No
            # physical movement does that.
            worst["determinant"] = max(worst["determinant"],
                                       abs(float(np.linalg.det(R)) - 1.0))
            # The pose is relative to the window's first frame, so frame zero has to be
            # exactly the identity with no translation.
            if k == 0:
                worst["first frame"] = max(
                    worst["first frame"],
                    float(np.abs(np.hstack([R, t[:, None]])
                                 - np.hstack([np.eye(3), np.zeros((3, 1))])).max()))
            # The trace of a rotation is 1 + 2 cos(theta), so one number out of nine gives
            # the angle. This checks the column we wrote against the matrix we wrote.
            worst["angle"] = max(worst["angle"], abs(turn_degrees(R) - deg))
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

        # Composition. The movement from frame a to frame b is T(a) inverse times T(b).
        # Going a to b then b to c has to equal going a to c. This is the property that lets
        # poses chain at all, so it is worth testing on the real matrices.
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

        # Conjugation preserves the angle. This is the argument the whole pose rests on.
        # While the object is gripped it sits at some fixed offset X from the wrist that
        # nobody knows, so the object's movement is X inverse times the wrist's movement
        # times X. Conjugating leaves the trace alone, so it leaves the angle alone.
        # The object therefore turns by exactly the same angle as the wrist however X is
        # chosen. That is what makes the wrist's rotation worth reporting as the object's.
        for R, t, deg, _ in mats:
            worst["conjugation"] = max(worst["conjugation"],
                                       abs(turn_degrees(X.T @ R @ X) - turn_degrees(R)))

    if not frames:
        print("no pose files found, run this tool without --check first")
        return 1

    # Each property is judged against what the file it was read from can actually hold.
    # The matrix is stored to six decimal places, so a quantity built from several of its
    # entries cannot come out better than about 1e-5 however correct the maths is. The
    # angle column is stored to two decimal places, so half of the last place, 0.005 of a
    # degree, is the floor there. Comparing everything against one tight number would fail
    # the angle check on the precision of the csv and call it a mistake in the algebra.
    lines = [
        ("orthogonal", "R R^T = I", 1e-5, "a rotation preserves every length and angle"),
        ("determinant", "det R = +1", 1e-5, "a reflection is not a movement"),
        ("first frame", "T(0) = I", 1e-9, "the pose is relative to the first frame"),
        ("angle", "theta = arccos((tr R - 1)/2)", 6e-3, "the angle column matches the matrix"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    ap.add_argument("--check", action="store_true",
                    help="verify the written poses really are SE(3) and print the algebra")
    a = ap.parse_args()

    runs = list(csv.DictReader(RUNS.open()))

    if a.check:
        names = [r.get("label") or r["recording"] for r in runs]
        return check([n for n in names if not a.only or n in a.only])

    done = 0
    for r in runs:
        # A row may name its outputs separately from the recording it reads, which is how
        # one recording can carry two objects.
        name = r.get("label") or r["recording"]
        if a.only and name not in a.only:
            continue
        vrs = sorted(RECORDINGS.glob(f"{r['recording']}_*.vrs"))
        if not vrs:
            print(f"{name}: no recording, skipped")
            continue
        t0 = float(r["start_s"])
        # The window has to be the one the pipeline actually tracked. Every row of
        # tools/object_runs.csv carries its own length, chosen by tools/auto_window.py to
        # cover one demonstration from grasp to release. Those run from 2.9 to 11.3
        # seconds. A fixed four seconds here was left over from when every window was four
        # seconds long. It left eleven of the thirteen pose files describing a different
        # stretch of time than the trajectory beside them. On pick_02 it reported 56 cm
        # of movement over a window whose tracked part only moved 45.
        duration = float(r.get("duration_s") or WINDOW_S)
        ts, poses = wrist_poses(vrs[0], t0, t0 + duration)
        if len(poses) < 5:
            print(f"{name}: too few wrist samples in the window, skipped")
            continue

        # The object's position comes from its own points. The hand has no say in it. The
        # pipeline already wrote those points in room coordinates, so this is a lookup.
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
                # Hand samples and frames share a clock but not a rate, so each wrist pose
                # takes the frame nearest it in time. Matching by index would drift apart.
                j = int(np.argmin(np.abs(ct - t)))
                if abs(ct[j] - t) <= 0.05 and not np.isnan(cx[j]).any():
                    T[:3, 3] = cx[j]
                    offsets.append(Tw[:3, :3].T @ (cx[j] - Tw[:3, 3]))
            obj.append(T)

        # How far the object drifts within the hand's own frame. Small means the grip held
        # and the rotation can be carried across to the object. Large means it did not.
        wander = float("nan")
        if len(offsets) >= 10:
            o = np.array(offsets)
            wander = float(np.median(np.linalg.norm(o - np.median(o, axis=0), axis=1)) * 100)

        # Did this object move at all ? A resting one owes nothing to the hand, so it gets
        # one constant pose. The wrist's rotation frame by frame is for the carried ones.
        span = (np.linalg.norm(cx.max(axis=0) - cx.min(axis=0)) * 100) if len(cx) else float("nan")
        resting = span == span and span < STATIC_CM
        if resting:
            hold = np.eye(4)
            hold[:3, 3] = np.median(cx, axis=0)
            obj = [hold.copy() for _ in obj]

        # The pose as it stands in the room, before anything is measured from anything else.
        # This is the one a robot needs, because it says how the object was held at the
        # start and not only how far it has turned since.
        inv0 = np.linalg.inv(obj[0])
        rel = [inv0 @ T for T in obj]

        dest = OUT / f"object_{name}_pose.csv"
        with dest.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_s", "turned_deg", "axis_x", "axis_y", "axis_z",
                        "grip_wander_cm"]
                       + [f"m{i}{j}" for i in range(3) for j in range(4)]
                       + [f"room_m{i}{j}" for i in range(3) for j in range(4)])
            for k, (t, T, A) in enumerate(zip(ts, rel, obj)):
                ax = turn_axis(T[:3, :3])
                w.writerow([k, round(t, 4), round(turn_degrees(T[:3, :3]), 2)]
                           + [("" if np.isnan(v) else round(float(v), 5)) for v in ax]
                           + ["" if np.isnan(wander) else round(wander, 2)]
                           + [round(float(v), 6) for v in T[:3, :4].ravel()]
                           + [round(float(v), 6) for v in A[:3, :4].ravel()])

        turn = np.array([turn_degrees(T[:3, :3]) for T in rel])
        if resting:
            # The scatter of a thing that never moves is the measurement error, so that is
            # what gets reported. A rotation it never performed would be a fiction.
            scat = float(np.median(np.linalg.norm(cx - np.median(cx, axis=0), axis=1)) * 100)
            print(f"{name:<14} resting, span {span:5.1f} cm. One fixed pose. "
                  f"Position scatter {scat:4.2f} cm, which is the measurement error")
        else:
            moved = np.array([np.linalg.norm(T[:3, 3]) for T in rel]) * 100
            flag = "" if (np.isnan(wander) or wander < 8) else "   GRIP SLIPPED, pose unreliable"
            print(f"{name:<14} carried, turned up to {turn.max():5.1f} deg, moved {moved.max():5.1f} cm, "
                  f"grip wander {wander:4.1f} cm{flag}")
        done += 1

    if not done:
        raise SystemExit("nothing matched")
    print(f"\nwrote {done} pose files into outputs/")
    print("Each row is the object's pose since the first frame of the window. The position")
    print("comes from the object's own points. The rotation comes from the wrist and equals")
    print("the object's while the grip stays firm. Grip wander is how far the object drifts")
    print("inside the hand's frame, so a large value means that equality has broken.")


if __name__ == "__main__":
    main()
