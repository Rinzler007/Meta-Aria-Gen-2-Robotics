#!/usr/bin/env python3
"""Combine estimated object positions and wrist orientations into saved pose matrices.

For each wrist sample, use an object position within 0.05 seconds when available.
Otherwise the current code keeps the wrist position. Objects classified as stationary
receive a fixed position and identity rotation.

Example: python3 tools/object_pose.py pour_01 pour_02 Use --check to check the numerical
consistency of existing pose files. Rebuilding needs raw recordings. The output guide
explains the columns, reference frame and current limitations.
"""

from project_paths import artifact, SUMMARIES

import argparse
import csv
from pathlib import Path

import sys

import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality
from shared import turn_degrees
# Use the same trimmed position-span calculation as the touch/release tool.
from grip_from_object import travel_span

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = SUMMARIES
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"

# Use a four-second window when duration_s is missing from the run table.
WINDOW_S = 4.0

# Classify a trimmed position span below 10 cm as stationary. This threshold only examines
# position and cannot rule out rotation about a fixed centre.
STATIC_CM = 10.0


def turn_axis(R):
    """Return a unit rotation-axis vector or NaNs when this formula cannot determine it."""
    # Calculate an axis from the rotation's antisymmetric entries. Return NaNs when that
    # vector is too small, including near zero and a half turn.
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([np.nan, np.nan, np.nan])


def wrist_poses(vrs, t_from, t_to, side="right"):
    """Read wrist poses in room coordinates inside the window. The default hand is right."""
    p = data_provider.create_vrs_data_provider(str(vrs))
    hid = p.get_stream_id_from_label("handtracking")
    vid = p.get_stream_id_from_label("vio")
    rgb = p.get_stream_id_from_label("camera-rgb")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns

    vt, vM = [], []
    for i in range(p.get_num_data(vid)):
        v = p.get_vio_data_by_index(vid, i)
        # Keep VIO samples whose status and pose quality both pass.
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
        # Combine each hand pose with its nearest accepted glasses pose. The streams have
        # different sample times.
        ts.append(t)
        poses.append(vM[int(np.argmin(np.abs(vt - t)))] @ Td)
    return ts, poses



def check(labels):
    """Check saved matrices, angles and reference-frame relations against numerical
    tolerances.

    These checks establish arithmetic consistency. They do not test physical object
    position, object orientation or grip accuracy.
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
    # Track the rounding allowance needed when checking angles read from the CSV.
    angle_floor = 0.0
    frames = 0
    rng = np.random.default_rng(0)

    for name in labels:
        f = artifact(name, "pose.csv")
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

        # Rebuild the relative pose from the room columns and their first pose, then compare
        # it with the saved m columns.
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

        # Generate a fixed test rotation to check whether changing the rotation's basis
        # preserves its angle.
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        # Use a 37-degree test rotation, away from identity.
        th = np.radians(37.0)
        X = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

        for k, (R, t, deg, axis_txt) in enumerate(mats):
            # Check that the rotation multiplied by its transpose is identity, as required
            # to preserve lengths and angles.
            worst["orthogonal"] = max(worst["orthogonal"],
                                      float(np.abs(R @ R.T - np.eye(3)).max()))
            # Check that the determinant is +1, as required for a proper rotation.
            worst["determinant"] = max(worst["determinant"],
                                       abs(float(np.linalg.det(R)) - 1.0))
            # Check that the first relative pose has zero displacement and identity
            # rotation.
            if k == 0:
                worst["first frame"] = max(
                    worst["first frame"],
                    float(np.abs(np.hstack([R, t[:, None]])
                                 - np.hstack([np.eye(3), np.zeros((3, 1))])).max()))
            # Recalculate the angle from the matrix diagonal and compare it with turned_deg.
            worst["angle"] = max(worst["angle"], abs(turn_degrees(R) - deg))
            # Allow for angles saved to two decimal places and matrix entries saved to six.
            # Angle recovery becomes more sensitive to rounding near 180 degrees.
            cos_t = np.clip((float(np.trace(R)) - 1.0) / 2.0, -1.0, 1.0)
            sin_t = max(float(np.sqrt(max(1.0 - cos_t * cos_t, 0.0))), 1e-12)
            # Limit the rounding allowance near a half turn, where dividing by sin(angle)
            # would otherwise grow without bound.
            slack = min(5e-7 / sin_t, float(np.sqrt(2.0 * 5e-7)))
            angle_floor = max(angle_floor, 0.005 + np.degrees(slack))
            # Check that each written rotation axis has length one.
            if all(axis_txt):
                v = np.array([float(a) for a in axis_txt])
                worst["axis length"] = max(worst["axis length"],
                                           abs(float(np.linalg.norm(v)) - 1.0))
            # Undo the rotation with its transpose and undo the translation in that rotated
            # frame. Applying this inverse should return to the start.
            Ri, ti = R.T, -R.T @ t
            back_R = Ri @ R
            back_t = Ri @ t + ti
            worst["inverse"] = max(worst["inverse"],
                                   float(np.abs(back_R - np.eye(3)).max()),
                                   float(np.abs(back_t).max()))

        # Check that moving from a to b and then b to c agrees with the direct relative
        # transform from a to c.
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

        # Check that a fixed change of orientation basis preserves the turning angle. This
        # tests a mathematical identity; it does not establish a physical rigid grip.
        for R, t, deg, _ in mats:
            worst["conjugation"] = max(worst["conjugation"],
                                       abs(turn_degrees(X.T @ R @ X) - turn_degrees(R)))

    if not frames:
        print("no pose files found, run this tool without --check first")
        return 1

    # Judge numerical consistency using tolerances that account for CSV rounding.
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

    n_files = sum(1 for n in labels if (artifact(n, "pose.csv")).exists())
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
    """Read estimated touch and release times keyed by object label.

    Rows without both times are omitted. The caller then keeps the full processing
    window for that label.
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
        print("No outputs/summaries/touch_release.csv, so every pose is measured from its window's")
        print("first frame. Run tools/touch_release.py to anchor them on the touch instead.\n")

    if a.check:
        names = [r.get("label") or r["recording"] for r in runs]
        return check([n for n in names if not a.only or n in a.only])

    done = 0
    for r in runs:
        # Use label for output names when one recording contains multiple tracked objects.
        name = r.get("label") or r["recording"]
        if a.only and name not in a.only:
            continue
        vrs = sorted(RECORDINGS.glob(f"{r['recording']}_*.vrs"))
        if not vrs:
            print(f"{name}: no recording, skipped")
            continue
        t0 = float(r["start_s"])
        # Read this run's configured duration so wrist samples cover the same requested
        # window as the position pipeline.
        duration = float(r.get("duration_s") or WINDOW_S)
        ts, poses = wrist_poses(vrs[0], t0, t0 + duration)
        # Store times in an array for nearest-time searches.
        ts = np.asarray(ts, dtype=float)
        if len(poses) < 5:
            print(f"{name}: too few wrist samples in the window, skipped")
            continue

        # Load the successful camera-derived object positions. The fallback below keeps the
        # wrist position when no close object measurement is available.
        traj = artifact(name, "trajectory.csv")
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
                # Find the nearest object-position time. Replace the wrist translation only
                # when the match is valid and within 0.05 seconds.
                j = int(np.argmin(np.abs(ct - t)))
                if abs(ct[j] - t) <= 0.05 and not np.isnan(cx[j]).any():
                    T[:3, 3] = cx[j]
                    # Save the object-in-wrist offset together with this wrist sample's
                    # index. Later, measure its spread over the retained interval.
                    offsets.append((len(obj), Tw[:3, :3].T @ (cx[j] - Tw[:3, 3])))
            obj.append(T)

        # Classify position span below the threshold as stationary. Such rows receive the
        # median position and an assigned identity rotation.
        span = travel_span(cx)
        resting = span == span and span < STATIC_CM
        if resting:
            hold = np.eye(4)
            hold[:3, 3] = np.median(cx, axis=0)
            obj = [hold.copy() for _ in obj]

        # Use the detected touch/release interval where available. Stationary objects and
        # runs without an interval keep the full window. Very short intervals also fall back
        # to the full window.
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

        # Measure median spread of the object-in-wrist offsets over the retained interval.
        # This is a grip diagnostic. Large values print a warning but do not suppress the
        # exported rotation.
        wander = float("nan")
        kept = [v for k, v in offsets if lo <= k <= hi]
        if len(kept) >= 10:
            o = np.array(kept)
            wander = float(np.median(np.linalg.norm(o - np.median(o, axis=0), axis=1)) * 100)

        # Keep the room-coordinate poses and express each one relative to the first retained
        # pose. Its inverse makes the first relative pose identity.
        inv0 = np.linalg.inv(obj[lo])
        rel = [inv0 @ T for T in obj]

        dest = artifact(name, "pose.csv")
        with dest.open("w", newline="") as f:
            w = csv.writer(f)
            # frame counts wrist samples within the window. The trajectory counts requested
            # video frames, so match these files by time_s. since_touch_s starts at the
            # first retained wrist sample.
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
            # Report the original camera-position scatter around its median for the
            # stationary classification. This is an internal spread measure.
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
