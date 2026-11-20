#!/usr/bin/env python3
"""Compare stereo positions with a point carried by a fixed wrist-to-object transform.

Read the right wrist and glasses poses from the raw recording. Initialise one object
point from a camera estimate at the wrist reference time, then follow it with the wrist.
The starting axes are chosen parallel to the room axes.
This is a separate experiment. It does not replace the existing trajectory or pose files.
"""

from project_paths import artifact, run_dir

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from shared import turn_degrees

REPO = Path(__file__).resolve().parent.parent


def checked_pose(matrix):
    """Reject missing values, reflections and matrices that are not rigid poses."""
    T = np.asarray(matrix, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("a pose must be a finite 4 by 4 matrix")
    R = T[:3, :3]
    if not (np.allclose(T[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            and np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0)
            and np.isclose(np.linalg.det(R), 1, atol=1e-6, rtol=0)):
        raise ValueError("a pose needs a proper rotation and bottom row [0, 0, 0, 1]")
    return T


def grasp_offset(wrist_at_grasp, object_at_grasp):
    """Describe the starting object frame relative to the wrist at grasp."""
    return np.linalg.inv(checked_pose(wrist_at_grasp)) @ checked_pose(object_at_grasp)


def carried_pose(wrist_now, offset):
    """Move the same object frame with the wrist under a rigid-grip assumption."""
    return checked_pose(wrist_now) @ checked_pose(offset)


def wrist_in_room(room_from_device, device_from_wrist):
    """Combine glasses tracking with the wrist measured relative to the glasses."""
    return checked_pose(np.asarray(room_from_device) @ np.asarray(device_from_wrist))


def tilt_degrees(initial_rotation, current_rotation):
    """Angle between the chosen frame's starting and current up directions.

    A turn around that up direction leaves tilt unchanged. This is an object
    tilt estimate only when the chosen up direction matches the object's up
    direction and the wrist-to-object relationship remains fixed.
    """
    before = np.asarray(initial_rotation, dtype=float)[:, 2]
    after = np.asarray(current_rotation, dtype=float)[:, 2]
    cosine = float(before @ after / (np.linalg.norm(before)*np.linalg.norm(after)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def nearest_index(times, query, max_gap):
    """Match the closest timestamp only within the allowed gap. Never fill a long gap."""
    times = np.asarray(times, dtype=float)
    if not len(times) or not np.isfinite(query) or max_gap < 0:
        return None
    if not np.isfinite(times).all():
        raise ValueError("timestamps must be finite")
    i = int(np.argmin(np.abs(times - query)))
    return i if abs(times[i] - query) <= max_gap + 1e-12 else None


def position_at_time(times, positions, query, max_gap):
    """Initialise from a camera estimate at the selected wrist reference time.

    Do not attach an earlier table position to a wrist that has already moved.
    This remains a visible-surface point estimate, not a measured object centre.
    """
    index = nearest_index(times, query, max_gap)
    if index is None or not np.isfinite(positions[index]).all():
        raise ValueError("no finite camera position near the wrist reference")
    return np.asarray(positions[index]).copy(), {"samples": 1, "time_s": float(times[index]),
                                               "time_gap_s": float(abs(times[index]-query))}


def read_wrist_samples(vrs, start, end, side, max_gap):
    """Read raw wrist poses and accepted VIO poses with a bounded time difference.

    The returned matrices map wrist coordinates into the recording's room frame.
    Missing hands and invalid VIO are counted. Missing samples are never propagated.
    """
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality

    provider = data_provider.create_vrs_data_provider(str(vrs))
    hand_id = provider.get_stream_id_from_label("handtracking")
    vio_id = provider.get_stream_id_from_label("vio")
    rgb_id = provider.get_stream_id_from_label("camera-rgb")
    first = provider.get_image_data_by_index(rgb_id, 0)[1].capture_timestamp_ns
    vt, poses = [], []
    for i in range(provider.get_num_data(vio_id)):
        value = provider.get_vio_data_by_index(vio_id, i)
        if value.status != VioStatus.VALID or value.pose_quality != TrackingQuality.GOOD:
            continue
        vt.append((value.capture_timestamp_ns - first) / 1e9)
        poses.append(np.asarray((value.transform_odometry_bodyimu @ value.transform_bodyimu_device)
                                .to_matrix()).reshape(4, 4))
    vt = np.asarray(vt)
    rows = []
    rejected = {"missing_hand": 0, "vio_gap": 0, "invalid_pose": 0}
    for i in range(provider.get_num_data(hand_id)):
        value = provider.get_hand_pose_data_by_index(hand_id, i)
        t = (value.tracking_timestamp.total_seconds() * 1e9 - first) / 1e9
        if not start <= t <= end:
            continue
        hand = getattr(value, side + "_hand")
        if hand is None:
            rejected["missing_hand"] += 1
            continue
        j = nearest_index(vt, t, max_gap)
        if j is None:
            rejected["vio_gap"] += 1
            continue
        try:
            T = wrist_in_room(poses[j], np.asarray(hand.transform_device_wrist.to_matrix()).reshape(4, 4))
        except ValueError:
            rejected["invalid_pose"] += 1
            continue
        rows.append((t, T, float(vt[j]), abs(float(vt[j]) - t)))
    if len(rows) < 2:
        raise ValueError("fewer than two valid wrist samples in the requested interval")
    rows.sort(key=lambda row: row[0])
    return rows, rejected


def camera_rows(path):
    """Read successful stereo positions. These are estimates of visible-surface centres."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([float(r.get("time_s") or "nan") for r in rows])
    positions = np.array([[float(r.get(key) or "nan") for key in ("world_x", "world_y", "world_z")]
                          for r in rows]).reshape(-1, 3)
    valid = np.isfinite(times) & np.isfinite(positions).all(axis=1)
    return times[valid], positions[valid]


def comparison_rows(samples, stereo_times, stereo_positions, offset, initial_rotation, max_gap):
    """Keep a separate camera position or an explicit missing value at each wrist time."""
    rows = []
    for t, wrist, vio_t, vio_gap in samples:
        pose = carried_pose(wrist, offset)
        j = nearest_index(stereo_times, t, max_gap)
        camera = stereo_positions[j] if j is not None else np.full(3, np.nan)
        difference = float(np.linalg.norm(pose[:3, 3] - camera) * 100)
        rows.append({"time_s": t, "vio_time_s": vio_t, "vio_gap_s": vio_gap,
                     "source": "fixed_wrist_offset_assumption",
                     "stereo_time_s": float(stereo_times[j]) if j is not None else float("nan"),
                     "stereo_gap_s": abs(float(stereo_times[j]) - t) if j is not None else float("nan"),
                     "stereo_available": j is not None, "difference_cm": difference,
                     "turned_deg": turn_degrees(initial_rotation.T @ pose[:3, :3]),
                     "tilt_deg": tilt_degrees(initial_rotation, pose[:3, :3]),
                     "pose": pose, "wrist": wrist, "camera": camera})
    return rows


def write_results(rows, directory):
    """Export predictions and camera observations in distinct columns with their sources."""
    fields = ["time_s", "vio_time_s", "vio_gap_s", "source", "stereo_time_s", "stereo_gap_s",
              "stereo_available", "difference_cm", "turned_deg", "tilt_deg"]
    fields += [f"stereo_{axis}" for axis in "xyz"]
    fields += [f"{prefix}_m{i}{j}" for prefix in ("object", "wrist") for i in range(3) for j in range(4)]
    with (directory / "pose.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = {k: row[k] for k in fields[:10]}
            out.update({f"stereo_{axis}": float(value) for axis, value in zip("xyz", row["camera"])})
            for prefix, key in (("object", "pose"), ("wrist", "wrist")):
                out.update({f"{prefix}_m{i}{j}": float(row[key][i, j]) for i in range(3) for j in range(4)})
            # Empty cells keep a failed camera observation visibly unavailable.
            out = {k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                   for k, v in out.items()}
            writer.writerow(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label")
    parser.add_argument("--grasp-s", type=float, required=True, help="visually selected grasp time")
    parser.add_argument("--end-s", type=float, required=True, help="end the experiment before release")
    parser.add_argument("--max-gap-s", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, help="optional new directory; default is this recording's fixed_grasp folder")
    args = parser.parse_args()
    if not (np.isfinite([args.grasp_s, args.end_s, args.max_gap_s]).all()
            and 0 <= args.grasp_s < args.end_s and args.max_gap_s > 0):
        parser.error("need 0 <= grasp < end and a positive time tolerance")
    if args.output_dir is None:
        args.output_dir = run_dir(args.label, "fixed_grasp")
    if args.output_dir.exists():
        parser.error("choose a new output directory so an earlier experiment is preserved")
    with (REPO / "tools/object_runs.csv").open() as stream:
        run = next((r for r in csv.DictReader(stream) if (r.get("label") or r["recording"]) == args.label), None)
    if run is None:
        parser.error("label is absent from tools/object_runs.csv")
    files = sorted((REPO / "recordings").glob(run["recording"] + "_*.vrs"))
    if len(files) != 1:
        parser.error("need exactly one matching raw recording")
    trajectory = artifact(args.label, "trajectory.csv")
    times, positions = camera_rows(trajectory)
    samples, rejected = read_wrist_samples(files[0], args.grasp_s - args.max_gap_s, args.end_s,
                                          "right", args.max_gap_s)
    grasp_i = nearest_index([r[0] for r in samples], args.grasp_s, args.max_gap_s)
    if grasp_i is None:
        parser.error("no valid wrist pose near the selected grasp")
    grasp = samples[grasp_i]
    samples = [r for r in samples if grasp[0] <= r[0] <= args.end_s]
    if len(samples) < 2:
        parser.error("need at least two valid samples after the grasp")
    centre, initial_stats = position_at_time(times, positions, grasp[0], args.max_gap_s)
    initial = np.eye(4)
    initial[:3, 3] = centre
    orientation_source = "chosen room-aligned axes at grasp; physical object axes unmeasured"
    position_source = "visible-surface centre from the nearest camera estimate at the wrist reference time"
    offset = grasp_offset(grasp[1], initial)
    rows = comparison_rows(samples, times, positions, offset, initial[:3, :3], args.max_gap_s)
    differences = [r["difference_cm"] for r in rows if np.isfinite(r["difference_cm"])]
    metadata = {"label": args.label, "recording": files[0].name, "hand": "right",
                "initial_observation": initial_stats,
                "grasp_requested_s": args.grasp_s, "grasp_sample_s": grasp[0], "end_s": args.end_s,
                "grasp_source": "manually selected from raw footage; not an exact measured contact event",
                "max_gap_s": args.max_gap_s, "initial_object_pose_room": initial.tolist(),
                "position_source": position_source, "orientation_source": orientation_source,
                "object_in_wrist": offset.tolist(), "wrist_samples": len(rows), "rejected_samples": rejected,
                "paired_camera_samples": len(differences),
                "median_disagreement_cm": float(np.median(differences)) if differences else None,
                "p95_disagreement_cm": float(np.percentile(differences, 95)) if differences else None,
                "trajectory_sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                "assumptions": [
                                "the same rigid grip is maintained through the selected interval",
                                "hand tracking and VIO remain accurate enough to carry the chosen frame"],
                "interpretation": "This compares a fixed carried point with a changing visible-surface centre. Neither is independent ground truth. Rotation comes from the wrist, so there is no independent object-angle comparison."}
    args.output_dir.mkdir(parents=True)
    write_results(rows, args.output_dir)
    (args.output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: metadata[k] for k in ("wrist_samples", "paired_camera_samples", "median_disagreement_cm", "p95_disagreement_cm", "orientation_source")}, indent=2))


if __name__ == "__main__":
    main()
