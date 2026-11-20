#!/usr/bin/env python3
"""Rebuild a comparison's wrist rotations from raw data and check the saved values.

This checks the data flow, timestamps and arithmetic. It does not measure the
physical object's rotation. --background also checks camera rotation against
stationary image features at the first and last tracked moments.
"""

from project_paths import run_dir

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions, VioStatus, TrackingQuality
from fixed_grasp import REPO, nearest_index, tilt_degrees


def rotation_angle(matrix):
    """Use a quaternion-based angle as a separate check on the trace formula."""
    return float(np.degrees(Rotation.from_matrix(matrix).magnitude()))


def high_frequency_check(provider, hand_id, first_ns, rows, summary):
    """Check the return with faster glasses poses at the same wrist sample times."""
    try:
        stream = provider.get_stream_id_from_label("vio_high_frequency")
    except Exception:
        return {"available": False, "reason": "No high-frequency VIO stream"}
    if stream is None or provider.get_num_data(stream) == 0:
        return {"available": False, "reason": "No high-frequency VIO samples"}
    poses, evidence = [], []
    for row in (rows[0], rows[-1]):
        time = float(row["time_s"])
        query = first_ns+int(time*1e9)
        sample = provider.get_hand_pose_data_by_time_ns(
            hand_id, query, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        hand = getattr(sample, summary["hand"]+"_hand")
        value = provider.get_vio_high_freq_data_by_time_ns(
            stream, query, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        actual = (value.tracking_timestamp.total_seconds()*1e9-first_ns)/1e9
        hand_time = (sample.tracking_timestamp.total_seconds()*1e9-first_ns)/1e9
        if hand is None or abs(hand_time-time) > 1e-5 or abs(actual-time) > summary["max_gap_s"]:
            return {"available": False, "reason": "No suitably timed hand and high-frequency head samples"}
        poses.append(np.asarray(value.transform_odometry_device.to_matrix()) @
                     np.asarray(hand.transform_device_wrist.to_matrix()))
        evidence.append({"wrist_time_s": hand_time, "head_time_s": actual,
                         "gap_s": abs(actual-hand_time), "quality_score": float(value.quality_score),
                         "session": value.session_uid})
    if evidence[0]["session"] != evidence[1]["session"]:
        return {"available": False, "reason": "High-frequency VIO session changed"}
    return {"available": True, "samples": evidence,
            "full_return_deg": rotation_angle(poses[0][:3, :3].T @ poses[1][:3, :3]),
            "limitation": "A timing/source consistency check, not an independent object-orientation measurement."}


def background_check(provider, rgb, first_ns, times, rotations, sessions, reference_times):
    """Estimate relative camera rotation from background image correspondences.

    Exclude the central object/hand area and reject inconsistent matches. This
    is an image consistency check with its own uncertainty, not ground truth.
    """
    import cv2
    cv2.setRNGSeed(0)
    calibration = provider.get_device_calibration().get_camera_calib("camera-rgb")
    mounting = np.asarray(calibration.get_transform_device_camera().to_matrix())[:3, :3]
    sift = cv2.SIFT_create(nfeatures=3500)
    features, actual_times = [], []
    for time in reference_times:
        image, record = provider.get_image_data_by_time_ns(
            rgb, first_ns+int(time*1e9), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        actual_times.append((record.capture_timestamp_ns-first_ns)/1e9)
        frame = image.to_numpy_array()[::2, ::2]
        mask = np.full(frame.shape[:2], 255, np.uint8)
        height, width = mask.shape
        mask[int(height*.42):, int(width*.3):int(width*.83)] = 0
        features.append(sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), mask))
    if any(descriptor is None for _, descriptor in features):
        return {"available": False, "reason": "No usable background descriptors"}
    matches = cv2.BFMatcher().knnMatch(features[0][1], features[1][1], k=2)
    good = [pair[0] for pair in matches if len(pair)==2 and pair[0].distance < .7*pair[1].distance]
    rays = [[], []]
    for match in good:
        pair = []
        for index, keypoint in enumerate((match.queryIdx, match.trainIdx)):
            ray = calibration.unproject(np.asarray(features[index][0][keypoint].pt)*2)
            if ray is None or np.asarray(ray)[2] <= .05:
                break
            ray = np.asarray(ray)
            pair.append(ray[:2]/ray[2])
        if len(pair)==2:
            for index in range(2):
                rays[index].append(pair[index])
    if len(rays[0]) < 20:
        return {"available": False, "reason": "Too few usable background matches"}
    a, b = [np.asarray(value) for value in rays]
    essential, mask = cv2.findEssentialMat(a, b, np.eye(3), method=cv2.RANSAC,
                                         prob=.999, threshold=.002)
    if essential is None or essential.shape != (3, 3):
        return {"available": False, "reason": "No unique usable essential matrix"}
    count, observed, _, _ = cv2.recoverPose(essential, a, b, np.eye(3), mask=mask.copy())
    if count < 20:
        return {"available": False, "reason": "Too few positive-depth correspondences"}
    # Interpolate only across short, accepted VIO intervals in one room session.
    for time in actual_times:
        upper = int(np.searchsorted(times, time))
        if (not 0 < upper < len(times) or times[upper]-times[upper-1] > .12
                or sessions[upper] != sessions[upper-1]):
            return {"available": False, "reason": "No short same-session VIO bracket"}
    head = Slerp(times, Rotation.from_matrix(rotations))(actual_times).as_matrix()
    expected = mounting.T @ head[1].T @ head[0] @ mounting
    return {"available": True, "rgb_times_s": actual_times,
            "usable_matches": len(a), "essential_inliers": int(mask.sum()),
            "positive_depth_inliers": int(count),
            "image_camera_turn_deg": rotation_angle(observed),
            "vio_camera_turn_deg": rotation_angle(expected),
            "rotation_difference_deg": rotation_angle(observed @ expected.T),
            "limitation": "Feature matching, calibration, planar scenes and small translation can affect this check. It does not validate object or hand orientation."}


def audit(directory, background=False):
    summary = json.loads((directory / "summary.json").read_text())
    with (directory / "pose.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    provider = data_provider.create_vrs_data_provider(str(REPO / "recordings" / summary["recording"]))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    hand_id = provider.get_stream_id_from_label("handtracking")
    vio_id = provider.get_stream_id_from_label("vio")
    first_ns = provider.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    times, poses, sessions = [], [], []
    for index in range(provider.get_num_data(vio_id)):
        value = provider.get_vio_data_by_index(vio_id, index)
        if value.status != VioStatus.VALID or value.pose_quality != TrackingQuality.GOOD:
            continue
        times.append((value.capture_timestamp_ns-first_ns)/1e9)
        poses.append(np.asarray((value.transform_odometry_bodyimu @
                                 value.transform_bodyimu_device).to_matrix()).reshape(4, 4))
        sessions.append(value.frontend_session_uid)
    times, poses = np.asarray(times), np.asarray(poses)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Accepted VIO timestamps must be present and strictly increasing")
    raw = {}
    for index in range(provider.get_num_data(hand_id)):
        value = provider.get_hand_pose_data_by_index(hand_id, index)
        time = (value.tracking_timestamp.total_seconds()*1e9-first_ns)/1e9
        hand = getattr(value, summary["hand"]+"_hand")
        if hand is not None:
            raw[round(time, 6)] = (time, hand)
    evidence, rebuilt, device_rotations, head_rotations = [], [], [], []
    for row in rows:
        time = float(row["time_s"])
        match = raw.get(round(time, 6))
        if match is None:
            raise ValueError("A saved pose has no raw hand sample at its timestamp")
        hand_time, hand = match
        index = nearest_index(times, hand_time, summary["max_gap_s"])
        if index is None:
            raise ValueError("A saved pose has no accepted VIO within its tolerance")
        device_wrist = np.asarray(hand.transform_device_wrist.to_matrix()).reshape(4, 4)
        room_wrist = poses[index] @ device_wrist
        saved = np.eye(4)
        saved[:3] = [[float(row[f"wrist_m{i}{j}"]) for j in range(4)] for i in range(3)]
        rebuilt.append(room_wrist)
        device_rotations.append(device_wrist[:3, :3])
        head_rotations.append(poses[index][:3, :3])
        evidence.append({"time_s": time, "vio_time_s": float(times[index]),
                         "vio_gap_s": float(abs(times[index]-hand_time)),
                         "hand_confidence": float(hand.confidence),
                         "rebuilt_pose_max_entry_difference": float(abs(room_wrist-saved).max()),
                         "vio_session": sessions[index]})
    for item, pose, row in zip(evidence, rebuilt, rows):
        item["rebuilt_full_turn_deg"] = rotation_angle(rebuilt[0][:3, :3].T @ pose[:3, :3])
        item["saved_full_turn_deg"] = float(row["turned_deg"])
    first_object = np.eye(4)
    first_object[:3] = [[float(rows[0][f"object_m{i}{j}"]) for j in range(4)] for i in range(3)]
    last_object = np.eye(4)
    last_object[:3] = [[float(rows[-1][f"object_m{i}{j}"]) for j in range(4)] for i in range(3)]
    report = {"label": summary["label"], "hand": summary["hand"], "samples": len(rows),
              "reference_time_s": evidence[0]["time_s"], "last_tracked_time_s": evidence[-1]["time_s"],
              "max_pose_rebuild_difference": max(x["rebuilt_pose_max_entry_difference"] for x in evidence),
              "max_vio_gap_s": max(x["vio_gap_s"] for x in evidence),
              "max_angle_rebuild_difference_deg": max(abs(x["rebuilt_full_turn_deg"]-x["saved_full_turn_deg"]) for x in evidence),
              "room_session_count": len(set(x["vio_session"] for x in evidence)),
              "final_device_wrist_turn_deg": rotation_angle(device_rotations[0].T @ device_rotations[-1]),
              "final_head_turn_deg": rotation_angle(head_rotations[0].T @ head_rotations[-1]),
              "final_room_wrist_turn_deg": evidence[-1]["rebuilt_full_turn_deg"],
              "final_tilt_change_deg": tilt_degrees(first_object[:3, :3], last_object[:3, :3]),
              "estimated_relocation_cm": float(np.linalg.norm(last_object[:3, 3]-first_object[:3, 3])*100),
              "estimated_height_change_cm": float((last_object[2, 3]-first_object[2, 3])*100),
              "physical_object_accuracy": "Unmeasured. Wrist rotation is a proxy under a fixed grip. A same-orientation physical return should give zero, but the recording has no independent measured orientation reference.",
              "return_angle_forced_to_zero": False}
    report["high_frequency_head_check"] = high_frequency_check(
        provider, hand_id, first_ns, rows, summary)
    if background:
        report["background_rotation_check"] = background_check(
            provider, rgb, first_ns, times, poses[:, :3, :3], sessions,
            [evidence[0]["time_s"], evidence[-1]["time_s"]])
    (directory / "audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label", help="recording label, such as pick_01")
    parser.add_argument("--directory", type=Path, help="optional folder for a separate trial")
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    audit(args.directory or run_dir(args.label, "fixed_grasp"), args.background)
