#!/usr/bin/env python3
"""Build object estimates from a wrist prediction and configured image corrections.

Read the right wrist and glasses poses from the raw recording. Initialise one object
point from a camera estimate at the wrist reference time, then follow it with the wrist.
The starting axes are chosen parallel to the room axes.
This is the standard pose builder. The run table selects the interval and hand.
A camera-only mode keeps the unheld bowl as a control with unknown orientation.
"""

from project_paths import artifact, run_dir, check_camera_source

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
    # SDK matrices use finite precision. Composing two poses can accumulate about 1e-6
    # orthogonality error. This tolerance checks rigidity without altering saved readings.
    R = T[:3, :3]
    if not (np.allclose(T[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            and np.allclose(R.T @ R, np.eye(3), atol=2e-6, rtol=0)
            and np.isclose(np.linalg.det(R), 1, atol=2e-6, rtol=0)):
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


def short_bracket(times, query, max_span):
    """Find neighbouring measurements without extrapolating or crossing a long gap."""
    times = np.asarray(times)
    i = int(np.searchsorted(times, query))
    if i < len(times) and abs(times[i]-query) < 1e-8:
        return i,i
    if i == 0 or i == len(times) or times[i]-times[i-1] > max_span+1e-9:
        return None
    return i-1,i


def read_vio_poses(provider, first_ns):
    """Read accepted glasses poses once for both pose generation and video projection."""
    from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality
    stream = provider.get_stream_id_from_label("vio")
    times,matrices,sessions=[],[],[]
    for i in range(provider.get_num_data(stream)):
        value = provider.get_vio_data_by_index(stream,i)
        if value.status != VioStatus.VALID or value.pose_quality != TrackingQuality.GOOD:
            continue
        times.append((value.capture_timestamp_ns-first_ns)/1e9)
        matrices.append(np.asarray((value.transform_odometry_bodyimu @ value.transform_bodyimu_device).to_matrix()).reshape(4,4))
        sessions.append(value.frontend_session_uid)
    return np.asarray(times),np.asarray(matrices),sessions


def vio_at_time(times, matrices, query, max_gap=.05, sessions=None):
    """Evaluate glasses motion at the requested time using a short valid bracket.

    Interpolate rotation and translation across at most 120 ms, which covers a
    normal 10 Hz VIO interval. Otherwise use a nearest accepted pose within 50 ms.
    Return its closest real support timestamp and gap for the saved timing fields.
    """
    nearest = nearest_index(times,query,max_gap)
    if nearest is None:
        return None
    pair = short_bracket(times,query,.12)
    if pair is None:
        return matrices[nearest],float(times[nearest]),abs(float(times[nearest])-query)
    lo,hi = pair
    if sessions is not None and sessions[lo] != sessions[hi]:
        return None
    if lo == hi:
        return matrices[lo],float(times[lo]),abs(float(times[lo])-query)
    from scipy.spatial.transform import Rotation,Slerp
    alpha=(query-times[lo])/(times[hi]-times[lo])
    matrix=np.eye(4)
    matrix[:3,:3]=Slerp([times[lo],times[hi]],Rotation.from_matrix(matrices[[lo,hi],:3,:3]))([query]).as_matrix()[0]
    matrix[:3,3]=(1-alpha)*matrices[lo,:3,3]+alpha*matrices[hi,:3,3]
    return checked_pose(matrix),float(times[nearest]),abs(float(times[nearest])-query)


def read_wrist_samples(vrs, start, end, side, max_gap, min_samples=2, query_times=None):
    """Evaluate the wrist at actual RGB frame times, with bounded hand interpolation.

    Meta's library supplies the interpolated device-coordinate wrist. Both raw
    hand samples must contain the selected hand and be at most 80 ms apart.
    Glasses motion is evaluated at that same image time. This prevents two nearby
    frames from using different head poses merely because their clocks differ.
    """
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.sensor_data import TimeDomain
    provider=data_provider.create_vrs_data_provider(str(vrs))
    hand_id=provider.get_stream_id_from_label("handtracking")
    rgb_id=provider.get_stream_id_from_label("camera-rgb")
    first=provider.get_image_data_by_index(rgb_id,0)[1].capture_timestamp_ns
    vt,poses,sessions=read_vio_poses(provider,first)
    relevant=[sessions[i] for i,t in enumerate(vt) if start-max_gap<=t<=end+max_gap]
    if len(set(relevant))>1:
        raise ValueError("the interval crosses a room-tracking session restart")
    hand_times,available=[],[]
    for i in range(provider.get_num_data(hand_id)):
        value=provider.get_hand_pose_data_by_index(hand_id,i)
        hand_times.append((value.tracking_timestamp.total_seconds()*1e9-first)/1e9)
        available.append(getattr(value,side+"_hand") is not None)
    hand_times=np.asarray(hand_times)
    rows=[];rejected={"missing_hand":0,"vio_gap":0,"invalid_pose":0}
    frame_times = query_times
    if frame_times is None:
        frame_times=[(provider.get_image_data_by_index(rgb_id,i)[1].capture_timestamp_ns-first)/1e9
                     for i in range(provider.get_num_data(rgb_id))]
    for t in frame_times:
        if not start<=t<=end:
            continue
        pair=short_bracket(hand_times,t,.08)
        if pair is None or not all(available[j] for j in set(pair)):
            rejected["missing_hand"]+=1
            continue
        head=vio_at_time(vt,poses,t,max_gap,sessions)
        if head is None:
            rejected["vio_gap"]+=1
            continue
        value=provider.get_interpolated_hand_pose_data(hand_id,first+int(t*1e9),TimeDomain.DEVICE_TIME)
        hand=getattr(value,side+"_hand") if value is not None else None
        if hand is None:
            rejected["missing_hand"]+=1
            continue
        try:
            matrix=wrist_in_room(head[0],np.asarray(hand.transform_device_wrist.to_matrix()).reshape(4,4))
        except ValueError:
            rejected["invalid_pose"]+=1
            continue
        rows.append((t,matrix,head[1],head[2]))
    if len(rows)<min_samples:
        raise ValueError(f"fewer than {min_samples} valid wrist samples in the requested interval")
    return rows,rejected


def camera_rows(path, vio=None):
    """Read stereo observations, optionally using the shared glasses-motion evaluation.

    Device-coordinate stereo points are retained measurements. Re-expressing them
    at their own times lets both methods use the same head compensation. The input
    trajectory file remains untouched as a source record.
    """
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    times,positions=[],[]
    for row in rows:
        t=float(row.get("time_s") or "nan")
        prefix="device" if vio is not None else "world"
        point=np.array([float(row.get(f"{prefix}_{a}") or "nan") for a in "xyz"])
        if not np.isfinite(t) or not np.isfinite(point).all():
            continue
        if vio is not None:
            vt,matrices,sessions=vio
            head=vio_at_time(vt,matrices,t,.05,sessions)
            if head is None:
                continue
            point=head[0][:3,:3]@point+head[0][:3,3]
        times.append(t);positions.append(point)
    return np.asarray(times),np.asarray(positions).reshape(-1,3)


def camera_in_room(path, vrs):
    """Use one common timing rule when comparing camera and wrist position methods."""
    from projectaria_tools.core import data_provider
    provider=data_provider.create_vrs_data_provider(str(vrs))
    rgb=provider.get_stream_id_from_label("camera-rgb")
    first=provider.get_image_data_by_index(rgb,0)[1].capture_timestamp_ns
    return camera_rows(path,read_vio_poses(provider,first))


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
    fields += ["hand", "wrist_time_s"]
    fields += [f"stereo_{axis}" for axis in "xyz"]
    fields += [f"{prefix}_m{i}{j}" for prefix in ("object", "wrist") for i in range(3) for j in range(4)]
    corrected=any('prediction' in row for row in rows)
    if corrected:
        fields += ['image_u','image_v','image_visible','point_stereo_depth_m','point_stereo_time_gap_s']
        fields += [f'prediction_m{i}{j}' for i in range(3) for j in range(4)]
        fields += ['wrist_turned_deg','wrist_tilt_deg']
        fields += ['orientation_source']
    with (directory / "pose.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = {k: row[k] for k in fields[:10]}
            out.update(hand=row.get("hand", "right"), wrist_time_s=row.get("wrist_time_s", row["time_s"]))
            out.update({f"stereo_{axis}": float(value) for axis, value in zip("xyz", row["camera"])})
            for prefix, key in (("object", "pose"), ("wrist", "wrist")):
                out.update({f"{prefix}_m{i}{j}": float(row[key][i, j]) for i in range(3) for j in range(4)})
            if corrected:
                out.update({key:row.get(key,float('nan')) for key in ['image_u','image_v','image_visible','point_stereo_depth_m','point_stereo_time_gap_s']})
                out.update({f'prediction_m{i}{j}':float(row['prediction'][i,j]) for i in range(3) for j in range(4)})
                out.update(wrist_turned_deg=row.get('wrist_turned_deg',float('nan')),wrist_tilt_deg=row.get('wrist_tilt_deg',float('nan')))
                out['orientation_source']='wrist_fixed_grip_proxy' if np.isfinite(row['pose'][:3,:3]).all() else 'unavailable'
            # Empty cells keep a failed camera observation visibly unavailable.
            out = {k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                   for k, v in out.items()}
            writer.writerow(out)


def wrist_poses(vrs, t_from, t_to, side="right"):
    """Supply bounded wrist samples to the optional contact-interval helper."""
    try:
        samples, _ = read_wrist_samples(vrs, t_from, t_to, side, 0.05)
    except ValueError:
        return [], []
    return [sample[0] for sample in samples], [sample[1] for sample in samples]


def control_rows(samples, times, positions, side, max_gap):
    """Keep camera positions for an unheld object without inventing its orientation."""
    out = []
    for t, point in zip(times, positions):
        j = nearest_index([s[0] for s in samples], t, max_gap)
        wrist = samples[j][1] if j is not None else np.full((4, 4), np.nan)
        pose = np.full((4, 4), np.nan)
        pose[:3, 3] = point
        pose[3] = [0, 0, 0, 1]
        out.append({"time_s": float(t), "hand": side,
                    "wrist_time_s": samples[j][0] if j is not None else np.nan,
                    "vio_time_s": samples[j][2] if j is not None else np.nan,
                    "vio_gap_s": samples[j][3] if j is not None else np.nan,
                    "source": "camera_position_only_control", "stereo_time_s": float(t),
                    "stereo_gap_s": 0.0, "stereo_available": True,
                    "difference_cm": np.nan, "turned_deg": np.nan, "tilt_deg": np.nan,
                    "pose": pose, "wrist": wrist, "camera": point})
    return out


def initial_frame_at_reference(wrist_reference, wrist_observation, camera_position):
    """Carry the initial camera point from its own time to the wrist reference time.

    Pairing a camera point at one time with a moving wrist at another time creates
    an incorrect offset, even when the time difference is only a few milliseconds.
    """
    point_in_wrist=np.linalg.inv(checked_pose(wrist_observation)) @ np.r_[camera_position,1.]
    initial=np.eye(4)
    initial[:3,3]=(checked_pose(wrist_reference)@point_in_wrist)[:3]
    return initial,grasp_offset(wrist_reference,initial)


def reviewed_interval(config):
    """Require a reviewed held interval instead of treating a contact proposal as truth."""
    start,end=float(config["pose_from_s"]),float(config["pose_to_s"])
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
        raise ValueError("pose interval must be finite, ordered and nonnegative")
    if config["pose_mode"] == "wrist_offset":
        if not config.get("interval_source", "").startswith("video_reviewed") or not config.get("pose_note"):
            raise ValueError("Review grasp and release in the video before using a fixed wrist offset")
    return start,end


def build_run(label, output_dir=None, overwrite=False, image_correction=None):
    """Generate one configured run. Preserve missing data and record every assumption."""
    from project_paths import runs
    config = runs().get(label)
    if config is None:
        raise ValueError(f"unknown run: {label}")
    start, end = reviewed_interval(config)
    gap, side, mode = 0.05, config["hand"], config["pose_mode"]
    if not (0 <= start < end and side in ("right", "left")):
        raise ValueError(f"invalid pose interval or hand for {label}")
    directory = Path(output_dir) if output_dir else run_dir(label)
    if not overwrite and any((directory / name).exists() for name in ("pose.csv", "summary.json")):
        raise FileExistsError(f"existing pose result for {label}; use --overwrite to regenerate")
    files = sorted((REPO / "recordings").glob(config["recording"] + "_*.vrs"))
    if len(files) != 1:
        raise ValueError(f"need exactly one raw recording for {label}")
    check_camera_source(label, config)
    camera_file = artifact(label, "trajectory.csv")
    times, positions = camera_in_room(camera_file,files[0])
    samples, rejected = read_wrist_samples(files[0], max(0, start-gap), end, side, gap, min_samples=0 if mode == "camera_control" else 2)
    initial_stats, offset, initial, reference = None, None, None, None
    if mode == "wrist_offset":
        j = nearest_index([s[0] for s in samples], start, gap)
        if j is None:
            raise ValueError(f"no wrist sample near the selected reference for {label}")
        reference = samples[j][0]
        samples = [s for s in samples if reference <= s[0] <= end]
        if len(samples) < 2:
            raise ValueError(f"not enough wrist samples after the reference for {label}")
        centre, initial_stats = position_at_time(times, positions, reference, gap)
        initial_stats["coordinate_conversion"] = "saved stereo device point evaluated with common-time VIO"
        observation_time=initial_stats["time_s"]
        observation_samples,_=read_wrist_samples(files[0],observation_time,observation_time,
            side,gap,min_samples=1,query_times=[observation_time])
        initial,offset=initial_frame_at_reference(samples[0][1],observation_samples[0][1],centre)
        initial_stats["wrist_evaluated_at_camera_time_s"]=observation_time
        rows = comparison_rows(samples, times, positions, offset, initial[:3, :3], gap)
        for row in rows:
            row.update(hand=side, wrist_time_s=row["time_s"])
    elif mode == "camera_control":
        keep = (times >= start) & (times <= end)
        rows = control_rows(samples, times[keep], positions[keep], side, gap)
    else:
        raise ValueError(f"unsupported pose mode: {mode}")
    if not rows:
        raise ValueError(f"no output samples for {label}")
    differences = [r["difference_cm"] for r in rows if np.isfinite(r["difference_cm"])]
    metadata = {
        "label": label, "recording": files[0].name, "hand": side, "mode": mode,
        "sampling": "actual RGB capture times; Meta SDK wrist interpolation across present-hand brackets <=80 ms",
        "vio_evaluation": "rotation and translation interpolated within accepted same-session spans <=120 ms; otherwise nearest accepted within 50 ms",
        "interval_source": config["interval_source"], "grip_note": config["grip_note"],
        "pose_note": config["pose_note"],
        "grasp_requested_s": start, "grasp_sample_s": reference, "end_s": end,
        "max_gap_s": gap, "initial_observation": initial_stats,
        "initial_object_pose_room": initial.tolist() if initial is not None else None,
        "object_in_wrist": offset.tolist() if offset is not None else None,
        "pose_rows": len(rows), "wrist_samples": sum(bool(np.isfinite(r["wrist"]).all()) for r in rows), "rejected_samples": rejected,
        "paired_camera_samples": sum(r["stereo_available"] for r in rows),
        "median_disagreement_cm": float(np.median(differences)) if differences else None,
        "p95_disagreement_cm": float(np.percentile(differences,95)) if differences else None,
        "trajectory_sha256": hashlib.sha256(camera_file.read_bytes()).hexdigest(),
        "camera_comparison": "original camera-position algorithm using saved stereo device points and the same common-time head evaluation as the wrist method",
        "position_source": ("camera point at reference carried with wrist" if mode == "wrist_offset"
                            else "camera observations of the unheld bowl"),
        "orientation_source": ("chosen room-aligned axes at reference, then wrist-derived turning; physical object axes unmeasured"
                               if mode == "wrist_offset" else "unavailable; no object orientation measurement"),
        "assumptions": [config["grip_note"], "Hand tracking and glasses tracking have finite measurement error."],
        "interpretation": "Camera disagreement is a comparison between estimates. It is not ground-truth error. Returning to the same physical orientation should return close to zero under a fixed grip and accurate tracking; no angle is forced to zero."
    }
    final_schema=image_correction is None or image_correction
    if image_correction is None:
        image_correction=config.get('tracking_mode')=='object_image_stereo'
    if image_correction and mode=='wrist_offset':
        from refine_object_pose import apply
        rows,metadata=apply(label,rows,metadata)
    elif final_schema:
        for row in rows:
            row['prediction']=row['pose'].copy() if mode=='wrist_offset' else np.full((4,4),np.nan)
            row['wrist_turned_deg']=row['turned_deg'] if mode=='wrist_offset' else np.nan
            row['wrist_tilt_deg']=row['tilt_deg'] if mode=='wrist_offset' else np.nan
    directory.mkdir(parents=True, exist_ok=True)
    # Build files in a temporary sibling folder before replacing the requested deliverables.
    import tempfile
    with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
        scratch = Path(scratch)
        write_results(rows, scratch)
        (scratch / "summary.json").write_text(json.dumps(metadata, indent=2)+"\n")
        for name in ("pose.csv", "summary.json"):
            (scratch/name).replace(directory/name)
    return metadata


def check_refinement_sources(directory,metadata):
    """Reject changed image, mask or depth inputs without needing the raw recording."""
    for name,key in [('object_tracks.npz','image_tracking_sha256'),('tracked_depths.npz','depth_cache_sha256')]:
        path=directory/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=metadata[key]:
            raise ValueError(f'{name}: saved correction input changed')
    tracking=json.loads((directory/'tracking.json').read_text())
    depths=json.loads((directory/'tracked_depths.json').read_text())
    if tracking['tracks_sha256']!=metadata['image_tracking_sha256'] or depths['sha256']!=metadata['depth_cache_sha256']:
        raise ValueError('tracking or depth source record differs from the saved result')
    inputs=depths['inputs']
    if (inputs['tracks_sha256']!=tracking['tracks_sha256'] or
        inputs['recording_sha256']!=tracking['recording_sha256'] or
        inputs['masks_sha256']!=tracking['masks_sha256']):
        raise ValueError('depth cache uses different tracking inputs')
    if hashlib.sha256((directory/'masks.npz').read_bytes()).hexdigest()!=tracking['masks_sha256']:
        raise ValueError('object masks changed after point tracking')


def check(labels):
    """Check saved results against the production transform and timestamp rules."""
    total = 0
    for label in labels:
        directory = run_dir(label)
        metadata = json.loads((directory/"summary.json").read_text())
        with (directory/"pose.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        times = np.array([float(r["time_s"]) for r in rows])
        if len(times) == 0 or np.any(np.diff(times) <= 0):
            raise ValueError(f"missing or unordered samples: {label}")
        matrices = []
        corrected=metadata.get('position_method')=='object_image_tracking_with_stereo_and_wrist_depth_prediction'
        if corrected:check_refinement_sources(directory,metadata)
        sources={'initial_object_feature_stereo','initial_object_feature_depth_prior','image_track_stereo','image_prediction_stereo',
                 'image_track_wrist_depth','image_prediction_wrist_depth','short_wrist_prediction',
                 'object_position_unavailable','image_track_stereo_without_mask','image_track_wrist_depth_without_mask',
                 'wrist_prediction_no_image_support'}
        local_offset=np.asarray(metadata['object_in_wrist'])[:3,3].copy() if corrected else None
        for row in rows:
            def matrix(prefix):
                M = np.eye(4)
                M[:3] = [[float(row[f"{prefix}_m{i}{j}"] or "nan") for j in range(4)] for i in range(3)]
                return M
            obj, wrist = matrix("object"), matrix("wrist")
            orientation_source='wrist_fixed_grip_proxy' if np.isfinite(obj[:3,:3]).all() else 'unavailable'
            if row.get('orientation_source') and row['orientation_source']!=orientation_source:
                raise ValueError(f'orientation source differs from the stored block: {label}')
            expected_source = ("camera_position_only_control" if metadata["mode"] == "camera_control"
                               else "fixed_wrist_offset_assumption")
            if (row['source'] not in sources if corrected else row["source"] != expected_source) or row["hand"] != metadata["hand"]:
                raise ValueError(f"source or selected hand differs from metadata: {label}")
            if (row["stereo_available"].lower() == "true") != bool(row["stereo_time_s"]):
                raise ValueError(f"camera availability differs from timestamp: {label}")
            unavailable=corrected and row['source']=='object_position_unavailable'
            if not np.isfinite(obj[:3,3]).all() and not unavailable:
                raise ValueError(f"missing object position in stored row: {label}")
            if row["wrist_time_s"] and abs(float(row["wrist_time_s"])-float(row["time_s"])) > metadata["max_gap_s"]+1e-9:
                raise ValueError(f"stale wrist: {label}")
            if row["vio_gap_s"] and float(row["vio_gap_s"]) > metadata["max_gap_s"]+1e-9:
                raise ValueError(f"stale VIO: {label}")
            if row["stereo_time_s"]:
                if abs(float(row["stereo_time_s"])-float(row["time_s"])) > metadata["max_gap_s"]+1e-9:
                    raise ValueError(f"stale camera observation: {label}")
            elif any(row[f"stereo_{a}"] for a in "xyz") or row["difference_cm"]:
                raise ValueError(f"missing camera observation was filled: {label}")
            if metadata["mode"] == "camera_control":
                if any(row[f"object_m{i}{j}"] for i in range(3) for j in range(3)) or row["turned_deg"] or row["tilt_deg"]:
                    raise ValueError(f"unobserved control rotation was invented: {label}")
                continue
            checked_pose(wrist)
            expected = carried_pose(wrist, np.asarray(metadata["object_in_wrist"]))
            if corrected:
                prediction=matrix('prediction');checked_pose(prediction)
                if not np.allclose(prediction,expected,atol=1e-10,rtol=0):
                    raise ValueError(f'raw wrist prediction changed: {label}')
                initial=np.asarray(metadata['initial_object_pose_room'])
                if abs(turn_degrees(initial[:3,:3].T@prediction[:3,:3])-float(row['wrist_turned_deg']))>1e-5:
                    raise ValueError(f'saved wrist angle differs from raw prediction: {label}')
                if unavailable:
                    if any(row[f'object_m{i}{j}'] for i in range(3) for j in range(4)) or row['turned_deg'] or row['tilt_deg']:
                        raise ValueError(f'unsupported object pose was filled: {label}')
                    continue
                if not np.allclose(obj[:3,:3],expected[:3,:3],atol=1e-10,rtol=0):
                    raise ValueError(f'image correction invented object orientation: {label}')
                if row['source']=='wrist_prediction_no_image_support':
                    carried=wrist[:3,:3]@local_offset+wrist[:3,3]
                    if not np.allclose(obj[:3,3],carried,atol=1e-10,rtol=0):
                        raise ValueError(f'visual-dropout prediction differs from the last corrected wrist relationship: {label}')
                else:
                    local_offset=wrist[:3,:3].T@(obj[:3,3]-wrist[:3,3])
                if 'stereo' in row['source']:
                    if not row['point_stereo_depth_m'] or float(row['point_stereo_depth_m'])<=0:
                        raise ValueError(f'stereo-supported position has no measured depth: {label}')
                if row['source'].startswith('image_') and not all(row.get(k) for k in ['image_u','image_v']):
                    raise ValueError(f'image-supported position lacks its tracked pixel: {label}')
            elif not np.allclose(obj, expected, atol=1e-10, rtol=0):
                raise ValueError(f"pose does not match its saved fixed relationship: {label}")
            checked_pose(obj)
            initial = np.asarray(metadata["initial_object_pose_room"])
            if abs(turn_degrees(initial[:3,:3].T@obj[:3,:3])-float(row["turned_deg"])) > 1e-5:
                raise ValueError(f"angle does not match orientation: {label}")
            if abs(tilt_degrees(initial[:3,:3], obj[:3,:3])-float(row["tilt_deg"])) > 1e-5:
                raise ValueError(f"tilt does not match chosen frame: {label}")
            matrices.append(obj)
        if matrices and not np.allclose(matrices[0], np.asarray(metadata["initial_object_pose_room"]), atol=1e-10, rtol=0):
            raise ValueError(f"reference does not reconstruct starting pose: {label}")
        if hashlib.sha256(artifact(label,"trajectory.csv").read_bytes()).hexdigest() != metadata["trajectory_sha256"]:
            raise ValueError(f"camera input changed since the pose was built: {label}")
        if metadata["pose_rows"] != len(rows):
            raise ValueError(f"metadata row count differs: {label}")
        total += len(rows)
        print(f"{label}: {len(rows)} rows checked ({metadata['mode']})")
    print(f"Checked {total} rows. These checks establish arithmetic consistency, not physical object accuracy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", nargs="*", help="run labels; default is every configured object")
    parser.add_argument("--overwrite", action="store_true", help="replace existing pose outputs")
    parser.add_argument("--check", action="store_true", help="check saved poses without regenerating them")
    args = parser.parse_args()
    from project_paths import runs
    labels = args.only or list(runs())
    if args.check:
        check(labels)
        return
    for label in labels:
        metadata = build_run(label, overwrite=args.overwrite)
        print(f"{label}: saved {metadata['pose_rows']} pose rows ({metadata['mode']})", flush=True)


if __name__ == "__main__":
    main()
