#!/usr/bin/env python3
"""Show the fixed-grasp comparison using the existing pose-video drawing style.

The shared draw_frame, draw_empty and equal_limits helpers come from animate_pose.
The recording, camera path and wrist-based path have separate panels. Both
graphs use the same axes, scale and clock. Saved poses and angles are unchanged.
"""

from project_paths import run_dir

import argparse
import csv
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions, VioStatus, TrackingQuality

from animate_pose import draw_frame, draw_empty, equal_limits, AXIS_NAMES, ARROW_CM, FPS
from view_frame import view_rotation

REPO = Path(__file__).resolve().parent.parent
CAMERA_COLOUR = "#F08025"


def draw_method(axis, positions, rotations, times, index, limits, live, camera=False):
    """Draw one method using the shared pose-video style and common limits."""
    draw_frame(axis, positions, rotations, index, limits, AXIS_NAMES)
    # The shared helper's first two lines are the complete and growing paths.
    # Break those lines across missing intervals without hiding a valid current dot.
    gaps = np.flatnonzero(np.diff(times) > .05)+1
    for line, points in zip(axis.lines[:2], (positions, positions[:index+1])):
        shown = points.copy()
        shown[gaps[gaps < len(shown)]] = np.nan
        line.set_data_3d((shown*100).T)
    if camera:
        axis.lines[1].set_color(CAMERA_COLOUR)
        for dot in axis.collections:
            dot.set_color(CAMERA_COLOUR)
    if not live:
        for arrow in axis.lines[2:]:
            arrow.set_visible(False)
        for dot in axis.collections:
            dot.set_visible(False)


def render(directory, context_s=0):
    summary = json.loads((directory / "summary.json").read_text())
    with (directory / "pose.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    times = np.array([float(row["time_s"]) for row in rows])
    angles = np.array([float(row["turned_deg"]) for row in rows])
    tilts = np.array([float(row["tilt_deg"]) for row in rows])
    camera_room = np.array([[float(row[f"stereo_{axis}"]) if row[f"stereo_{axis}"] else np.nan
                             for axis in "xyz"] for row in rows])
    carried_room = np.array([[float(row[f"object_m{i}3"]) for i in range(3)] for row in rows])
    wrist_rotations = np.array([[[float(row[f"wrist_m{i}{j}"]) for j in range(3)]
                                 for i in range(3)] for row in rows])
    # Choose the same fixed wearer-facing view as the existing task video.
    with (REPO / "tools/object_runs.csv").open() as handle:
        run = next(row for row in csv.DictReader(handle)
                   if (row.get("label") or row["recording"]) == summary["label"])
    display_reference = float(run["start_s"])
    display, display_gap = view_rotation(run["recording"], display_reference)
    if display is None:
        raise ValueError("No accepted glasses pose for choosing display directions")
    origin = carried_room[0].copy()
    positions = (carried_room-origin) @ display.T
    camera = (camera_room-origin) @ display.T
    rotations = np.einsum("ij,njk->nik", display, wrist_rotations)
    all_positions = np.concatenate([positions, camera])
    limits = equal_limits(all_positions[np.isfinite(all_positions).all(axis=1)])

    provider = data_provider.create_vrs_data_provider(str(REPO / "recordings" / summary["recording"]))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    first_image, first_record = provider.get_image_data_by_index(rgb, 0)
    first_ns = first_record.capture_timestamp_ns
    calibration = provider.get_device_calibration().get_camera_calib("camera-rgb")
    device_from_rgb = np.asarray(calibration.get_transform_device_camera().to_matrix()).reshape(4,4)
    vio_id = provider.get_stream_id_from_label("vio")
    vio_times, vio_poses = [], []
    for index in range(provider.get_num_data(vio_id)):
        value = provider.get_vio_data_by_index(vio_id, index)
        if value.status != VioStatus.VALID or value.pose_quality != TrackingQuality.GOOD:
            continue
        vio_times.append((value.capture_timestamp_ns-first_ns)/1e9)
        vio_poses.append(np.asarray((value.transform_odometry_bodyimu @
                                    value.transform_bodyimu_device).to_matrix()).reshape(4,4))
    vio_times = np.asarray(vio_times)
    if not len(vio_times):
        raise ValueError("No accepted glasses poses for projecting the positions")
    if not np.isfinite(context_s) or context_s < 0:
        raise ValueError("Context duration must be finite and nonnegative")
    # As in the task videos, begin at the recording's first RGB frame.
    playback = np.arange(0., times[-1]+context_s+1e-9, 1/FPS)
    fig = plt.figure(figsize=(19.2,6))
    image_axis = fig.add_axes([.005,.10,.305,.78])
    image_axis.axis("off")
    camera_graph = fig.add_axes([.345,.07,.295,.79],projection="3d")
    wrist_graph = fig.add_axes([.675,.07,.295,.79],projection="3d")
    fig.text(.1575,.885,"Recording",ha="center",fontsize=12)
    fig.text(.4925,.885,"Original: camera position",ha="center",fontsize=12,color=CAMERA_COLOUR)
    fig.text(.8225,.885,"New: point carried with wrist",ha="center",fontsize=12)
    image_artist = image_axis.imshow(first_image.to_numpy_array())
    image_dots = [image_axis.plot([], [], "o", color=colour, ms=6,
                                 markeredgecolor="white", markeredgewidth=1.2)[0]
                  for colour in (CAMERA_COLOUR, "black")]
    title = fig.suptitle("", fontsize=12)
    fig.text(.5,.018,"Both graphs share the same origin, axes and scale. Arrows and angles use the same wrist readings.",
             ha="center",fontsize=9)
    frame_note = "x is to the wearer's right, y is away from them, z is up"
    destination = directory / "comparison.mp4"
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=FPS,bitrate=2600)
    frame_gaps, projected_frames, largest_projection_gap = [], 0, 0.
    with writer.saving(fig,str(destination),dpi=110):
        for time in playback:
            image, record = provider.get_image_data_by_time_ns(
                rgb,first_ns+int(time*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
            pixels = image.to_numpy_array()
            image_artist.set_data(pixels)
            frame_time = (record.capture_timestamp_ns-first_ns)/1e9
            frame_gaps.append(abs(frame_time-time))
            index = int(np.argmin(abs(times-time)))
            live = times[0]-1e-4 <= time <= times[-1]+1e-4 and abs(times[index]-time) <= .05
            if time < times[0]-1e-4:
                for graph in (camera_graph,wrist_graph):
                    draw_empty(graph,limits,AXIS_NAMES,"waiting for the selected grasp")
                title.set_text(f"{summary['label']}    {time:.2f} s in recording    pose starts at {times[0]:.2f} s\n{frame_note}")
            else:
                draw_method(camera_graph,camera,rotations,times,index,limits,live,camera=True)
                draw_method(wrist_graph,positions,rotations,times,index,limits,live)
                state = "wrist turn" if live else "last wrist turn"
                title.set_text(f"{summary['label']}    {time-times[0]:.2f} s since grasp    {state} {angles[index]:.1f} degrees    tilt {tilts[index]:.1f} degrees\n{frame_note}")
            nearest_vio = int(np.argmin(abs(vio_times-frame_time)))
            vio_gap = float(abs(vio_times[nearest_vio]-frame_time))
            rgb_from_room = np.linalg.inv(vio_poses[nearest_vio] @ device_from_rgb)
            visible = 0
            for dot, points in zip(image_dots,(camera_room,carried_room)):
                dot.set_data([],[])
                if not live or vio_gap > .05 or abs(times[index]-frame_time) > .05 or not np.isfinite(points[index]).all():
                    continue
                point = rgb_from_room @ np.r_[points[index],1]
                pixel = calibration.project(point[:3]) if point[2] > 0 else None
                if pixel is not None:
                    u,v = np.asarray(pixel).reshape(2)
                    if 0 <= u < pixels.shape[1] and 0 <= v < pixels.shape[0]:
                        dot.set_data([u],[v]);visible += 1
            if visible:
                projected_frames += 1
                largest_projection_gap = max(largest_projection_gap,vio_gap)
            writer.grab_frame()
    plt.close(fig)
    report = {"video":destination.name,"frames":len(playback),"fps":FPS,"video_size":[2112,660],
              "panels":["recording","camera_position","wrist_based_position"],
              "shared_graph_limits_cm":[list(pair) for pair in limits],
              "style_source":"tools/animate_pose.py: draw_frame, draw_empty, equal_limits",
              "first_recording_time_s":float(playback[0]),"last_recording_time_s":float(playback[-1]),
              "max_rgb_time_gap_s":float(max(frame_gaps)),"max_projection_vio_gap_s":largest_projection_gap,
              "frames_with_projected_positions":projected_frames,"positions_smoothed":False,
              "common_origin_room_m":origin.tolist(),"room_to_display_rotation":display.tolist(),
              "display_reference_s":display_reference,"display_vio_time_gap_s":float(display_gap),
              "pose_interval_s":[float(times[0]),float(times[-1])],"context_seconds_after_tracking":context_s,
              "wrist_arrow_length_cm":ARROW_CM,
              "path_colours":{"camera":CAMERA_COLOUR,"wrist":"#555555","current_wrist_point":"black"},
              "path_context":"Each graph shows its complete route in pale grey and its observed route growing with the recording.",
              "angle_source":"Both wrist-derived angle columns are read unchanged from pose.csv.",
              "last_tilt_deg":float(tilts[-1]),"last_full_3d_turn_deg":float(angles[-1]),
              "overlay_source":"Saved 3D positions projected using recorded RGB calibration and a nearby accepted glasses pose at the actual frame time."}
    (directory/"render.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label", help="recording label, such as pick_01")
    parser.add_argument("--directory", type=Path, help="optional folder for a separate trial")
    parser.add_argument("--context-s",type=float,default=0,help="seconds of raw footage after the tracked interval")
    args = parser.parse_args()
    render(args.directory or run_dir(args.label, "fixed_grasp"), args.context_s)
