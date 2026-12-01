#!/usr/bin/env python3
"""Play the recording beside the saved object pose. Use --compare for camera comparison.

The black dot is the predicted object point. RGB arrows show measured wrist axes
at that point. No smoothing, automatic angle reset or stationary flattening is applied.
"""
from project_paths import run_dir, runs
import argparse
import csv
import json
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions, VioStatus, TrackingQuality
from view_frame import view_rotation
from object_pose import REPO, nearest_index, read_vio_poses, vio_at_time
ARROW_CM = 7.0
AXIS_COLOURS = ("#D62728", "#2CA02C", "#1F77B4")
FPS = 30
CAMERA_COLOUR = "#F08025"


def load(label, directory=None):
    """Read the same saved samples used by the static plot and summary."""
    directory = Path(directory) if directory is not None else run_dir(label)
    summary = json.loads((directory/"summary.json").read_text())
    with (directory/"pose.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    def values(keys):
        return np.array([[float(row[k] or "nan") for k in keys] for row in rows])
    return summary, values(["time_s"])[:,0], values([f"object_m{i}3" for i in range(3)]), values(
        [f"wrist_m{i}{j}" for i in range(3) for j in range(3)]).reshape(-1,3,3), values(
        ["wrist_turned_deg" if rows[0].get('wrist_turned_deg') else "turned_deg"])[:,0], values([f"stereo_{a}" for a in "xyz"])


def draw_frame(ax3d, tx, pR, k, lims, names):
    """Draw the current object position, route so far and three wrist-direction arrows."""
    ax3d.clear()
    cm = tx * 100

    # Show the full displayed route in grey as background context.
    ax3d.plot(cm[:, 0], cm[:, 1], cm[:, 2], color="#CCCCCC", lw=1.2)
    # Draw the route up to the current moment with a darker line.
    ax3d.plot(cm[:k + 1, 0], cm[:k + 1, 1], cm[:k + 1, 2], color="#555555", lw=2.0)

    here = cm[k]
    # Each column gives one wrist-axis direction. Draw it from the current object position.
    for col, colour in zip(range(3), AXIS_COLOURS):
        d = pR[k][:, col] * ARROW_CM
        ax3d.plot([here[0], here[0] + d[0]], [here[1], here[1] + d[1]],
                  [here[2], here[2] + d[2]], color=colour, lw=3.0)
    ax3d.scatter(*here, color="black", s=22)

    ax3d.set_xlim(lims[0]); ax3d.set_ylim(lims[1]); ax3d.set_zlim(lims[2])
    ax3d.set_xlabel(names[0], fontsize=9)
    ax3d.set_ylabel(names[1], fontsize=9)
    ax3d.set_zlabel(names[2], fontsize=9)
    ax3d.tick_params(labelsize=7)
    # Choose a slightly raised and sideways viewing angle so movement along all three axes
    # is easier to see.
    ax3d.view_init(elev=20, azim=-75)


def draw_empty(ax3d, lims, names, note):
    """Draw the empty graph and a message when no pose is being displayed."""
    ax3d.clear()
    (x0, x1), (y0, y1), (z0, z1) = lims
    ax3d.set_xlim(x0, x1); ax3d.set_ylim(y0, y1); ax3d.set_zlim(z0, z1)
    ax3d.set_xlabel(names[0]); ax3d.set_ylabel(names[1]); ax3d.set_zlabel(names[2])
    ax3d.text2D(0.5, 0.5, note, transform=ax3d.transAxes, ha="center", va="center",
                fontsize=11, color="#888888")


def equal_limits(tx):
    """Give all three graph axes the same scale and leave room for the path and arrows."""
    cm = tx * 100
    centre = (cm.max(axis=0) + cm.min(axis=0)) / 2
    # Leave enough space around the path for the wrist arrows.
    half = max(np.ptp(cm, axis=0).max() / 2, ARROW_CM) + ARROW_CM * 1.4
    return [(c - half, c + half) for c in centre]


# Label all axes in centimetres. The caption explains whether they use the fixed wearer-
# facing display frame or the recording's room frame.
AXIS_NAMES = ("x (cm)", "y (cm)", "z (cm)")


def broken_path(points, times):
    """Insert a gap in the drawn line wherever tracking has no nearby sample."""
    out = []
    for i, point in enumerate(points):
        if i and times[i]-times[i-1] > .05:
            out.append([np.nan]*3)
        out.append(point)
    return np.asarray(out)


def draw_method(axis, positions, rotations, times, index, limits, live, camera=False, control=False,predicted=False):
    """Use the established arrows and black dot without joining missing intervals."""
    draw_frame(axis, positions, rotations, index, limits, AXIS_NAMES)
    for line, points, clock in zip(axis.lines[:2], (positions, positions[:index+1]), (times, times[:index+1])):
        line.set_data_3d((broken_path(points, clock)*100).T)
    if camera:
        axis.lines[1].set_color(CAMERA_COLOUR)
        for dot in axis.collections:
            dot.set_color(CAMERA_COLOUR)
    elif predicted:
        for dot in axis.collections:
            dot.set_facecolor('none');dot.set_edgecolor('black')
    if not live or control:
        for arrow in axis.lines[2:]:
            arrow.set_visible(False)
    if not live:
        for dot in axis.collections:
            dot.set_visible(False)


def render(label, compare=False, directory=None):
    """Project saved points into real video frames and draw their time-aligned route."""
    directory = Path(directory) if directory is not None else run_dir(label)
    summary, times, carried_room, wrist_rotations, angles, camera_room = load(label,directory)
    with (directory/'pose.csv').open() as stream:
        sources=[row['source'] for row in csv.DictReader(stream)]
    corrected=bool(summary.get('position_method'))
    control = summary["mode"] == "camera_control"
    config = runs()[label]
    display, display_gap = view_rotation(config["recording"], float(config["start_s"]))
    if display is None:
        raise ValueError("No accepted glasses pose for choosing display directions")
    origin = carried_room[0].copy()
    positions = (carried_room-origin) @ display.T
    camera = (camera_room-origin) @ display.T
    rotations = np.einsum("ij,njk->nik", display, wrist_rotations)
    all_positions = np.concatenate([positions,camera]) if compare else positions
    limits = equal_limits(all_positions[np.isfinite(all_positions).all(axis=1)])
    provider = data_provider.create_vrs_data_provider(str(REPO/"recordings"/summary["recording"]))
    rgb = provider.get_stream_id_from_label("camera-rgb")
    first_image, first_record = provider.get_image_data_by_index(rgb,0)
    first_ns = first_record.capture_timestamp_ns
    last_ns = provider.get_image_data_by_index(rgb,provider.get_num_data(rgb)-1)[1].capture_timestamp_ns
    calibration = provider.get_device_calibration().get_camera_calib("camera-rgb")
    device_from_rgb = np.asarray(calibration.get_transform_device_camera().to_matrix()).reshape(4,4)
    vt, vp, sessions = read_vio_poses(provider, first_ns)
    window_end=float(config["start_s"])+float(config["duration_s"])
    finish = min((last_ns-first_ns)/1e9, window_end if control else max(window_end,times[-1]+.75))
    playback = np.arange(max(0,float(config["start_s"])),finish+1e-9,1/FPS)
    fig = plt.figure(figsize=(19.2,6) if compare else (13,5.4))
    image_axis = fig.add_axes([.005,.10,.305 if compare else .46,.77]);image_axis.axis("off")
    graphs = ([fig.add_axes([.345,.10,.295,.73],projection="3d"),fig.add_axes([.675,.10,.295,.73],projection="3d")]
              if compare else [fig.add_axes([.52,.10,.45,.73],projection="3d")])
    fig.text(.157 if compare else .23,.885,"Recording",ha="center",fontsize=12)
    if compare:
        fig.text(.49,.885,"Camera position",ha="center",fontsize=12,color=CAMERA_COLOUR)
    fig.text(.82 if compare else .74,.885,"Camera control" if control else "Object point with image correction" if corrected else "Object point followed with the wrist",ha="center",fontsize=12)
    artist = image_axis.imshow(first_image.to_numpy_array())
    dots = [image_axis.plot([],[],"o",color=c,ms=6,markeredgecolor="white",markeredgewidth=1.2)[0]
            for c in ((CAMERA_COLOUR,"black") if compare else ("black",))]
    title = fig.suptitle("",fontsize=12)
    caption = ("The bowl stays on the table. The graph preserves its measured position scatter. Orientation is unavailable." if control else
               "Black dot: estimated object point. Arrows: measured wrist directions. Turning assumes a fixed grip.")
    if config["recording"].startswith("grip_"):
        caption = "Gripping task: the grip can change. The black object point and turning assume a fixed relationship to the wrist."
    if corrected:
        caption = "Solid dot: tracked point with stereo support. Hollow dot: prediction. Arrows and turning describe the wrist."
    fig.text(.5,.028,caption,ha="center",fontsize=9)
    destination = directory/("comparison.mp4" if compare else "pose.mp4")
    temporary = destination.with_name(destination.stem+".partial.mp4")
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=FPS,bitrate=2200,extra_args=["-threads","2"])
    max_rgb_gap, projected = 0., 0
    with writer.saving(fig,str(temporary),dpi=100):
        for clock in playback:
            image, record = provider.get_image_data_by_time_ns(rgb,first_ns+int(clock*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
            pixels = image.to_numpy_array();artist.set_data(pixels)
            actual = (record.capture_timestamp_ns-first_ns)/1e9
            max_rgb_gap = max(max_rgb_gap,abs(actual-clock))
            index = int(np.argmin(abs(times-actual)))
            live = times[0]-1e-8 <= actual <= times[-1]+1e-8 and abs(times[index]-actual) <= .05
            if actual < times[0]:
                for graph in graphs:
                    draw_empty(graph,limits,AXIS_NAMES,"waiting for usable camera positions" if control else "waiting for the saved reference")
            else:
                methods = (camera,positions) if compare else (positions,)
                for k,(graph,points) in enumerate(zip(graphs,methods)):
                    available=live and np.isfinite(points[index]).all()
                    predicted=corrected and not (compare and k==0) and sources[index] not in ('image_track_stereo','initial_object_feature_stereo')
                    draw_method(graph,points,rotations,times,index,limits,available,camera=compare and k==0,control=control,predicted=predicted)
                    if live and not available:
                        graph.text2D(.5,.9,'Object position unavailable' if not (compare and k==0) else 'Camera position unavailable',transform=graph.transAxes,ha='center',fontsize=10)
            timing = f"{actual:.2f} s in recording"
            if live:
                timing += f"    {actual-times[0]:.2f} s since reference"
                if not control:
                    timing += f"    wrist-derived turn {angles[index]:.1f} degrees"
                if corrected:
                    timing += ('    object position unavailable' if sources[index]=='object_position_unavailable' else
                               '    wrist prediction; image correction unavailable' if sources[index]=='wrist_prediction_no_image_support' else
                               '    object point predicted' if sources[index] not in ('image_track_stereo','initial_object_feature_stereo') else
                               '    stereo-supported object point')
            else:
                timing += (("    camera positions not yet available" if control else "    before the held reference") if actual < times[0] else
                           ("    camera interval ended" if control else "    held interval ended") if actual > times[-1] else "    tracking sample unavailable")
            title.set_text(f"{label}    {timing}\nx is right at the window start, y is forward at the window start, z is up")
            head = vio_at_time(vt,vp,actual,.05,sessions)
            projection = np.linalg.inv(head[0]@device_from_rgb) if head is not None else None
            for dot,points in zip(dots, (camera_room,carried_room) if compare else (carried_room,)):
                dot.set_data([],[])
                if corrected and dot is dots[-1]:
                    predicted=sources[index] not in ('image_track_stereo','initial_object_feature_stereo')
                    dot.set_markerfacecolor('none' if predicted else 'black')
                    dot.set_markeredgecolor('black' if predicted else 'white')
                if not live or projection is None or not np.isfinite(points[index]).all():
                    continue
                point = projection @ np.r_[points[index],1]
                pixel = calibration.project(point[:3]) if point[2]>0 else None
                if pixel is not None:
                    u,v = np.asarray(pixel).reshape(2)
                    if 0<=u<pixels.shape[1] and 0<=v<pixels.shape[0]:
                        dot.set_data([u],[v]);projected+=1
            writer.grab_frame()
    plt.close(fig)
    temporary.replace(destination)
    report = {"video":destination.name,"frames":len(playback),"fps":FPS,"panels":len(graphs)+1,
              "pose_sha256":hashlib.sha256((directory/'pose.csv').read_bytes()).hexdigest(),
              "video_sha256":hashlib.sha256(destination.read_bytes()).hexdigest(),
              "max_rgb_time_gap_s":max_rgb_gap,"projected_dots":projected,
              "common_origin_room_m":origin.tolist(),"room_to_display_rotation":display.tolist(),
              "display_vio_time_gap_s":float(display_gap),"positions_smoothed":False,
              "pose_interval_s":[float(times[0]),float(times[-1])],"playback_interval_s":[float(playback[0]),float(playback[-1])],"arrows":"measured wrist axes at estimated object point",
              "angle":"unchanged turned_deg from pose.csv; fixed-grip estimate",
              "physical_accuracy":"unmeasured"}
    name = "comparison_render.json" if compare else "render.json"
    (directory/name).write_text(json.dumps(report,indent=2)+"\n")
    print(f"{label}: {destination.name}, {len(playback)} frames",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only",nargs="*",help="labels; default all configured runs")
    parser.add_argument("--compare",action="store_true",help="add a second graph for camera positions")
    parser.add_argument("--jobs",type=int,default=2,help="number of independent video processes; default 2")
    args = parser.parse_args()
    labels=list(dict.fromkeys(args.only or list(runs())))
    if args.jobs < 1:
        parser.error("jobs must be positive")
    for label in labels:
        if label not in runs():
            parser.error(f"unknown run: {label}")
    if args.jobs > 1 and len(labels) > 1:
        # Matplotlib stays in separate processes. Each process writes a different run.
        def one(label):
            options=["--compare"] if args.compare else []
            subprocess.run([sys.executable,str(Path(__file__).resolve()),label,"--jobs","1",*options],check=True)
        with ThreadPoolExecutor(max_workers=min(args.jobs,len(labels))) as pool:
            list(pool.map(one,labels))
    else:
        for label in labels:
            render(label,args.compare)
