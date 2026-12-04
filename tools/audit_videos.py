#!/usr/bin/env python3
"""Check every saved pose and video, then make pictures for a human review.

Outline departures identify moments to inspect. They do not measure physical
accuracy: masks can drift and the hand can hide the chosen object point.
This command never changes a position, orientation or video.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions

from compare_pose import LABEL_FONT, frame_panel, mask_path, outline_distance
from object_pose import read_vio_poses, vio_at_time
from project_paths import DIAGNOSTICS, REPO, run_dir, runs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intervals(rows, field):
    """Keep exact first and last sample times for each uninterrupted flag."""
    result, active = [], None
    for row in rows:
        if active is not None and (not row[field] or row['time_s']-active['to_s'] > .05):
            result.append(active)
            active = None
        if row[field]:
            if active is None:
                active = dict(from_s=row['time_s'], to_s=row['time_s'], samples=0)
            active['to_s'] = row['time_s']
            active['samples'] += 1
    if active is not None:
        result.append(active)
    return result


def video_check(directory, name, destination):
    """Decode the whole MP4, checking its count and sampling actual rendered frames."""
    movie = directory/name
    report_name = 'render.json' if name == 'pose.mp4' else 'comparison_render.json'
    info = json.loads((directory/report_name).read_text())
    if info.get('pose_sha256') and info['pose_sha256']!=digest(directory/'pose.csv'):
        raise ValueError(f'{movie}: video was rendered from another pose file')
    if info.get('video_sha256') and info['video_sha256']!=digest(movie):
        raise ValueError(f'{movie}: video bytes differ from the render record')
    decoder = imageio_ffmpeg.read_frames(str(movie), pix_fmt='rgb24')
    header = next(decoder)
    width, height = header['size']
    expected_size = (1300, 540) if name == 'pose.mp4' else (1920, 600)
    if (width, height) != expected_size or abs(header['fps']-info['fps']) > .001:
        raise ValueError(f'{movie}: unexpected dimensions or frame rate')
    selections = set(np.linspace(0, info['frames']-1, 12).round().astype(int))
    sheet = Image.new('RGB', (1500, 4*245), 'white')
    draw = ImageDraw.Draw(sheet)
    count = 0
    for index, pixels in enumerate(decoder):
        if index in selections:
            slot = sorted(selections).index(index)
            picture = Image.frombytes('RGB', (width, height), pixels)
            picture.thumbnail((500, 215))
            x, y = slot % 3 * 500, slot // 3 * 245
            sheet.paste(picture, (x, y+25))
            time = info['playback_interval_s'][0]+index/info['fps']
            draw.text((x+5, y+3), f'{time:.2f} s, rendered frame {index}', font=LABEL_FONT, fill='black')
        count += 1
    if count != info['frames']:
        raise ValueError(f'{movie}: decoded {count}, metadata says {info["frames"]}')
    sheet.save(destination/(Path(name).stem+'_video.jpg'), quality=92)
    return dict(file=str(movie.relative_to(REPO)), sha256=digest(movie), frames=count,
                width=width, height=height, fps=header['fps'], decoded=True)


def reference_context(provider,rgb,first,config,destination):
    """Show raw footage before the reference so a delayed pickup cannot go unnoticed."""
    last=provider.get_image_data_by_index(rgb,provider.get_num_data(rgb)-1)[1].capture_timestamp_ns
    finish=min((last-first)/1e9,float(config['pose_from_s'])+.5)
    sheet=Image.new('RGB',(1920,3*400),'white')
    for slot,time in enumerate(np.linspace(0,finish,12)):
        image,capture=provider.get_image_data_by_time_ns(rgb,first+round(float(time)*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
        picture=Image.fromarray(image.to_numpy_array());picture.thumbnail((480,355))
        x,y=slot%4*480,slot//4*400;sheet.paste(picture,(x,y+35))
        actual=(capture.capture_timestamp_ns-first)/1e9
        ImageDraw.Draw(sheet).text((x+5,y+5),f'{actual:.2f}s; raw frame, no markers',font=LABEL_FONT,fill='black')
    sheet.save(destination/'reference_context.jpg',quality=93)


def audit(label):
    config = runs()[label]
    directory = run_dir(label)
    destination = DIAGNOSTICS/'video_review'/label
    destination.mkdir(parents=True, exist_ok=True)
    summary = json.loads((directory/'summary.json').read_text())
    with (directory/'pose.csv').open() as stream:
        poses = list(csv.DictReader(stream))
    provider = data_provider.create_vrs_data_provider(str(REPO/'recordings'/summary['recording']))
    rgb = provider.get_stream_id_from_label('camera-rgb')
    first = provider.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    reference_context(provider,rgb,first,config,destination)
    calibration = provider.get_device_calibration().get_camera_calib('camera-rgb')
    mount = np.asarray(calibration.get_transform_device_camera().to_matrix()).reshape(4,4)
    times, heads, sessions = read_vio_poses(provider, first)
    mask_file = mask_path(label, config)
    masks = np.load(mask_file) if mask_file else None
    records = []
    for row in poses:
        time = float(row['time_s'])
        image, capture = provider.get_image_data_by_time_ns(rgb, first+round(time*1e9), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        actual = (capture.capture_timestamp_ns-first)/1e9
        pixels = image.to_numpy_array()
        height, width = pixels.shape[:2]
        head = vio_at_time(times, heads, actual, .05, sessions)
        transform = np.linalg.inv(head[0]@mount) if head is not None else None
        point = np.array([float(row[f'object_m{i}3'] or 'nan') for i in range(3)])
        object_available=bool(np.isfinite(point).all())
        q = transform@np.r_[point, 1] if transform is not None and object_available else None
        projected = calibration.project(q[:3]) if q is not None and q[2]>0 else None
        uv = np.asarray(projected).reshape(2) if projected is not None else None
        visible = bool(uv is not None and 0<=uv[0]<width and 0<=uv[1]<height)
        key = f'm{round((actual-float(config["start_s"]))*30):04d}'
        mask = np.unpackbits(masks[key])[:height*width].reshape(height,width).astype(np.uint8) if masks is not None and key in masks else None
        contours = []
        available = mask is not None and bool(mask.any())
        distance, inside = None, None
        if available:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
            distance, inside = outline_distance(filled, uv)
        records.append(dict(time_s=time, rgb_time_s=actual, rgb_gap_s=abs(time-actual),
            object_available=object_available,source=row['source'],
            dot_on_screen=visible, mask_available=available,
            outside_outline=bool(object_available and available and not inside), outline_distance_px=distance,
            camera_missing=not bool(row['stereo_x']), turned_deg=row['turned_deg'],
            tilt_deg=row['tilt_deg'], u=float(uv[0]) if uv is not None else None,
            v=float(uv[1]) if uv is not None else None))
    with (destination/'frames.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, records[0].keys())
        writer.writeheader(); writer.writerows(records)
    # Show the complete interval at regular times, with extra frames at the
    # largest outline departures. These pictures are evidence to inspect.
    uniform = set(np.linspace(0,len(records)-1,16).round().astype(int))
    worst = sorted(range(len(records)), key=lambda i: records[i]['outline_distance_px'] or 0, reverse=True)
    for index in worst:
        if len(uniform)>=20:
            break
        if all(abs(records[index]['time_s']-records[j]['time_s'])>.35 for j in uniform):
            uniform.add(index)
    sheet = Image.new('RGB', (2400, ((len(uniform)+3)//4)*590), 'white')
    for slot, index in enumerate(sorted(uniform)):
        row = records[index]
        image, _ = provider.get_image_data_by_time_ns(rgb, first+round(row['rgb_time_s']*1e9), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        pixels = image.to_numpy_array()
        key=f'm{round((row["rgb_time_s"]-float(config["start_s"]))*30):04d}'
        H,W=pixels.shape[:2]
        crop_mask=np.unpackbits(masks[key])[:H*W].reshape(H,W).astype(np.uint8) if masks is not None and key in masks else None
        predicted=row['source'] not in ('image_track_stereo','initial_object_feature_stereo','camera_position_only_control','fixed_wrist_offset_assumption')
        panel = frame_panel(label, row['rgb_time_s'], pixels, [], crop_mask,
                            np.array([row['u'],row['v']]) if row['u'] is not None else None, None,wrist_predicted=predicted)
        heading = ImageDraw.Draw(panel)
        heading.rectangle((0,0,600,34), fill='white')
        status='; position unavailable' if not row['object_available'] else '; predicted' if predicted else ''
        heading.text((8,8), f'{label}: {row["rgb_time_s"]:.2f} s{status}', font=LABEL_FONT, fill='black')
        # This review deliberately shows raw footage and the saved object dot,
        # without treating a possibly wrong segmentation as ground truth.
        sheet.paste(panel, (slot%4*600, slot//4*590))
    if masks is not None:masks.close()
    sheet.save(destination/'object_dot.jpg', quality=92)
    videos = [video_check(directory, 'pose.mp4', destination)]
    if (directory/'comparison.mp4').exists():
        videos.append(video_check(directory, 'comparison.mp4', destination))
    result = dict(label=label, mode=summary['mode'], pose_sha256=digest(directory/'pose.csv'),
        rows=len(records), interval_s=[records[0]['time_s'],records[-1]['time_s']],
        max_rgb_gap_s=max(r['rgb_gap_s'] for r in records),
        unavailable_camera_intervals=intervals(records,'camera_missing'),
        outline_review_intervals=intervals(records,'outside_outline'),
        off_screen_samples=sum(r['object_available'] and not r['dot_on_screen'] for r in records),
        unavailable_object_samples=sum(not r['object_available'] for r in records),
        videos=videos, physical_accuracy='not independently measured',
        visual_review='Inspect object_dot.jpg and the rendered-video sheets; automatic flags do not establish correctness.')
    (destination/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'{label}: {len(records)} pose samples, {len(videos)} complete videos checked',flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('only', nargs='*', help='run labels, default all thirteen')
    args = parser.parse_args()
    labels = args.only or list(runs())
    if set(labels)-set(runs()):
        parser.error('unknown run label')
    for label in labels:
        audit(label)
    write_report()


def write_report():
    """Combine machine checks with explicitly recorded, source-bound visual notes."""
    note_file = REPO/'tools/video_review.csv'
    notes = {}
    if note_file.exists():
        with note_file.open() as stream:
            notes = {row['label']: row for row in csv.DictReader(stream)}
    lines = ['# Video review', '',
        '[Start here](../../../README.md) | [How to read the outputs](../../../docs/running.md#read-the-pictures) | [Current status](../../../docs/status.md)\n\nThis is the generated evidence report for the saved videos. `python tools/audit_videos.py` checks every saved pose row and reads every video frame. A pose row is one saved result at a particular time. The human notes below describe selected pictures inspected in time order. Reading all frames checks the video file; looking at selected pictures is a separate visual review.', '',
        'The black dot shows the estimated object point. In corrected runs, a solid dot has visible-feature and accepted depth support. A hollow dot uses prediction. If an image update fails, the wrist carries the last accepted point and the video labels that prediction. A missing wrist or glasses reading can still leave a gap. Rotation is estimated from the wrist. These checks do not measure the exact physical position or angle.', '',
        '| Run | Saved pose rows | Videos fully read | Visual review | Inspected times in recording (s) |',
        '| --- | --- | --- | --- | --- |']
    details = []
    for label in runs():
        directory = DIAGNOSTICS/'video_review'/label
        path = directory/'audit.json'
        if not path.exists():
            lines.append(f'| {label} | unavailable | not checked | review incomplete | |')
            continue
        report = json.loads(path.read_text())
        if report['pose_sha256'] != digest(run_dir(label)/'pose.csv'):
            lines.append(f'| {label} | changed | not current | audit needs rerunning | |')
            continue
        stale=False
        for movie in report['videos']:
            file=REPO/movie['file']
            if not file.exists() or movie['sha256'] != digest(file):stale=True
        if stale:
            lines.append(f'| {label} | {report["rows"]} | changed | video audit needs rerunning | |')
            continue
        note = notes.get(label)
        current = note is not None and note['pose_sha256'] == report['pose_sha256']
        state = note['finding'] if current else 'visual review needed'
        evidence = note['evidence_times_s'] if current else ''
        lines.append(f'| {label} | {report["rows"]} | {len(report["videos"])} | {state} | {evidence} |')
        relative = label
        details.extend(['', f'## {label}', '',
            note['observation'] if current else 'No visual note matches the current pose file.', '',
            f'[Real pictures with the saved dot]({relative}/object_dot.jpg), [pictures from the final video]({relative}/pose_video.jpg) and [checks at each saved time]({relative}/frames.csv).'])
        details.append(f'[Pictures before the chosen starting time]({relative}/reference_context.jpg).')
        if len(report['videos'])>1:
            details.append(f'[Internal comparison-video frames]({relative}/comparison_video.jpg).')
        missing = report['unavailable_camera_intervals']
        if missing:
            spans = ', '.join(f'{p["from_s"]:.2f} to {p["to_s"]:.2f} s ({p["samples"]} samples)' for p in missing)
            details.append(f'The earlier camera-position table has no observation at these times: {spans}. The final position may still use wrist prediction.')
    lines.extend(details)
    lines.extend(['', '## Understand the checks', '',
        'The checks mark missing camera positions, dots projected outside the picture and dots outside the saved object outline. These are reasons to inspect the real frame. An outline can be wrong and a hand can hide the object point. A dot inside the outline does not prove that its depth is correct.', '',
        'The audit reads the saved results and leaves the poses and videos unchanged. It does not move the dot or reset the ending angle. Its report uses review notes from `tools/video_review.csv`. A note is current only when it matches the reviewed pose file. The report can find problems to inspect, but it cannot separate all causes of error or prove physical accuracy.', ''])
    (DIAGNOSTICS/'video_review/README.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
