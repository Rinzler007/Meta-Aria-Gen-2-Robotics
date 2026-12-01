#!/usr/bin/env python3
"""Compare camera and wrist-offset positions at the same saved video times.

The camera columns in pose.csv re-express the original stereo device points with
shared timing. The visible-outline check uses saved SAM masks as a diagnostic.
It measures image consistency, rather than independent 3D position accuracy.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain,TimeQueryOptions
from project_paths import REPO,SUMMARIES,run_dir,runs,mask_path
from object_pose import read_vio_poses,vio_at_time


LABEL_FONT=ImageFont.truetype(font_manager.findfont("DejaVu Sans"),18)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()



def outline_distance(mask,uv):
    """Measure image-plane distance to the filled visible outline in native pixels."""
    if uv is None:
        return None,False
    u,v=np.rint(uv).astype(int)
    H,W=mask.shape
    if not (0<=u<W and 0<=v<H):
        return None,False
    if mask[v,u]:
        return 0.,True
    distance=cv2.distanceTransform(1-mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return float(distance[v,u]),False


def frame_panel(label,time,pixels,contours,mask,wrist_uv,camera_uv,wrist_predicted=False):
    """Show a real frame even when this time has no usable SAM mask."""
    shown=pixels.copy();H,W=shown.shape[:2]
    if contours:
        cv2.drawContours(shown,contours,-1,(20,190,30),3)
    for uv,colour,predicted in [(camera_uv,(255,130,20),False),(wrist_uv,(0,0,0),wrist_predicted)]:
        if uv is not None and np.isfinite(uv).all():
            u,v=np.rint(uv).astype(int)
            cv2.circle(shown,(u,v),13,(255,255,255),-1)
            cv2.circle(shown,(u,v),10,colour,3 if predicted else -1)
    if mask is not None and mask.any():
        ys,xs=np.nonzero(mask);centre=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2])
        span=max(750,min(max(H,W),float(max(np.ptp(xs),np.ptp(ys)))+360))
        x0=int(max(0,min(W-span,centre[0]-span/2)));y0=int(max(0,min(H-span,centre[1]-span/2)))
        shown=shown[y0:int(min(H,y0+span)),x0:int(min(W,x0+span))]
    picture=Image.fromarray(shown);picture.thumbnail((600,550))
    panel=Image.new('RGB',(600,590),'white');panel.paste(picture,((600-picture.width)//2,35))
    title=f'{label}: {time:.2f} s in recording'
    if mask is None:title+='; mask unavailable'
    ImageDraw.Draw(panel).text((8,8),title,fill='black',font=LABEL_FONT)
    return panel


def compare(label,images=True):
    """Compare saved estimates without moving either method's point to an outline."""
    config=runs()[label];directory=run_dir(label)
    metadata=json.loads((directory/'summary.json').read_text())
    with (directory/'pose.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    if metadata['mode']!='wrist_offset':
        return None
    source=mask_path(label,config)
    if source is None:
        raise FileNotFoundError(f'{label}: matching SAM masks are required for the visible-outline check; rerun the camera stage')
    masks=np.load(source)
    provider=data_provider.create_vrs_data_provider(str(REPO/'recordings'/metadata['recording']))
    rgb=provider.get_stream_id_from_label('camera-rgb')
    first=provider.get_image_data_by_index(rgb,0)[1].capture_timestamp_ns
    calibration=provider.get_device_calibration().get_camera_calib('camera-rgb')
    mount=np.asarray(calibration.get_transform_device_camera().to_matrix()).reshape(4,4)
    vt,poses,sessions=read_vio_poses(provider,first)
    counts=dict(mask_frames=0,common_frames=0,camera_available=0,camera_inside_common=0,
                wrist_inside_common=0,wrist_inside_all=0,wrist_unprojectable=0)
    distances=[];candidates=[]
    choices=set(np.linspace(0,len(rows)-1,6).round().astype(int))
    for index,row in enumerate(rows):
        time=float(row['time_s'])
        image,record=provider.get_image_data_by_time_ns(rgb,first+int(time*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
        actual=(record.capture_timestamp_ns-first)/1e9
        pixels=image.to_numpy_array();H,W=pixels.shape[:2]
        head=vio_at_time(vt,poses,actual,.05,sessions)
        transform=np.linalg.inv(head[0]@mount) if head is not None else None
        def project(point):
            if transform is None or not np.isfinite(point).all():
                return None
            q=transform@np.r_[point,1.]
            uv=calibration.project(q[:3]) if q[2]>0 else None
            return np.asarray(uv).reshape(2) if uv is not None else None
        wrist_point=np.array([float(row[f'object_m{i}3'] or 'nan') for i in range(3)])
        camera_point=np.array([float(row[f'stereo_{a}'] or 'nan') for a in 'xyz'])
        wrist_uv,camera_uv=project(wrist_point),project(camera_point)
        available=bool(np.isfinite(camera_point).all())
        counts['camera_available']+=int(available)
        key=f"m{int(round((actual-float(config['start_s']))*30)):04d}"
        if key not in masks:
            if images and index in choices:
                candidates.append(frame_panel(label,actual,pixels,[],None,wrist_uv,camera_uv))
            continue
        mask=np.unpackbits(masks[key])[:H*W].reshape(H,W).astype(np.uint8)
        if not mask.any():
            if images and index in choices:
                candidates.append(frame_panel(label,actual,pixels,[],None,wrist_uv,camera_uv))
            continue
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        filled=np.zeros_like(mask);cv2.drawContours(filled,contours,-1,1,cv2.FILLED)
        wd,wi=outline_distance(filled,wrist_uv);cd,ci=outline_distance(filled,camera_uv)
        counts['mask_frames']+=1;counts['wrist_inside_all']+=int(wi)
        counts['wrist_unprojectable']+=int(wrist_uv is None)
        if available and np.isfinite(wrist_point).all():
            counts['common_frames']+=1
            counts['camera_inside_common']+=int(ci);counts['wrist_inside_common']+=int(wi)
            if wd is not None:
                distances.append(wd)
        if images and index in choices:
            candidates.append(frame_panel(label,actual,pixels,contours,filled,wrist_uv,camera_uv))
    masks.close()
    if counts['common_frames']==0:
        raise ValueError(f'{label}: no common frames with a usable outline')
    percent=lambda count,total:round(100*count/total,2) if total else None
    camera_support=percent(counts['camera_inside_common'],counts['common_frames'])
    wrist_support=percent(counts['wrist_inside_common'],counts['common_frames'])
    result=dict(label=label,from_s=float(rows[0]['time_s']),to_s=float(rows[-1]['time_s']),
        pose_rows=len(rows),camera_available_pct=percent(counts['camera_available'],len(rows)),
        common_outline_frames=counts['common_frames'],camera_inside_outline_pct=camera_support,
        wrist_inside_outline_pct=wrist_support,
        wrist_outline_distance_p95_px=round(float(np.percentile(distances,95)),3) if distances else None,
        median_position_disagreement_cm=metadata['median_disagreement_cm'],
        interpretation='visible-outline consistency only; physical accuracy unmeasured')
    report=dict(**result,counts=counts,pose_sha256=sha256(directory/'pose.csv'),
        camera_input_sha256=sha256(directory/'trajectory.csv'),mask_cache=str(source.relative_to(REPO)),
        mask_sha256=sha256(source),
        comparison_rule='Both methods use the same frame times and shared VIO evaluation. Compare outline support only on frames where both position methods are available.',
        limitations=['The camera method uses these masks, so this is not independent validation.',
            'The mask can drift onto a different object or exclude an occluded part. A valid fixed object point can be hidden by a hand.',
            'Being inside an outline does not establish correct depth, a correct material point or physical rotation.'])
    (directory/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    if images:
        sheet=Image.new('RGB',(1800,1230),'white')
        ImageDraw.Draw(sheet).text((8,5),'Orange: repeated camera estimate. Black: current object-point estimate. Green: saved SAM outline.',fill='black',font=LABEL_FONT)
        for i,panel in enumerate(candidates):sheet.paste(panel,((i%3)*600,30+(i//3)*590))
        sheet.save(directory/'comparison.png')
    print(f"{label}: camera {camera_support}% / wrist {wrist_support}% inside the outline on {counts['common_frames']} common frames",flush=True)
    return result


def save_summary():
    """Write the shared comparison table and its plain-English reading guide."""
    results=[]
    for label,config in runs().items():
        path=run_dir(label)/'comparison.json'
        if config['pose_mode']=='wrist_offset' and path.is_file():
            report=json.loads(path.read_text())
            if report['pose_sha256']!=sha256(run_dir(label)/'pose.csv'):
                raise ValueError(f'{label}: comparison is stale; regenerate it before making the project summary')
            results.append({key:report[key] for key in ['label','from_s','to_s','pose_rows','camera_available_pct','common_outline_frames','camera_inside_outline_pct','wrist_inside_outline_pct','wrist_outline_distance_p95_px','median_position_disagreement_cm','interpretation']})
    SUMMARIES.mkdir(parents=True,exist_ok=True)
    with (SUMMARIES/'method_comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,results[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(results)
    lines=['# Comparing camera observations and final object estimates','',
        'This report is generated by `python tools/compare_pose.py`. Every value comes from saved pose files, raw recordings and the recorded mask cache. The pictures use projected estimates without moving either point to an outline.','',
        '## What was compared','',
        'The camera method calculates a new representative surface position at each time. The final estimate uses the wrist predictor, with object-image corrections in configured runs. Both use the corrected common timing and head compensation. Corrected runs can select a different material point from the earlier surface average. This compares the two position methods rather than replaying old timing defects. Original source measurements remain in trajectory.csv.','',
        '## How to read the numbers','',
        'Camera availability says how often a nearby camera estimate exists during the saved wrist interval. Outline support says how often the projected dot falls within the saved visible outline. The two outline percentages use only frames where both estimates exist. Higher support means better agreement with this image outline.','',
        'The camera method already uses the object mask, so this test favours its observed surface points. The mask can also drift onto a different object and a fixed point can be hidden by the hand or cereal. These percentages are a visual screening check and are not position accuracy, depth accuracy or rotation accuracy.','',
        '| Run | Camera available | Camera dot inside outline | Final dot inside outline | Video | Pictures |',
        '| --- | --- | --- | --- | --- | --- |']
    for r in results:
        rel='../'+str(run_dir(r['label']).relative_to(REPO))
        lines.append(f"| {r['label']} | {r['camera_available_pct']:.1f}% | {r['camera_inside_outline_pct']:.1f}% | {r['wrist_inside_outline_pct']:.1f}% | [comparison]({rel}/comparison.mp4) | [frames]({rel}/comparison.png) |")
    lines += ['','## What each method adds','',
        'The final method retains a wrist prediction and can update its position using object-image evidence in configured runs. Its source fields distinguish supported positions, predictions and unavailable samples. Wrist-only runs still require the object to remain fixed in the hand. The camera method follows the visible object surface and can follow it before grasp and after release, but its representative point changes with the view and missing depth leaves a gap.','',
        'The comparison videos show the recording and two graphs with the same axes, scale and timing. Both graphs draw wrist-derived arrows. The displayed turning angle uses the corrected wrist reference and is not a separately measured object rotation.','',
        'Residual drift on a spoon is not repaired by clamping the dot to its outline or by choosing a reference to make the ending angle zero. Use the image checks alongside the video and the assumptions in each summary.json.','']
    (REPO/'docs/comparison.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('only',nargs='*',help='labels; default all held-object runs')
    p.add_argument('--no-images',action='store_true',help='write numerical reports without contact sheets')
    args=p.parse_args();labels=args.only or [label for label,c in runs().items() if c['pose_mode']=='wrist_offset']
    unknown=set(labels)-set(runs())
    if unknown:p.error(f'unknown labels: {sorted(unknown)}')
    for label in labels:compare(label,not args.no_images)
    save_summary()


if __name__=='__main__':main()
