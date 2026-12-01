#!/usr/bin/env python3
"""Track candidate object-image details independently of wrist rotation.

This stage records image observations and visibility. It does not invent depth,
replace an SE(3) pose or interpret image motion as physical object rotation.
The pinned public CoTracker model is loaded through PyTorch's model hub.
"""
import argparse
import csv
import hashlib
import json
import tempfile
import shutil
from pathlib import Path
import cv2
import numpy as np
import torch
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
from project_paths import REPO, DIAGNOSTICS, runs, run_dir,file_sha256,mask_path

MODEL_REVISION='82e02e8029753ad4ef13cf06be7f4fc5facdda4d'
FEATURE_SEED_VERSION=2
MODEL_WEIGHT_SHA256='205d34789f19699d64b22cf93f9b697f15f28d4025240e31532e504109837218'


def material_queries(image, mask, spoon=False, dense=False):
    """Seed actual object material, adding spaced surface points for a dense trial."""
    feature_mask=mask.copy()
    if spoon:
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
        red=(((hsv[:,:,0]<12)|(hsv[:,:,0]>170))&(hsv[:,:,1]>95)&(hsv[:,:,2]>65))
        if dense:
            rgb=image.astype(float)
            red&=(rgb[:,:,0]>1.6*rgb[:,:,1])&(rgb[:,:,0]>1.4*rgb[:,:,2])
        feature_mask*=red.astype(np.uint8)
    features=cv2.goodFeaturesToTrack(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),maxCorners=64 if dense else 24,
        qualityLevel=.005,minDistance=3 if dense else 4,mask=feature_mask*255)
    points=[] if features is None else list(features[:,0])
    if dense:
        # Maximise spacing over the visible material. Textureless surface queries
        # are still model estimates and must pass later object-evidence checks.
        interior=cv2.distanceTransform(feature_mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        yy,xx=np.nonzero(interior>=1.5)
        available=np.c_[xx,yy].astype(np.float32)
        if len(available):
            distance=np.full(len(available),np.inf)
            for point in points:distance=np.minimum(distance,np.linalg.norm(available-point,axis=1))
            while len(points)<64:
                j=int(np.argmax(distance))
                if distance[j]<3.:break
                point=available[j].copy();points.append(point)
                distance=np.minimum(distance,np.linalg.norm(available-point,axis=1))
    return np.asarray(points,dtype=np.float32).reshape(-1,2)


def seed_frames(label):
    """Derive initialisation from production code without overwriting the final pose."""
    from object_pose import build_run,read_vio_poses,vio_at_time
    with tempfile.TemporaryDirectory() as scratch:
        summary=build_run(label,Path(scratch),overwrite=True,image_correction=False)
        path=Path(scratch)/'pose.csv'
        seed_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        poses=list(csv.DictReader(path.open()))
    provider=data_provider.create_vrs_data_provider(str(REPO/'recordings'/summary['recording']))
    rgb=provider.get_stream_id_from_label('camera-rgb')
    first=provider.get_image_data_by_index(rgb,0)[1].capture_timestamp_ns
    cal=provider.get_device_calibration().get_camera_calib('camera-rgb')
    mount=np.asarray(cal.get_transform_device_camera().to_matrix()).reshape(4,4)
    times,heads,sessions=read_vio_poses(provider,first)
    rows=[]
    for row in poses:
        time=float(row['time_s']);head=vio_at_time(times,heads,time,.05,sessions)
        p=np.array([float(row[f'object_m{i}3']) for i in range(3)])
        q=np.linalg.inv(head[0]@mount)@np.r_[p,1.]
        uv=cal.project(q[:3]) if q[2]>0 else None
        rows.append(dict(time_s=time,u=float(uv[0]) if uv is not None else '',v=float(uv[1]) if uv is not None else ''))
    return summary,rows,seed_hash


def export_tracks(label,source,result,seed):
    """Promote matching model inputs as reproducible tracking inputs, not final poses."""
    summary,rows,seed_hash=seed
    source=Path(source)
    if (result['seed_pose_sha256']!=seed_hash or
            result['model_revision']!=MODEL_REVISION or result['weights_sha256']!=MODEL_WEIGHT_SHA256):
        raise ValueError(f'{label}: saved image tracks belong to another initialisation')
    track_file=source/'tracks.npz'
    with np.load(track_file) as data:
        candidate_tracks=int(data['tracks'].shape[1])
        if not np.allclose(data['times'],[r['time_s'] for r in rows],atol=1e-9,rtol=0):
            raise ValueError('tracked frame times differ from current raw inputs')
    directory=run_dir(label);destination=directory/'object_tracks.npz'
    temporary=destination.with_name('object_tracks.partial.npz')
    shutil.copyfile(track_file,temporary);temporary.replace(destination)
    stat=(REPO/'recordings'/summary['recording']).stat()
    metadata=dict(result,seed_pose_sha256=seed_hash,
        recording_size_mtime_ns=[stat.st_size,stat.st_mtime_ns],
        recording_sha256=file_sha256(REPO/'recordings'/summary['recording']),
        masks_sha256=hashlib.sha256(mask_path(label,runs()[label]).read_bytes()).hexdigest(),
        tracks_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        interpretation='Object image observations and occluded predictions. Visibility is kept separately; stereo support is checked by the pose stage.')
    metadata.pop('pose_sha256',None)
    metadata.pop('visible_samples',None)
    metadata['candidate_tracks']=candidate_tracks
    record=directory/'tracking.partial.json'
    record.write_text(json.dumps(metadata,indent=2)+'\n')
    record.replace(directory/'tracking.json')
    print(f'{label}: exported checked image tracks',flush=True)


def review(label):
    """Show both visible tracks and occluded predictions from the saved model output."""
    from PIL import Image,ImageDraw,ImageFont
    from matplotlib import font_manager
    LABEL_FONT=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),18)
    destination=DIAGNOSTICS/'object_tracking'/label
    destination.mkdir(parents=True,exist_ok=True)
    canonical=run_dir(label)
    meta=json.loads((canonical/'tracking.json').read_text())
    data=np.load(canonical/'object_tracks.npz')
    tracks=data['tracks'];visibility=data['visible'];times=data['times']
    summary=json.loads((run_dir(label)/'summary.json').read_text())
    selected=summary.get('object_track_selection',{}).get('index',0) if summary.get('image_tracking_sha256')==meta.get('tracks_sha256') else 0
    provider=data_provider.create_vrs_data_provider(str(REPO/'recordings'/summary['recording']))
    rgb=provider.get_stream_id_from_label('camera-rgb')
    first=provider.get_image_data_by_index(rgb,0)[1].capture_timestamp_ns
    x0,y0,x1,y1=meta['crop_xyxy']
    sheet=Image.new('RGB',(1920,1600),'white')
    for slot,index in enumerate(np.linspace(0,len(times)-1,16).round().astype(int)):
        image,_=provider.get_image_data_by_time_ns(rgb,first+round(times[index]*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
        picture=cv2.resize(image.to_numpy_array()[y0:y1,x0:x1],(512,384))
        xy=np.rint([(tracks[index,selected,0]-x0)*512/(x1-x0),(tracks[index,selected,1]-y0)*384/(y1-y0)]).astype(int)
        cv2.circle(picture,tuple(xy),7,(255,255,255),-1)
        cv2.circle(picture,tuple(xy),4,(0,0,0) if visibility[index,selected] else (0,100,255),-1)
        panel=Image.fromarray(picture);panel.thumbnail((480,355))
        x,y=slot%4*480,slot//4*400;sheet.paste(panel,(x,y+35))
        status='visible' if visibility[index,selected] else 'occluded prediction'
        ImageDraw.Draw(sheet).text((x+4,y+5),f'{times[index]:.2f}s; {status}',font=LABEL_FONT,fill='black')
    sheet.save(destination/'review.jpg',quality=93)


def track(label,device,force=False,dense=False):
    directory=run_dir(label);config=runs()[label]
    dense=dense or config.get('feature_seed')=='material_grid'
    seed_version=3 if dense else FEATURE_SEED_VERSION
    summary,rows,pose_hash=seed_frames(label)
    if summary['mode']!='wrist_offset':return
    manifest=directory/'tracking.json';saved=directory/'object_tracks.npz'
    if not force and manifest.exists() and saved.exists():
        old=json.loads(manifest.read_text());stat=(REPO/'recordings'/summary['recording']).stat()
        if (old.get('seed_pose_sha256')==pose_hash and old.get('model_revision')==MODEL_REVISION
                and old.get('feature_seed_version')==seed_version
                and old.get('recording_sha256')==file_sha256(REPO/'recordings'/summary['recording'])
                and old.get('weights_sha256')==MODEL_WEIGHT_SHA256
                and old.get('masks_sha256')==hashlib.sha256(mask_path(label,config).read_bytes()).hexdigest()
                and old.get('tracks_sha256')==hashlib.sha256(saved.read_bytes()).hexdigest()):
            print(f'{label}: checked tracking inputs reused',flush=True)
            if 'pose_sha256' in old or 'visible_samples' in old or 'candidate_tracks' not in old:
                old.pop('pose_sha256',None);old.pop('visible_samples',None)
                with np.load(saved) as data:old['candidate_tracks']=int(data['tracks'].shape[1])
                temporary=directory/'tracking.partial.json'
                temporary.write_text(json.dumps(old,indent=2)+'\n');temporary.replace(manifest)
            return
    provider=data_provider.create_vrs_data_provider(str(REPO/'recordings'/summary['recording']))
    rgb=provider.get_stream_id_from_label('camera-rgb')
    first=provider.get_image_data_by_index(rgb,0)[1].capture_timestamp_ns
    masks=np.load(mask_path(label,config))
    initial_image=provider.get_image_data_by_index(rgb,0)[0].to_numpy_array()
    H,W=initial_image.shape[:2]
    # Use a fixed crop covering the saved masks and predictions throughout the
    # interval. This improves image detail without making per-frame dot edits.
    xs=[float(r['u']) for r in rows if r['u']];ys=[float(r['v']) for r in rows if r['v']]
    for row in rows:
        key=f'm{round((float(row["time_s"])-float(config["start_s"]))*30):04d}'
        if key in masks:
            m=np.unpackbits(masks[key])[:H*W].reshape(H,W)
            yy,xx=np.nonzero(m)
            if len(xx):xs.extend([int(xx.min()),int(xx.max())]);ys.extend([int(yy.min()),int(yy.max())])
    x0=max(0,int(min(xs))-100);x1=min(W,int(max(xs))+101)
    y0=max(0,int(min(ys))-100);y1=min(H,int(max(ys))+101)
    size=(512,384)
    frames=[]
    for row in rows:
        image,_=provider.get_image_data_by_time_ns(rgb,first+round(float(row['time_s'])*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
        frames.append(cv2.resize(image.to_numpy_array()[y0:y1,x0:x1],size))
    key=f'm{round((float(rows[0]["time_s"])-float(config["start_s"]))*30):04d}'
    mask=np.unpackbits(masks[key])[:H*W].reshape(H,W).astype(np.uint8)
    mask=cv2.resize(mask[y0:y1,x0:x1],size,interpolation=cv2.INTER_NEAREST)
    material='object mask'
    spoon=config['recording'].startswith(('scoop_','grip_'))
    if spoon:
        material='red spoon material within initial SAM mask; cereal pixels excluded'
    features=material_queries(frames[0],mask,spoon,dense)
    initial=np.array([(float(rows[0]['u'])-x0)*512/(x1-x0),
                      (float(rows[0]['v'])-y0)*384/(y1-y0)],dtype=np.float32)
    points=np.vstack([initial,features])
    queries=torch.tensor(np.column_stack([np.zeros(len(points)),points]),dtype=torch.float32,device=device)[None]
    model=torch.hub.load(f'facebookresearch/co-tracker:{MODEL_REVISION}', 'cotracker3_online',trust_repo=True).to(device)
    weights=Path(torch.hub.get_dir())/'checkpoints/scaled_online.pth'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=MODEL_WEIGHT_SHA256:
        raise ValueError('CoTracker weights differ from the pinned model checksum')
    def chunk(start):
        chosen=[frames[min(i,len(frames)-1)] for i in range(start,start+16)]
        return torch.as_tensor(np.stack(chosen),device=device).float().permute(0,3,1,2)[None]
    with torch.inference_mode():
        model(chunk(0),is_first_step=True,queries=queries,add_support_grid=True)
        for start in range(0,max(1,len(frames)-8),8):
            tracks,visibility=model(chunk(start),add_support_grid=True)
            if start%80==0:print(f'{label}: model through frame {min(start+16,len(frames))}/{len(frames)}',flush=True)
    tracks=tracks[0,:len(frames)].cpu().numpy();visibility=visibility[0,:len(frames)].cpu().numpy()
    tracks[:,:,0]=tracks[:,:,0]*(x1-x0)/512+x0
    tracks[:,:,1]=tracks[:,:,1]*(y1-y0)/384+y0
    result=dict(label=label,samples=len(rows),
                model_revision=MODEL_REVISION,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                seed_pose_sha256=pose_hash,crop_xyxy=[x0,y0,x1,y1],device=device,
                feature_seed_version=seed_version,feature_material=material,
                interpretation='Image observations only. Not promoted to final pose outputs until validated with depth.')
    with tempfile.TemporaryDirectory() as scratch:
        np.savez_compressed(Path(scratch)/'tracks.npz',times=np.array([float(r['time_s']) for r in rows]),tracks=tracks,visible=visibility)
        export_tracks(label,Path(scratch),result,(summary,rows,pose_hash))
    print(result,flush=True)
    del model
    if device=='mps':torch.mps.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('only',nargs='*')
    parser.add_argument('--device',default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--review',action='store_true',help='redraw saved tracks without running the model')
    parser.add_argument('--force',action='store_true',help='rerun model inference even when checked tracks exist')
    parser.add_argument('--dense',action='store_true',help='test spaced object-material queries; save a backup before replacing tracks')
    args=parser.parse_args()
    for label in args.only or [k for k,v in runs().items() if v.get('tracking_mode')=='object_image_stereo']:
        review(label) if args.review else track(label,args.device,args.force,args.dense)
