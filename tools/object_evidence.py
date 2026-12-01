#!/usr/bin/env python3
"""Test what several object details can establish in the existing recordings.

Short image recoveries remain predictions. Rotation is an optional experiment:
stereo builds a small reference shape and PnP follows that shape in the images.
The command writes diagnostics, never replaces a final object rotation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def red_material_visible(image,pixels,radius=4):
    """Check whether a small patch still contains the red spoon material."""
    height,width=image.shape[:2];result=[]
    for uv in pixels:
        if not np.isfinite(uv).all():result.append(False);continue
        x,y=np.rint(uv).astype(int)
        if not (0<=x<width and 0<=y<height):result.append(False);continue
        patch=image[max(0,y-radius):min(height,y+radius+1),max(0,x-radius):min(width,x+radius+1)]
        hsv=cv2.cvtColor(patch,cv2.COLOR_RGB2HSV);rgb=patch.astype(float)
        red=(((hsv[:,:,0]<12)|(hsv[:,:,0]>170))&(hsv[:,:,1]>95)&(hsv[:,:,2]>65)
             &(rgb[:,:,0]>1.6*rgb[:,:,1])&(rgb[:,:,0]>1.4*rgb[:,:,2]))
        result.append(bool(red.mean()>=.20))
    return np.array(result,bool)


def material_visibility(tracks,visible,image_at):
    """Downgrade a model visibility claim when the spoon material is covered.

    A red patch never upgrades an invisible model point. This cannot establish
    which particular red surface was seen and remains an additional check.
    """
    checked=visible.copy()
    for k in range(len(tracks)):
        if checked[k].any():checked[k]&=red_material_visible(image_at(k),tracks[k])
    return checked


def feature_candidates(tracks, visible, times, masks, config, image, area, reference=0):
    """Keep material features with consistent object-mask support across the clip."""
    from refine_object_pose import object_outlines
    height,width=image.shape[:2]
    key=f'm{round((float(times[reference])-float(config["start_s"]))*30):04d}'
    material=np.unpackbits(masks[key])[:height*width].reshape(height,width).astype(np.uint8)
    spoon=config['recording'].startswith(('scoop_','grip_'))
    if spoon:
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);rgb=image.astype(float)
        material*=(((hsv[:,:,0]<12)|(hsv[:,:,0]>170))&(hsv[:,:,1]>95)&(hsv[:,:,2]>65)
                    &(rgb[:,:,0]>1.6*rgb[:,:,1])&(rgb[:,:,0]>1.4*rgb[:,:,2])).astype(np.uint8)
    candidates=[]
    for j,uv in enumerate(tracks[reference]):
        if not np.isfinite(uv).all():continue
        x,y=np.rint(uv).astype(int)
        if 0<=x<width and 0<=y<height and material[y,x] and visible[reference,j]:candidates.append(j)
    supported=np.zeros(tracks.shape[1],int);eligible=0
    for k,time in enumerate(times):
        key=f'm{round((float(time)-float(config["start_s"]))*30):04d}'
        if key not in masks:continue
        mask=np.unpackbits(masks[key])[:height*width].reshape(height,width).astype(np.uint8)
        contours=object_outlines(mask,area,spoon)
        if not contours:continue
        eligible+=1
        for j in candidates:
            uv=tracks[k,j]
            if np.isfinite(uv).all():supported[j]+=any(cv2.pointPolygonTest(c,tuple(map(float,uv)),True)>=-3 for c in contours)
    return np.array([j for j in candidates if eligible and supported[j]>=.9*eligible],dtype=int)


def spread(points):
    """Return the smaller image spread; points on one line cannot fix a 2D map."""
    points=np.asarray(points,float)
    if len(points)<3 or not np.isfinite(points).all():return 0.
    return float(np.linalg.svd(points-points.mean(0),compute_uv=False)[1]/np.sqrt(len(points)))


def recover_image_point(before, now, anchor, max_error_px=2., min_points=6):
    """Predict the same hidden point from nearby visible object details.

    A local affine map is allowed only with enough well-spread neighbours,
    held-out agreement and no large extrapolation. It cannot measure visibility.
    """
    before=np.asarray(before,float);now=np.asarray(now,float);anchor=np.asarray(anchor,float)
    if (before.shape!=now.shape or before.ndim!=2 or before.shape[1]!=2 or
            len(before)<min_points or not np.isfinite(np.r_[before.ravel(),now.ravel(),anchor]).all()):return None
    if spread(before)<2. or spread(now)<2.:return None
    # Keep the anchor near the measured neighbourhood instead of extending a
    # handle motion across a whole object face.
    if np.min(np.linalg.norm(before-anchor,axis=1))>35.:return None
    hull=cv2.convexHull(before.astype(np.float32))
    if cv2.pointPolygonTest(hull,tuple(map(float,anchor)),True)<-8.:return None
    cv2.setRNGSeed(0)
    affine,inliers=cv2.estimateAffine2D(before,now,method=cv2.RANSAC,
        ransacReprojThreshold=max_error_px,maxIters=500,confidence=.995,refineIters=10)
    if affine is None or inliers is None:return None
    good=inliers.ravel().astype(bool)
    if good.sum()<min_points or good.mean()<.8:return None
    singular=np.linalg.svd(affine[:,:2],compute_uv=False)
    if singular.min()<.5 or singular.max()>2. or np.linalg.det(affine[:,:2])<=0:return None
    # Every validation point is left out of its fitted affine map.
    errors=[]
    a,b=before[good],now[good]
    for k in range(len(a)):
        keep=np.arange(len(a))!=k
        if spread(a[keep])<2.:return None
        design=np.c_[a[keep],np.ones(keep.sum())]
        fit=np.linalg.lstsq(design,b[keep],rcond=None)[0]
        errors.append(np.linalg.norm(np.r_[a[k],1.]@fit-b[k]))
    if np.percentile(errors,90)>max_error_px:return None
    predicted=affine@np.r_[anchor,1.]
    return predicted,dict(neighbours=int(good.sum()),held_out_p90_px=float(np.percentile(errors,90)))


def fit_image_pose(points, pixels, focal, max_error_px=3., min_points=8):
    """Fit a reference 3D shape to calibrated image rays without a wrist prior.

    Pixels here are undistorted coordinates scaled by focal length. Native
    fisheye pixels must be unprojected by the recording's calibration first.
    """
    points=np.asarray(points,float);pixels=np.asarray(pixels,float)
    if (points.shape!=(len(pixels),3) or pixels.ndim!=2 or pixels.shape[1]!=2 or
            len(points)<min_points or not np.isfinite(np.r_[points.ravel(),pixels.ravel()]).all()):return None
    axes=np.linalg.svd(points-points.mean(0),compute_uv=False)
    if axes[1]<.005 or axes[1]/axes[0]<.08 or spread(pixels)<3.:return None
    K=np.diag([float(focal),float(focal),1.])
    cv2.setRNGSeed(0)
    ok,rvec,tvec,inliers=cv2.solvePnPRansac(points,pixels,K,None,
        iterationsCount=300,reprojectionError=max_error_px,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None:return None
    indices=inliers.ravel()
    if len(indices)<min_points or len(indices)<.8*len(points):return None
    try:rvec,tvec=cv2.solvePnPRefineLM(points[indices],pixels[indices],K,None,rvec,tvec)
    except cv2.error:return None
    rotation=cv2.Rodrigues(rvec)[0];camera=points@rotation.T+tvec.ravel()
    if np.any(camera[indices,2]<=.1):return None
    reproj=camera[:,:2]/camera[:,2,None]*focal
    error=np.linalg.norm(reproj-pixels,axis=1)
    if np.percentile(error[indices],90)>max_error_px:return None
    # Refitting after withholding different quarters checks sensitivity to the
    # chosen feature subset. The withheld pixels never enter that refit.
    angles=[];held_out=[]
    if len(indices)<12:return None
    for fold in range(4):
        withheld=indices[np.arange(len(indices))%4==fold]
        fitted=indices[np.arange(len(indices))%4!=fold]
        ok,rv,tv=cv2.solvePnP(points[fitted],pixels[fitted],K,None,
            rvec.copy(),tvec.copy(),True,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:return None
        R=cv2.Rodrigues(rv)[0]
        angles.append(float(np.degrees(np.arccos(np.clip((np.trace(R.T@rotation)-1)/2,-1,1)))))
        q=points[withheld]@R.T+tv.ravel()
        if np.any(q[:,2]<=.1):return None
        held_out.extend(np.linalg.norm(q[:,:2]/q[:,2,None]*focal-pixels[withheld],axis=1))
    if max(angles)>5. or np.percentile(held_out,90)>4.:return None
    pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=tvec.ravel()
    return pose,dict(inliers=indices.tolist(),p90_reprojection_px=float(np.percentile(error[indices],90)),
        p90_held_out_px=float(np.percentile(held_out,90)),subset_rotation_spread_deg=max(angles))


def recover_track(tracks,visible,times,selected,candidates,mask_at,area,spoon):
    """Recover short gaps without switching the selected material point."""
    from refine_object_pose import mask_support
    pixels=tracks[:,selected].copy();observed=visible[:,selected].copy();recoveries=[]
    for k,time in enumerate(times):
        mask=mask_at(k)
        usable,inside=mask_support(mask,pixels[k],area,spoon)
        if observed[k] and (not usable or inside):continue
        for earlier in range(k-1,-1,-1):
            if time-times[earlier]>.20:break
            if not visible[earlier,selected]:continue
            old_mask=mask_at(earlier)
            if not mask_support(old_mask,tracks[earlier,selected],area,spoon)[1]:continue
            ids=candidates[visible[k,candidates]&visible[earlier,candidates]]
            ids=np.array([j for j in ids if j!=selected and
                mask_support(mask,tracks[k,j],area,spoon)[1] and
                mask_support(old_mask,tracks[earlier,j],area,spoon)[1]],int)
            result=recover_image_point(tracks[earlier,ids],tracks[k,ids],tracks[earlier,selected])
            if result is None:continue
            uv,quality=result
            if usable and mask_support(mask,uv,area,spoon)[1]:
                pixels[k]=uv;observed[k]=False
                recoveries.append(dict(time_s=float(time),reference_time_s=float(times[earlier]),
                    u=float(uv[0]),v=float(uv[1]),**quality))
                break
    return pixels,observed,recoveries


def experiment(label, destination, track_directory=None, stride=1):
    """Write image-based rotation candidates and recovery checks outside final poses."""
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.sensor_data import TimeDomain,TimeQueryOptions
    from project_paths import runs,run_dir,REPO,mask_path,file_sha256
    from object_pose import read_vio_poses,vio_at_time
    from refine_object_pose import select_track,mask_support
    from shared import turn_degrees
    from stereo_point import StereoPoint,point_on_ray
    config=runs()[label];directory=run_dir(label);source=Path(track_directory) if track_directory else directory
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    tracking_file=source/'object_tracks.npz';tracking_meta=source/'tracking.json'
    if not tracking_file.exists():return dict(label=label,status='no_saved_object_tracks')
    manifest=json.loads(tracking_meta.read_text())
    if file_sha256(tracking_file)!=manifest['tracks_sha256']:raise ValueError('changed object tracks')
    tracks=np.load(tracking_file);xy=tracks['tracks'];visible=tracks['visible'];times=tracks['times']
    summary=json.loads((directory/'summary.json').read_text());vrs=REPO/'recordings'/summary['recording']
    if file_sha256(vrs)!=manifest['recording_sha256']:raise ValueError('changed raw recording')
    masks_file=mask_path(label,config)
    if file_sha256(masks_file)!=manifest['masks_sha256']:raise ValueError('changed object masks')
    masks=np.load(masks_file)
    provider=data_provider.create_vrs_data_provider(str(vrs));rgb=provider.get_stream_id_from_label('camera-rgb')
    first=provider.get_image_data_by_index(rgb,0)[1].capture_timestamp_ns
    calibration=provider.get_device_calibration().get_camera_calib('camera-rgb')
    mount=np.asarray(calibration.get_transform_device_camera().to_matrix()).reshape(4,4)
    vt,heads,sessions=read_vio_poses(provider,first)
    H,W=provider.get_image_data_by_index(rgb,0)[0].to_numpy_array().shape[:2]
    def image(k):return provider.get_image_data_by_time_ns(rgb,first+round(float(times[k])*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)[0].to_numpy_array()
    def mask_at(k):
        key=f'm{round((float(times[k])-float(config["start_s"]))*30):04d}'
        return np.unpackbits(masks[key])[:H*W].reshape(H,W).astype(np.uint8) if key in masks else None
    contours,_=cv2.findContours(mask_at(0),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    area=max((cv2.contourArea(c) for c in contours),default=0)
    reference=image(0)
    if config['recording'].startswith(('scoop_','grip_')):
        visible=material_visibility(xy,visible,image)
    selected,selection=select_track(xy,visible,times,masks,config,reference,area)
    candidates=feature_candidates(xy,visible,times,masks,config,reference,area)
    stereo=StereoPoint(provider,first)
    reference_head=vio_at_time(vt,heads,float(times[0]),.05,sessions)[0]
    room_from_camera=reference_head@mount
    with (directory/'pose.csv').open() as stream:poses=list(csv.DictReader(stream))
    if not np.allclose([float(p['time_s']) for p in poses],times,atol=1e-9,rtol=0):raise ValueError('different tracked times')
    wrist=np.array([[[float(p[f'wrist_m{r}{c}']) for c in range(4)] for r in range(3)]+[[0,0,0,1]] for p in poses])
    prior=np.asarray(summary['initial_object_pose_room'])[:3,3]
    prior_depth=(np.linalg.inv(room_from_camera)@np.r_[prior,1.])[2]
    reference_points=[];model_ids=[]
    for j in candidates:
        depth,_=stereo.measure(float(times[0]),xy[0,j],float(prior_depth))
        if depth is None:continue
        q=point_on_ray(calibration.unproject(xy[0,j]),depth)
        if q is not None:
            model_ids.append(j);reference_points.append((room_from_camera@np.r_[q,1.])[:3])
    model=np.asarray(reference_points).reshape(-1,3)
    centre=model.mean(0) if len(model) else np.zeros(3);model=model-centre
    model_ids=np.array(model_ids,int);focal=float(calibration.get_focal_lengths()[0])
    offsets={int(j):np.linalg.inv(wrist[0])@np.r_[point+centre,1.] for j,point in zip(model_ids,model)}
    spoon=config['recording'].startswith(('scoop_','grip_'));records=[]
    recovery_count=0;stereo_pass=0;reference_fit=None
    _,_,recoveries=recover_track(xy,visible,times,selected,candidates,mask_at,area,spoon)
    recovery_by_time={r['time_s']:r for r in recoveries}
    # Each accepted fit uses visible details within the plausible object mask.
    for k in range(0,len(times),stride):
        mask=mask_at(k);observed=[];normalised=[]
        for m,j in enumerate(model_ids):
            if not np.isfinite(xy[k,j]).all() or not (0<=xy[k,j,0]<W and 0<=xy[k,j,1]<H):continue
            usable,inside=mask_support(mask,xy[k,j],area,spoon)
            if not visible[k,j] or (usable and not inside):continue
            ray=calibration.unproject(xy[k,j])
            if ray is None or ray[2]<=0:continue
            observed.append(m);normalised.append(np.asarray(ray)[:2]/ray[2]*focal)
        fit=fit_image_pose(model[observed],np.asarray(normalised).reshape(-1,2),focal)
        record=dict(time_s=float(times[k]),visible_model_points=len(observed),rotation_status='insufficient_or_unstable_image_geometry',
            object_image_turned_deg='',wrist_turned_deg=poses[k].get('wrist_turned_deg') or poses[k]['turned_deg'],
            inliers=0,held_out_px='',subset_spread_deg='',stereo_checks=0,stereo_p90_residual_cm='',
            recovered_u='',recovered_v='',recovery_neighbours=0)
        if fit is not None:
            camera_pose,quality=fit;head=vio_at_time(vt,heads,float(times[k]),.05,sessions)
            current_mount=head[0]@mount
            inliers=np.asarray(quality['inliers'],int);used=np.asarray(observed)[inliers]
            residuals=[]
            for m in used:
                j=int(model_ids[m]);prediction=np.linalg.inv(current_mount)@wrist[k]@offsets[j]
                depth,_=stereo.measure(float(times[k]),xy[k,j],float(prediction[2]))
                if depth is None:continue
                q=point_on_ray(calibration.unproject(xy[k,j]),depth)
                fitted=camera_pose[:3,:3]@model[m]+camera_pose[:3,3]
                residuals.append(float(np.linalg.norm(q-fitted)))
            record.update(inliers=len(inliers),held_out_px=quality['p90_held_out_px'],
                subset_spread_deg=quality['subset_rotation_spread_deg'],stereo_checks=len(residuals),
                stereo_p90_residual_cm=float(np.percentile(residuals,90)*100) if residuals else '')
            # Current stereo verifies several independently recovered distances.
            # A good projection alone is insufficient for a 3D rotation claim.
            if len(residuals)>=6 and np.percentile(residuals,90)<=.015:
                R=(current_mount@camera_pose)[:3,:3]
                if k==0:reference_fit=R
                if reference_fit is not None:
                    record.update(rotation_status='image_and_stereo_candidate',object_image_turned_deg=turn_degrees(reference_fit.T@R))
                    stereo_pass+=1
            else:record['rotation_status']='image_fit_not_confirmed_by_stereo'
        recovered=recovery_by_time.get(float(times[k]))
        if recovered is not None:
            record.update(recovered_u=recovered['u'],recovered_v=recovered['v'],
                recovery_neighbours=recovered['neighbours']);recovery_count+=1
        records.append(record)
    with (destination/'object_evidence.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    report=dict(label=label,samples=len(records),material_candidates=len(candidates),reference_stereo_points=len(model),
        rotation_candidates=stereo_pass,short_image_recoveries=recovery_count,
        rotation_status_counts={s:sum(r['rotation_status']==s for r in records) for s in sorted({r['rotation_status'] for r in records})},
        selected_track=int(selected),candidate_ids=candidates.tolist(),model_ids=model_ids.tolist(),
        physical_accuracy='unmeasured; image/stereo consistency is not ground truth',
        feature_picture_legend='Black: selected image track. Green: other model-visible features passing material checks. Orange: hidden or material-unconfirmed features. These are image tracks, not final 3D poses.',
        input_tracks_sha256=file_sha256(tracking_file),input_masks_sha256=file_sha256(masks_file),
        input_pose_sha256=file_sha256(directory/'pose.csv'),
        input_summary_sha256=file_sha256(directory/'summary.json'),
        input_tracking_manifest_sha256=file_sha256(tracking_meta),
        raw_recording_sha256=manifest['recording_sha256'],code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (destination/'object_evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    # These are the model's saved object-feature coordinates on actual frames.
    # No feature is placed by hand for the diagnostic pictures.
    from PIL import Image,ImageDraw
    from compare_pose import LABEL_FONT
    x0,y0,x1,y1=manifest['crop_xyxy']
    sheet=Image.new('RGB',(1500,4*310),'white');draw=ImageDraw.Draw(sheet)
    for slot,k in enumerate(np.linspace(0,len(times)-1,12).round().astype(int)):
        frame=Image.fromarray(image(k)[y0:y1,x0:x1]);marks=ImageDraw.Draw(frame)
        for j in candidates:
            if not np.isfinite(xy[k,j]).all():continue
            u,v=xy[k,j]-[x0,y0];radius=4
            colour='black' if j==selected else '#008000' if visible[k,j] else '#dd7700'
            marks.ellipse((u-radius,v-radius,u+radius,v+radius),outline='white',fill=colour,width=1)
        frame.thumbnail((500,275));x=slot%3*500;y=slot//3*310;sheet.paste(frame,(x,y+30))
        draw.text((x+4,y+3),f'{times[k]:.2f}s; saved model feature locations',font=LABEL_FONT,fill='black')
    sheet.save(destination/'features.jpg',quality=92)
    print(json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    from project_paths import runs,DIAGNOSTICS,run_dir,OUTPUTS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('only',nargs='*')
    parser.add_argument('--output',type=Path,help='diagnostic folder; dense trials default to their own diagnostics folder')
    parser.add_argument('--tracking-root',type=Path,help='use object tracks from this input tree with the usual task folders')
    parser.add_argument('--stride',type=int,default=1,help='sample interval; 1 checks every saved pose time')
    parser.add_argument('--dense-trial',type=Path,help='copy inputs here and test dense object-material tracks without changing final outputs')
    parser.add_argument('--videos',action='store_true',help='render ordinary pose videos for the isolated dense trial')
    parser.add_argument('--resume',action='store_true',help='reuse an existing isolated dense trial and rebuild its checked results')
    args=parser.parse_args()
    if args.stride<1:parser.error('stride must be positive')
    if args.output is None:
        args.output=(args.dense_trial/'diagnostics/object_evidence') if args.dense_trial else DIAGNOSTICS/'object_evidence'
    labels=args.only or [k for k,c in runs().items() if c['pose_mode']=='wrist_offset']
    if set(labels)-set(runs()):parser.error('unknown recording label')
    if any(runs()[label]['pose_mode']!='wrist_offset' for label in labels):
        parser.error('object-feature rotation needs a held-object recording; the bowl stays a camera control')
    if args.videos and not args.dense_trial:parser.error('--videos requires an isolated --dense-trial folder')
    if args.resume and not args.dense_trial:parser.error('--resume requires an isolated --dense-trial folder')
    if args.tracking_root and args.dense_trial:parser.error('choose a tracking input tree or a dense trial, not both')
    if args.dense_trial:
        import shutil,project_paths
        sources={label:run_dir(label) for label in labels}
        project_paths.OUTPUTS=args.dense_trial.resolve()
        from track_object import track
        from object_pose import build_run,check
        for label in labels:
            target=run_dir(label)
            if target.resolve()==sources[label].resolve():raise ValueError('a trial must not replace the canonical output folder')
            if target.exists():
                if not args.resume:raise FileExistsError(f'refusing to overwrite trial folder: {target}; use --resume for an existing trial')
            else:shutil.copytree(sources[label],target)
            runs()[label]['tracking_mode']='object_image_stereo'
            runs()[label]['tracking_recovery']='neighbours'
            runs()[label]['material_check']='red_patch'
            runs()[label]['feature_seed']='material_grid'
            track(label,'mps' if __import__('torch').backends.mps.is_available() else 'cpu',dense=True)
            build_run(label,overwrite=True)
            check([label])
            if args.videos:
                from animate_pose import render
                render(label)
    for label in labels:
        source=run_dir(label)
        if args.tracking_root and not args.dense_trial:
            source=args.tracking_root/source.relative_to(OUTPUTS)
        experiment(label,args.output/label,source,args.stride)
