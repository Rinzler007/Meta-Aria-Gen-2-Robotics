"""Correct the object's image bearing while retaining explicit depth sources.

The point tracker can follow motion within the fingers. Accepted image points
can use left/right-supported stereo depth or an explicit wrist depth prediction.
For a hidden spoon detail, stereo may recover the opposite shallow surface;
the original detail's image location remains a model prediction.
These are estimates, not independently validated physical measurements.
"""
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import cv2
from projectaria_tools.core import data_provider
from project_paths import REPO, run_dir,file_sha256
from object_pose import read_vio_poses, vio_at_time
from stereo_point import StereoPoint, point_on_ray,CODE_SHA256 as STEREO_CODE_SHA256

CODE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def object_outlines(mask,reference_area,spoon=False):
    """Keep plausible object outlines once, so feature selection can reuse them."""
    if reference_area<=0 or mask is None or not mask.any():return []
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    plausible=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if not .10*reference_area<=area<=4.*reference_area:continue
        if spoon:
            shape=contour.reshape(-1,2).astype(float)
            if len(shape)<3:continue
            covariance=np.cov(shape.T)
            axes=np.linalg.eigvalsh(covariance)
            if axes[0]<=0 or np.sqrt(axes[1]/axes[0])<1.5:continue
        plausible.append(contour)
    return plausible


def mask_support(mask,uv,reference_area,spoon=False):
    """Reject an unsupported point or implausible spoon mask without moving the point."""
    if uv is None or not np.isfinite(uv).all():return False,False
    plausible=object_outlines(mask,reference_area,spoon)
    inside=any(cv2.pointPolygonTest(c,tuple(map(float,uv)),True)>=-3. for c in plausible)
    return bool(plausible),bool(inside)


def select_track(tracks,visible,times,masks,config,reference_image,reference_area,reference_index=0):
    """Select a persistent object-surface feature, not cereal or a background corner.

    This is an offline choice among the model's existing tracks. It uses initial
    material evidence and agreement with plausible object masks across the clip.
    It never relocates a point or uses an ending angle as a target.
    """
    H,W=reference_image.shape[:2]
    spoon=config['recording'].startswith(('scoop_','grip_'))
    key=f'm{round((float(times[reference_index])-float(config["start_s"]))*30):04d}'
    initial=np.unpackbits(masks[key])[:H*W].reshape(H,W).astype(np.uint8)
    material=initial.copy()
    if spoon:
        hsv=cv2.cvtColor(reference_image,cv2.COLOR_RGB2HSV)
        material*=(((hsv[:,:,0]<12)|(hsv[:,:,0]>170))&(hsv[:,:,1]>95)&(hsv[:,:,2]>65)).astype(np.uint8)
        colour=reference_image.astype(float)
        material*=((colour[:,:,0]>1.6*colour[:,:,1])&(colour[:,:,0]>1.4*colour[:,:,2])).astype(np.uint8)
    interior=cv2.distanceTransform(material,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    candidates=[]
    for j,uv in enumerate(tracks[reference_index]):
        x,y=np.rint(uv).astype(int)
        if 0<=x<W and 0<=y<H and material[y,x]:candidates.append(j)
    if not candidates:raise ValueError('no model feature starts on the selected object material')
    support=np.zeros(tracks.shape[1],int);observed=np.zeros_like(support);eligible=0
    for k,time in enumerate(times):
        key=f'm{round((float(time)-float(config["start_s"]))*30):04d}'
        if key not in masks:continue
        mask=np.unpackbits(masks[key])[:H*W].reshape(H,W).astype(np.uint8)
        contours=object_outlines(mask,reference_area,spoon)
        if not contours:continue
        eligible+=1
        for j in candidates:
            inside=any(cv2.pointPolygonTest(c,tuple(map(float,tracks[k,j])),True)>=-3. for c in contours)
            support[j]+=int(inside);observed[j]+=int(inside and visible[k,j])
    if not eligible:raise ValueError('no plausible object masks support feature selection')
    stable=[j for j in candidates if support[j]>=.9*eligible]
    pool=stable or candidates
    # Prefer directly visible material features among tracks that consistently
    # agree with the object. Do not choose a mostly hidden point for a tiny gain
    # in total mask agreement.
    def score(j):
        x,y=np.rint(tracks[reference_index,j]).astype(int)
        primary=int(observed[j]) if stable else int(support[j])
        secondary=int(support[j]) if stable else int(observed[j])
        return (primary,secondary,float(interior[y,x]),-j)
    selected=max(pool,key=score)
    return selected,dict(index=int(selected),candidate_features=len(candidates),
        supported_frames=int(support[selected]),visible_supported_frames=int(observed[selected]),
        usable_mask_frames=eligible,stable_candidates=len(stable),
        selection='initial object material; prefer visible features with at least 90 percent mask agreement; no endpoint or angle fitting')


def accept_image_point(usable_mask,inside_mask,visible,agreement,spoon):
    """A usable contradictory mask vetoes a point. A missing mask is not a veto."""
    if usable_mask:return bool(inside_mask and (visible or spoon))
    return bool(visible and agreement>=.9)


def supported_depth(measured, predicted, limit_m=.05):
    """Reject a sudden depth correction, keeping the raw reading in the export.

    The wrist already predicts the hand's motion. A stereo reading more than
    5 cm from that local depth is not accepted as a single-frame correction.
    This conservative continuity policy can also reject real fast in-hand
    motion. A fallback remains explicitly predicted, not measured accuracy.
    """
    return measured is not None and np.isfinite(measured) and abs(measured-predicted)<=limit_m


def local_wrist_point(wrist,offset,observation=None):
    """Carry the last corrected object point when the image cannot update it.

    Only an accepted image observation changes the relationship. Continuing it
    with the wrist is a prediction, even when a mask disagrees or is missing.
    The caller must already have accepted the wrist sample and held interval.
    """
    wrist=np.asarray(wrist,float);offset=np.asarray(offset,float)
    if wrist.shape!=(4,4) or offset.shape!=(3,) or not np.isfinite(wrist).all() or not np.isfinite(offset).all():
        raise ValueError('a local prediction needs an accepted wrist pose and finite relationship')
    if observation is None:
        return wrist[:3,:3]@offset+wrist[:3,3],offset.copy()
    point=np.asarray(observation,float)
    if not np.isfinite(point).all():raise ValueError('an unavailable image point cannot update the wrist relationship')
    return point.copy(),wrist[:3,:3].T@(point-wrist[:3,3])


def apply(label, rows, metadata):
    directory=run_dir(label)
    track_file=directory/'object_tracks.npz'
    manifest=json.loads((directory/'tracking.json').read_text())
    from project_paths import runs,mask_path
    config=runs()[label]
    expected_seed=3 if config.get('feature_seed')=='material_grid' else 2
    if manifest.get('feature_seed_version')!=expected_seed:
        raise ValueError('object-feature seeding changed; rebuild the object tracks before the pose')
    from object_pose import write_results
    with tempfile.TemporaryDirectory() as scratch:
        write_results(rows,Path(scratch))
        seed_hash=hashlib.sha256((Path(scratch)/'pose.csv').read_bytes()).hexdigest()
    if seed_hash!=manifest['seed_pose_sha256']:
        raise ValueError(f'{label}: tracked image point uses another initialisation; run track_object.py')
    if hashlib.sha256(track_file.read_bytes()).hexdigest()!=manifest['tracks_sha256']:
        raise ValueError(f'{label}: object image tracks changed without their source record')
    tracking=np.load(track_file)
    times=tracking['times']
    if len(times)!=len(rows) or not np.allclose(times,[r['time_s'] for r in rows],atol=1e-9,rtol=0):
        raise ValueError(f'{label}: image tracks have different frame times; rebuild them')
    vrs=REPO/'recordings'/metadata['recording']
    if manifest.get('recording_sha256')!=file_sha256(vrs):
        raise ValueError(f'{label}: recording changed after point tracking')
    provider=data_provider.create_vrs_data_provider(str(vrs))
    rgb=provider.get_stream_id_from_label('camera-rgb')
    first=provider.get_image_data_by_index(rgb,0)[1].capture_timestamp_ns
    calibration=provider.get_device_calibration().get_camera_calib('camera-rgb')
    mount=np.asarray(calibration.get_transform_device_camera().to_matrix()).reshape(4,4)
    vt,heads,sessions=read_vio_poses(provider,first)
    stereo=None
    masks=np.load(mask_path(label,config))
    if hashlib.sha256(mask_path(label,config).read_bytes()).hexdigest()!=manifest['masks_sha256']:
        raise ValueError('object masks changed after feature tracking')
    spoon=config['recording'].startswith(('scoop_','grip_'))
    reference_index=int(np.argmin(abs(times-float(manifest['tracking_reference_sample_s'])))) if manifest.get('tracking_reference_s') is not None else 0
    first_key=f'm{round((float(times[reference_index])-float(config["start_s"]))*30):04d}'
    width,height=map(int,calibration.get_image_size())
    initial_mask=np.unpackbits(masks[first_key])[:height*width].reshape(height,width).astype(np.uint8)
    initial_contours,_=cv2.findContours(initial_mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    reference_area=max((cv2.contourArea(c) for c in initial_contours),default=0)
    if reference_area<=0:raise ValueError('initial object mask has no usable area')
    from projectaria_tools.core.sensor_data import TimeDomain,TimeQueryOptions
    reference_image=provider.get_image_data_by_time_ns(rgb,first+round(float(times[reference_index])*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)[0].to_numpy_array()
    checked_visibility=tracking['visible']
    if spoon and config.get('material_check')=='red_patch':
        from object_evidence import material_visibility
        def image_at(k):
            return provider.get_image_data_by_time_ns(rgb,first+round(float(times[k])*1e9),TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)[0].to_numpy_array()
        checked_visibility=material_visibility(tracking['tracks'],tracking['visible'],image_at)
        metadata['material_visibility_check']='A model-visible point also needs red spoon material in at least 20 percent of its 9 by 9 pixel patch. Covered or conflicting points stay predicted or unavailable. This does not establish physical accuracy.'
    selected,selection=select_track(tracking['tracks'],checked_visibility,times,masks,config,reference_image,reference_area,reference_index)
    pixels=tracking['tracks'][:,selected];visible=checked_visibility[:,selected]
    if spoon and config.get('material_check')=='red_patch':
        metadata['material_visibility_downgrades']=int(np.sum(tracking['visible'][:,selected]&~visible))
    if config.get('tracking_recovery')=='neighbours':
        from object_evidence import feature_candidates,recover_track
        candidates=feature_candidates(tracking['tracks'],checked_visibility,times,masks,config,
            reference_image,reference_area,reference_index)
        def mask_at(k):
            key=f'm{round((float(times[k])-float(config["start_s"]))*30):04d}'
            return np.unpackbits(masks[key])[:height*width].reshape(height,width).astype(np.uint8) if key in masks else None
        pixels,visible,recoveries=recover_track(tracking['tracks'],checked_visibility,times,selected,
            candidates,mask_at,reference_area,spoon)
        metadata['image_recovery']=dict(method='short local affine map from visible material neighbours',
            candidate_features=len(candidates),recovered_samples=len(recoveries),samples=recoveries,
            interpretation='Same material point inferred across at most 0.20 seconds; remains a prediction.')
    original=[r['pose'].copy() for r in rows]
    # Initialise the selected material point using stereo at its own image time.
    # The earlier surface-average point remains in trajectory.csv and the backups.
    first_head=vio_at_time(vt,heads,float(times[0]),.05,sessions)[0]
    first_mount=first_head@mount
    old_point=original[0][:3,3].copy()
    camera_prior=(np.linalg.inv(first_mount)@np.r_[old_point,1.])[2]
    stereo=StereoPoint(provider,first)
    initial_depth,initial_depth_gap=stereo.measure(float(times[0]),pixels[0],float(camera_prior))
    chosen_initial_depth=initial_depth if initial_depth is not None else float(camera_prior)
    ray=calibration.unproject(np.asarray(pixels[0],dtype=float))
    if ray is None:raise ValueError('selected object feature has no calibrated reference ray')
    new_initial=(first_mount@np.r_[point_on_ray(ray,chosen_initial_depth),1.])[:3]
    initial=np.asarray(metadata['initial_object_pose_room']).copy();initial[:3,3]=new_initial
    new_offset=np.linalg.inv(rows[0]['wrist'])@initial
    offset=new_offset[:3,3].copy()
    original=[row['wrist']@new_offset for row in rows]
    metadata['legacy_initial_point_room_m']=old_point.tolist()
    metadata['initial_object_pose_room']=initial.tolist()
    metadata['object_in_wrist']=new_offset.tolist()
    metadata['object_track_selection']=selection
    metadata['initial_feature_depth_source']='stereo' if initial_depth is not None else 'retained camera depth prior'
    metadata['initial_feature']=dict(time_s=float(times[0]),u=float(pixels[0,0]),v=float(pixels[0,1]),
        depth_m=float(chosen_initial_depth),stereo_depth_available=initial_depth is not None,
        stereo_time_gap_s=float(initial_depth_gap),definition='one automatically selected persistent point on object material; not the physical object centre')
    cache_file=directory/'tracked_depths.npz';cache_meta=directory/'tracked_depths.json'
    inputs=dict(tracks_sha256=manifest['tracks_sha256'],recording_sha256=manifest['recording_sha256'],
                masks_sha256=manifest['masks_sha256'],
                stereo_code_sha256=STEREO_CODE_SHA256,
                correction_code_sha256=CODE_SHA256,
                method_version=1,initial_point_room_m=original[0][:3,3].tolist())
    inputs['selected_track_index']=int(selected)
    if config.get('tracking_recovery')=='neighbours' or config.get('material_check')=='red_patch':
        import object_evidence
        inputs['recovery_code_sha256']=hashlib.sha256(Path(object_evidence.__file__).read_bytes()).hexdigest()
        inputs['image_pixels_sha256']=hashlib.sha256(pixels.tobytes()).hexdigest()
        inputs['checked_visibility_sha256']=hashlib.sha256(visible.tobytes()).hexdigest()
    cached=None
    if cache_file.exists() and cache_meta.exists():
        saved=json.loads(cache_meta.read_text())
        if saved.get('inputs')==inputs and saved.get('sha256')==hashlib.sha256(cache_file.read_bytes()).hexdigest():
            saved=np.load(cache_file)
            if np.array_equal(saved['times'],times):cached=saved
    depths=[];gaps=[];previous_pixel=None
    H,W=height,width
    counts={};rejected_depths=0
    for index,row in enumerate(rows):
        time=row['time_s'];wrist=row['wrist']
        row['prediction']=original[index]
        row['image_u'],row['image_v']=map(float,pixels[index])
        row['image_visible']=bool(visible[index])
        row['wrist_turned_deg']=row['turned_deg'];row['wrist_tilt_deg']=row['tilt_deg']
        head=vio_at_time(vt,heads,time,.05,sessions)
        if head is None:raise ValueError('pose time unexpectedly lacks head support')
        room_from_camera=head[0]@mount
        predicted_room,_=local_wrist_point(wrist,offset)
        predicted_camera=np.linalg.inv(room_from_camera)@np.r_[predicted_room,1.]
        uv=pixels[index]
        in_image=bool(np.isfinite(uv).all() and 0<=uv[0]<W and 0<=uv[1]<H)
        coherent=previous_pixel is None or np.linalg.norm(uv-previous_pixel)<.15*W
        key=f'm{round((time-float(config["start_s"]))*30):04d}'
        mask=np.unpackbits(masks[key])[:H*W].reshape(H,W).astype(np.uint8) if key in masks else None
        usable_mask,inside_mask=mask_support(mask,uv,reference_area,spoon)
        agreement=selection['supported_frames']/selection['usable_mask_frames']
        eligible=in_image and coherent and accept_image_point(usable_mask,inside_mask,bool(visible[index]),agreement,spoon)
        ray=calibration.unproject(uv) if in_image else None
        depth=None;gap=np.nan
        if index and eligible and predicted_camera[2]>.1:
            if cached is not None:
                depth=float(cached['depths'][index]);gap=float(cached['gaps'][index])
                if not np.isfinite(depth):depth=None
            else:
                if stereo is None:stereo=StereoPoint(provider,first)
                depth,gap=stereo.measure(time,uv,float(predicted_camera[2]))
        depths.append(float(depth) if depth is not None else np.nan);gaps.append(gap)
        row['point_stereo_depth_m']=float(depth) if depth is not None else np.nan
        row['point_stereo_time_gap_s']=gap
        if depth is not None and not supported_depth(depth,float(predicted_camera[2])):
            rejected_depths+=1
            depth=None
        if index==0:
            point=original[0][:3,3].copy();source=('initial_object_feature_stereo' if visible[index] else 'image_prediction_stereo') if initial_depth is not None else ('initial_object_feature_depth_prior' if visible[index] else 'image_prediction_wrist_depth')
            row['point_stereo_depth_m']=float(initial_depth) if initial_depth is not None else np.nan
            row['point_stereo_time_gap_s']=initial_depth_gap
        elif ray is not None and eligible and predicted_camera[2]>.1:
            chosen=depth if depth is not None else float(predicted_camera[2])
            q=point_on_ray(ray,chosen)
            point=(room_from_camera@np.r_[q,1.])[:3]
            source=('image_track_stereo' if depth is not None and visible[index] else
                    'image_prediction_stereo' if depth is not None else
                    'image_track_wrist_depth' if visible[index] else 'image_prediction_wrist_depth')
            if not usable_mask and visible[index]:source+='_without_mask'
        else:
            point=predicted_room;source='wrist_prediction_no_image_support'
        row['pose']=original[index].copy();row['pose'][:3,3]=point
        if not np.isfinite(point).all():
            row['pose'][:3,:]=np.nan
            row['turned_deg']=np.nan;row['tilt_deg']=np.nan
        row['source']=source
        row['difference_cm']=float(np.linalg.norm(point-row['camera'])*100)
        counts[source]=counts.get(source,0)+1
        if source!='wrist_prediction_no_image_support':
            _,offset=local_wrist_point(wrist,offset,point)
        previous_pixel=uv if in_image else None
    if cached is None:
        temporary=cache_file.with_name(cache_file.stem+'.partial.npz')
        np.savez_compressed(temporary,times=times,depths=np.asarray(depths),gaps=np.asarray(gaps))
        temporary.replace(cache_file)
        cache_meta.write_text(json.dumps(dict(inputs=inputs,sha256=hashlib.sha256(cache_file.read_bytes()).hexdigest()),indent=2)+'\n')
    metadata['stereo_depth_continuity']=dict(max_correction_m=.05,rejected_samples=rejected_depths,
        interpretation='Raw stereo depths remain saved. Corrections beyond 5 cm from the local wrist depth use an explicitly predicted depth instead. This policy can reject real rapid in-hand motion.')
    metadata.update(position_method='object_image_tracking_with_stereo_and_wrist_depth_prediction',
        position_source='tracked object image bearing; stereo when supported; wrist depth prediction otherwise',
        image_tracking_sha256=manifest['tracks_sha256'],position_source_counts=counts,
        depth_cache_sha256=hashlib.sha256(cache_file.read_bytes()).hexdigest(),
        orientation_source='wrist-derived rotation under the original fixed-grip assumption; image correction does not measure object rotation',
        object_in_wrist_interpretation='initial relationship and uncorrected prediction only; position is subsequently corrected using image tracks',
        correction_limits='An occluded point is a model prediction. A wrist-derived depth is a prediction. Image alignment does not establish physical 3D or rotation accuracy.')
    metadata['mask_gate']='A usable mask must agree within 3 native pixels. Spoon masks need elongation >=1.5 and area within 0.1 to 4 times the initial area. Without a usable mask, only a model-visible feature with >=90 percent whole-clip object-mask agreement can update the point. Rejected points are not moved onto the outline.'
    metadata['spoon_surface_assumption']='For the spoon, stereo may measure the opposite shallow surface while the original surface is hidden; the image point remains a model prediction.' if spoon else None
    metadata['unavailable_object_rows']=counts.get('object_position_unavailable',0)
    metadata['visual_dropout_policy']='Continue the last accepted local wrist relationship through rejected or missing image evidence, within the reviewed held interval and accepted wrist samples. Source wrist_prediction_no_image_support marks this continuation as predicted. Rejected image points never update the local relationship.'
    metadata['assumptions']=['The wrist relationship predicts locally and is updated by accepted object-image evidence.',
        'Hidden image points are model predictions. Wrist depth is a prediction when stereo is unavailable.',
        'Orientation still uses the wrist under a fixed-grip assumption; the image correction does not validate physical object rotation.']
    differences=[r['difference_cm'] for r in rows if np.isfinite(r['difference_cm'])]
    metadata['median_disagreement_cm']=float(np.median(differences)) if differences else None
    metadata['p95_disagreement_cm']=float(np.percentile(differences,95)) if differences else None
    return rows,metadata
