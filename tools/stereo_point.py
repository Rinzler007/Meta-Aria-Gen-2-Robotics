"""Measure depth along a tracked colour-camera ray using the raw stereo pair.

Left/right consistency rejects unsupported disparity. The wrist supplies a
search-depth prior, not a replacement stereo measurement.
"""
import cv2
import numpy as np
import hashlib
from pathlib import Path
from projectaria_tools.core import calibration
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
from projectaria_tools.core.sophus import SO3

CODE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def point_on_ray(ray, depth):
    """Use colour-camera forward depth in metres, rather than treating pixels as XYZ."""
    ray=np.asarray(ray,dtype=float)
    if not np.isfinite(ray).all() or ray[2]<=0 or not np.isfinite(depth) or depth<=0:
        return None
    return ray*(depth/ray[2])


def depth_on_ray(ray, disparity, rect_from_rgb, focal, baseline, prior_depth):
    """Find a supported stereo surface intersecting the colour-image ray."""
    ray=np.asarray(ray,dtype=float)/ray[2]
    a=rect_from_rgb[:3,:3]@ray;b=rect_from_rgb[:3,3]
    if a[2]<=0:return None
    H,W=disparity.shape;cx=(W-1)/2;cy=(H-1)/2
    depths=np.arange(max(.10,prior_depth-.25),min(2.,prior_depth+.25),.001)
    q=depths[:,None]*a+b
    u=focal*q[:,0]/q[:,2]+cx;v=focal*q[:,1]/q[:,2]+cy
    ui=np.rint(u).astype(int);vi=np.rint(v).astype(int)
    inside=(ui>=0)&(ui<W)&(vi>=0)&(vi<H)&(q[:,2]>0)
    if not inside.any():return None
    ui,vi=ui[inside],vi[inside]
    pixels=np.unique(np.column_stack([ui,vi]),axis=0)
    d=disparity[pixels[:,1],pixels[:,0]]
    good=np.isfinite(d)&(d>0)
    if not good.any():return None
    pixels,d=pixels[good],d[good]
    z=(focal*baseline/d-b[2])/a[2]
    p=z[:,None]*a+b
    projected=np.column_stack([focal*p[:,0]/p[:,2]+cx,focal*p[:,1]/p[:,2]+cy])
    good=(z>.10)&(z<2.)&(np.linalg.norm(projected-pixels,axis=1)<1.)
    if not good.any():return None
    values=z[good]
    closest=values[np.argmin(abs(values-prior_depth))]
    return float(np.median(values[abs(values-closest)<.02]))


class StereoPoint:
    def __init__(self,provider,first_ns):
        self.provider=provider;self.first_ns=first_ns
        dev=provider.get_device_calibration()
        self.left=dev.get_camera_calib('slam-front-left')
        self.right=dev.get_camera_calib('slam-front-right')
        self.rgb=dev.get_camera_calib('camera-rgb')
        self.left_id=provider.get_stream_id_from_label('slam-front-left')
        self.right_id=provider.get_stream_id_from_label('slam-front-right')
        L=np.asarray(self.left.get_transform_device_camera().to_matrix()).reshape(4,4)
        R=np.asarray(self.right.get_transform_device_camera().to_matrix()).reshape(4,4)
        C=np.asarray(self.rgb.get_transform_device_camera().to_matrix()).reshape(4,4)
        self.device_from_left=L;self.device_from_rgb=C
        from object_pose import read_vio_poses
        self.vio_times,self.vio_poses,self.vio_sessions=read_vio_poses(provider,first_ns)
        relative=np.linalg.inv(L)@R
        self.baseline=float(np.linalg.norm(relative[:3,3]))
        x=relative[:3,3]/self.baseline;y=np.cross([0.,0.,1.],x);y/=np.linalg.norm(y)
        self.rect_rotation=np.vstack([x,y,np.cross(x,y)])
        self.focal=float(self.left.get_focal_lengths()[0])
        self.rect_cal=calibration.get_linear_camera_calibration(512,512,self.focal,'rect')
        self.left_warp=SO3.from_matrix(self.rect_rotation.T)
        self.right_warp=SO3.from_matrix((self.rect_rotation@relative[:3,:3]).T)
        options=dict(numDisparities=128,blockSize=5,P1=8*25,P2=32*25,
                     disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=100,
                     speckleRange=32,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.matcher=cv2.StereoSGBM_create(minDisparity=0,**options)
        self.reverse=cv2.StereoSGBM_create(minDisparity=-128,**options)
        self._prepared_time=None
        self._prepared=None

    def _prepare(self,time):
        """Rectify one stereo pair once, even when several object details use it."""
        if self._prepared_time==time:return self._prepared
        self._prepared_time=time
        self._prepared=None
        stamp=self.first_ns+round(time*1e9)
        l,lr=self.provider.get_image_data_by_time_ns(self.left_id,stamp,TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
        r,rr=self.provider.get_image_data_by_time_ns(self.right_id,stamp,TimeDomain.DEVICE_TIME,TimeQueryOptions.CLOSEST)
        gap=max(abs(lr.capture_timestamp_ns-stamp),abs(rr.capture_timestamp_ns-stamp))/1e9
        if gap>.02 or abs(lr.capture_timestamp_ns-rr.capture_timestamp_ns)/1e9>.005:
            self._prepared=(None,None,gap)
            return self._prepared
        left=calibration.distort_by_calibration_and_apply_rotation(l.to_numpy_array(),self.rect_cal,self.left,self.left_warp)
        right=calibration.distort_by_calibration_and_apply_rotation(r.to_numpy_array(),self.rect_cal,self.right,self.right_warp)
        disparity=self.matcher.compute(left,right).astype(float)/16
        reverse=self.reverse.compute(right,left).astype(float)/16
        yy,xx=np.indices(disparity.shape)
        xr=np.rint(xx-disparity).astype(int);inside=(xr>=0)&(xr<disparity.shape[1])&(disparity>0)
        support=np.zeros_like(inside)
        support[inside]=abs(disparity[inside]+reverse[yy[inside],xr[inside]])<1.5
        disparity[~support]=np.nan
        from object_pose import vio_at_time
        left_time=(lr.capture_timestamp_ns-self.first_ns)/1e9
        left_head=vio_at_time(self.vio_times,self.vio_poses,left_time,.05,self.vio_sessions)
        rgb_head=vio_at_time(self.vio_times,self.vio_poses,time,.05,self.vio_sessions)
        if left_head is None or rgb_head is None:
            self._prepared=(None,None,gap)
            return self._prepared
        rect=np.eye(4);rect[:3,:3]=self.rect_rotation
        transform=rect@np.linalg.inv(left_head[0]@self.device_from_left)@rgb_head[0]@self.device_from_rgb
        self._prepared=(disparity,transform,gap)
        return self._prepared

    def measure(self,time,uv,prior_depth):
        """Measure one detail, reusing the stereo calculation at the same time."""
        disparity,transform,gap=self._prepare(time)
        if disparity is None:return None,gap
        ray=self.rgb.unproject(np.asarray(uv,dtype=float))
        if ray is None:return None,gap
        depth=depth_on_ray(ray,disparity,transform,self.focal,self.baseline,prior_depth)
        return depth,gap
