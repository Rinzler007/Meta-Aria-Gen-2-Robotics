#!/usr/bin/env python3
"""Check the fixed-grasp calculation using motions whose answers are known.

Run python3 tools/test_pose.py. These tests check arithmetic and missing-data
handling. Real object-pose accuracy requires independent observations.
"""

import project_paths
from unittest.mock import patch

import csv
import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from object_pose import (initial_frame_at_reference, short_bracket, vio_at_time, reviewed_interval, control_rows, camera_rows, carried_pose, checked_pose, comparison_rows, grasp_offset,
                         nearest_index, position_at_time, tilt_degrees,check_refinement_sources,
                         wrist_in_room, write_results)
from shared import turn_degrees
from stereo_point import point_on_ray,depth_on_ray
from refine_object_pose import mask_support,select_track,accept_image_point,local_wrist_point
from object_evidence import recover_image_point,fit_image_pose,recover_track,material_visibility
import cv2


def pose(angle=0, position=(0, 0, 0)):
    """Make a known turn about room Z with an optional position, in metres."""
    a = np.radians(angle)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    T[:3, 3] = position
    return T


class FixedGraspTests(unittest.TestCase):
    def test_visual_dropout_continues_last_corrected_point_with_the_wrist(self):
        offset=np.array([.1,0,0])
        point,offset=local_wrist_point(pose(),offset,[.2,0,0])
        np.testing.assert_allclose(point,[.2,0,0])
        for angle in [20,40,70,90]:
            point,unchanged=local_wrist_point(pose(angle,(1,0,0)),offset)
            np.testing.assert_allclose(unchanged,offset)
        np.testing.assert_allclose(point,[1,.2,0],atol=1e-12)
        point,offset=local_wrist_point(pose(90,(1,0,0)),offset,[1,.3,0])
        returned,_=local_wrist_point(pose(),offset)
        np.testing.assert_allclose(returned,[.3,0,0],atol=1e-12)

    def test_rejected_image_cannot_poison_the_local_wrist_relationship(self):
        offset=np.array([.1,.2,.3]);before=offset.copy()
        with self.assertRaises(ValueError):local_wrist_point(pose(),offset,[np.nan,0,0])
        np.testing.assert_array_equal(offset,before)
        with self.assertRaises(ValueError):local_wrist_point(np.full((4,4),np.nan),offset)

    def test_changed_feature_seeding_rejects_stale_tracking_before_building(self):
        from refine_object_pose import apply
        with tempfile.TemporaryDirectory() as scratch:
            directory=Path(scratch)
            (directory/'tracking.json').write_text(json.dumps(dict(feature_seed_version=2)))
            with patch('refine_object_pose.run_dir',return_value=directory),patch('project_paths.runs',return_value={'sample':{'feature_seed':'material_grid'}}):
                with self.assertRaisesRegex(ValueError,'seeding changed'):apply('sample',[],{})

    def test_stereo_pair_is_shared_by_features_but_not_by_different_times(self):
        from stereo_point import StereoPoint
        from types import SimpleNamespace
        class Provider:
            calls=0
            def get_image_data_by_time_ns(self,stream,stamp,*args):
                self.calls+=1
                return None,SimpleNamespace(capture_timestamp_ns=stamp+30_000_000)
        meter=StereoPoint.__new__(StereoPoint);meter.provider=Provider()
        meter.first_ns=0;meter.left_id=0;meter.right_id=1
        meter._prepared_time=None;meter._prepared=None
        self.assertIsNone(meter.measure(1.,[10,10],.6)[0])
        self.assertIsNone(meter.measure(1.,[20,20],.6)[0])
        self.assertEqual(meter.provider.calls,2)
        self.assertIsNone(meter.measure(2.,[10,10],.6)[0])
        self.assertEqual(meter.provider.calls,4)

    def test_cereal_or_a_hand_cannot_keep_a_spoon_point_marked_visible(self):
        image=np.full((60,80,3),[150,115,85],np.uint8)
        image[10:30,10:30]=[200,20,20]
        tracks=np.array([[[20,20],[50,40],[20,20]]],float)
        checked=material_visibility(tracks,np.array([[True,True,False]]),lambda k:image)
        np.testing.assert_array_equal(checked,[[True,False,False]])

    def test_dense_queries_stay_on_red_object_material(self):
        from track_object import material_queries
        image=np.full((80,120,3),[150,115,85],np.uint8)
        image[20:60,25:90]=[200,20,20]
        mask=np.ones((80,120),np.uint8)
        points=material_queries(image,mask,spoon=True,dense=True)
        self.assertGreater(len(points),12)
        for x,y in points:
            red,green,blue=image[int(round(y)),int(round(x))]
            self.assertGreater(float(red),1.6*float(green))
            self.assertGreater(float(red),1.4*float(blue))

    def test_recovered_point_stays_predicted_and_long_gaps_are_not_bridged(self):
        grid=np.array([[x,y] for x in [10,20,30,40] for y in [10,20,30,40]],float)
        selected=5;tracks=np.array([grid,grid+[4,2],grid+[8,4]])
        tracks[1,selected]=[90,90]
        visible=np.ones((3,16),bool);visible[1:,selected]=False
        mask=np.ones((100,100),np.uint8)
        pixels,observed,recovered=recover_track(tracks,visible,np.array([0,.1,.5]),selected,
            np.arange(16),lambda k:mask,9801.,False)
        np.testing.assert_allclose(pixels[1],grid[selected]+[4,2],atol=1e-6)
        self.assertFalse(observed[1]);self.assertEqual(len(recovered),1)
        np.testing.assert_array_equal(pixels[2],tracks[2,selected])

    def test_neighbour_recovery_preserves_the_same_material_point(self):
        before=np.array([[x,y] for x in [0,10,20,30] for y in [0,10,20,30]],float)
        affine=np.array([[.95,-.1,40],[.1,.95,-12.]])
        now=np.c_[before,np.ones(len(before))]@affine.T
        anchor=np.array([12.,17.])
        recovered,info=recover_image_point(before,now,anchor)
        np.testing.assert_allclose(recovered,affine@np.r_[anchor,1],atol=1e-5)
        self.assertEqual(info['neighbours'],16)

    def test_neighbour_recovery_rejects_a_line_and_distant_extrapolation(self):
        line=np.c_[np.arange(10)*4,np.zeros(10)]
        self.assertIsNone(recover_image_point(line,line+5,[10,0]))
        grid=np.array([[x,y] for x in [0,10,20] for y in [0,10,20]],float)
        self.assertIsNone(recover_image_point(grid,grid+5,[200,200]))

    def test_neighbour_recovery_rejects_disagreement_and_reflection(self):
        grid=np.array([[x,y] for x in [0,10,20,30] for y in [0,10,20,30]],float)
        wrong=grid+5;wrong[:5]+=np.array([100,-100])
        self.assertIsNone(recover_image_point(grid,wrong,[15,15]))
        self.assertIsNone(recover_image_point(grid,grid*[-1,1],[15,15]))

    def test_image_rotation_recovers_known_rotation_without_wrist_input(self):
        rng=np.random.default_rng(42)
        model=rng.uniform([-.05,-.04,-.02],[.05,.04,.02],(24,3))
        R=pose(37)[:3,:3];q=model@R.T+[.02,-.03,.65]
        fitted,quality=fit_image_pose(model,q[:,:2]/q[:,2,None]*700,700)
        np.testing.assert_allclose(fitted[:3,:3],R,atol=1e-6)
        np.testing.assert_allclose(fitted[:3,3],[.02,-.03,.65],atol=1e-6)
        self.assertLess(quality['p90_held_out_px'],1e-5)

    def test_image_rotation_known_return_is_zero_without_an_endpoint_target(self):
        rng=np.random.default_rng(7);model=rng.uniform(-.04,.04,(24,3))
        turns=[]
        for angle in [0,70,0]:
            q=model@pose(angle)[:3,:3].T+[0,0,.6]
            fitted,_=fit_image_pose(model,q[:,:2]/q[:,2,None]*700,700)
            turns.append(turn_degrees(fitted[:3,:3]))
        np.testing.assert_allclose(turns,[0,70,0],atol=1e-5)

    def test_image_rotation_cancels_head_tilt_for_a_stationary_object(self):
        rng=np.random.default_rng(12);model=rng.uniform(-.04,.04,(24,3))
        fixed=np.eye(4);fixed[:3,3]=[.05,.02,.65]
        for tilt in [0,15,-20]:
            a=np.radians(tilt);head=np.eye(4)
            head[:3,:3]=[[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]
            head[:3,3]=[.02,0,0]
            camera=np.linalg.inv(head)@fixed
            q=model@camera[:3,:3].T+camera[:3,3]
            fitted,_=fit_image_pose(model,q[:,:2]/q[:,2,None]*700,700)
            np.testing.assert_allclose(head@fitted,fixed,atol=1e-6)

    def test_image_rotation_refuses_too_few_or_collinear_features(self):
        self.assertIsNone(fit_image_pose(np.zeros((5,3)),np.zeros((5,2)),700))
        model=np.c_[np.linspace(-.04,.04,20),np.zeros((20,2))]
        self.assertIsNone(fit_image_pose(model,model[:,:2]*1000,700))

    def test_image_rotation_rejects_large_feature_disagreement(self):
        rng=np.random.default_rng(5);model=rng.uniform(-.04,.04,(24,3))
        q=model+[0,0,.6];pixels=q[:,:2]/q[:,2,None]*700
        pixels[:10]=rng.uniform(-200,200,(10,2))
        self.assertIsNone(fit_image_pose(model,pixels,700))

    def test_changed_tracking_input_invalidates_a_saved_refinement(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory=Path(scratch)
            values={'object_tracks.npz':b'tracks','tracked_depths.npz':b'depths','masks.npz':b'masks'}
            for name,value in values.items():(directory/name).write_bytes(value)
            hashes={name:hashlib.sha256(value).hexdigest() for name,value in values.items()}
            tracking=dict(tracks_sha256=hashes['object_tracks.npz'],masks_sha256=hashes['masks.npz'],recording_sha256='raw')
            depths=dict(sha256=hashes['tracked_depths.npz'],inputs=tracking)
            (directory/'tracking.json').write_text(json.dumps(tracking))
            (directory/'tracked_depths.json').write_text(json.dumps(depths))
            metadata=dict(image_tracking_sha256=hashes['object_tracks.npz'],depth_cache_sha256=hashes['tracked_depths.npz'])
            check_refinement_sources(directory,metadata)
            (directory/'object_tracks.npz').write_bytes(b'changed tracks')
            with self.assertRaises(ValueError):check_refinement_sources(directory,metadata)

    def test_visible_feature_can_survive_missing_mask_but_not_a_contradiction(self):
        self.assertTrue(accept_image_point(False,False,True,.95,True))
        self.assertFalse(accept_image_point(True,False,True,.95,True))
        self.assertFalse(accept_image_point(False,False,False,.95,True))
        self.assertFalse(accept_image_point(False,False,True,.5,True))
    def test_selected_object_feature_excludes_cereal_and_a_background_track(self):
        H,W=100,160
        image=np.zeros((H,W,3),np.uint8)
        image[40:51,10:51]=[200,20,20]
        image[45,15]=[150,120,80]
        masks={}
        for k,left in enumerate([10,30,50]):
            mask=np.zeros((H,W),np.uint8);mask[40:51,left:left+41]=1
            masks[f'm{k:04d}']=np.packbits(mask)
        tracks=np.array([[[15,45],[20,45],[40,45]],
                         [[35,45],[40,45],[40,45]],
                         [[55,45],[60,45],[40,45]]],float)
        selected,info=select_track(tracks,np.ones((3,3),bool),np.arange(3)/30,masks,
            {'recording':'scoop_test','start_s':'0'},image,400)
        self.assertEqual(selected,1)
        self.assertEqual(info['supported_frames'],3)

    def test_camera_ray_uses_metric_depth_instead_of_pixel_addresses(self):
        np.testing.assert_allclose(point_on_ray([1.,.5,2.],.4),[.2,.1,.4])
        self.assertIsNone(point_on_ray([1,0,-1],.4))
        self.assertIsNone(point_on_ray([1,0,1],float('nan')))

    def test_known_stereo_surface_and_missing_disparity(self):
        disparity=np.full((512,512),30.)
        depth=depth_on_ray([.1,.05,1.],disparity,np.eye(4),250.,.06,.6)
        self.assertAlmostEqual(depth,.5)
        disparity[:]=np.nan
        self.assertIsNone(depth_on_ray([0,0,1],disparity,np.eye(4),250.,.06,.6))

    def test_a_round_bowl_cannot_license_a_spoon_correction(self):
        circle=np.zeros((160,160),np.uint8);cv2.circle(circle,(80,80),30,1,-1)
        self.assertEqual(mask_support(circle,np.array([80.,80.]),2800,spoon=True),(False,False))
        spoon=np.zeros_like(circle);cv2.rectangle(spoon,(20,65),(140,85),1,-1)
        self.assertEqual(mask_support(spoon,np.array([80.,75.]),2400,spoon=True),(True,True))
        point=np.array([80.,120.]);before=point.copy()
        self.assertEqual(mask_support(spoon,point,2400,spoon=True),(True,False))
        np.testing.assert_array_equal(point,before)

    def test_unavailable_object_does_not_erase_wrist_or_prediction(self):
        rows=comparison_rows([(0.,pose(),0.,0.)],np.array([0.]),np.zeros((1,3)),np.eye(4),np.eye(3),.05)
        row=rows[0];row['prediction']=row['pose'].copy();row['pose'][:3]=np.nan
        row.update(source='object_position_unavailable',turned_deg=np.nan,tilt_deg=np.nan,wrist_turned_deg=0.,wrist_tilt_deg=0.)
        with tempfile.TemporaryDirectory() as directory:
            write_results(rows,Path(directory))
            with (Path(directory)/'pose.csv').open() as stream:
                saved=next(csv.DictReader(stream))
        self.assertEqual(saved['object_m00'],'')
        self.assertEqual(saved['orientation_source'],'unavailable')
        self.assertEqual(float(saved['wrist_m00']),1.)
        self.assertEqual(float(saved['prediction_m00']),1.)
        self.assertEqual(float(saved['wrist_turned_deg']),0.)

    def test_blank_room_position_is_unavailable_and_empty_table_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            path.write_text("time_s,world_x,world_y,world_z\n1,,,\n2,.1,.2,.3\n")
            times, points = camera_rows(path)
            np.testing.assert_array_equal(times, [2.])
            np.testing.assert_allclose(points, [[.1,.2,.3]])
            path.write_text("time_s,world_x,world_y,world_z\n")
            times, points = camera_rows(path)
            self.assertEqual(points.shape, (0,3))
            self.assertEqual(len(times), 0)

    def test_known_return_to_start_has_zero_angle_without_resetting_the_end(self):
        samples = [(1., pose(), 1., 0.), (2., pose(90), 2., 0.), (3., pose(), 3., 0.)]
        rows = comparison_rows(samples, np.array([1.,2.,3.]), np.zeros((3,3)),
                               np.eye(4), np.eye(3), .05)
        np.testing.assert_allclose([row["turned_deg"] for row in rows], [0.,90.,0.], atol=1e-12)

    def test_head_only_motion_keeps_a_stationary_wrist_fixed_in_room(self):
        fixed_wrist = pose(35, (.3, .2, -.5))
        heads = [pose(), pose(50, (.2, -.1, 0))]
        tilted = np.eye(4)
        tilted[:3, :3] = [[1,0,0],[0,0,-1],[0,1,0]]
        heads.append(tilted)
        for head in heads:
            measured = np.linalg.inv(head) @ fixed_wrist
            np.testing.assert_allclose(wrist_in_room(head, measured), fixed_wrist, atol=1e-12)

    def test_upright_turn_has_no_tilt_but_has_full_rotation(self):
        self.assertAlmostEqual(tilt_degrees(np.eye(3), pose(35)[:3, :3]), 0)
        self.assertAlmostEqual(turn_degrees(pose(35)[:3, :3]), 35)

    def test_tilt_detects_sideways_turn_and_return(self):
        sideways = np.array([[1,0,0],[0,0,-1],[0,1,0]])
        self.assertAlmostEqual(tilt_degrees(np.eye(3), sideways), 90)
        self.assertAlmostEqual(tilt_degrees(np.eye(3), np.eye(3)), 0)

    def test_tilt_is_unchanged_by_a_common_room_rotation(self):
        start = pose(20)[:3, :3]
        now = np.array([[1,0,0],[0,0,-1],[0,1,0]])
        room = pose(63)[:3, :3]
        self.assertAlmostEqual(tilt_degrees(start, now), tilt_degrees(room @ start, room @ now))

    def test_reference_position_uses_reference_time_after_object_has_moved(self):
        times = np.array([0., 1., 2.])
        positions = np.array([[0., 0., 0.], [.2, 0., .1], [.4, 0., .2]])
        point, detail = position_at_time(times, positions, 1.01, .05)
        np.testing.assert_array_equal(point, positions[1])
        self.assertEqual(detail["time_s"], 1.)

    def test_reference_position_does_not_reuse_a_stale_camera_sample(self):
        with self.assertRaises(ValueError):
            position_at_time(np.array([0.]), np.zeros((1, 3)), 1., .05)

    def test_reconstructs_initial_pose(self):
        wrist, obj = pose(32, (1, 2, 3)), pose(-17, (1.2, 1.8, 3.1))
        np.testing.assert_allclose(carried_pose(wrist, grasp_offset(wrist, obj)), obj, atol=1e-12)

    def test_translation_carries_same_point(self):
        offset = grasp_offset(pose(), pose(position=(0.1, 0, 0)))
        moved = carried_pose(pose(position=(1, 2, 3)), offset)
        np.testing.assert_allclose(moved[:3, 3], [1.1, 2, 3])

    def test_wrist_rotation_moves_an_offset_point(self):
        offset = grasp_offset(pose(), pose(position=(0.1, 0, 0)))
        moved = carried_pose(pose(90), offset)
        np.testing.assert_allclose(moved[:3, 3], [0, 0.1, 0], atol=1e-12)
        self.assertAlmostEqual(turn_degrees(moved[:3, :3]), 90)

    def test_object_can_turn_with_a_stationary_centre(self):
        # A rigid offset lets the wrist travel around the stationary object's centre.
        wrist0 = pose(position=(0.1, 0, 0))
        wrist90 = pose(90, (0, 0.1, 0))
        obj = carried_pose(wrist90, grasp_offset(wrist0, pose()))
        np.testing.assert_allclose(obj[:3, 3], [0, 0, 0], atol=1e-12)
        self.assertAlmostEqual(turn_degrees(obj[:3, :3]), 90)

    def test_chosen_initial_axes_do_not_change_point_trajectory(self):
        wrist0, wrist_now = pose(20, (0.1, 0.2, 0)), pose(95, (0.3, 0.4, 0.1))
        obj_a, obj_b = pose(0, (0.2, 0.4, 0)), pose(73, (0.2, 0.4, 0))
        a = carried_pose(wrist_now, grasp_offset(wrist0, obj_a))
        b = carried_pose(wrist_now, grasp_offset(wrist0, obj_b))
        np.testing.assert_allclose(a[:3, 3], b[:3, 3])
        self.assertAlmostEqual(turn_degrees(obj_a[:3, :3].T @ a[:3, :3]),
                               turn_degrees(obj_b[:3, :3].T @ b[:3, :3]))

    def test_whole_experiment_can_change_room_coordinates(self):
        room_change = pose(47, (3, 4, 5))
        wrist0, obj0, wrist_now = pose(12), pose(31, (0.2, 0.3, 0.1)), pose(60, (0.2, 0.1, 0))
        expected = room_change @ carried_pose(wrist_now, grasp_offset(wrist0, obj0))
        actual = carried_pose(room_change @ wrist_now,
                              grasp_offset(room_change @ wrist0, room_change @ obj0))
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_missing_depth_does_not_become_a_camera_observation(self):
        samples = [(1.0, pose(), 1.0, 0), (2.0, pose(30), 2.0, 0)]
        rows = comparison_rows(samples, np.array([1.0]), np.array([[0.1, 0, 0]]),
                               pose(position=(0.1, 0, 0)), np.eye(3), 0.05)
        self.assertTrue(rows[0]["stereo_available"])
        self.assertFalse(rows[1]["stereo_available"])
        self.assertTrue(np.isnan(rows[1]["camera"]).all())
        self.assertTrue(np.isnan(rows[1]["difference_cm"]))
        self.assertTrue(np.isfinite(rows[1]["pose"]).all())
        self.assertEqual(rows[1]["source"], "fixed_wrist_offset_assumption")
        with tempfile.TemporaryDirectory() as directory:
            write_results(rows, Path(directory))
            with (Path(directory) / "pose.csv").open() as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(saved[1]["stereo_x"], "")
            self.assertEqual(saved[1]["difference_cm"], "")
            self.assertAlmostEqual(float(saved[1]["turned_deg"]), 30)
            self.assertAlmostEqual(float(saved[1]["tilt_deg"]), 0)
            self.assertAlmostEqual(float(saved[1]["wrist_m00"]), np.cos(np.radians(30)))

    def test_time_matching_rejects_stale_samples(self):
        self.assertIsNone(nearest_index([1, 2], 1.5, 0.05))
        self.assertEqual(nearest_index([1, 2], 1.04, 0.05), 0)
        self.assertEqual(nearest_index([1], 1.05, 0.05), 0)
        self.assertIsNone(nearest_index([], 1, 0.05))

    def test_rejects_nonrigid_or_invalid_initial_poses(self):
        for invalid in (np.ones((3, 3)), np.full((4, 4), np.nan),
                        np.diag([1, 1, -1, 1]), np.diag([2, 1, 1, 1])):
            with self.assertRaises(ValueError):
                checked_pose(invalid)



class TimeAlignmentTests(unittest.TestCase):
    def test_initial_camera_and_wrist_are_matched_at_the_observation_time(self):
        # The camera observes x=.1 at t0. By the reference time the wrist moved .2 m.
        # That same object point should now be x=.3, while its wrist offset stays .1.
        initial,offset=initial_frame_at_reference(pose(position=(.2,0,0)),pose(),np.array([.1,0,0]))
        np.testing.assert_allclose(initial[:3,3],[.3,0,0],atol=1e-12)
        np.testing.assert_allclose(offset[:3,3],[.1,0,0],atol=1e-12)
        np.testing.assert_allclose(carried_pose(pose(position=(.4,0,0)),offset)[:3,3],[.5,0,0])

    def test_short_bracket_rejects_extrapolation_and_long_gaps(self):
        self.assertEqual(short_bracket([1.,1.033],1.02,.08),(0,1))
        self.assertIsNone(short_bracket([1.,1.2],1.02,.08))
        self.assertIsNone(short_bracket([1.,1.033],.99,.08))
        self.assertEqual(short_bracket([1.,1.033],1.,.08),(0,0))

    def test_vio_interpolates_rotation_and_position_at_the_frame_time(self):
        matrices=np.array([pose(0,(0,0,0)),pose(90,(.2,0,0))])
        matrix,support,gap=vio_at_time(np.array([1.,1.1]),matrices,1.05,.05,['one','one'])
        np.testing.assert_allclose(matrix,pose(45,(.1,0,0)),atol=1e-12)
        self.assertAlmostEqual(gap,.05)

    def test_vio_does_not_interpolate_across_a_tracking_restart(self):
        self.assertIsNone(vio_at_time(np.array([1.,1.1]),np.array([pose(),pose(90)]),1.05,.05,['one','two']))

    def test_vio_long_gap_keeps_only_a_nearby_measured_support(self):
        matrices=np.array([pose(),pose(90)])
        self.assertIsNone(vio_at_time(np.array([1.,1.3]),matrices,1.15,.05))
        got=vio_at_time(np.array([1.,1.3]),matrices,1.02,.05)
        np.testing.assert_array_equal(got[0],matrices[0])

    def test_camera_comparison_uses_the_same_glasses_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"trajectory.csv"
            path.write_text("time_s,device_x,device_y,device_z,world_x,world_y,world_z\n1.05,1,0,0,99,99,99\n")
            times,points=camera_rows(path,(np.array([1.,1.1]),np.array([pose(),pose(90)]),['one','one']))
            np.testing.assert_allclose(points,[[2**-.5,2**-.5,0]],atol=1e-12)


class ComparisonTests(unittest.TestCase):
    def test_outline_check_reports_departure_without_moving_the_point(self):
        from compare_pose import outline_distance
        mask=np.zeros((30,30),dtype=np.uint8);mask[10:20,10:20]=1
        uv=np.array([25.,15.]);original=uv.copy()
        distance,inside=outline_distance(mask,uv)
        self.assertFalse(inside);self.assertAlmostEqual(distance,6)
        np.testing.assert_array_equal(uv,original)
        self.assertEqual(outline_distance(mask,np.array([15.,15.])),(0.,True))
        self.assertEqual(outline_distance(mask,None),(None,False))

    def test_changed_camera_settings_reject_the_old_export(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(project_paths,"OUTPUTS",Path(directory)):
                folder=project_paths.run_dir("pick_01",create=True)
                config=project_paths.runs()["pick_01"].copy()
                (folder/"camera_source.json").write_text(json.dumps(dict(inputs=project_paths.camera_settings("pick_01",config))))
                config['prompt_x']=str(int(config['prompt_x'])+1)
                with self.assertRaises(ValueError):project_paths.check_camera_source("pick_01",config)


class IntervalReviewTests(unittest.TestCase):
    def test_contact_proposal_cannot_silently_become_a_grasp_reference(self):
        with self.assertRaises(ValueError):
            reviewed_interval(dict(pose_from_s="1",pose_to_s="2",pose_mode="wrist_offset",
                                   interval_source="existing_contact_proposal",pose_note="not reviewed"))

    def test_invalid_interval_is_rejected_before_reading_raw_data(self):
        for start,end in [(2,1),(-1,2),(float("nan"),2),(1,float("inf"))]:
            with self.assertRaises(ValueError):
                reviewed_interval(dict(pose_from_s=start,pose_to_s=end,pose_mode="camera_control"))

    def test_every_selected_hold_has_an_explicit_video_review_note(self):
        for config in project_paths.runs().values():
            reviewed_interval(config)
            if config["pose_mode"] == "wrist_offset":
                self.assertTrue(config["pose_note"])
                self.assertEqual(config["hand"],"right")


class ControlTests(unittest.TestCase):
    def test_unheld_bowl_keeps_real_scatter_without_object_rotation(self):
        times=np.array([1.,2.])
        points=np.array([[.1,.2,.3],[.11,.18,.31]])
        rows=control_rows([],times,points,"right",.05)
        with tempfile.TemporaryDirectory() as directory:
            write_results(rows,Path(directory))
            with (Path(directory)/"pose.csv").open() as stream:
                saved=list(csv.DictReader(stream))
        for source, row in zip(points,saved):
            np.testing.assert_allclose([float(row[f"object_m{i}3"]) for i in range(3)],source)
            self.assertEqual(row["turned_deg"],"")
            self.assertEqual(row["tilt_deg"],"")
            self.assertEqual(row["object_m00"],"")
            self.assertEqual(row["wrist_m00"],"")
            self.assertEqual(row["hand"],"right")

    def test_control_records_separate_wrist_timestamp_only_when_nearby(self):
        rows=control_rows([(1.01,pose(),1.01,0)],np.array([1.,2.]),np.zeros((2,3)),"right",.05)
        self.assertEqual(rows[0]["wrist_time_s"],1.01)
        self.assertTrue(np.isnan(rows[1]["wrist_time_s"]))
        self.assertTrue(np.isnan(rows[1]["wrist"]).all())

    def test_video_line_break_preserves_both_sides_of_a_tracking_gap(self):
        from animate_pose import broken_path
        points=np.array([[1.,2.,3.],[4.,5.,6.],[7.,8.,9.]])
        shown=broken_path(points,np.array([0.,.033,.3]))
        self.assertEqual(len(shown),4)
        self.assertTrue(np.isnan(shown[2]).all())
        np.testing.assert_array_equal(shown[3],points[2])


class StereoContinuityTests(unittest.TestCase):
    def test_large_depth_jump_is_rejected_and_nearby_depth_is_supported(self):
        from refine_object_pose import supported_depth
        self.assertFalse(supported_depth(.74,.53))
        self.assertTrue(supported_depth(.55,.53))
        self.assertFalse(supported_depth(None,.53))
        self.assertFalse(supported_depth(float('nan'),.53))


class OutputPathTests(unittest.TestCase):
    def test_all_outputs_use_one_task_and_recording_structure(self):
        folder = project_paths.run_dir("pour_02")
        self.assertEqual(folder.relative_to(project_paths.OUTPUTS).as_posix(),
                         "pouring/pour_02")

    def test_bowl_stays_with_its_source_recording(self):
        path = project_paths.run_dir("scoop_01_bowl")
        self.assertEqual(path.relative_to(project_paths.OUTPUTS).as_posix(),
                         "scooping/scoop_01/objects/bowl")

    def test_written_artifact_is_discovered_under_same_label(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(project_paths, "OUTPUTS", Path(directory)):
                path = project_paths.artifact("pick_01", "pose.csv")
                path.write_text("time_s\n")
                self.assertEqual(project_paths.saved_labels("pose.csv"), ["pick_01"])
                self.assertEqual(project_paths.label_for(path), "pick_01")

    def test_unknown_task_is_rejected(self):
        with self.assertRaises(ValueError):
            project_paths.run_dir("unknown")


if __name__ == "__main__":
    unittest.main()
