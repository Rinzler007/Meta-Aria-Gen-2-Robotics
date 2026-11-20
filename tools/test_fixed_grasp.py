#!/usr/bin/env python3
"""Check the fixed-grasp calculation using motions whose answers are known.

Run python3 tools/test_fixed_grasp.py. These tests check arithmetic and missing-data
handling. Real object-pose accuracy requires independent observations.
"""

import project_paths
from unittest.mock import patch

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fixed_grasp import (camera_rows, carried_pose, checked_pose, comparison_rows, grasp_offset,
                         nearest_index, position_at_time, tilt_degrees,
                         wrist_in_room, write_results)
from shared import turn_degrees


def pose(angle=0, position=(0, 0, 0)):
    """Make a known turn about room Z with an optional position, in metres."""
    a = np.radians(angle)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    T[:3, 3] = position
    return T


class FixedGraspTests(unittest.TestCase):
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



class OutputPathTests(unittest.TestCase):
    def test_approaches_share_task_and_recording_structure(self):
        original = project_paths.run_dir("pour_02")
        carried = project_paths.run_dir("pour_02", "fixed_grasp")
        self.assertEqual(original.relative_to(project_paths.OUTPUTS).as_posix(),
                         "original/pouring/pour_02")
        self.assertEqual(carried.relative_to(project_paths.OUTPUTS).as_posix(),
                         "fixed_grasp/pouring/pour_02")

    def test_bowl_stays_with_its_source_recording(self):
        path = project_paths.run_dir("scoop_01_bowl")
        self.assertEqual(path.relative_to(project_paths.OUTPUTS).as_posix(),
                         "original/scooping/scoop_01/objects/bowl")

    def test_written_artifact_is_discovered_under_same_label(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(project_paths, "OUTPUTS", Path(directory)):
                path = project_paths.artifact("pick_01", "pose.csv")
                path.write_text("time_s\n")
                self.assertEqual(project_paths.saved_labels("pose.csv"), ["pick_01"])
                self.assertEqual(project_paths.label_for(path), "pick_01")

    def test_unknown_approach_is_rejected(self):
        with self.assertRaises(ValueError):
            project_paths.run_dir("pick_01", "unknown")


if __name__ == "__main__":
    unittest.main()
