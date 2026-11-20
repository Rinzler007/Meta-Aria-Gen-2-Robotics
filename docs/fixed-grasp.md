# Compare camera tracking with wrist tracking

This branch tests one estimated object point carried with the right wrist.
The original pipeline and its results remain available.

## Watch the comparison

Three panels play at the same time: the recording, the original camera path
and the new wrist-based path.

* [Can pickup and placement](../outputs/fixed_grasp/picking/pick_01/comparison.mp4).
* [Pouring](../outputs/fixed_grasp/pouring/pour_02/comparison.mp4).

Both graphs use the same drawing helpers as the existing pose videos. The
middle graph contains only the camera path, with an orange current point. The
right graph contains only the wrist-based path, with a black current point.
Pale grey shows each method's complete route as context. Both graphs share the
same initial point, fixed axes, centimetre scale and viewing direction.
Matching dots on the recording are calculated using the camera calibration.
The red, green and blue arrows and the common angle caption use the same
recorded wrist orientations in both graphs. This compares position methods;
it does not compare independent object-rotation measurements.

## Follow the calculation

The code keeps the starting relationship between the wrist and object fixed.

1. Read the existing camera-derived object positions.
2. Read Meta's right-wrist pose and combine it with the nearby accepted glasses
   pose to express the wrist in the room.
3. At the selected grasp moment, take a camera position within 0.05 seconds
   of the actual wrist sample. Calculate the object's relationship to the wrist.
4. Carry that point with the wrist while keeping the relationship fixed.
   Compare it with the separate camera position at each time.

```text
object_in_wrist = inverse(wrist_at_start) × object_at_start
object_now = wrist_now × object_in_wrist
```

The starting object position and wrist pose must refer to the same moment.
This corrects an earlier trial that could attach a pre-pickup position to a
wrist that had already moved. Missing camera observations remain missing in the
camera columns. The wrist prediction is labelled separately.

The starting axes are chosen parallel to the room axes. They are not measured
object-specific axes. The grasp and end times are selected from the footage:
1.6 to 6.05 seconds for the can and 2.7 to 11.4 seconds for pouring. These are
reviewed intervals, not measured contact events or verified rigid-grip boundaries.
The videos start at the recording's beginning and include one second after
the tracked interval. The title shows time since grasp, wrist turn and tilt.

## Read the rotation correctly

The angle values come from wrist tracking under a fixed-grip assumption.

`turned_deg` is the shortest full 3D orientation difference from the reference.
`tilt_deg` compares the chosen frame's starting and current up directions.
For an initially upright object, turning around the upright direction leaves
tilt unchanged. The source times, both angles and both poses are in one CSV.

The can ends around 3.5 degrees of tilt change and 35.1 degrees of full turn.
Pouring ends around 15.4 degrees of tilt change and 16.8 degrees of full turn.
A return to exactly the same physical orientation should give an angle near
zero. These wrist-derived results have not verified that return. No ending
angle is reset or forced to zero.

The raw-data audit reproduces the saved poses. Faster head-pose matching does
not remove the mismatch. Background matching supports the recorded head rotation,
but does not establish object rotation. An independent object-feature check was
inconclusive. Physical object-rotation accuracy remains unresolved.

## Reproduce the results

Use the environment in [Running the project](running.md) and the original raw recordings.
The default destination is `outputs/fixed_grasp/<task>/<recording>/`.
The producer stops if that folder already exists, preserving its previous result.
The renderer and audit tool accept the same recording label.

```bash
python3 tools/test_fixed_grasp.py

# Create a new result when its destination does not already exist.
python3 tools/fixed_grasp.py pick_01 --grasp-s 1.6 --end-s 6.05
python3 tools/animate_comparison.py pick_01 --context-s 1
python3 tools/check_pose_comparison.py pick_01 --background

python3 tools/fixed_grasp.py pour_02 --grasp-s 2.7 --end-s 11.4
python3 tools/animate_comparison.py pour_02 --context-s 1
python3 tools/check_pose_comparison.py pour_02 --background
```

To repeat the calculation while keeping the existing result, give the producer a
new folder with `--output-dir`. Give the renderer and audit that same folder with
`--directory`. These overrides are for separate trials. The normal published
results use the shared folder structure in the [output guide](deliverables.md).

## Find the important files

Each retained file has one role.

| Tool | Role |
| --- | --- |
| `tools/fixed_grasp.py` | Calculate the carried point and save the poses, angles and source times. |
| `tools/animate_comparison.py` | Reuse the original pose-video drawing helpers and add the comparison path and image dots. |
| `tools/check_pose_comparison.py` | Rebuild poses from raw data and check the saved values. |
| `tools/test_fixed_grasp.py` | Test known motions, head compensation, return to zero and missing data. |

| File in each `outputs/fixed_grasp/<task>/<recording>/` folder | Contents |
| --- | --- |
| `pose.csv` | Camera positions, predicted object poses, measured wrist poses, both angles and matching times. Positions are metres and angles are degrees. |
| `summary.json` | Starting point, reference time, fixed transform and assumptions. |
| `comparison.mp4` | Recording and live comparison graph. |
| `render.json` | Video filename within this folder, display axes and timing checks. |
| `audit.json` | Raw-data reconstruction, endpoint findings and head-pose checks. |

The CSV stores the first three rows of each 4 by 4 pose matrix. Its bottom row
is always `[0, 0, 0, 1]`. Camera and VIO timestamps remain separate from the wrist
timestamp so their alignment can be inspected.

Smoothing trials, duplicate angle tables, preview images and detailed diagnostic
dumps were removed from this branch. A verified copy of the earlier work is
preserved outside the repository. Raw recordings and baseline results were kept.
