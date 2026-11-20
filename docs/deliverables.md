# Reading the saved results

[Start here](../README.md) | [How it works](how-it-works.md) | [Current limitations](status.md)

Use `pour_02` as the example below. Each approach has its own folder. Within
it, the task and recording tell you where to look. Both approaches use the name
`pose.csv` for their pose export.

## Find one recording's results

Everything for one run sits together, including its video.

```text
outputs/
  original/
    pouring/pour_02/
      recording.mp4
      trajectory.csv
      pose.csv
      clouds.npz
      cloud.png
      pose.png
      pose_moments.png
      pose.mp4
    scooping/scoop_01/
      ...
      objects/bowl/
        trajectory.csv
        pose.csv
        clouds.npz
        ...
    picking/pick_01/...
    gripping/grip_01/...
  fixed_grasp/
    pouring/pour_02/
      pose.csv
      comparison.mp4
      summary.json
      render.json
      audit.json
    picking/pick_01/
      ...
  summaries/
    object_summary.csv
    repeatability.csv
    touch_release.csv
    ...
  diagnostics/
    room_frame_bowl.png
    se3_formula.png
    outline_shrinks.png
```

`original` contains the earlier pipeline's results for all thirteen object runs.
`fixed_grasp` contains the wrist-carried-point comparison for the two recordings
reviewed on this branch. The same task names are used in both: `pouring`,
`scooping`, `picking` and `gripping`.

The bowl belongs to the `scoop_01` recording, so its separate object results sit
in `objects/bowl`. The shared colour recording stays in the parent recording folder.

The pose CSV is the file to share when discussing position and orientation.
The original `trajectory.csv` is also retained because it contains camera positions
outside the shorter pose interval and supplies several plots and calculations.
Keeping both preserves those measurements. The cloud archives and optional local
PLY, model and wide-layout figures stay with the same recording too.

Reports that compare recordings live in `summaries`. General diagnostic pictures
live in `diagnostics`. The path rules are defined once in
[project_paths.py](../tools/project_paths.py), which the notebook and tools use.

## Start with the picture you recognise

Open `outputs/original/pouring/pour_02/pose.mp4`. The recording plays on the left. On the right,
the black dot is one estimated object position and the growing line joins earlier
positions. The grey line gives the whole displayed route. Red, green and blue are
the wrist's directions, drawn at the object position.

The usual graph axes are x across the wearer to their right, y away from them
and z up. These display axes are fixed using the glasses' facing direction near
the window start. They stay fixed as the video plays. The coloured wrist arrows
turn inside them. The same saved position data also supplies the static trajectory plots.

## The main files

These filenames belong to `outputs/original/pouring/pour_02/`.

| File | What you can inspect |
| --- | --- |
| `trajectory.csv` | One position for each processed frame with a usable stereo result. |
| `clouds.npz` | The retained 3D surface points, separated by successful frame. |
| `pose.csv` | Position and wrist-based orientation, with a turning angle. |
| `cloud.png` | A surface snapshot, combined-cloud attempt and two path plots. |
| `pose.png` | Turning and movement plots with pose matrices. |
| `pose_moments.png` | Selected video moments beside the corresponding pose drawings. |
| `pose.mp4` | Recording and estimated pose shown together over time. |

## The trajectory table

A CSV is a plain-text table that Python or a spreadsheet can read.

| Column | Meaning |
| --- | --- |
| `frame` | Requested video frame within the processing window, starting at zero. Missing results leave gaps. |
| `time_s` | Requested sample time in seconds from the first colour frame. |
| `n_points` | Number of retained 3D locations averaged for this position. |
| `device_x`, `device_y`, `device_z` | Representative position relative to the glasses, in metres. |
| `world_x`, `world_y`, `world_z` | That position expressed in the recording's room frame, in metres. |

Use the world columns to study movement through the room. Each recording has its
own room frame, so coordinate values from two takes do not describe a shared origin.
The reported position is the mean of retained visible surface locations. Which
surface parts are recovered can change during the action.

```python
import csv

with open("outputs/original/pouring/pour_02/trajectory.csv") as f:
    rows = list(csv.DictReader(f))

first = rows[0]
print("Time in the recording:", first["time_s"], "seconds")
print("Position in metres:", [first["world_" + a] for a in "xyz"])
```

## How to read the four cloud panels

The figure made by `render_object_cloud.py` usually has two rows. With `--row`,
the same four panels appear in a single row. Read the panel titles.

**One frame.** Imagine pausing the tin video and finding a 3D location on each
visible detail that gives a usable stereo match. Every dot is one of those
locations. Together they describe part of the visible surface. The graph shows
a side view in centimetres, centred on that snapshot. Thin regions and holes
are places where few or no points survived the depth and mask checks. The tool
chooses the frame containing the most retained points for this example panel.

**The object, every frame pooled.** The code tries to combine many surface
snapshots into one shape. It subtracts the estimated object position at each
time and tries to undo the turning. The renderer divides the side view into
small hexagons. It counts how many projected points land in each hexagon and
draws higher counts darker. A dark patch is an area where many estimates overlap.

The displayed width is the diagonal of the XYZ bounding box after trimming the
outer 1 percent at each end of each coordinate. It describes the reconstructed
cloud's spread. This checkout's alignment has a frame mismatch, described in
[status](status.md#the-combined-cloud-needs-an-alignment-review). A compact or
dark shape alone does not establish reconstruction accuracy.

**The path from above.** Every dot is one saved object position, as if looking
down at the table. Colour advances through time. A circle marks the start and a
cross marks the finish. The displayed displacement is the straight distance
between those two positions. It differs from the distance along the whole route.

**The height against time.** Left to right is elapsed time from the first saved
trajectory row. Up and down is height relative to the displayed starting
position, in centimetres. A rise shows the estimated object being lifted.

The notebook also produces a picture stacking all frames' points in room
coordinates. That picture contains the route as well as the surface. A large
stack can come from a small object being carried across the table.

## Reading the point-cloud archive in Python

An NPZ is a compressed collection of named NumPy arrays. The coordinates are in metres.

| Key | Contents |
| --- | --- |
| `frame_000`, `frame_001`, ... | An array of XYZ surface locations for each successful frame, in room coordinates. |
| `trajectory_world` | Requested frame number followed by room X, Y and Z, for successful frames. |
| `trajectory_device` | Requested frame number, device X, Y and Z then point count. Includes failed frames with NaNs. |

The cloud keys count successful frames consecutively. After a failed frame,
`frame_060` need not mean requested video frame 60. Match the sorted cloud keys
to the ordered trajectory CSV rows or `trajectory_world` rows.

```python
import numpy as np

with np.load("outputs/original/pouring/pour_02/clouds.npz") as z:
    keys = sorted(k for k in z.files if k.startswith("frame_"))
    first_surface = z[keys[0]]  # One XYZ row per retained surface point.
    path = z["trajectory_world"][:, 1:4]
```

The PLY export stacks those surface points into a file for a 3D viewer. Use the
NPZ when the time or frame each group came from matters. A model NPZ is the
separate attempted combination made by `object_model.py`.

## The pose table

This checkout writes 32 columns per pose row. A row combines a position with an
orientation. Read the [method guide](how-it-works.md#10-compare-the-current-orientation-with-the-start)
for the relative rotation and angle calculation.

| Column group | Meaning |
| --- | --- |
| `frame` | Wrist sample index within the window. This differs from the trajectory's frame index. |
| `time_s` | Wrist sample time in seconds from the first colour frame. |
| `since_touch_s` | Time since the first retained pose row. Usually anchored near the estimated touch. |
| `turned_deg` | Shortest wrist orientation change from that reference, from 0 to 180 degrees. |
| `axis_x`, `axis_y`, `axis_z` | Direction of the relative rotation axis, in the reference frame. Empty where the calculation leaves it undefined. |
| `grip_wander_cm` | Median distance of object-in-wrist offsets from their median, over the retained interval. One summary value repeated on each row. |
| `m00` through `m23` | Top three rows of the relative 4 by 4 pose matrix. |
| `room_m00` through `room_m23` | Top three rows of the pose in room coordinates. |

For a matrix, the first digit is the row and the second is the column, counting
from zero. Columns 0 to 2 describe directions. Column 3 gives position in metres.
The omitted bottom row is always `0 0 0 1`.

The relative matrix is `inverse(room_start) × room_now`. Its first row of saved
poses is identity because it compares the reference with itself. Its position
columns describe displacement expressed in the initial reference axes. The
room columns retain room position and the initial wrist orientation for moving objects.

The intended interval is the estimated hold. If no touch/release is available
or the detected interval is too short, the implementation keeps the full window.
It also gives an object classified as stationary one fixed median position and
identity orientation. That identity orientation is assigned by the code.

**Important in this checkout:** a pose row without an object position within
50 milliseconds retains the wrist position. There is no source column marking
that substitution. Use the trajectory CSV to inspect camera-derived object
positions. See [the confirmed limitations](status.md#pose-positions-can-fall-back-to-the-wrist).

### Reading the turning angle

Zero means the wrist matches its starting orientation. Stopping while tipped
60 degrees keeps the angle near 60. Returning to the start brings it near zero.
A full turn also ends near zero because this compares orientations. Total turn
in a summary is a separate calculation adding changes between successive samples.

### Combining files by time

Do not join pose and trajectory files using `frame` or row number. One is based
on wrist samples and the other on requested video frames. Match `time_s` with an
explicit tolerance and retain a missing result if no sample is close enough.
The pose builder uses 0.05 seconds for its object-position match.

The pose video trims 0.2 seconds at either end of a sufficiently long hold for
display. Its displayed elapsed clock starts at the trimmed trajectory time,
while `turned_deg` keeps the pose file's original reference. These origins can
differ, so check `time_s` and `since_touch_s` when comparing exact moments.

## Other useful outputs

| File | What it helps inspect |
| --- | --- |
| `object_summary.csv`, `.png` | Saved position counts, cloud counts and movement measures per run. |
| `repeatability.csv`, `repeatability_phase.csv`, `.png` | Differences between three takes, with optional phase selection. |
| `touch_release.csv` | Estimated touch/release times and the stationary-object classification. |
| `grasp_intervals.csv`, `.png` | Hand-shape proposals for holding periods. |
| `grip_from_object.csv` | Hand-to-object distances. |
| `object_head_motion.csv` | Glasses movement during each window. |
| `room_frame_bowl.png` | Stationary bowl positions before and after the room conversion. |
| `se3_formula.png` | Pose-matrix illustration with all column groups in the current CSV schema. |
| `outline_shrinks.png` | Example outline-size changes for inspection. |

## What the nine pose checks mean

`python3 tools/object_pose.py --check` reads saved pose files and checks:

1. The rotation preserves lengths and angles.
2. Its determinant is +1, as required for a proper rotation.
3. The first relative pose is identity.
4. The saved angle agrees with the saved rotation matrix.
5. Defined rotation axes have unit length.
6. Applying a transform and its inverse returns to the start.
7. Chaining relative movements agrees with the direct movement.
8. Expressing the same rotation in another fixed orientation preserves its angle.
9. The relative matrices agree with the room matrices and their first pose.

The checks passed on the current 3,697 saved pose rows. They check numerical
consistency. Physical position and object-angle accuracy need separate evidence.
