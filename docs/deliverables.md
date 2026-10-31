# What comes out and how to read it

*Start with [the README](../README.md). For how these files get made, read `docs/how-it-works.md`.*

This file is the reference for the output files. Somebody working on the robot side should
be able to use our results from this page alone, with no need to read our code.

Everything lands in `outputs/`. Distances are in metres, except in the figures, which are
labelled in centimetres because that is easier to read off a picture.

## The files

The pipeline writes these for each recording.

| File | What it holds |
| --- | --- |
| `object_<name>_trajectory.csv` | The object centre, frame by frame, in both frames of reference |
| `object_<name>_clouds.npz` | The object's 3D points, kept frame by frame |
| `object_<name>_cloud.png` | The object and the path it took, four panels |

The tools in step 7 of `docs/running.md` then add these.

| File | What it holds |
| --- | --- |
| `object_<name>_pose.csv` | The 4 by 4 pose per frame |
| `object_<name>_pose.png` | The turn angle, the axis, the translation and three matrices |
| `object_<name>_pose_moments.png` | Six moments of the recording with the pose drawn under each |
| `object_<name>_view.csv` | The same path with its axes named right, forward and up |
| `object_<name>_model.npz` | Every frame pooled into the object's own frame |
| `object_<name>_model_refined.npz` | The same, with each frame fitted to the model |
| `object_<name>_cloud_world.ply` | Every point stacked, for CloudCompare or MeshLab |

The PLY and the two model files stay out of git. They hold the same information as
`_clouds.npz`. `tools/export_ply.py` and `tools/object_model.py` rebuild them in
seconds from files that are committed.

## The trajectory

One row per frame.

| Column | Meaning |
| --- | --- |
| `frame` | Counts from the start of the window, never from the start of the recording |
| `time_s` | Seconds from the first colour frame of the recording |
| `n_points` | How many 3D points were found on the object in this frame |
| `device_x`, `device_y`, `device_z` | The object centre as the glasses see it |
| `world_x`, `world_y`, `world_z` | The object centre in the room |

Those two sets of coordinates describe the same instant twice. The difference between
them is the whole point of this project. The device frame rides along on the wearer's head.
The room frame stays put while people walk about in it. `docs/how-it-works.md` step 6
explains the conversion.

A robot learning the movement needs the room frame. The device frame sits beside it so
anybody can check the correction for themselves.

## Axes a viewer can name

The room frame's vertical is gravity. Its two horizontal axes are whatever the odometry
happened to choose when the session started, which depends on where the wearer was facing.
So `world_x` points a different way in every recording. Watch a clip where the arm sweeps
left and right, then look at the graph beside it: the line climbs an axis labelled y.

`tools/view_frame.py` turns the room about the vertical until the axes face the way the
wearer was facing when the window opened, writing `object_<name>_view.csv`.

| Column | Meaning |
| --- | --- |
| `frame`, `time_s` | Which frame it is and when it happened |
| `x_cm` | Across the body to the wearer's right, the direction an arm sweeps in |
| `y_cm` | Away from the wearer, towards whatever they are working on |
| `z_cm` | Against gravity |
| `turned_deg` | How far the object has turned, which this rotation leaves alone |
| `axis_x`, `axis_y`, `axis_z` | The axis it turned about, in these same directions |

All three positions are measured from the object's place in the window's first frame. The
two horizontal axes move and they move by a turn about the vertical, so every distance and
every angle is identical to the trajectory file. The axes simply acquire names.

For eg. the three takes of the grip task are one spoon carried across a table three times.
In room coordinates their travel lands on whichever axis the odometry picked. Here all
three put it on `x_cm`, at 31.4, 32.0 and 31.3 cm.

## The point clouds

`object_<name>_clouds.npz` holds one array per frame plus the two trajectories.

| Key | Shape | Contents |
| --- | --- | --- |
| `frame_000` … `frame_NNN` | `(N, 3)` | The object's points for that frame, in room coordinates |
| `trajectory_world` | `(N, 4)` | Frame number, then the centre in room coordinates |
| `trajectory_device` | `(N, 5)` | Frame number, the centre as the glasses see it, then the point count |

`N` changes from frame to frame, from a few hundred on a spoon to a couple of thousand on a
jug, because it depends on how much of the object both cameras could see at that instant.

```python
import numpy as np
z = np.load("outputs/object_scoop_01_clouds.npz")
frame_60 = z["frame_060"]            # (N, 3) in metres, room coordinates
path = z["trajectory_world"][:, 1:]  # (N, 3) the trajectory on its own
```

The PLY holds the same points with every frame concatenated. That is convenient for looking
at and lossy for anything else, since the frame each point came from is gone. Use the npz
for work and the PLY for opening in a viewer.

## The SE(3) pose

`object_<name>_pose.csv` holds one 4 by 4 matrix per frame. SE(3) is the standard way
robotics writes down "an object is here, turned this way".

    T = [ R  t ]      R is 3 by 3, which way the object is turned
        [ 0  1 ]      t is 3 by 1, where the object is

Writing a point as four numbers ending in 1 turns a rotation and a shift into one
multiplication, `p' = T p`. A chain of movements then becomes a product of matrices and
undoing one becomes an inverse. That is how a measurement travels between frames of
reference.

| Column | Meaning |
| --- | --- |
| `frame`, `time_s` | Which frame it is and when it happened |
| `turned_deg` | How far the object has turned since the first frame |
| `axis_x`, `axis_y`, `axis_z` | The axis it turned about, as a unit vector |
| `grip_wander_cm` | How far the object drifts inside the hand across the window |
| `m00` … `m23` | The top three rows of T, read across. The fourth row is always 0 0 0 1 |
| `room_m00` … `room_m23` | The same pose written in the room, keeping the starting attitude |

### The two halves come from different places

**The translation is the object's own position**, taken from the 3D points the stereo
recovered inside its outline. **The rotation is the wrist's**, because the glasses report
which way a hand is turned while staying silent about objects.

You can check the first half yourself. The length of the translation in this file equals
the distance the object travelled in `object_<name>_trajectory.csv`, to 0.000 cm on nine of
the thirteen recordings. The rest differ because hand samples arrive at 30 Hz while frames
arrive at their own rate. A resting object gets one fixed pose on purpose.

The second half is the assumption the whole pose rests on and
`tools/check_pose_against_hot3d.py` is what tests it. A gripped object turns as far as the
wrist to a median of 0.26 degrees. `docs/how-it-works.md` step 7 explains why that holds.

### Which block to read

The `m` columns are measured from the window's first frame, so row zero is the identity and
every row answers "how far has it turned since the demonstration began".

The `room_m` columns are the same pose written in the room, so they also carry which way the
object was facing when the window opened.

**A robot needs the `room_m` block.** Told only that a jug turned 94 degrees, an arm still
has to be told which way the jug was pointing when the pouring started. The room block is
also what makes two takes comparable, since both are then written in one shared frame.
Measured from their own first frames, three takes of scooping begin as much as 114 degrees
apart while every one of them reads as the identity, which is why the earlier repeatability
numbers were as loose as they were.

`tools/object_pose.py --check` verifies the two blocks agree, by measuring the room block
from its own first frame and confirming it reproduces the relative block.

One consequence is worth flagging. The translation in the `m` block is written in the first
frame's own directions, so its three numbers are something other than the room's x, y and
z. Its length is the distance travelled, which is why the check above compares lengths. For
a position in directions a person can name, read `object_<name>_view.csv`.
`tools/render_pose.py --formula` draws every one of these columns beside the matrix it came
from.

### Seeing a pose

A plot of the turn angle is a plot of one number worked out from the pose. To see the pose
itself, `tools/animate_pose.py` writes an mp4 with the recording playing on one side and
three arrows on the other, drawn at the object's place in the room and turning exactly as
the matrix says. The arrows are the three columns of R, which are the object's own x, y and
z directions seen from the room.

The object's orientation at the start of a window is unknown, since there is no definition
of what counts as the front of a spoon. The arrows therefore begin lined up with the room's
own axes. Every turn after that is measured. **The turning is real and the starting
orientation is a choice.**

The videos land in `videos/`, which git ignores. `--still` writes the same thing as one
picture of six moments into `outputs/`, which git keeps.

### Checking the poses are real

```bash
python3 tools/object_pose.py --check
```

It reads the committed pose files and tests nine properties on all 3,035 frames: that
`R Rᵀ = I`, that `det R = +1`, that `T(0) = I`, that the angle column matches
`arccos((tr R − 1)/2)`, that the axis is a unit vector, that `T⁻¹ = [Rᵀ, −Rᵀt]` undoes `T`,
that `T(a→b) T(b→c) = T(a→c)`, that conjugating a rotation leaves its angle alone and that
the room block reproduces the relative block. Every one holds to the precision the csv
stores.

The eighth test is the argument the pose rests on. While the object is gripped it sits at
some fixed offset `X` from the wrist that nobody can measure, so the object's movement is
`X⁻¹` times the wrist's movement times `X`. Conjugating leaves the trace alone, so it
leaves the angle alone. The object therefore turns by exactly the same angle as the wrist
whatever `X` happens to be, which is what makes the wrist's rotation worth reporting as the
object's.

## How to read the cloud figure

`object_<name>_cloud.png` has four panels. The top row is the object. The bottom row is
where it went. Keeping those two apart is the whole point, because an earlier version drew
every frame's points at the position the object held in that frame, which made a smear in
which the object and the path were both invisible.

**One frame** is the surface both cameras could see at a single instant. It is thin and it
shows one side only, because depth comes from matching what the two forward cameras each
saw. Each of them only ever sees the near face.

**The object** is every frame carried back into the object's own frame, where the object
stands still and the path falls away. It is drawn as a density, since a hundred thousand
dots at any readable size paint a solid block. The dark core is the object. The pale halo
is stereo noise. That halo is where the haze comes from.

**The path from above** and **the height against time** are the trajectory, drawn with no
surface points at all so the line is the only thing to read. The start is a circle and the
finish is a cross.

Pooling every frame into the object's own frame gives these sizes.

| Object | Stacked along its path | Pooled into its own frame |
| --- | --- | --- |
| Spoons | 34 to 43 cm | 14 to 22 cm |
| Soup tins | 56 to 77 cm | 14 to 16 cm |
| Red bowl, which never moves | 25 cm | 24 cm |
| Jugs | 54 to 60 cm | 47 to 52 cm |

The first three are the right sizes for those objects. The bowl barely changes, because it
never moves, so its stack was already the object. The jugs come out two to three times too
wide, which `docs/status.md` explains.

## Everything else in outputs/

The files above are written once per recording. These are written once for the whole set
and they are the measurements and the checks standing behind the deliverables.

| File | What it holds | Written by |
| --- | --- | --- |
| `object_summary.csv`, `.png` | Every run in one table and one figure | `object_summary.py` |
| `object_head_motion.csv` | How far the glasses moved during each window | `object_head_motion.py` |
| `grasp_intervals.csv`, `.png` | When the hand closed on something, from its shape | `grasp_intervals.py` |
| `grip_from_object.csv` | When the hand touched the object, from the distance | `grip_from_object.py` |
| `grip_features.csv` | Every hand shape scored, to show that none does better | `grip_features.py` |
| `object_rotation.csv` | The turn from the object's shape beside the turn from the wrist | `object_rotation.py` |
| `repeatability.csv` | Whether three takes agree over the whole window | `repeatability.py` |
| `repeatability_phase.csv` | The same over the same share of every grip | `repeatability.py --phase` |
| `repeatability.png` | Those two side by side, three dots per task | `repeatability.py --figure` |
| `proposed_prompts.csv` | Where the rule puts the prompt, with whether it lands | `propose_prompt.py` |
| `proposed_prompts_phase.csv` | The same at the phase aligned window start | `propose_prompt.py --phase` |
| `room_frame_bowl.png` | The still bowl in both frames, on one scale | `check_room_frame.py --figure` |
| `tracker_follows_the_hand.png` | Where the outline goes when the object is put down | `score_masks.py --figure` |
| `outline_shrinks.png` | The tracked outline at the start of a clip beside it later on | `check_tracking.py --zoom` |
| `outline_story.png` | The spoon outline shrinking, then landing on the bowl | `check_tracking.py --retrack-at` |
| `se3_formula.png` | Every pose column drawn beside the matrix it came from | `render_pose.py --formula` |
| `contact_vs_pilot_<name>.csv` | Our contact calls beside Meta's labels, frame by frame | `check_contact_against_pilot.py` |
| `depth_vs_pilot.csv` | Our stereo depth beside Meta's depth maps, point by point | `check_depth_against_pilot.py` |
| `wrist_world_frame_summary.csv`, `.png` | The hand measured across all twelve recordings | `notebooks/wrist_world_frame.ipynb` |
| `wrist_scoop_01_device_vs_room.png` | One hand path drawn in both frames, side by side | `notebooks/wrist_world_frame.ipynb` |
