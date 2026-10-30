# What comes out and how to read it

Dasharadhan set the scope as two things per recording. The path an object travels while
somebody moves it around. Also the point cloud belonging to that object. This file says what
those look like on disk, so somebody working on the robot side can use them without reading
any of our code.

Everything lives in `outputs/`. Distances are in metres, except in the figures, which are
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
| `object_<name>_pose.csv` | The 4 by 4 pose per frame, measured from the window's first frame |
| `object_<name>_pose.png` | The turn angle, the axis, the translation and three matrices |
| `object_<name>_pose_moments.png` | Six moments of the recording with the pose drawn under each |
| `object_<name>_view.csv` | The same path with its axes named right, forward and up |
| `object_<name>_model.npz` | Every frame pooled into the object's own frame |
| `object_<name>_model_refined.npz` | The same, with each frame fitted to the model |
| `object_<name>_cloud_world.ply` | Every point stacked, for CloudCompare or MeshLab |

The PLY and the two model files are not in git. They hold nothing the `_clouds.npz` does
not. `tools/export_ply.py` and `tools/object_model.py` rebuild them in seconds from files
that are committed.

## The trajectory

One row per frame.

| Column | Meaning |
| --- | --- |
| `frame` | Counts from the start of the window, never from the start of the recording |
| `time_s` | Seconds from the first colour frame of the recording |
| `n_points` | How many 3D points were found on the object in this frame |
| `device_x`, `device_y`, `device_z` | The object centre as the glasses see it |
| `world_x`, `world_y`, `world_z` | The object centre in the room |

The two sets of coordinates are the same instant described twice. The difference between
them is the whole point of this project. The device frame moves with the wearer's
head. The room frame stays put. The README explains why that matters.

A robot learning the movement needs the room frame. The device frame is there so anybody
can check the correction for themselves.

## Axes a viewer can name

The room frame's vertical is gravity. Its two horizontal axes are whatever the odometry
chose when the session started, from wherever the wearer happened to be facing, so
`world_x` points a different way in every recording. Watch a clip where the arm sweeps
left and right, look at the graph beside it. The line climbs an axis labelled y.

`tools/view_frame.py` turns the room about the vertical until the axes face the way the
wearer was facing when the window opened. It writes `object_<name>_view.csv`. The axes keep
the names x, y and z. What changes is that they now point somewhere a person can name.

| Column | Meaning |
| --- | --- |
| `frame`, `time_s` | Which frame it is and when it happened |
| `x_cm` | Across the body to the wearer's right, the direction an arm sweeps in |
| `y_cm` | Away from the wearer, towards whatever they are working on |
| `z_cm` | Against gravity |
| `turned_deg` | How far the object has turned, which this does not change |
| `axis_x`, `axis_y`, `axis_z` | The axis it turned about, in these same directions |

All three are measured from the object's position in the window's first frame. Only the
two horizontal axes move and only by a turn about the vertical, so no distance and no angle
is different from the trajectory file. The axes acquire names.

The three takes of the grip task are one spoon carried across a table three times. In room
coordinates their travel lands on whichever axis the odometry picked. Here all three put it
on `x_cm`, at 31.4, 32.0 and 31.3 cm.

## The point clouds

`object_<name>_clouds.npz` holds one array per frame plus the two trajectories.

| Key | Shape | Contents |
| --- | --- | --- |
| `frame_000` … `frame_NNN` | `(N, 3)` | The object's points for that frame, in room coordinates |
| `trajectory_world` | `(N, 4)` | Frame number, then the centre in room coordinates |
| `trajectory_device` | `(N, 5)` | Frame number, the centre as the glasses see it, then the point count |

`N` differs from frame to frame, from a few hundred on a spoon to a couple of thousand on a
jug, because it depends on how much of the object both cameras could see.

```python
import numpy as np
z = np.load("outputs/object_scoop_01_clouds.npz")
frame_60 = z["frame_060"]            # (N, 3) in metres, room coordinates
path = z["trajectory_world"][:, 1:]  # (N, 3) the trajectory on its own
```

The PLY holds the same points with the frames concatenated. That is convenient for looking
at and lossy for anything else, since the frame each point came from is gone. Use the npz
for work and the PLY for opening in a viewer.

## The SE(3) pose

`object_<name>_pose.csv` holds one 4 by 4 matrix per frame.

    T = [ R  t ]      R is 3 by 3, which way the object is turned
        [ 0  1 ]      t is 3 by 1, where the object is

Writing a point as four numbers ending in 1 makes the turn and the shift a single
multiplication, `p' = T p`. A chain of movements is then a product of matrices. Undoing one
is an inverse. That is how a measurement moves between frames of reference.

| Column | Meaning |
| --- | --- |
| `frame`, `time_s` | Which frame it is and when it happened |
| `turned_deg` | How far the object has turned since the first frame |
| `axis_x`, `axis_y`, `axis_z` | The axis it turned about, as a unit vector |
| `grip_wander_cm` | How far the object drifts inside the hand across the window |
| `m00` … `m23` | The top three rows of T, read across. The fourth row is always 0 0 0 1 |
| `room_m00` … `room_m23` | The same pose written in the room, so it keeps the starting attitude |

**The two halves come from different places and it matters.** The translation is the
object's own position, taken from the 3D points the stereo recovered inside its outline.
The rotation is the wrist's, because the glasses never report which way an object is
facing. So the pose says where the object is from measuring the object. It says which way
the object is turned from measuring the hand holding it.

You can check the first half for yourself. The length of the translation in this file
equals the distance the object travelled in `object_<name>_trajectory.csv`, to 0.000 cm on
nine of the thirteen recordings. The rest differ because hand samples arrive at 30 Hz while
frames arrive at their own rate. A resting object also gets one fixed pose on purpose.

The second half is the assumption the whole pose rests on.
`tools/check_pose_against_hot3d.py` is what tests it. A gripped object turns as far as the
wrist to a median of 0.26 degrees.

**Which block to read.** The `m` columns are measured from the window's first frame, so row
zero is the identity and they say how far the object has turned since. The `room_m` columns
are the same pose written in the room, so they also say which way it was facing when the
window opened.

A robot needs the second. Told only that a jug turned 94 degrees, an arm still has to be
told which way the jug was pointing when the pouring began. The room block is also what
makes two takes comparable, since both are then written in one frame. Measured from their
own first frames, three takes of scooping start as much as 114 degrees apart while every
one of them reads as the identity, which is why the earlier repeatability numbers were as
loose as they were.

`tools/object_pose.py --check` verifies the two agree, by measuring the room block from its
own first frame and confirming it reproduces the relative block. That also means the translation is written in the first frame's own
directions, so its three numbers are not the room's x, y and z. Its length is the distance
travelled. That is why the check above compares lengths. For a position in named
directions use `object_<name>_view.csv`. `tools/render_pose.py --formula` draws every one of these columns beside the
matrix it came from.

### Seeing a pose

A plot of the turn angle is a plot of one number worked out from the pose. To see the pose
itself, `tools/animate_pose.py` writes an mp4 with the recording playing on one side and
three arrows on the other, drawn at the object's place in the room and turning exactly as
the matrix says. The arrows are the three columns of R, which are the object's own x, y and
z directions seen from the room.

The object's orientation at the start of a window is unknown, since nothing says what
counts as the front of a spoon. The arrows therefore begin lined up with the room's own
axes. Every turn after that is measured. The turning is real. The starting orientation
is a choice.

The videos land in `videos/`, which is not in git. `--still` writes the same thing as one
picture of six moments into `outputs/`, which is.

### Checking the poses are real

```bash
python3 tools/object_pose.py --check
```

It reads the committed pose files and tests, on all 3,035 frames, that `R R^T = I`, that
`det R = +1`, that `T(0) = I`, that the angle column matches `arccos((tr R - 1)/2)`, that
the axis is a unit vector, that `T^-1 = [R^T, -R^T t]` undoes `T`, that
`T(a->b) T(b->c) = T(a->c)` and that conjugating a rotation leaves its angle alone. Every
one holds to the precision the csv stores.

That last test is the argument the pose rests on. While the object is gripped it sits at
some fixed offset `X` from the wrist that nobody can measure, so the object's movement is
`X^-1` times the wrist's movement times `X`. Conjugating leaves the trace alone, so it
leaves the angle alone. The object therefore turns by exactly the same angle as the wrist
whatever `X` happens to be. That is what makes the wrist's rotation worth reporting as the
object's.

## How to read the cloud figure

`object_<name>_cloud.png` has four panels. The top row is the object. The bottom row is
where it went. Keeping them apart is the whole point, because an earlier version drew every
frame's points at the position the object held in that frame, which made a smear in which
neither the object nor the path could be seen.

**One frame** is the surface both cameras could see at a single instant. It is thin and it
is only ever one side, because depth comes from matching what the two forward cameras each
saw and neither can see round the back.

**The object** is every frame carried back into the object's own frame, where the object
stands still and the path falls away. It is drawn as a density, since a hundred thousand
dots at any readable size paint a solid block. The dark core is the object. The pale halo
is stereo noise. That halo is where the haze comes from.

**The path from above** and **the height against time** are the trajectory, drawn with no
surface points at all so the line is the only thing to read. The start is a circle and the
finish is a cross.

The object pooled into its own frame comes out at these sizes.

| Object | Stacked along its path | Pooled into its own frame |
| --- | --- | --- |
| Spoons | 34 to 43 cm | 14 to 22 cm |
| Soup tins | 56 to 77 cm | 14 to 16 cm |
| Red bowl, which never moves | 25 cm | 24 cm |
| Jugs | 54 to 60 cm | 47 to 52 cm |

The first three are the right sizes for those objects. The bowl barely changes, because it
never moves, so its stack was already the object. The jugs are two to three times too wide,
which `docs/status.md` explains.

## Everything else in outputs/

The files above are written once per recording. These are written once for the whole set.
They are the measurements and the checks that stand behind the deliverables.

| File | What it holds | Written by |
| --- | --- | --- |
| `object_summary.csv`, `.png` | Every run in one table and one figure | `object_summary.py` |
| `object_head_motion.csv` | How far the glasses moved during each window | `object_head_motion.py` |
| `grasp_intervals.csv`, `.png` | When the hand closed on something, from its shape | `grasp_intervals.py` |
| `grip_from_object.csv` | When the hand touched the object, from the distance | `grip_from_object.py` |
| `grip_features.csv` | Every hand shape scored, to show none does better | `grip_features.py` |
| `object_rotation.csv` | The turn from the object's shape beside the turn from the wrist | `object_rotation.py` |
| `repeatability.csv` | Whether three takes agree over the whole window | `repeatability.py` |
| `repeatability_phase.csv` | The same over the same share of every grip | `repeatability.py --phase` |
| `repeatability.png` | Those two side by side, three dots per task | `repeatability.py --figure` |
| `proposed_prompts.csv` | Where the rule puts the prompt, with whether it lands | `propose_prompt.py` |
| `proposed_prompts_phase.csv` | The same at the phase aligned window start | `propose_prompt.py --phase` |
| `room_frame_bowl.png` | The still bowl in both frames, on one scale | `check_room_frame.py --figure` |
| `tracker_follows_the_hand.png` | Where the outline goes when the object is put down | `score_masks.py --figure` |
| `outline_shrinks.png` | The tracked outline at the start of a clip beside it later on | `check_tracking.py --zoom` |
| `outline_story.png` | The same, with a third panel showing where re-pointing sends it | `check_tracking.py --retrack-at` |
| `se3_formula.png` | Every column of the pose file beside the matrix it came from | `render_pose.py --formula` |
| `contact_vs_pilot_<name>.csv` | Our contact against Meta's labels, frame by frame | `check_contact_against_pilot.py` |
| `depth_vs_pilot.csv` | Our stereo depth against Meta's depth maps | `check_depth_against_pilot.py` |
| `wrist_world_frame_summary.csv`, `.png` | The hand measured across all twelve recordings | `wrist_world_frame.ipynb` |
| `wrist_scoop_01_device_vs_room.png` | One hand path drawn in both frames | `wrist_world_frame.ipynb` |

## Two warnings about using this data

**Do not use path length.** Adding up the distance between consecutive frames measures how
steady the object's centre is. It does not measure how far the object went. A spoon's centre moves about
0.2 cm between frames and a translucent jug's about 1.9 cm, so the jug totals 287 cm while
staying inside a 21 cm box. Net displacement and the box diagonal use only positions, so
neither accumulates this.

**Look at the frames before trusting a run.** The pipeline watches the mask area, which
catches an outline collapsing onto a highlight or swallowing the table. It cannot see
whether the outline is on the right object, since a mask sliding from a spoon onto a bowl
of similar size keeps its area.

```bash
python3 tools/check_tracking.py scoop_01
```

That draws eight frames spread across the window with the outline on each. A flag from the
area check is a request to look, never a verdict, since an object carried away from the
camera shrinks without anything going wrong. No flag is not a guarantee either.
