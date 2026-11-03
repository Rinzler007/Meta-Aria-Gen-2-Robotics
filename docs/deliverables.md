# The output files and how to read them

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
| `object_<name>_pose.png` | The turn angle with the carry shaded, the axis, the translation, how the object was held at the start and three matrices |
| `object_<name>_pose_moments.png` | Six moments of the recording with the pose drawn under each |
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
chose when the session started, which depends on where the wearer was facing. So `world_x`
points a different way in every recording.

`tools/view_frame.py` works out the turn about the vertical that points those axes the way
the wearer was facing, giving x across the body to their right, y away from them and z
against gravity. Every figure and every video in this project is drawn in those axes.
Running the tool prints a table and writes nothing.

Only the two horizontal axes move and they move by a turn about the vertical, so every
distance and every angle is identical to the trajectory file.

For eg. the three takes of the grip task are one spoon carried across a table three times.
In room coordinates their travel lands on whichever axis the odometry picked. In these axes
all three put it across the body, at 31.2, 28.9 and 32.7 cm.

The odometry needs about a second before it calls a pose good and four of our windows open
before that, for eg. `grip_01` opens at 0.42 s while its first good pose lands at 1.12 s.
Those four take the facing from the earliest good pose and the tool prints how far it
reached. The wearer is standing at a table in that opening second, turning 0.0 to 8.6
degrees in the first half second and 0.5 to 12.0 degrees in the first whole one, so the
longest reach costs about ten degrees of yaw.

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
| `frame` | Which frame of the tracked window this is, counting from its first frame |
| `time_s` | Seconds from the first colour frame of the recording |
| `since_touch_s` | Seconds since your hand closed on the object, so it starts at zero |
| `turned_deg` | How far the object has turned since your hand closed on it |
| `axis_x`, `axis_y`, `axis_z` | The axis it turned about, as a unit vector |
| `grip_wander_cm` | How far the object drifts inside the hand while it is held |
| `m00` … `m23` | The top three rows of T, read across. The fourth row is always 0 0 0 1 |
| `room_m00` … `room_m23` | The same pose written in the room, keeping which way the object faced at the start |

**This file holds the held stretch only.** The first row is the frame your hand closed on
the object and the last row is the frame you let go. The window the pipeline tracked is
wider than that on purpose, because the tracker needs a run up before the touch. Those
extra frames are left out here. Their positions are still in the trajectory file.

So `frame` does not start at zero. It starts at whichever frame of the window the touch
landed on, which keeps it meaning the same thing as `frame` in the trajectory file beside
it. That is what lets the two be joined.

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

### Where the pose sits

The pose sits at the object's place, with the object's own position and the hand's
orientation. The glasses report the wrist and they never report which way a spoon faces,
so while the grip holds we treat the object as rigidly attached to the wrist.

| Part of the pose | Where it comes from | How far it is from the hand |
| --- | --- | --- |
| Position | The object's own 3D points | 9.3 to 23.9 cm from the wrist, depending on the object |
| Orientation | The wrist, from the hand tracker | It is the hand's, carried to the object |

Every pose here is therefore the object's pose up to one fixed offset between the hand's
axes and the object's own. Nothing in a video can measure that offset. It stays the same
for as long as the object is held, so it changes none of the turning and none of the path.

### Which way the hand's own axes point

The hand tracker gives the wrist as a full pose. What its three axes mean on a real hand is
not written down anywhere, so we measured it, by putting all 21 landmarks into the wrist's
own frame across 135 samples from two recordings.

| Where it sits in the wrist's frame | x | y | z |
| --- | --- | --- | --- |
| The five fingertips | −10.3 to −7.5 cm | −5.8 to −4.8 | −1.5 to +2.6 |
| The knuckles | −11.1 to −8.7 cm | −3.5 to −2.9 | −3.1 to +1.7 |
| The palm | −7.3 cm | −1.7 | +0.4 |
| The wrist itself | 0 | 0 | 0 |

So **−x runs along the hand towards the fingers**, with every fingertip 7 to 11 cm out that
way. **−y is the way the palm faces**, which is why the tips sit about 2 cm further along
−y than the knuckles when the fingers curl. **z runs across the hand from the little finger
to the thumb**, the thumb at +2.6 cm and the little finger at −1.5.

That lets the `room_m` block at the touch be read in words. Here is how each take began.

| Take | The fingers point | The palm faces |
| --- | --- | --- |
| scoop_01 | forward, a little left | down |
| scoop_02 | down, a little left | left |
| scoop_03 | down and forward | back and left |
| pour_01 | forward | left |
| pour_02 | forward | left |
| pour_03 | forward | left |
| pick_01 | forward | left |
| pick_02 | forward | left |
| pick_03 | forward | down and left |
| grip_01 | forward and down | left |
| grip_02 | forward, a little left | down |
| grip_03b | down and forward | left and forward |

The three pours begin within a few degrees of each other, which is what three takes of one
action should look like. The three grips begin as much as 140.3 degrees apart.

### Two numbers for the turning

The turn panel prints two numbers. The first is how far the wrist turned since the hand
closed on the object. The second is how far it turned once the object was actually moving,
which is the part shaded green.

Both are needed. A demonstration has two parts. You pick the object up, you may hold it
still for a while, then you carry it. Our takes hold still for anything from 0.1 to 4.0
seconds and the wrist turns the whole time. So the first number cannot be used to compare
two takes, because one of them may have four seconds of stirring inside it. The second
number leaves that out. Three takes of scooping read 117, 160 and 71 by the first number
and 100, 98 and 97 by the second.

### Which block to read

The `m` columns are measured from the moment your hand closed on the object, so the first
row is the identity and every row answers "how far has it turned since I picked it up".

The `room_m` columns are the same pose written in the room, so they also carry which way the
object was facing when the window opened.

**A robot needs the `room_m` block.** Told only that a jug turned 94 degrees, an arm still
has to be told which way the jug was pointing when the pouring started. The room block is
also what makes two takes comparable, since both are then written in one shared frame.
Three takes of gripping begin as much as 140 degrees apart, which the room block is what
records.

Anchoring the `m` block on the touch helps with the same problem from the other side. All
three takes start at the same event in the action.

`tools/object_pose.py --check` verifies the two blocks agree, by measuring the room block
from its own first frame and confirming it reproduces the relative block.

One consequence follows. The translation in the `m` block is written in the first
frame's own directions, so its three numbers are something other than the room's x, y and
z. Its length is the distance travelled, which is why the check above compares lengths. The
`room_m` block beside it holds the same position in the room's own axes.
`tools/render_pose.py --formula` draws every one of these columns beside the matrix it came
from.

### Seeing a pose

A plot of the turn angle is a plot of one number worked out from the pose. To see the pose
itself, `tools/animate_pose.py` writes an mp4 with the recording playing on one side and
three arrows on the other, drawn at the object's place in the room and turning exactly as
the matrix says. The arrows are the three columns of R from the `room_m` block, so they are
the way the object is actually facing at that instant.

**They do not begin lined up with the room.** On the first frame they show how the hand was
really holding the object at the moment it closed. An arm has to be told that before a
turn of 94 degrees means anything.

Whose axes are these ? The hand's, carried to the object's place. The glasses report the
wrist and they never report which way a spoon faces, so while the grip holds we treat the
object as rigidly attached to the wrist. Every pose in this repository is therefore the
object's pose up to one fixed offset between the hand's axes and the object's own, which
nothing in a video can measure. That offset stays the same for as long as the object is
held, so it changes none of the turning and none of the path.

The videos land in `videos/` and all thirteen are committed, so a fresh clone can watch
them without the recordings. `--still` writes the same thing as one picture of six moments
into `outputs/`.

### Checking the poses are real

```bash
python3 tools/object_pose.py --check
```

It reads the committed pose files and tests nine properties on all 3,697 frames: that
`R Rᵀ = I`, that `det R = +1`, that `T(0) = I`, that the angle column matches
`arccos((tr R − 1)/2)`, that the axis is a unit vector, that `T⁻¹ = [Rᵀ, −Rᵀt]` undoes `T`,
that `T(a→b) T(b→c) = T(a→c)`, that rewriting a rotation in other axes leaves its angle
alone and that
the room block reproduces the relative block. Every one holds to the precision the csv
stores.

The eighth test is the argument the pose rests on. While the object is gripped it sits at
some fixed offset `X` from the wrist that we never measure, so the object's movement is
`X⁻¹` times the wrist's movement times `X`. Sandwiching a rotation between a turn and
its reverse leaves the trace alone, so it leaves the angle alone. The object therefore turns by exactly the same angle as the wrist
whatever `X` happens to be, which is what makes the wrist's rotation worth reporting as the
object's.

## How to read the cloud figure

`object_<name>_cloud.png` has four panels. The top row is the object. The bottom row is
where it went. Keeping those two apart is the whole point. Drawing every frame's points at
the position the object held in that frame makes a smear in which the object and the path
are both invisible.

**One frame** is the surface both cameras could see at a single instant. It is thin and it
shows one side only, because depth comes from matching what the two forward cameras each
saw. Each of them only ever sees the near face.

**The object** is every frame carried back into the object's own frame, where the object
stands still and the path falls away. It is drawn as a density, since a hundred thousand
dots at any readable size paint a solid block. The dark core is the object. The pale halo
is stereo noise. That halo is where the haze comes from.

**The path from above** and **the height against time** are the trajectory, drawn with no
surface points at all so the line is the only thing to read. The start is a circle and the
finish is a cross. The path is in the wearer's axes, so across the page is across the body
in every recording. Its window is square and both axes carry the same centimetre, so a
carry that runs one way still looks like a carry that runs one way.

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
| `touch_release.csv` | When each hand closed on its object and when it let go | `touch_release.py` |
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
| `wrist_world_frame_summary.csv`, `.png` | The hand measured across all twelve recordings | `notebooks/wrist_world_frame.ipynb` |
| `wrist_scoop_01_device_vs_room.png` | One hand path drawn in both frames, side by side | `notebooks/wrist_world_frame.ipynb` |

## Checks against outside data

`outputs/` holds our own twelve recordings alone. These two files come from Meta's Pilot
Dataset, so they live in their own folder.

| File | What is in it | Written by |
| --- | --- | --- |
| `contact_vs_pilot_<name>.csv` | Our contact calls beside Meta's labels, frame by frame | `check_contact_against_pilot.py` |
| `depth_vs_pilot.csv` | Our stereo depth beside Meta's depth maps, point by point | `check_depth_against_pilot.py` |
