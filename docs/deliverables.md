# The output files

*Start with [the README](../README.md). For how these are produced, read
[docs/how-it-works.md](how-it-works.md).*

Every file lands in `outputs/`. `<name>` is the object, for example `pour_02`.

| File | What it holds |
| --- | --- |
| `object_<name>_trajectory.csv` | Where the object was, one row per frame |
| `object_<name>_clouds.npz` | The object's 3D points, kept frame by frame |
| `object_<name>_pose.csv` | The 4 by 4 pose per frame, from the touch to the release |
| `object_<name>_cloud.png` | The object and the path it took, four panels |
| `object_<name>_pose.png` | The turning, the axis, the movement and three matrices |
| `object_<name>_pose_moments.png` | Six moments of the recording with the pose under each |

## The trajectory

`object_<name>_trajectory.csv` is the main deliverable. One row per frame.

| Column | Meaning |
| --- | --- |
| `frame` | Which frame of the window this is, counting from zero |
| `time_s` | Seconds from the first colour frame of the recording |
| `n_points` | How many 3D points were found on the object that frame |
| `device_x`, `device_y`, `device_z` | Where the object is, measured from the glasses, in metres |
| `world_x`, `world_y`, `world_z` | Where the object is in the room, in metres |

**Use the world columns.** The device columns move when the head moves, so a motionless
object appears to travel in them. The world columns have the head taken out.

## The point clouds

`object_<name>_clouds.npz` holds one array per frame plus the two trajectories.

| Key | Shape | Contents |
| --- | --- | --- |
| `frame_000` … `frame_NNN` | `(N, 3)` | The object's points for that frame, in room coordinates |
| `trajectory_world` | `(N, 4)` | Frame number, then the centre in room coordinates |
| `trajectory_device` | `(N, 5)` | Frame number, the centre seen from the glasses, then the point count |

`N` changes from frame to frame, from a few hundred points on a spoon to a couple of
thousand on a jug, because it depends on how much of the object both cameras could see.

```python
import numpy as np
z = np.load("outputs/object_scoop_01_clouds.npz")
frame_60 = z["frame_060"]            # (N, 3) in metres, room coordinates
path = z["trajectory_world"][:, 1:]  # the trajectory on its own
```

`tools/export_ply.py` writes a PLY beside each one for CloudCompare or MeshLab. The PLY has
every frame stacked together, so the frame each point came from is lost. Use the npz for
work and the PLY for looking.

## The pose

`object_<name>_pose.csv` holds one 4 by 4 matrix per frame. SE(3) is the standard way
robotics writes down that an object is in one place and turned one way.

    T = [ R  t ]      R is 3 by 3 and says which way it is turned
        [ 0  1 ]      t is 3 by 1 and says where it is

| Column | Meaning |
| --- | --- |
| `frame` | Which frame of the window this is |
| `time_s` | Seconds from the first colour frame of the recording |
| `since_touch_s` | Seconds since the hand closed on the object, so it starts at zero |
| `turned_deg` | How far the object has turned since the hand closed on it |
| `axis_x`, `axis_y`, `axis_z` | The axis it turned about, as a unit vector |
| `grip_wander_cm` | How far the object drifts inside the hand while it is held |
| `m00` … `m23` | The top three rows of T, read across. The fourth row is always 0 0 0 1 |
| `room_m00` … `room_m23` | The same pose written in the room |

This file covers the held stretch only. Its first row is the frame the hand closed on the
object and its last row is the frame it let go.

### The two sets of columns

The `m` columns are measured from the moment the hand closed. Their first row is all ones
down the diagonal, so every row answers how far the object has turned since it was picked
up.

The `room_m` columns are the same pose written in the room, so they also carry which way
the object was facing at the start. A robot arm needs both. Told only that a jug turned 94
degrees it still has to be told which way the jug was pointing when the pouring began.

Three takes of gripping begin as much as 140 degrees apart, which is why the starting
orientation has to be kept.

### When the turn reads zero

`turned_deg` is zero on the first row of every pose file, which is the frame the hand
closed on the object. Zero is a moment and not a hand position. No way of holding a spoon
counts as zero degrees.

Three things follow and all three matter when reading a graph.

| What happens | What the number does |
| --- | --- |
| The object comes back to how it was first held | It falls back to zero |
| The object is turned a full circle | It reads zero, because it is an angle between two positions |
| The object stops moving while held 60 degrees over | It stays at 60 |

### What is measured and what is borrowed

The translation is the object's own position, taken from its 3D points.

The rotation is the wrist's, because the glasses report which way a hand is turned and say
nothing about objects. Every pose here is therefore the object's pose up to one fixed
offset between the hand's directions and the object's own. That offset stays the same for
as long as the object is held, so it changes neither the turning nor the path.

## The object that nobody holds

One of the thirteen is the red bowl in `scoop_01`. It is in the set because an object that
never moves is how the error bar is measured. Its position is one fixed place, the middle
of every sighting. The scatter around that place is the 1.47 cm this project quotes.

## Checking the poses are real

```bash
python3 tools/object_pose.py --check
```

This reads the committed pose files and tests nine properties on every frame. A rotation
times its own transpose gives the identity. Its determinant is plus one. The first row is
the identity. The angle column matches the matrix it came from. The axis is a unit vector.
The inverse undoes the transform. Movements chain by multiplying. Rewriting a rotation in
other axes leaves its angle alone. And the room columns reproduce the relative ones.

It passes on 3,697 frames across the thirteen objects. This tests the arithmetic. Whether
the glasses measured the right thing is a different question, which `docs/status.md`
covers.

## Everything else in outputs

| File | What it holds |
| --- | --- |
| `object_summary.csv`, `.png` | Every run in one table and one figure |
| `repeatability.csv`, `repeatability_phase.csv`, `.png` | Whether the three takes of a task agree |
| `touch_release.csv` | When each hand closed on its object and when it let go |
| `grasp_intervals.csv`, `.png` | When a hand is holding something, from the hand shape |
| `grip_from_object.csv` | How close the hand came to the object, frame by frame |
| `object_head_motion.csv` | How far the glasses moved during each window |
| `se3_formula.png` | The pose matrix drawn beside every column of the pose file |
| `room_frame_bowl.png` | The bowl in both frames, which gives the error bar |
| `outline_shrinks.png` | The tracked outline at the start of a clip beside it later |
