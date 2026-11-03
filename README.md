# Meta Aria Gen 2 Robotics

Advanced Project II, Stony Brook University.

## What this project produces

Two things per object, from the glasses alone.

| | File, one per object | Size of it |
| --- | --- | --- |
| The path the object travels through the room | `outputs/object_<name>_trajectory.csv` | 4,826 frames carry a 3D position across 13 objects |
| The point cloud of the object | `outputs/object_<name>_clouds.npz`, plus `object_<name>_cloud_world.ply` to open in CloudCompare or MeshLab | 128,553 to 1,011,167 points per object |

Thirteen objects across twelve recordings, because `scoop_01` carries a second one. The
path is in room coordinates, so it is the object moving and never the head. A typical
position is good to **1.47 cm**, measured on a bowl that nobody touches.

Everything else in this repository exists to produce those two files, to check them or to
draw them.

| Extra | Where |
| --- | --- |
| The object's pose, so an arm knows which way it was held | `outputs/object_<name>_pose.csv` |
| A picture of the object and its path | `outputs/object_<name>_cloud.png` |
| A video of the recording beside the pose | `videos/<name>_pose.mp4` |

## The job in one paragraph

A person puts on a pair of camera glasses and does an everyday kitchen job with their
hands. They pour from a jug. They scoop with a spoon. They pick a tin off the table. The
glasses record it. This project reads that recording and works out where the object went
and what shape it is.

The glasses are the only equipment. The object has an ordinary life: it sits on a table,
somebody picks it up, nobody sticks a marker on it and nobody draws around it by hand.

## Start here

Read these three things in this order.

1. **The rest of this file.**
2. **`docs/how-it-works.md`**, which is the journey of one recording from raw video to a
   path through the room. Every step also says which file and which notebook cell does that
   step, so it can be read with the code open beside it.
3. **Run the three commands** under "Try it in two minutes" below, so you see real output.

## Navigation

Find your question on the left.

| What you want                                 | Where to go                                             |
| --------------------------------------------- | ------------------------------------------------------- |
| How it works step by step with the code named | **`docs/how-it-works.md`**                              |
| What is inside every output file              | `docs/deliverables.md`                                  |
| Which command to type and in what order       | `docs/running.md`                                       |
| What the 33 tools are for                     | `docs/running.md`, "The 33 tools"                       |
| How accurate it is and what is still open     | `docs/status.md`                                        |
| How the pose is anchored on the touch         | `docs/status.md`, "How the pose is anchored"            |
| Approaches set aside so you skip them         | `docs/status.md`, "Approaches set aside"                |
| Which recordings exist with a video of each   | `docs/recordings.md`                                    |
| How to make a new recording                   | `docs/glasses_runbook.md`                               |
| The week by week history                      | `reports/`                                              |
| The pipeline itself as readable code          | **`notebooks/object_pipeline.ipynb`**                   |
| One result file per recording                 | `outputs/`                                              |

## Where the code lives

There are two kinds of code here.

**The pipeline is the notebook.** `notebooks/object_pipeline.ipynb` turns a recording into
results. It is a notebook on purpose, so each step's output sits directly
under the code that produced it. Its cell outputs are committed, so it can be read without
being run. To produce all twelve results at once, `tools/run_all_objects.py` drives it.

**The tools are everything around it.** They prepare a run, check a result, draw a figure or
score the work against outside data. They are grouped by job in `docs/running.md`.

This is the map from the eight steps in `docs/how-it-works.md` to the code that does each.

| Step | What happens | Where it lives |
| --- | --- | --- |
| 0 | Choose the window from the action, with no hand picking | `tools/auto_window.py --action` |
| 1 | Somebody points at the object, once | `tools/object_runs.csv`, helped by `tools/find_prompt.py` |
| 2 | SAM 2 draws the outline and carries it both ways | notebook cells 8 and 10, alarm in cell 12 |
| 3 | The two cameras give distance | notebook cell 14 |
| 4 | A pixel plus a distance becomes a 3D point | notebook cell 18 |
| 5 | Keep only the points on the object | notebook cell 18 |
| 6 | Convert out of the head and into the room | notebook cells 18 and 20 |
| 7 | Take the orientation from the wrist | `tools/object_pose.py` |
| 8 | Write it down as one 4 by 4 matrix | `tools/object_pose.py` |
| 9 | Start the pose at the moment the hand touches | `tools/touch_release.py` |
| 10 | The live graph beside the video | `tools/animate_pose.py` |

Six helpers that more than one tool needs live in `tools/shared.py`. Nothing else is shared,
so every other tool can be read on its own.

## The output files

Point the pipeline at one recording and it fills `outputs/` with these.

| File                             | What it holds                                              |
| -------------------------------- | ---------------------------------------------------------- |
| `object_<name>_trajectory.csv`   | Where the object was, frame by frame                       |
| `object_<name>_pose.csv`         | The pose from the touch to the release, as a 4 by 4 matrix |
| `object_<name>_clouds.npz`       | The object's 3D points, kept frame by frame                |
| `object_<name>_cloud.png`        | A picture of the object and the path it took               |
| `object_<name>_pose_moments.png` | The recording, with the object's axes drawn underneath     |

Open `outputs/object_pour_02_pose_moments.png` to see one. The top row is the recording and
the bottom row is the object's pose at that same moment, so you can watch the jug tip over
and watch the drawn axes tip with it.

## Try it in two minutes

```bash
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
pip install -r requirements.txt
```

The recordings are 5.1 GB and git ignores them. These three commands read files that are
committed, so they run on a fresh clone with no recordings and no downloads.

```bash
python3 tools/object_summary.py      # every recording in one table
python3 tools/repeatability.py       # whether the three takes of a task agree
python3 tools/object_pose.py --check # proves the poses are real rigid body transforms
```

Every tool answers `--help`. The help text says what that tool is for and what it found.

## What the glasses can and cannot do

The glasses are Meta Aria Gen 2. They look like normal glasses with no screen. While
recording they save video at 30 frames a second. A chip inside also works out two useful
extras on its own: 21 points on each hand, plus where the glasses themselves are in the
room.

Here is the gap this project exists to fill. The glasses have plenty to say about hands and
about the wearer's own head. About objects they are silent. There is no depth sensor and no
object detector on the device. Everything we report about an object is worked out
afterwards from the raw camera images.

## Why anybody wants this

Teaching a robot usually means an expert driving the robot by hand, over and over, in a
room full of motion capture cameras. That is slow and it is expensive. If a pair of glasses
on an ordinary person's face can produce the same lesson, then the lesson can be recorded
in a real kitchen by somebody who has never met a robot.

The long term aim is a wheelchair user looking at a cup and a robot arm bringing it to
them. This project is the first piece: learn to see where the cup went. The robot arm
belongs to a later project.

## Every file and what it does

```
README.md              this file
requirements.txt       the Python packages the project needs
.gitignore             what git leaves out, with the reason beside each line
```

### `outputs/` the results

Six files for each of the thirteen objects. `<name>` is the recording, for eg. `pour_02`.

```
object_<name>_trajectory.csv     THE PATH. Where the object was, one row per frame
object_<name>_clouds.npz         THE POINT CLOUD. The object's 3D points, frame by frame
object_<name>_pose.csv           Which way the object was facing, frame by frame
object_<name>_cloud.png          Picture of the object and the path it took
object_<name>_pose.png           Picture of the turning, the axis and the movement
object_<name>_pose_moments.png   Six moments of the video with the pose drawn under each
```

Then one of each of these, covering all the recordings together.

```
object_summary.csv .png   Every recording in one table and one picture
touch_release.csv         When the hand closed on each object and when it let go
repeatability.csv         Whether the three takes of a task agree
repeatability_phase.csv   The same, measured over the same stretch of each take
repeatability.png         The three takes of each task drawn together
grasp_intervals.csv .png  When a hand is holding something, from the hand shape alone
grip_from_object.csv      How close the hand came to the object, frame by frame
grip_features.csv         Whether the shape of a hand says it is holding something
object_head_motion.csv    How far the wearer's head moved during each recording
object_rotation.csv       The turning worked out from the object's shape, as a cross check
proposed_prompts.csv      Where a rule would place the click point
proposed_prompts_phase.csv  The same rule scored over the grip only
se3_formula.png           The pose matrix drawn beside every column of the pose file
room_frame_bowl.png       A bowl nobody touches, in both frames, which gives the error bar
outline_shrinks.png       The tracked outline at the start of a clip beside it later on
outline_story.png         The spoon outline shrinking, then landing on the bowl
tracker_follows_the_hand.png  Where the outline goes when the object is put down
wrist_world_frame_summary.csv .png  The hand measured across all twelve recordings
wrist_scoop_01_device_vs_room.png   One hand path drawn in both frames side by side
```

### `videos/` the videos

```
<name>.mp4         The recording itself, with timestamps burnt in
<name>_pose.mp4    The same footage beside the object's axes turning in the room
```

### `docs/` the written explanation

```
how-it-works.md    One recording from raw video to a path, step by step
deliverables.md    Every output file and every column inside it
running.md         Which command to type and in what order
status.md          How accurate it is and what is still open
recordings.md      Which recordings exist, generated by a tool
glasses_runbook.md How to make a new recording with the glasses
```

### `notebooks/` the pipeline

```
object_pipeline.ipynb    Turns one recording into the path and the point cloud
wrist_world_frame.ipynb  Checks the hand path in room coordinates
```

### `tools/` the 33 command line tools

Getting a recording ready.

```
check_recordings.py   Checks a recording is usable and writes docs/recordings.md
export_video.py       Turns a recording into an mp4 you can watch
grasp_intervals.py    Finds when a hand takes hold of something and lets go
grip_features.py      Asks whether the shape of a hand says it is holding something
auto_window.py        Picks the stretch of each recording to work on
find_prompt.py        Searches a recording for good click points on the object
propose_prompt.py     Suggests the click point from the hand, the eyes and SAM
prompt_rule.py        Scores ways of guessing where the object is
gaze_prompt.py        Tests whether where you look says which object matters
```

Running the pipeline.

```
run_all_objects.py    Runs the pipeline over every recording in object_runs.csv
retrack.py            Re-points the outline when the tracker starts to lose it
check_tracking.py     Draws frames with the tracked outline on them, so you can look
```

Working out the pose.

```
touch_release.py      Finds the frame the hand touches the object and the frame it lets go
grip_from_object.py   Measures how close the hand is to the object, frame by frame
object_pose.py        Writes the 4 by 4 pose per frame. Also proves it is a real one
object_model.py       Merges every frame's surface into one model of the object
object_model_refine.py  The same, with each frame fitted to the model
object_head_motion.py   Measures how far the head moved during each window
object_rotation.py    Works out the turning from the object's shape, with no hand involved
view_frame.py         Works out the axes a viewer can name: across, away and up
```

Drawing and reporting.

```
render_object_cloud.py  Draws the object and its path, four panels per recording
render_pose.py          Draws the turning, the axis, the movement and the matrices
animate_pose.py         Writes the mp4 of the recording beside the pose
object_summary.py       Puts every run in one table and one picture
repeatability.py        Asks whether the three takes of a task agree
export_ply.py           Rebuilds the .ply point clouds from the committed npz files
```

Checking against outside data.

```
check_pose_against_hot3d.py     Tests the assumption that the object turns as the wrist does
check_depth_against_pilot.py    Tests our depth against Meta's depth maps
check_contact_against_pilot.py  Tests our touch detection against Meta's labels
check_against_pilot.py          Tests the hand shape version of the same thing
check_room_frame.py             Measures how much of the head the room conversion removes
score_masks.py                  Tests whether our outline is really on the object
```

Shared pieces and settings.

```
shared.py            The few helpers more than one tool needs, kept in one place
object_runs.csv      Which recording, which window and which click point, per object
pilot_runs.csv       The same for a sequence from Meta's Pilot Dataset
video_links.csv      The Drive links for each recording
```

### `checks/` results from outside data

```
contact_vs_pilot_cook0_avocado.csv  Our touch calls beside Meta's labels
depth_vs_pilot.csv                  Our depth beside Meta's depth maps
```

### `reports/` the weekly write-ups

```
Week 1.docx to Week 6.docx   One per week of the project
```

### Folders excluded from git

```
recordings/   the .vrs recordings, 5.1 GB
models/       the SAM 2 weights, downloaded on demand
cache/        exported frames and outlines, rebuilt whenever they are missing
reference/    papers and downloaded datasets
vendor/       Meta's SDK samples, unmodified
```

Every tool finds the repository from its own location, so this folder can be moved or
renamed freely.

## Two warnings

**Look at the frames before you trust a run.** Type
`python3 tools/check_tracking.py <recording>`. The pipeline watches the size of the outline
it is tracking, which catches the outline collapsing or swallowing the table. The size
alone cannot tell you the outline is still on the right object. Your eyes can.

**Never run `git clean -x` in this folder.** Git ignores the recordings while they sit on
the disk, which is exactly what that command deletes. The weights and the cache would come
back on their own. The 5.1 GB of recordings would not.

## Environment

Python 3.12.14 on macOS with no GPU. The virtual environment lives outside the repository
at `~/projectaria_gen2_python_env`. Every pin in `requirements.txt` was read out of that
environment, so each one is a version that has actually worked here.
