# Object tracking from Meta Aria Gen 2 recordings

This project takes a recording made with Meta Aria Gen 2 glasses and works out two things
about an object the wearer handles.

| What it produces | Where it goes |
| --- | --- |
| The path the object travels through the room | `outputs/object_<name>_trajectory.csv` |
| The object's surface as 3D points, frame by frame | `outputs/object_<name>_clouds.npz` |

Twelve recordings were made on 8 October 2026. They hold thirteen objects, because
`scoop_01` has a second one worth tracking. Across those thirteen, 4,826 frames carry a 3D
position and each object has between 128,553 and 1,011,167 points.

## What the glasses give and what this code adds

The glasses record video at 30 frames a second. A chip inside them also works out 21 points
on each hand and where the glasses themselves are in the room.

The glasses never say where an object is or which way it faces. This code works that out.
It follows the object's outline through the video. It uses the two forward cameras to
measure how far away the object is and turns that into 3D points. Then it converts those
points out of the wearer's head and into the room.

## What is measured and what is borrowed

The object's position is measured from the object's own 3D points.

The object's rotation is the wrist's rotation. The glasses report which way a hand is
turned and they say nothing about which way a spoon is turned, so while the hand holds the
object the two are treated as turning together.

## Running it

```bash
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
pip install -r requirements.txt
```

These read files that are already committed, so they work on a fresh copy with no
recordings present.

```bash
python3 tools/object_summary.py       # every recording in one table
python3 tools/object_pose.py --check  # proves the poses are real rigid body transforms
python3 tools/render_object_cloud.py  # redraws the object figures
```

`docs/running.md` has the full order for a new recording.

## How accurate it is

One recording contains a bowl that nobody touches. It should measure no movement at all, so
whatever movement it appears to have is our error. A typical frame is out by **1.47 cm**.

That number comes from one object in one recording. A carried object has no equivalent
check, so treat 1.47 cm as the best case.

`docs/status.md` lists what is accurate and what is still open.

## Where to look

| What you want | Where it is |
| --- | --- |
| How the method works, step by step | `docs/how-it-works.md` |
| What is inside every output file | `docs/deliverables.md` |
| Which commands to run and in what order | `docs/running.md` |
| How accurate it is and what is unsolved | `docs/status.md` |
| Which recordings exist | `docs/recordings.md` |
| How to make a new recording | `docs/glasses_runbook.md` |

## Every file in this repository

### The pipeline

```
notebooks/object_pipeline.ipynb   Turns one recording into the path and the point cloud
tools/run_all_objects.py          Runs that notebook over every recording
tools/object_runs.csv             The window and the click point for each recording
```

### Building the pose

```
tools/touch_release.py     Finds when the hand closed on the object and when it let go
tools/object_pose.py       Writes the 4 by 4 pose for every frame
tools/grip_from_object.py  Distance from the hand to the object, used by the two above
tools/object_model.py      Pools every frame into one model of the object
tools/shared.py            Five small helpers that several tools need
```

### Drawing the results

```
tools/render_object_cloud.py  The object and the path it took, four panels
tools/render_pose.py          The turning, the axis and the movement
tools/animate_pose.py         The videos, recording beside pose
tools/view_frame.py           Works out the across and away and up axes for those three
tools/export_video.py         Exports a recording to mp4
tools/export_ply.py           Rebuilds the PLY clouds for CloudCompare or MeshLab
```

### Setting up a new recording

```
tools/check_recordings.py  Checks a recording is usable and writes docs/recordings.md
tools/find_prompt.py       Finds a pixel on the object to click
tools/grasp_intervals.py   Finds when a hand is holding something, from the hand shape
tools/auto_window.py       Proposes the window for each recording from the grip
tools/check_tracking.py    Draws frames with the tracked outline on them
```

### Reporting

```
tools/object_summary.py      Every run in one table and one figure
tools/repeatability.py       Whether the three takes of a task agree
tools/object_head_motion.py  How far the glasses moved during each window
tools/check_room_frame.py    How much head movement the room conversion removes
```

### Results

```
outputs/    The thirteen trajectories, point clouds and figures
videos/     The twelve recordings and the thirteen pose videos
docs/       The written explanation
reports/    The weekly reports, one per week
```

### Folders kept out of git

```
recordings/  The raw .vrs files, 5.1 GB
cache/       Working files that the pipeline rebuilds when they are missing
models/      The SAM 2 model, downloaded on demand
vendor/      Meta's sample code, extracted in one command
```
