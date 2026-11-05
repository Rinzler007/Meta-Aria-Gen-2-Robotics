# Running this repository

*Start with [the README](../README.md). For what these commands are doing, read
[docs/how-it-works.md](how-it-works.md).*

## Setup

```bash
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
pip install -r requirements.txt
```

## What runs without a recording

The recordings are 5.1 GB and git keeps them out, so a fresh copy of this repository
arrives with the code and the results. These commands read what is committed.

```bash
python3 tools/object_summary.py       # every recording in one table
python3 tools/repeatability.py        # whether the three takes of a task agree
python3 tools/object_pose.py --check  # proves the poses are real rigid body transforms
python3 tools/render_object_cloud.py  # redraws the object figures
python3 tools/render_pose.py          # redraws the pose figures
python3 tools/export_ply.py           # rebuilds the PLY clouds, which git ignores
```

Every video is committed as well, both the twelve recordings and the thirteen pose videos
made from them, so they can be watched without the `.vrs` files.

## The shortest run on one recording

With the recording present, these four commands produce both deliverables and a video.

```bash
python3 tools/run_all_objects.py pour_01   # the path and the point cloud
python3 tools/touch_release.py             # when the hand closed on the object and let go
python3 tools/object_pose.py               # the 4 by 4 pose per frame
python3 tools/animate_pose.py pour_01      # the video, to see whether it worked
```

That writes these.

| File | What it is |
| --- | --- |
| `outputs/object_pour_01_trajectory.csv` | The path, one row per frame |
| `outputs/object_pour_01_clouds.npz` | The point cloud, frame by frame |
| `outputs/object_pour_01_pose.csv` | The pose from the touch to the release |
| `outputs/touch_release.csv` | One row per object |
| `videos/pour_01_pose.mp4` | The recording beside the pose turning |

A cold run takes about fifteen minutes and almost all of it is the first command. Outlines
are cached per window, so a second run of the same window takes about three.

## Setting up a new recording

### 1. Check the recording is usable

```bash
python3 tools/check_recordings.py recordings/*.vrs
python3 tools/check_recordings.py --manifest   # refreshes docs/recordings.md
```

### 2. Find when the hand was holding something

```bash
python3 tools/grasp_intervals.py
python3 tools/auto_window.py --action          # shows the window it would choose
python3 tools/auto_window.py --action --write  # writes it into tools/object_runs.csv
```

### 3. Pick a pixel on the object

```bash
python3 tools/find_prompt.py scoop_01 --from 2.84 --to 4.84
```

That writes a contact sheet of candidate pixels into `outputs/`. Open it and pick the frame where the object looks most plainly like itself. Put that
pixel and its second into `tools/object_runs.csv`.

Two things to watch for. On a transparent object the search tends to return whatever solid
thing is behind it. And a pixel that looks clean on one frame can still fail, because this
runs the single frame matcher while the pipeline runs the video one.

### 4. Run the pipeline

```bash
python3 tools/run_all_objects.py           # everything in object_runs.csv
python3 tools/run_all_objects.py pour_01   # or one recording
```

### 5. Look at the frames

```bash
python3 tools/check_tracking.py pour_01
```

The drift check inside the pipeline watches the area of the outline. It catches an outline
collapsing or swallowing the table. Telling you the outline is on the right object is
beyond it, so use your eyes.

### 6. Build everything that depends on the runs

```bash
python3 tools/touch_release.py        # when the hand closed on the object and let go
python3 tools/object_pose.py          # the 4 by 4 pose per frame
python3 tools/object_head_motion.py   # how far the glasses moved per window
python3 tools/object_model.py         # one model of the object from every frame
python3 tools/grip_from_object.py     # how close the hand came to the object
python3 tools/render_object_cloud.py  # the object and its path
python3 tools/render_pose.py          # the turning
python3 tools/view_frame.py           # the travel along the wearer's own axes
python3 tools/animate_pose.py --smooth 9   # the videos
python3 tools/object_summary.py       # every run in one table
python3 tools/repeatability.py        # whether the three takes agree
python3 tools/export_ply.py           # the PLY clouds
python3 tools/object_pose.py --check  # proves the poses are rigid body transforms
```

The order matters in four places. `touch_release.py` runs before `object_pose.py`, because
the pose is measured from the touch and that is the tool that finds it. `object_pose.py`
runs before the model tool and before `render_object_cloud.py`, since both undo the pose it
writes. `object_summary.py` picks up the head motion when it is there. And
`repeatability.py` reads the summary.

## What every tool does

### The pipeline

| Tool | What it does |
| --- | --- |
| `run_all_objects.py` | Runs the notebook over everything in `object_runs.csv` |
| `touch_release.py` | Finds when the hand closed on the object and when it let go |
| `object_pose.py` | Writes the 4 by 4 pose per frame |
| `grip_from_object.py` | Distance from the hand to the object |
| `object_model.py` | Pools every frame into one model of the object |
| `shared.py` | The five helpers more than one tool needs |

### Drawing

| Tool | What it does |
| --- | --- |
| `render_object_cloud.py` | The object and its path, four panels per recording |
| `render_pose.py` | The turning, the axis, the movement and the matrices |
| `animate_pose.py` | The mp4 of the recording beside the pose |
| `view_frame.py` | The across and away and up axes. Prints a table and writes nothing |
| `export_video.py` | Exports a recording to mp4 |
| `export_ply.py` | Rebuilds the PLY clouds |

### Preparing a recording

| Tool | What it does |
| --- | --- |
| `check_recordings.py` | Validates a recording and writes the manifest |
| `find_prompt.py` | Searches for usable pixels to click |
| `grasp_intervals.py` | When a hand is holding something, from the hand shape |
| `auto_window.py` | Proposes the window from the grip |
| `check_tracking.py` | Draws frames with the tracked outline on them |

### Reporting

| Tool | What it does |
| --- | --- |
| `object_summary.py` | Every run in one table and one figure |
| `repeatability.py` | Whether the three takes of a task agree |
| `object_head_motion.py` | How far the glasses moved during each window |
| `check_room_frame.py` | How much head movement the room conversion removes |
