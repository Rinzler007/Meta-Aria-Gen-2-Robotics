# Running the project

[Start here](../README.md) | [How it works](how-it-works.md) | [Read the outputs](deliverables.md)

Run the commands below from the repository root unless a step says otherwise.
You can read the code, tables and videos before rerunning anything. Regeneration
commands replace files under `outputs/`, so use a working copy when
you want to preserve the current results.

## 1. Set up the recorded environment

```bash
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
python3 -m pip install -r requirements.txt
```

The requirements file pins the versions used for this project. Device access,
notebook execution and result analysis use different parts of that environment.
The current batch runner expects Jupyter at the environment path above.

To rebuild positions, put the raw `.vrs` files in `recordings/` and make sure
the notebook can load `models/sam2_b.pt`. The notebook checks that both folders
exist. Raw recordings, model weights and intermediate cache files are excluded
from Git. See the [glasses runbook](glasses_runbook.md) for recording and download.

All generated results now use the [shared output folders](deliverables.md#find-one-recordings-results).
Original and fixed-grasp results are separated by approach, then grouped by task
and recording. Trajectory CSVs are retained beside the pose files.

## 2. Inspect saved results first

Open `outputs/original/pouring/pour_02/pose.mp4`, `outputs/original/pouring/pour_02/cloud.png` and
`outputs/original/pouring/pour_02/trajectory.csv`. The [output guide](deliverables.md)
explains the panels and columns.

This command reads saved pose files and prints the numerical checks:

```bash
python3 tools/object_pose.py --check
```

It passed on 3,697 rows in the reviewed checkout. Read [status](status.md) for
what those checks establish and the implementation limitations they cannot detect.

For the separate wrist-to-object comparison, follow
[the fixed-grasp guide](fixed-grasp.md). It uses the raw recording and existing
stereo positions without replacing the baseline outputs.

## 3. Rebuild one existing run

Use `pour_02`, which has a recording, chosen window and prompt in the run table.
The optional notebook copy below keeps execution outputs out of the committed
notebook. It must sit beside the original because the notebook locates the
repository from its parent folder.

```bash
python3 tools/run_all_objects.py pour_02 --notebook notebooks/object_pipeline_local.ipynb
python3 tools/check_tracking.py pour_02
python3 tools/touch_release.py pour_02
python3 tools/object_pose.py pour_02
python3 tools/animate_pose.py pour_02
```

The first command calculates masks, stereo points and the trajectory. The second
writes sample frames with outlines for visual inspection. Touch/release then
estimates the held interval. The pose tool combines object position with wrist
orientation. The final command makes `outputs/original/pouring/pour_02/pose.mp4`.

The local notebook copy is an extra working file. It is not automatically ignored
by Git. Without `--notebook`, the runner edits and executes the main notebook in place.

Cached masks can shorten a repeat run. Before changing the prompt pixel, model
or calculation settings, review the cache limitation in [status](status.md).
Do not assume that a rerun recomputed every intermediate result.

## 4. Prepare a new recording

### Check the file

```bash
python3 tools/check_recordings.py recordings/*.vrs
```

Read the stream, hand-tracking and VIO checks, then inspect the generated contact
sheets to see whether the task stays in view. A technically usable file still
needs this visual check.

To rebuild the recording inventory from local raw files:

```bash
python3 tools/check_recordings.py --manifest
```

This replaces `docs/recordings.md`, including its introductory text. Run it only
when the local recordings are the set you intend to inventory. In that table,
Hand tracking describes detections of the estimated acting hand, Pose counts
accepted glasses poses and Head gives the glasses' accumulated travel. The
stationary label in Head means below the tool's walking threshold.

### Propose the action window

```bash
python3 tools/grasp_intervals.py
python3 tools/auto_window.py --action
```

The first command writes the hand-shape plots and intervals. The second prints
window proposals. Review them against the video before writing them:

```bash
python3 tools/auto_window.py --action --write
```

That command updates existing rows in `tools/object_runs.csv`. For a new recording,
add a row yourself. The hand-shape tool also needs the new name in that table,
or you can pass its recording name directly to inspect it first.

### Choose the object and prompt

```bash
python3 tools/find_prompt.py scoop_01 --from 2.84 --to 4.84
```

This existing example searches a short interval and writes candidate outlines
for inspection. For a new run, use its name and a suitable interval. Choose a
frame where the object is clear and record the selected pixel and time.

| Run-table field | What to enter |
| --- | --- |
| `recording` | Filename prefix before the appended date and time, for example `pour_02`. |
| `label` | Output name if different from the recording. The bowl uses `scoop_01_bowl`. |
| `start_s` | Window start, in seconds from the first colour frame. |
| `duration_s` | Window duration, in seconds. |
| `prompt_s` | Time of the frame containing the selected prompt pixel. Keep it inside the window. |
| `prompt_x`, `prompt_y` | Pixel column and row in the original colour frame. |
| `note` | What is being followed and anything the next reader should watch for. |

Run the pipeline for the new label and inspect outlines across the window.
Changing a window also requires checking that the saved prompt still belongs
to a usable frame inside it.

The current pose builder defaults to the right wrist, matching the selected
October takes. The run table has no hand-side field. A new left-handed take
needs an implementation review before its pose is interpreted.

## 5. Rebuild figures and reports

After positions and poses exist, these commands write additional results:

```bash
python3 tools/object_model.py pour_02
python3 tools/render_object_cloud.py pour_02
python3 tools/render_pose.py pour_02
python3 tools/animate_pose.py pour_02 --still
```

The model and combined-cloud panel are diagnostic attempts with the alignment
limitation documented in [status](status.md). The cloud renderer calls the model
builder directly; it does not depend on a previously saved model archive.

For the full set, omit labels. These reporting commands also write files:

```bash
python3 tools/object_head_motion.py
python3 tools/object_summary.py
python3 tools/repeatability.py
python3 tools/repeatability.py --phase 21 84
python3 tools/export_ply.py
```

Run head-motion reporting before the summary if you want those values included.
The repeatability tool reads trajectory and pose files directly. Its phase
selection uses `grasp_intervals.csv`. To recompute all positions, run
`run_all_objects.py` without labels, then rebuild touch/release and pose files
before drawing their downstream results.

`animate_pose.py --smooth 9` smooths the displayed position line over nine
samples. It leaves the saved position tables unchanged. Use unsmoothed data for
reporting movement measures and state any display smoothing when showing a video.

## Tool map

| Tool | Purpose |
| --- | --- |
| `run_all_objects.py` | Applies each run-table row to the main notebook and executes it. |
| `grasp_intervals.py` | Proposes holding periods from hand shape. |
| `auto_window.py` | Converts those periods into processing-window proposals. |
| `find_prompt.py` | Shows candidate SAM prompt pixels and outlines. |
| `check_tracking.py` | Writes frames with tracked outlines for inspection. |
| `touch_release.py` | Estimates touch and release using object and hand measurements. |
| `object_pose.py` | Writes wrist-based pose tables or checks saved matrices with `--check`. |
| `grip_from_object.py` | Computes distances between the hand and recovered object surface. |
| `object_model.py` | Attempts to align and combine clouds from multiple times. |
| `render_object_cloud.py` | Draws the four cloud and trajectory panels. |
| `render_pose.py` | Draws angle, movement and matrix illustrations. |
| `animate_pose.py` | Draws pose videos or selected still moments. |
| `view_frame.py` | Defines display directions and can print movement ranges. |
| `object_head_motion.py` | Summarises glasses movement during processing windows. |
| `object_summary.py` | Writes a table and figure comparing runs. |
| `repeatability.py` | Compares measures across three takes of each task. |
| `check_room_frame.py` | Inspects the stationary bowl before and after the room conversion. |
| `check_recordings.py` | Checks raw files and can rebuild the recording inventory. |
| `export_video.py` | Exports colour footage as MP4. |
| `export_ply.py` | Exports stacked clouds for a 3D viewer. |
| `shared.py` | Imported helpers for angles, alignment, cloud width and carry selection. |

## A small validation recording to discuss

One proposed next check is an opaque object placed at known positions and turned
to known angles, with pauses and a return to its start. Keep it and the working
hand in view. Record the reference positions and angles independently, then
compare saved estimates at the pauses. A flat angle plateau shows stable
behaviour. Agreement with the reference angle measures correctness.

This is a suggested experiment for discussion. The [status guide](status.md)
separates it from what has already been checked.
