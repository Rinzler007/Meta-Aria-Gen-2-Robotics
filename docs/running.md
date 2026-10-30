# Running this repository

What to run, in what order. Each step says what you get back.

## Setup

```bash
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
pip install -r requirements.txt
```

## What runs with no data

A fresh clone arrives with the code and the results but none of the recordings, since they
are 5.1 GB and `.gitignore` keeps them out. These still work, because what they read is
committed.

```bash
python3 tools/object_summary.py       # every recording in one table
python3 tools/repeatability.py        # whether the three takes of a task agree
python3 tools/repeatability.py --phase 21 84   # the same, over the same stretch of each take
python3 tools/object_pose.py --check  # proves the poses are real rigid body transforms
python3 tools/render_object_cloud.py  # redraws the object figures
python3 tools/export_ply.py           # rebuilds the PLY clouds, which are not in git
```

You can also read both notebooks without running them. Their cell outputs are committed on
purpose, so they are a record of what was actually observed. For most questions reading is
faster than rerunning.

## Getting recordings

**Record your own.** `docs/glasses_runbook.md` has every command, from pairing to download.
Use profile 10.

**Use the existing ones.** They are not in git. `docs/recordings.md` lists all of them with
a link to watch each. Ask for the files.

## The whole procedure

Every step from a fresh recording to committed results. Each one says what it reads and
what it leaves behind, so you can start anywhere and see what is already done.

### 1. Check the recording while you are still in the lab

```bash
python3 tools/check_recordings.py recordings/*.vrs
python3 tools/check_recordings.py --manifest   # refreshes docs/recordings.md
```

It prints stream rates, hand tracking quality and pose quality, then writes a twelve panel
contact sheet beside each file. Look at the sheets. A task that is out of shot cannot be
fixed later.

### 2. Find when the hand is holding something

```bash
python3 tools/grasp_intervals.py
```

Writes `outputs/grasp_intervals.csv` and a figure. The window comes from this, so it runs
before anything that needs a window.

This reads the shape of the hand and it only works on our own recordings. On somebody
else's it performs at chance. There is a better method in `tools/grip_from_object.py`,
which measures the distance from the hand to the object. It cannot be used here, because
it needs the object cloud that the window produces.

### 3. Let the windows follow from that

```bash
python3 tools/auto_window.py          # shows what it would choose
python3 tools/auto_window.py --write  # writes the choices into tools/object_runs.csv
```

Each window runs from shortly after the hand closes to shortly before it opens, covering
one whole demonstration.

### 4. Find a pixel on the object in each window's first frame

```bash
python3 tools/find_prompt.py scoop_01 --from 2.84 --to 4.84 --expect 2500 12000
```

This is the one step still done by eye. Run it once per recording using that recording's
own window start, then look at the contact sheet it writes into `cache/`. Pick a panel
whose outline sits on the object and nothing else. Put its time and coordinate into
`tools/object_runs.csv`. Make the window start at the time of that panel, since the prompt
has to sit in the first frame.

Two things to watch for. On a transparent object the search tends to return whatever solid
thing is behind it. And a coordinate that looks clean on one frame can still fail, because
this runs SAM on a single frame while the pipeline runs SAM 2 over the video. On `grip_03b`
a point giving a clean 7,143 pixel spoon on one frame gave the whole red bowl under the
video tracker.

### 5. Run the pipeline

```bash
python3 tools/run_all_objects.py          # everything in object_runs.csv
python3 tools/run_all_objects.py pour_01  # or part of it
```

Masks are cached per window, so a second run skips the slow part. A cold run is about
15 minutes and a cached one about 3.

### 6. Look at the frames before believing any of it

```bash
python3 tools/check_tracking.py pour_01
```

The drift check inside the pipeline works on mask area. It catches an outline collapsing or
swallowing the table. It cannot tell you the outline is on the right object.

### 7. Build everything that depends on the runs

```bash
python3 tools/object_pose.py          # 4 by 4 pose per frame
python3 tools/object_head_motion.py   # head travel per window
python3 tools/object_model.py         # one model of the object from every frame
python3 tools/object_model_refine.py  # the same, with each frame fitted to the model
python3 tools/grip_from_object.py     # when the hand touched the object
python3 tools/render_object_cloud.py  # the object and its path, four panels each
python3 tools/render_pose.py          # the pose, four panels each
python3 tools/view_frame.py           # the path in the wearer's axes: right, forward, up
python3 tools/animate_pose.py --smooth 9   # the pose as video, one mp4 per recording
python3 tools/object_summary.py       # all runs in one table and figure
python3 tools/repeatability.py        # whether the three takes of a task agree
python3 tools/export_ply.py           # the PLY clouds, which are not in git
python3 tools/object_pose.py --check  # proves the poses are rigid body transforms
```

In that order. `object_pose.py` has to come before both model tools and before
`render_object_cloud.py`, since all three undo the pose it writes. `object_summary.py`
picks up the head motion if it is there. The summary is what `repeatability.py` reads.

### 8. Check what can be checked against outside labels

Everything above is measured against our own recordings. These score the same work against
Meta's Aria Gen 2 Pilot Dataset, recorded on the same glasses by somebody else. Download a
sequence into `reference/pilot_cook_0/` first, which `docs/status.md` explains.

```bash
python3 tools/check_against_pilot.py reference/pilot_cook_0   # grip, from the hand's shape
python3 tools/grip_features.py reference/pilot_cook_0         # whether a better shape exists
python3 tools/prompt_rule.py reference/pilot_cook_0           # the prompt, from the hand
python3 tools/gaze_prompt.py reference/pilot_cook_0           # the prompt, with the eyes
python3 tools/propose_prompt.py --sheet                       # that rule, on our recordings
```

Scoring the contact detection needs our tracker run on their recording first, which
`tools/pilot_runs.csv` sets up. The scratch notebook keeps their outputs out of the
committed one.

```bash
ln -s "$PWD/reference/pilot_cook_0/cook_0.vrs" recordings/cook0_pilot.vrs
python3 tools/run_all_objects.py --runs tools/pilot_runs.csv \
    --notebook notebooks/_pilot_scratch.ipynb
python3 tools/check_contact_against_pilot.py cook0_avocado reference/pilot_cook_0
python3 tools/check_depth_against_pilot.py
```

## Working on one recording

Step 5 runs the whole set. To work on a single recording and watch what each stage does,
open `notebooks/object_pipeline.ipynb` from inside the `notebooks` folder. Its whole
configuration is one cell near the top.

```python
RECORDING  = "grip_03b"
LABEL      = "grip_03b"   # names the outputs, so one recording can hold two objects
START_S    = 4.86
DURATION_S = 11.34
PROMPT     = [1036, 761]
MAX_DEPTH  = 2.0
SEARCH_RADIUS = 0.25
```

Everything else derives from those. Cache names carry the window so two windows cannot
collide. The output names carry the label, so there is one current result for each.
Set `FORCE_PROPAGATION` when you change the prompt or the window.

The notebook holds one recording's outputs at a time, which is why the twelve choices live
in `tools/object_runs.csv` and `tools/run_all_objects.py` produces the set. Use the
notebook to read what the pipeline does. Use the tool to run it.

`notebooks/wrist_world_frame.ipynb` is separate. It measures the hand across all twelve
recordings and writes `outputs/wrist_world_frame_summary.png` and `.csv`. It takes about
10 minutes.

## Tools

| Tool | What it does | Needs recordings |
| --- | --- | --- |
| `check_recordings.py <files>` | Validates recordings and writes contact sheets | yes |
| `check_recordings.py --manifest` | Regenerates `docs/recordings.md` | yes |
| `find_prompt.py <recording>` | Searches for usable prompt points, writes a contact sheet | yes |
| `run_all_objects.py [names]` | Runs the pipeline over everything in `object_runs.csv` | yes |
| `check_tracking.py <recording>` | Draws frames with the tracked outline on them | no, reads the cache |
| `check_tracking.py --zoom` | Two frames side by side, cropped on the outline, for a slide | no, reads the cache |
| `check_tracking.py --retrack-at N` | Adds a panel showing frame N as `retrack.py` left it | no, reads the cache |
| `retrack.py <label>` | Re-points the outline at the object when its area says it has slipped | yes |
| `score_masks.py <label> <pilot>` | Scores our outline against Meta's labelled object | no, reads the pilot data |
| `grasp_intervals.py` | When the hand closed on something, from the hand's shape | yes |
| `auto_window.py` | Proposes each window from the grip detection | no |
| `auto_window.py --phase LO HI` | Proposes the same share of every grip, for eg. 21 to 84 | no |
| `object_pose.py` | The object's pose per frame, as a 4 by 4 matrix | yes |
| `object_pose.py --check` | Verifies those poses are SE(3) and prints the algebra | no |
| `object_head_motion.py` | How far the glasses moved during each window | yes |
| `view_frame.py` | The path in the wearer's own axes: right, forward and up | yes |
| `shared.py` | The few helpers more than one tool needs. Nothing runs it directly | no |
| `check_room_frame.py` | How much of the head the room conversion actually removes | yes |
| `check_room_frame.py --figure` | Draws the still bowl's path in both frames, side by side | yes |
| `object_model.py` | Pools the per frame surfaces into one model of the object | no |
| `object_model_refine.py` | The same, fitting each frame to the model so far | no |
| `object_rotation.py` | The turn read off the object's own shape, with no wrist involved | no |
| `grip_from_object.py` | When the hand touched the object, from the distance | yes |
| `render_object_cloud.py` | The object and its path, four panels per recording | no |
| `render_pose.py` | The turn angle, the axis, the translation and the matrices | no |
| `render_pose.py --formula` | Draws every column of the pose file and where it comes from | no |
| `animate_pose.py` | An mp4: the video beside the object's pose axes moving | yes |
| `animate_pose.py --smooth N` | The same with a calmer line, for eg. `--smooth 9` | yes |
| `animate_pose.py --room` | The same in the odometry's own axes, which have no meaning | yes |
| `animate_pose.py --still` | The same as one picture of six moments | yes |
| `animate_pose.py --still --moments N` | The same with N moments, so each one is drawn larger | yes |
| `object_summary.py` | Every run in one table and one figure | no |
| `repeatability.py` | Whether the three takes of a task agree | no |
| `repeatability.py --phase LO HI` | The same, over the same stretch of every take | no |
| `repeatability.py --figure` | Draws the three takes of each task, both ways | no |
| `export_ply.py` | Rebuilds the PLY clouds, which are not in git | no |
| `export_video.py` | Exports recordings to mp4s in `videos/` | yes |
| `propose_prompt.py` | Applies the winning prompt rule to our own recordings | yes |
| `propose_prompt.py --phase LO HI` | The same, at the phase aligned window start | yes |
| `prompt_rule.py <pilot>` | Scores prompt rules built from the hand | no, reads the pilot data |
| `gaze_prompt.py <pilot>` | Scores prompt rules that use where the wearer looks | no, reads the pilot data |
| `grip_features.py <pilot>` | Scores every hand shape, to see if a better one exists | no, reads the pilot data |
| `check_against_pilot.py <pilot>` | Scores the hand shape grip detection | no, reads the pilot data |
| `check_contact_against_pilot.py` | Scores the object distance contact detection | no, reads the pilot data |
| `check_contact_against_pilot.py --stop-at-drift` | The same, stopping where the mask drifts | no, reads the pilot data |
| `check_depth_against_pilot.py` | Scores our stereo depth against Meta's depth maps | no, reads the pilot data |
| `check_pose_against_hot3d.py` | Checks the wrist rotation assumption against motion capture | no, reads HOT3D |
| `check_pose_against_hot3d.py --sweep` | The same at several grip firmnesses | no, reads HOT3D |

## Things that will bite you

**Activate the virtual environment before any `aria_gen2` command.** Without it `device
list` still works while every authenticated command fails with a confusing error about no
devices being found.

**Never run `aria_gen2 auth pair` on a laptop that is already paired.** It replaces the
stored certificate and locks you out until somebody with the Companion App approves it
again. Use `aria_gen2 auth check` to confirm an existing pairing.

**Never run `aria_gen2 recording delete-all`.** The glasses are shared lab equipment and
hold about thirty five recordings belonging to other people.

**Never run `git clean -x` in this repository.** The recordings sit on disk while git
ignores them, which makes them exactly what that command deletes. The weights and the cache
would come back on their own. The 5.1 GB of recordings would not.

**Save figures before calling `plt.show()`.** Show closes the figure, so a savefig after it
writes a blank white image.
