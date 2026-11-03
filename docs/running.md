# Running this repository

*Start with [the README](../README.md). For what these commands are doing, read `docs/how-it-works.md`.*

Which commands to type, in what order. `docs/how-it-works.md` explains what they are doing.

## Setup

```bash
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
pip install -r requirements.txt
```

## What runs on a fresh clone

A fresh clone arrives with the code and the results while the recordings stay behind, since
they are 5.1 GB and `.gitignore` keeps them out. These still work, because what they read
is committed.

```bash
python3 tools/object_summary.py       # every recording in one table
python3 tools/repeatability.py        # whether the three takes of a task agree
python3 tools/repeatability.py --phase 21 84   # the same, over the same stretch of each take
python3 tools/object_pose.py --check  # proves the poses are real rigid body transforms
python3 tools/render_object_cloud.py  # redraws the object figures
python3 tools/export_ply.py           # rebuilds the PLY clouds, which git ignores
```

Everything in `videos/` is committed too, the twelve recordings and the thirteen pose
videos made from them, so a fresh clone can watch both without the `.vrs` files.

Both notebooks can also be read without running them. Their cell outputs are committed on
purpose, so they record what was actually observed. For most questions, reading is faster
than rerunning.

## Getting recordings

**Record your own.** `docs/glasses_runbook.md` has every command, from pairing the glasses
to downloading the file. Use profile 10.

**Use the existing twelve.** `docs/recordings.md` lists them all with a link to watch each
one. The `.vrs` files are too large for git, so ask for them.

## The whole procedure

Each step says what it reads and what it leaves behind, so you can start anywhere and see
what has already been done.

### 1. Check the recording in the lab

```bash
python3 tools/check_recordings.py recordings/*.vrs
python3 tools/check_recordings.py --manifest   # refreshes docs/recordings.md
```

It prints stream rates, hand tracking quality and pose quality, then writes a twelve panel
contact sheet beside each file. Look at the sheets while you are still in the room. A task
that happened out of shot can only be fixed by recording it again.

### 2. Find when the hand is holding something

```bash
python3 tools/grasp_intervals.py
```

Writes `outputs/grasp_intervals.csv` and a figure. The window comes from this, so it runs
before anything that needs a window.

This reads the shape of the hand and it works on our own recordings only. On somebody
else's it performs at chance. The better method lives in `tools/grip_from_object.py`, which
measures the distance from the hand to the object. It cannot run here, because it needs
the object cloud that the window produces.

### 3. Let the windows follow from that

```bash
python3 tools/auto_window.py --action          # shows what it would choose
python3 tools/auto_window.py --action --write  # writes it into tools/object_runs.csv
```

`--action` opens each window 1.5 seconds before the hand closed and shuts it 1.5 seconds
after it let go, so the touch and the release both sit inside what gets tracked. That is
what lets the pose start at the touch in step 8.

Without `--action` it trims inwards, which puts the touch about six tenths of a second
outside the window on every one of the twelve and leaves the pose nowhere meaningful to
start from. Use `--action`.

### 4. Find a pixel on the object

```bash
python3 tools/find_prompt.py scoop_01 --from 2.84 --to 4.84 --expect 2500 12000
```

This is the one step still done by eye. Run it once per recording, then look at the contact
sheet it writes into `cache/`. Pick a panel whose outline sits on the object alone, then put
its time into `prompt_s` and its coordinate into `prompt_x` and `prompt_y` in
`tools/object_runs.csv`.

The prompt can sit anywhere in the window. Pick the frame where the object looks most
plainly like itself. The tracker reaches the earlier
frames by running backwards from there.

Two things to watch for. On a transparent object the search tends to return whatever solid
thing is behind it. And a coordinate that looks clean on one frame can still fail, because
this runs SAM on a single frame while the pipeline runs SAM 2 across the video. On
`grip_03b` a point that gave a clean 7,143 pixel spoon on one frame gave the whole red bowl
under the video tracker.

### 5. Run the pipeline

```bash
python3 tools/run_all_objects.py          # everything in object_runs.csv
python3 tools/run_all_objects.py pour_01  # or one recording
```

Outlines are cached per window, so a second run skips the slow part. A cold run takes about
15 minutes and a cached one about 3.

### 6. Look at the frames

```bash
python3 tools/check_tracking.py pour_01
```

The drift check inside the pipeline works on the outline's area. It catches an outline
collapsing or swallowing the table. Telling you the outline is on the right object is
beyond it, so use your eyes.

### 7. Build everything that depends on the runs

```bash
python3 tools/touch_release.py        # when the hand closed on the object and let go
python3 tools/object_pose.py          # 4 by 4 pose per frame, measured from the touch
python3 tools/object_head_motion.py   # head travel per window
python3 tools/object_model.py         # one model of the object from every frame
python3 tools/object_model_refine.py  # the same, with each frame fitted to the model
python3 tools/grip_from_object.py     # when the hand touched the object
python3 tools/render_object_cloud.py  # the object and its path, four panels each
python3 tools/render_pose.py          # the pose, four panels each
python3 tools/view_frame.py           # checks the travel along the wearer's own axes
python3 tools/animate_pose.py --smooth 9   # the pose as video, one mp4 per recording
python3 tools/object_summary.py       # all runs in one table and figure
python3 tools/repeatability.py        # whether the three takes of a task agree
python3 tools/export_ply.py           # the PLY clouds, which git ignores
python3 tools/object_pose.py --check  # proves the poses are rigid body transforms
```

That order matters in four places. `touch_release.py` has to run before `object_pose.py`,
because the pose is measured from the touch and that is the tool that finds it.
`object_pose.py` has to run before both model tools and before `render_object_cloud.py`,
since all three undo the pose it writes. `object_summary.py` picks up the head motion when
it is there. And `repeatability.py` reads the summary.

### 8. Score the work against outside labels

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

## Working on one recording by hand

Step 5 runs the whole set. To work on a single recording and watch what each stage does,
open `notebooks/object_pipeline.ipynb` from inside the `notebooks` folder. Its entire
settings sit in one cell near the top.

```python
RECORDING  = "grip_03b"
LABEL      = "grip_03b"   # names the outputs, so one recording can hold two objects
START_S    = 4.86
DURATION_S = 11.34
PROMPT     = [1036, 761]
MAX_DEPTH  = 2.0
SEARCH_RADIUS = 0.25
```

Everything else derives from those five. Cache names carry the window, so two windows
cannot collide. Output names carry the label, so there is one current result for each. Set
`FORCE_PROPAGATION` after changing the prompt or the window.

The notebook holds one recording's outputs at a time, which is why the twelve choices live
in `tools/object_runs.csv` and `tools/run_all_objects.py` produces the whole set. Use the
notebook to read what the pipeline does. Use the tool to run it.

`notebooks/wrist_world_frame.ipynb` is a separate thing. It measures the hand across all
twelve recordings and writes `outputs/wrist_world_frame_summary.png` and `.csv`, taking
about 10 minutes.

## The 33 tools

The folder is flat, so this is the map. Every tool answers `--help`.

### The pipeline in order

| Tool | What it does |
| --- | --- |
| `check_recordings.py <files>` | Validates recordings and writes contact sheets |
| `grasp_intervals.py` | When the hand closed on something, read from the hand's shape |
| `auto_window.py --action` | Proposes each window from the grip, opening it before the touch |
| `find_prompt.py <recording>` | Searches for usable prompt points, writes a contact sheet |
| `run_all_objects.py [names]` | Runs the pipeline over everything in `object_runs.csv` |
| `touch_release.py` | When the hand closed on the object and when it let go |
| `object_pose.py` | The object's pose per frame, measured from the touch |
| `grip_from_object.py` | When the hand touched the object, read from the distance |
| `object_head_motion.py` | How far the glasses moved during each window |
| `object_model.py` | Pools the per frame surfaces into one model of the object |

### Looking at the results

| Tool | What it does |
| --- | --- |
| `check_tracking.py <recording>` | Draws frames with the tracked outline on them |
| `render_object_cloud.py` | The object and its path, four panels per recording |
| `render_pose.py` | The turn angle, the axis, the translation and the matrices |
| `animate_pose.py` | An mp4: the video beside the object's pose axes moving |
| `view_frame.py` | Checks the travel along the wearer's own axes. Prints a table and writes nothing |
| `object_summary.py` | Every run in one table and one figure |
| `export_video.py` | Exports recordings to mp4s in `videos/`, which are committed |
| `export_ply.py` | Rebuilds the PLY clouds for CloudCompare or MeshLab |

### Proving the numbers

Each of these produces a number quoted in `docs/status.md`. Run one to check that document
is telling the truth.

| Tool | What it proves |
| --- | --- |
| `object_pose.py --check` | The poses are genuine SE(3) transforms, 3,697 frames |
| `check_room_frame.py` | How much of the head movement the room conversion removes |
| `repeatability.py` | Whether the three takes of a task agree |
| `check_depth_against_pilot.py` | Our stereo depth against Meta's depth maps |
| `check_pose_against_hot3d.py` | The wrist rotation assumption against motion capture |
| `check_contact_against_pilot.py` | Our contact detection against Meta's labels |
| `check_against_pilot.py <pilot>` | Grip detection from the hand's shape, against their labels |
| `score_masks.py <label> <pilot>` | Our outline against Meta's labelled object |

### Research that fed into the pipeline

These were run once to decide how the pipeline should work. Their conclusions are already
built in.

| Tool | What it decided |
| --- | --- |
| `prompt_rule.py <pilot>` | Which rule places the prompt best from the hand alone |
| `gaze_prompt.py <pilot>` | Whether adding the eyes helps, which it does: 39.6% to 46.3% |
| `grip_features.py <pilot>` | Whether any hand shape reads grip well, which none does |
| `propose_prompt.py` | Applies the winning rule to our own recordings |

### Experiments set aside

Kept so that nobody spends a week rediscovering them. `docs/status.md` has the full account
of each.

| Tool | What it tried and what happened |
| --- | --- |
| `object_rotation.py` | Rotation from the object's own shape. Reads 24.4° on a motionless bowl |
| `retrack.py` | Re-pointing a slipped outline. Follows the hand to the wrong object |
| `object_model_refine.py` | Fitting each frame to the model. One pass helps, six make it worse |

### Shared code

| Tool | What it does |
| --- | --- |
| `shared.py` | The six helpers more than one tool needs. Imported only, never run |

### Useful flags

| Flag | What it adds |
| --- | --- |
| `check_recordings.py --manifest` | Regenerates `docs/recordings.md` |
| `check_tracking.py --zoom` | Two frames side by side, cropped on the outline, for a slide |
| `check_tracking.py --retrack-at N` | Adds a panel showing frame N as `retrack.py` left it |
| `auto_window.py --phase LO HI` | Proposes the same share of every grip, for eg. 21 to 84 |
| `auto_window.py` with no flag | Trims inwards, which is what it did before `--action` |
| `repeatability.py --phase LO HI` | The same, over the same stretch of every take |
| `repeatability.py --figure` | Draws the three takes of each task, both ways |
| `animate_pose.py --smooth N` | A calmer line, for eg. `--smooth 9` |
| `animate_pose.py --still` | One picture of six moments, with no video written |
| `animate_pose.py --room` | The odometry's own axes, which carry no meaning |
| `render_pose.py --formula` | Draws every column of the pose file and where it comes from |
| `check_room_frame.py --figure` | The still bowl's path in both frames, side by side |
| `check_pose_against_hot3d.py --sweep` | The rotation check at several grip firmnesses |
| `check_contact_against_pilot.py --stop-at-drift` | Stops where the outline drifts |
| `object_model_refine.py --passes N` | Repeats the fit, which makes things worse |
| `propose_prompt.py --phase LO HI` | Proposes at the phase aligned window start |

## Things that will bite you

**Activate the virtual environment before any `aria_gen2` command.** Without it `device
list` still works while every authenticated command fails with a confusing error about no
devices being found.

**Never run `aria_gen2 auth pair` on a laptop that is already paired.** It replaces the
stored certificate and locks you out until somebody with the Companion App approves it
again. Use `aria_gen2 auth check` to confirm an existing pairing.

**Never run `aria_gen2 recording delete-all`.** The glasses are shared lab equipment and
hold about thirty five recordings belonging to other people.

**Never run `git clean -x` in this repository.** Git ignores the recordings while they sit
on disk, which makes them exactly what that command deletes. The weights and the cache
would come back on their own. The 5.1 GB of recordings would not.

**Save figures before calling `plt.show()`.** Show closes the figure, so a `savefig` after
it writes a blank white image.
