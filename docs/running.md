# Running this repository

The README explains why each thing was built. This file says what to run, in what order.
This also says what you get back. Start here if you have just cloned the repository.

## The short version

```bash
# once
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
pip install -r requirements.txt

# this works on a fresh clone with no data at all
python3 tools/render_object_cloud.py

# everything else needs the recordings
cd notebooks && jupyter notebook
```

## What runs without any data

A fresh clone arrives with the code and the deliverables but none of the recordings, since
they are 5.1 GB and `.gitignore` keeps them out. Two things still work, because what they
read is committed:

| Command                                | What it does                                  | Needs                               |
| -------------------------------------- | --------------------------------------------- | ----------------------------------- |
| `python3 tools/render_object_cloud.py` | Redraws the object cloud figures              | the `object_*_clouds.npz` files     |
| `python3 tools/object_summary.py`      | Collects every run into one table and figure  | the `object_*_trajectory.csv` files |
| `python3 tools/export_ply.py`          | Rebuilds the PLY clouds, which are not in git | the `object_*_clouds.npz` files     |

Everything else needs recordings. You can also read every notebook without running it,
because the cell outputs are committed on purpose. That is the record of what was actually
observed. For most questions reading is faster than rerunning.

## Getting the data

There are two routes.

**Record your own.** `docs/glasses_runbook.md` has every command, from pairing through to
download. Use profile 10. Then check what you captured before you leave the lab:

```bash
python3 tools/check_recordings.py recordings/*.vrs
```

That prints stream rates, hand tracking quality, pose quality and a verdict. It also writes
a twelve panel contact sheet next to each file. Look at the sheets. If the task is not in
view in every panel, record again, because that is the one thing you cannot fix later.

**Use the existing recordings.** They are not in git. `docs/recordings.md` lists all of
them with what each contains, so you can see what you are missing. Ask for the files.

## The notebooks, in order

Read the order column. The filenames carry no numbers. Run them from the
`notebooks` folder so each one can work the repository out from its own location.

| Order | Notebook                  | Needs                        | Produces                                     | Time                                  |
| ----- | ------------------------- | ---------------------------- | -------------------------------------------- | ------------------------------------- |
| 1     | `object_pipeline.ipynb`   | one recording, SAM weights   | the four `object_<recording>_*` deliverables | 15 min cold, 3 min with cached masks  |
| 2     | `wrist_world_frame.ipynb` | the twelve October recordings | `wrist_world_frame_summary.png` and `.csv`  | 10 min                                |

The times are rough. They were measured on an M1 with no GPU, except the cold run of notebook 3,
which depends on how long SAM 2 takes to propagate on your machine.

### What depends on what

Nothing. The five numbered notebooks are independent of each other and each reads the recordings
directly, so you can run any one of them on its own.

`object_pipeline.ipynb` is the slow one on a first run, because SAM 2 encodes every frame and
carries a memory between them. It caches the masks, so a second run skips that entirely. Set
`FORCE_PROPAGATION` when you change the prompt or the window.

### Redrawing the cloud without recomputing it

```bash
python3 tools/render_object_cloud.py
```

Notebook 3 writes the cloud data and also draws the figure. This script redraws it from the npz
alone, which is the only thing in the repository that runs on a fresh clone with no recordings,
because the npz is committed and the 5.1 GB of recordings are not.

## Pointing the pipeline at a different recording

`object_pipeline.ipynb` holds its whole configuration in one cell:

```python
RECORDING  = "scoop_01"
START_S    = 7.6
DURATION_S = 4.0
PROMPT     = [1090, 820]
MAX_DEPTH  = 2.0
SEARCH_RADIUS = 0.25
```

To run it on `pour_02`, change `RECORDING`, pick a window where the object is moving, then find
a `PROMPT`. Everything else derives from those. Cache names carry the window so two windows
cannot collide, while the deliverables are named per recording so there is one current result
for each.

Notebooks 1, 2, 4 and 5 take a filename near the top and nothing else.

### Where the twelve choices are kept

Those three numbers are the only thing that differs between one run and the next, so they
live in `tools/object_runs.csv`, one row per recording, each with a note saying what the
prompt point sits on. `tools/run_all_objects.py` reads that file, rewrites the three lines
in the notebook and executes it, which is how the whole set gets re-run after a change to
the pipeline.

Use the notebook to work on one recording and to read what the pipeline does, since every
step's output sits next to the code that produced it. Use the tool to produce the set,
since the notebook can only hold one recording's outputs at a time.

### Finding a prompt point

This is the one step still done by eye, because no automatic rule has been made to work.
Deriving the coordinate from the hand needs the fingertips and the glasses number the 21
landmarks without saying which are which, so the fingertips have to be inferred. Every way
of inferring them moves as the hand opens and closes and the coordinate then lands on a bowl
or on the wearer's arm.

What works:

1. Plot a frame where the object is clear of anything sharing its colour, with real pixel
   coordinates on the axes and a grid over it.
2. Read a coordinate off the object and run SAM once on that point.
3. Judge it by mask area first. On this spoon a good mask is 4,000 to 7,000 pixels. A few
   hundred means you hit a highlight, 20,000 means a bowl, 100,000 or more means the table
   or an arm.
4. Then look at the outline. Area alone will not tell you the mask is on the right object.
5. Then run the pipeline and look at `tools/check_tracking.py <recording>`, because steps 1
   to 4 use SAM on one frame while the pipeline uses SAM 2 over the video and the two do
   not always choose the same object from the same point. On `grip_03b` a point giving a
   clean 7,143 pixel spoon on one frame gave the whole red bowl under the video tracker.

`tools/find_prompt.py <recording>` does steps 1 to 3 by brute force and writes a ranked
contact sheet to `cache/prompt_<recording>.png`, which leaves you steps 4 and 5.

Picking the window matters as much as picking the point. Scooping spends most of its time inside
one bowl and the carry between bowls lasts under a second. A window centred on a carry shows the
room frame correction clearly. A window sitting over a bowl shows the object barely moving, which
is a true result and a useless demonstration.

## Tools

| Tool                                    | What it does                                                                       | Needs recordings       |
| --------------------------------------- | ---------------------------------------------------------------------------------- | ---------------------- |
| `tools/check_recordings.py <files>`     | Validates recordings and writes contact sheets. Run it in the lab.                 | yes                    |
| `tools/check_recordings.py --manifest`  | Regenerates `docs/recordings.md` from what is in `recordings/`.                    | yes                    |
| `tools/find_prompt.py <recording>`      | Searches a recording for usable prompt points and writes a ranked contact sheet.   | yes                    |
| `tools/run_all_objects.py [recordings]` | Runs the object pipeline over everything in `tools/object_runs.csv`.               | yes                    |
| `tools/check_tracking.py <recording>`   | Draws frames with the tracked mask outlined, to see what area cannot tell you.     | no, it reads the cache |
| `tools/object_head_motion.py`           | How far the glasses moved during each pipeline window.                             | yes                    |
| `tools/grasp_intervals.py`              | Finds when the hand closed on something, from the shape of the hand.               | yes                    |
| `tools/grip_from_object.py`             | Finds when the hand touched the object, from the distance between the two.         | yes                    |
| `tools/object_model.py`                 | Pools the per frame surfaces into one model of the object.                         | no                     |
| `tools/object_model_refine.py`          | The same, correcting each frame against the model built so far.                    | no                     |
| `tools/grip_features.py <pilot folder>` | Scores every hand shape against outside labels. Answers whether a better one exists. | no, it reads the pilot data |
| `tools/check_against_pilot.py <folder>` | Scores the hand shape grip detection against outside labels.                       | no, it reads the pilot data |
| `tools/check_contact_against_pilot.py`  | Scores the object distance contact detection against outside labels.               | no, it reads the pilot data |
| `tools/prompt_rule.py <pilot folder>`   | Scores rules that place the prompt coordinate from the hand.                       | no, it reads the pilot data |
| `tools/gaze_prompt.py <pilot folder>`   | Scores rules that place it using where the wearer is looking.                      | no, it reads the pilot data |
| `tools/propose_prompt.py`               | Applies the winning rule to our own recordings and checks it against the masks.    | yes                    |
| `tools/object_summary.py`               | Collects every object run into one table and one figure.                           | no                     |
| `tools/repeatability.py`                | Whether the three takes of a task give the same measurement.                       | no                     |
| `tools/auto_window.py`                  | Proposes each window from the grip detection.                                       | no                     |
| `tools/object_pose.py`                  | The object's pose per frame, as a 4 by 4 matrix.                                   | yes                    |
| `tools/object_pose.py --check`          | Verifies the written poses really are SE(3) and prints the algebra behind them.    | no                     |
| `tools/render_pose.py`                  | Draws the turn angle, the axis, the translation and three of the matrices.         | no                     |
| `tools/animate_pose.py`                 | An mp4 per recording: the video beside the object's pose axes moving in the room.  | yes                    |
| `tools/animate_pose.py --still`         | The same as one picture of six moments, for a slide or an email.                   | yes                    |
| `tools/render_object_cloud.py`          | Draws the object and its path, four panels per recording.                          | no                     |
| `tools/export_ply.py`                   | Rebuilds the PLY clouds from the same npz files. They are deliberately not in git. | no                     |
| `tools/export_video.py`                 | Exports recordings to shareable mp4s in `videos/`, with timestamps burnt in.       | yes                    |

Regenerate the manifest after adding recordings. Editing it by hand will not survive.

### The whole procedure, start to finish

Every step from a fresh recording to the committed results. Each one names what it reads
and what it leaves behind, so you can start anywhere and see what is already done.

**1. Check the recording while you are still in the lab.**

```bash
python3 tools/check_recordings.py recordings/*.vrs
python3 tools/check_recordings.py --manifest        # refreshes docs/recordings.md
```

It prints stream rates, hand tracking quality and pose quality, then writes a twelve panel
contact sheet beside each file. Look at the sheets. A task that is out of shot cannot be
fixed later.

**2. Find when the hand is holding something.**

```bash
python3 tools/grasp_intervals.py
```

Writes `outputs/grasp_intervals.csv` and a figure. The window comes from this, so it runs
before anything needing a window.

This reads the shape of the hand and it only works on our own recordings. On somebody
else's it performs at chance, which `tools/check_against_pilot.py` measures and
`tools/grip_features.py` explains. Once the pipeline has run there is a better answer in
`tools/grip_from_object.py`, which measures the distance from the hand to the object. It
cannot be used here, because it needs the object cloud that the window produces.

**3. Let the windows follow from that.**

```bash
python3 tools/auto_window.py            # shows what it would choose
python3 tools/auto_window.py --write    # puts the choices into tools/object_runs.csv
```

Each window runs from shortly after the hand closes to shortly before it opens, covering
one whole demonstration.

**4. Find a pixel on the object in each window's first frame.**

```bash
python3 tools/find_prompt.py scoop_01 --from 2.84 --to 4.84 --expect 2500 12000
```

Run it once per recording using that recording's own window start, then look at the contact
sheet it writes into `cache/`. Pick a panel whose outline sits on the object and nothing
else. Put its time and coordinate into `tools/object_runs.csv`. Make the window start the time
of that panel, since the prompt has to sit in the first frame.

This is the step nobody has automated. On a transparent object the search tends to return
whatever solid thing is behind it, so find those by eye.

**5. Run the pipeline.**

```bash
python3 tools/run_all_objects.py              # everything in object_runs.csv
python3 tools/run_all_objects.py pour_01      # or part of it
```

Produces the four deliverables per object. Masks are cached per window, so a second run
skips the slow part.

**6. Look at the frames before believing any of it.**

```bash
python3 tools/check_tracking.py pour_01
```

The drift check inside the pipeline works on mask area. It catches a mask collapsing or
swallowing the table. It cannot tell you the outline is on the right object.

**7. Build everything that depends on the runs.**

```bash
python3 tools/object_pose.py          # 4 by 4 pose per frame
python3 tools/object_head_motion.py   # head travel per window
python3 tools/object_model.py         # one model of the object from every frame
python3 tools/object_model_refine.py  # the same, with each frame fitted to the model
python3 tools/grip_from_object.py     # when the hand touched the object
python3 tools/render_object_cloud.py  # the object and its path, four panels each
python3 tools/render_pose.py          # the pose, four panels each
python3 tools/animate_pose.py         # the pose as video, one mp4 per recording
python3 tools/object_summary.py       # all runs in one table and figure
python3 tools/repeatability.py        # whether the three takes of a task agree
python3 tools/export_ply.py           # the PLY clouds, which are not in git
```

In that order. `object_pose.py` has to come before either model tool and before
`render_object_cloud.py`, since all three undo the pose it writes. `object_summary.py`
picks up the head motion if it is there. The summary is what `repeatability.py` reads.

Then check the poses really are rigid body transforms, which reads the files just written
and needs no recordings:

```bash
python3 tools/object_pose.py --check
```

**8. Check the parts that can be checked against outside labels.**

Everything above is measured against our own recordings. These four score the same work
against Meta's Aria Gen 2 Pilot Dataset, which was recorded on the same glasses by somebody
else. Download a sequence into `reference/pilot_cook_0/` first, which `docs/status.md`
explains.

```bash
python3 tools/check_against_pilot.py reference/pilot_cook_0   # grip, from the hand's shape
python3 tools/grip_features.py reference/pilot_cook_0         # whether a better shape exists
python3 tools/prompt_rule.py reference/pilot_cook_0           # the prompt, from the hand
python3 tools/gaze_prompt.py reference/pilot_cook_0           # the prompt, with the eyes
```

The rule those last two settle on can then be pointed at our own recordings, where the
cached masks say whether each proposal landed on the object a person picked:

```bash
python3 tools/propose_prompt.py --sheet
```

Scoring the contact detection needs our tracker run on their recording first, which
`tools/pilot_runs.csv` sets up. The scratch notebook keeps their outputs out of the
committed one:

```bash
ln -s "$PWD/reference/pilot_cook_0/cook_0.vrs" recordings/cook0_pilot.vrs
python3 tools/run_all_objects.py --runs tools/pilot_runs.csv \
    --notebook notebooks/_pilot_scratch.ipynb
python3 tools/check_contact_against_pilot.py cook0_avocado reference/pilot_cook_0
```

## Things that will bite you

**Activate the virtual environment before any `aria_gen2` command.** Without it `device
list` still works while every authenticated command fails with a confusing error about no
devices being found.

**Never run `aria_gen2 auth pair` on a laptop that is already paired.** It replaces the
stored certificate and locks you out until somebody with the Companion App re-approves it.
Use `aria_gen2 auth check` to confirm an existing pairing instead.

**Never run `git clean -x` in this repository.** The recordings sit on disk while git
ignores them, which makes them exactly what that command deletes. The weights and the cache would
come back on their own. The 5.1 GB of recordings would not.

**Never run `aria_gen2 recording delete-all`.** The glasses are shared lab equipment and
hold about thirty five recordings belonging to other people.

**Save figures before calling `plt.show()`.** Show closes the figure, so a savefig after it
writes a blank white image.

## Environment

Python 3.12.14 on macOS with no GPU. The virtual environment lives outside the repository
at `~/projectaria_gen2_python_env`. Every pin in `requirements.txt` was read out of that
environment, so each one is a version that has genuinely worked. Nobody picked them.
