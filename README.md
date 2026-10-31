# Meta Aria Gen 2 Robotics

Advanced Project II, Stony Brook University.

## What this does

Somebody wears camera glasses and does an ordinary task with their hands, such as pouring
from a jug. This project turns that recording into two things a robot could learn from.

1. Where the object travelled through the room.
2. The 3D points that make up the object.

Nothing is stuck to the object. Nobody labels anything by hand. The glasses see it all.

The glasses are the whole of this project. A robot copying these demonstrations is the
reason for doing it and is a later project. No robot arm is involved here.

## What comes out

Point the pipeline at one recording and it writes these into `outputs/`.

| File | What it holds |
| --- | --- |
| `object_<name>_trajectory.csv` | Where the object was, frame by frame |
| `object_<name>_pose.csv` | The same, plus which way it was facing, as a 4 by 4 matrix |
| `object_<name>_clouds.npz` | The object's 3D points, kept frame by frame |
| `object_<name>_cloud.png` | A picture of the object and the path it took |
| `object_<name>_pose_moments.png` | The recording, with the object's axes drawn underneath |

Open `outputs/object_pour_02_pose_moments.png` to see what one looks like. The top row is
the recording and the bottom row is the pose at that moment, so you can watch the jug tip
and watch the axes tip with it.

`docs/deliverables.md` describes every column of every file.

## See it working

```bash
python3 -m venv ~/projectaria_gen2_python_env
source ~/projectaria_gen2_python_env/bin/activate
pip install -r requirements.txt
```

These three read files that are committed, so they work on a fresh clone with no
recordings and no downloads.

```bash
python3 tools/object_summary.py      # every recording in one table
python3 tools/repeatability.py       # whether the three takes of a task agree
python3 tools/object_pose.py --check # proves the poses are real rigid body transforms
```

## Read these in order

1. **This file.** What the project is and what it produces.
2. **`docs/deliverables.md`.** What the output files contain. Read it before running
   anything, so you know what you are trying to produce.
3. **`docs/how-it-works.md`.** What happens inside the pipeline, step by step, with every
   transform named. Read it before changing anything.
4. **`docs/running.md`.** The full procedure, from a fresh recording to committed results.
5. **`docs/status.md`.** What works, what the numbers are and what is still open.
6. **`docs/recordings.md`.** Which recordings exist, with a link to watch each one.
7. **`docs/glasses_runbook.md`.** Only when you need to make a new recording.

`reports/` holds the weekly write-ups. They are a history of the project. They are not a
guide to it.

## How it works

**The glasses.** Meta Aria Gen 2, worn like normal glasses, no screen. While recording they
save video at 30 frames a second. A chip inside also works out 21 points on each hand and
where the glasses are in the room. They say nothing about objects and they have no depth
sensor. The rest of this exists to solve that.

**Finding the object.** Somebody types one pixel coordinate on the object. SAM 2 outlines
the object in that frame and follows the outline through the rest of the window.

**Getting depth.** Distance comes from comparing the two front cameras, the way two eyes
judge distance. They sit 14.23 cm apart and point outward by 40.05 degrees, so the
rectified geometry is built here. Checked against Meta's own depth maps for the same
frames, it agrees to a median of 3.46 cm over 53,842 points.

**The object.** Every 3D point falling inside the outline belongs to the object.

**The window.** The pipeline works on one window per recording, running from the moment the
hand closes on the object to the moment it lets go.

## The idea the project turns on

The **device frame** sits on the glasses and moves with the wearer's head. A cup standing
still changes its device frame position whenever the wearer looks elsewhere. This is what
the glasses report.

The **room frame** stays put. The glasses track their own position, so chaining that with a
position measured from the glasses takes the head movement back out.

This matters more than it sounds. During a reach the head turns to follow the hand, so the
recording captures only the difference between the two movements. Across all twelve
recordings the hand covers 1.41 times more ground in the room than the glasses report. A
robot copying the raw recording would reach short every time.

## Layout

```
notebooks/     the pipeline, with its cell outputs kept on purpose
outputs/       the deliverables and the figures
tools/         the command line tools
docs/          the documents listed above
reports/       the weekly write-ups
recordings/    the .vrs files, 5.1 GB, ignored
models/        the SAM 2 weights, ignored
cache/         frames and masks, rebuilt on demand, ignored
videos/        mp4 exports for sharing, ignored
reference/     papers and downloaded datasets, ignored
vendor/        Meta's SDK samples, unmodified, ignored
```

Everything works the repository out from its own location, so this folder can be moved or
renamed.

## Before you trust a run

**Look at the frames.** Run `python3 tools/check_tracking.py <recording>`. The pipeline
watches the mask area, which catches an outline collapsing or swallowing the table. It
cannot tell you the outline is on the right object.

**Never run `git clean -x` here.** The recordings sit on disk while git ignores them, which
makes them exactly what that command deletes.

## Environment

Python 3.12.14 on macOS with no GPU. The virtual environment lives outside the repository
at `~/projectaria_gen2_python_env`. Every pin in `requirements.txt` was read out of that
environment, so each one is a version that has worked.
