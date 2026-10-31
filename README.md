# Meta Aria Gen 2 Robotics

Advanced Project II, Stony Brook University.

## The story in one paragraph

A person puts on a pair of camera glasses and does an everyday kitchen job with their
hands. They pour from a jug. They scoop with a spoon. They pick a tin off the table. The
glasses record it. This project reads that recording and works out two things about the
object the person was holding: the path it travelled through the room, plus the shape of the
object as a cloud of 3D points. Those two things are what a robot would need if it were
going to copy the job later.

The glasses are the only equipment. The object has an ordinary life: it sits on a table,
somebody picks it up, nobody sticks a marker on it and nobody draws around it by hand.

## Why anybody wants this

Teaching a robot usually means an expert driving the robot by hand, over and over, in a
room full of motion capture cameras. That is slow and it is expensive. If a pair of glasses
on an ordinary person's face can produce the same lesson, then the lesson can be recorded
in a real kitchen by somebody who has never met a robot.

The long term aim is a wheelchair user looking at a cup and a robot arm bringing it to
them. This project is the first piece: learn to see where the cup went. The robot arm
belongs to a later project.

## What the glasses can and cannot do

The glasses are Meta Aria Gen 2. They look like normal glasses with no screen. While
recording they save video at 30 frames a second. A chip inside also works out two useful
extras on its own: 21 points on each hand, plus where the glasses themselves are in the
room.

Here is the gap this project exists to fill. The glasses have plenty to say about hands and
about the wearer's own head. About objects they are silent. There is no depth sensor and no
object detector on the device. Everything we report about an object is worked out
afterwards from the raw camera images.

## What comes out

Point the pipeline at one recording and it fills `outputs/` with these.

| File | What it holds |
| --- | --- |
| `object_<name>_trajectory.csv` | Where the object was, frame by frame |
| `object_<name>_pose.csv` | The same, plus which way it was facing, as a 4 by 4 matrix |
| `object_<name>_clouds.npz` | The object's 3D points, kept frame by frame |
| `object_<name>_cloud.png` | A picture of the object and the path it took |
| `object_<name>_pose_moments.png` | The recording, with the object's axes drawn underneath |

Open `outputs/object_pour_02_pose_moments.png` to see one. The top row is the recording and
the bottom row is the object's pose at that same moment, so you can watch the jug tip over
and watch the drawn axes tip with it.

`docs/deliverables.md` goes through every column of every file.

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

## Where to read next

1. **`docs/how-it-works.md`.** The journey of one recording, from raw video to a path
   through the room. Start here. It is the document that explains the project.
2. **`docs/deliverables.md`.** What is inside each output file, column by column.
3. **`docs/running.md`.** Every command, in order, plus what each of the 32 tools is for.
4. **`docs/status.md`.** What works, how accurate it is and what is still open.
5. **`docs/recordings.md`.** The twelve recordings, with a link to watch each one.
6. **`docs/glasses_runbook.md`.** Only needed when you want to make a new recording.

`reports/` holds the six weekly write-ups. They are the history of the project. Read them
for how it got here. Read the documents above for how it works.

## Layout

```
notebooks/     the pipeline itself, with its cell outputs kept on purpose
tools/         32 command line tools, grouped in docs/running.md
outputs/       the deliverables and the figures
docs/          the documents listed above
reports/       the weekly write-ups
recordings/    the .vrs recordings, 5.1 GB, ignored by git
models/        the SAM 2 weights, ignored
cache/         frames and masks, rebuilt on demand, ignored
videos/        mp4 exports for sharing, ignored
reference/     papers and downloaded datasets, ignored
vendor/        Meta's SDK samples, unmodified, ignored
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
