# Following an object with Meta Aria Gen 2 glasses

Imagine picking up a jug, pouring into a bowl and putting it down somewhere else.
This project uses the glasses' recording to estimate where the jug went and how it
turned. A pose video plays the recording beside a moving graph so we can inspect
those estimates while watching the action.

The position comes from the cameras. The turning comes from Meta's wrist tracking,
with the assumption that the object stays fixed in the hand during a grip.

## Start by watching one example

Open [the pouring pose video](outputs/original/pouring/pour_02/pose.mp4). The left side shows the
recording. On the right, the black dot is the calculated object position, the line
joins earlier positions and the three coloured arrows show the wrist's directions
at that position. The graph is built from saved measurements.

The arrows use the wrist as a guide to the held object's turning. The project has
yet to measure the physical object-pose error against an independent reference.
The [current limitations](docs/status.md) explain what needs care in this checkout.

## What goes in and what we calculate

A `.vrs` file is one recording containing several channels, called streams. A camera
stream is a video. The code reads it one frame at a time. A frame is a still picture. Other
streams contain timed hand-tracking and glasses-motion measurements.

| Available in the recording | What this project does with it |
| --- | --- |
| Colour video | SAM 2 follows the selected object's outline. |
| Left and right front-camera videos | Stereo matching estimates distances to visible details. |
| Camera calibration | Tells the code the cameras' geometry and how they are mounted. |
| Glasses pose, called VIO | Expresses the object position in the recording's room coordinates. |
| Hand landmarks and wrist pose | Helps choose the action window and supplies wrist orientation. |

For each processed video frame, the code recovers 3D locations on the visible
object and averages the retained locations into one representative position.
Repeating this over time gives the trajectory, which means the object's estimated
path. The [method guide](docs/how-it-works.md) follows this calculation from start
to finish and explains where each formula gets its inputs.

## What was recorded

There are three selected takes each of pouring, scooping, picking and gripping.
That gives twelve recordings from 8 October 2026. We also track the stationary
red bowl in `scoop_01`, giving thirteen object runs. The bowl lets us inspect how
much a stationary object's calculated position wanders.

The saved files currently contain 4,826 successful position rows and 3,697 pose
rows. These are counts of saved results. Their meaning and limitations are in the
[output guide](docs/deliverables.md).

## A reading order for the code discussion

1. Watch `outputs/original/pouring/pour_02/pose.mp4` and identify the dot, line and arrows.
2. Read Parts 1 and 2 of the [code walkthrough](docs/code-walkthrough.md) for the whole
   sequence and each feature's file-to-file flow.
3. Open `tools/object_runs.csv` to see the recording, time window and prompt pixel.
4. Follow `notebooks/object_pipeline.ipynb` from its settings to its saved trajectory,
   using Part 3 of the walkthrough beside the code.
5. Read `tools/touch_release.py` and `tools/object_pose.py` for the wrist-based pose.
6. Read `tools/animate_pose.py` for how those saved results become the pose video.
7. Discuss the [limitations and possible next steps](docs/status.md).

You can follow that route without rerunning the pipeline. The notebook includes
outputs from a saved run. Its current settings select the bowl, so compare its
`LABEL` with the example you are discussing.

## Find the right guide

| Question | Guide |
| --- | --- |
| Which files run in each feature and how does their code work? | [Code walkthrough](docs/code-walkthrough.md) |
| How does the calculation work? | [How it works](docs/how-it-works.md) |
| What do the graphs, matrices and file columns mean? | [Reading the outputs](docs/deliverables.md) |
| How do I set up and run it? | [Running the project](docs/running.md) |
| What has been checked and what remains uncertain? | [Current status](docs/status.md) |
| How does the new fixed wrist-to-object comparison work? | [Fixed-grasp experiment](docs/fixed-grasp.md) |
| Which recordings exist? | [Recording list](docs/recordings.md) |
| How were the glasses used to record them? | [Glasses runbook](docs/glasses_runbook.md) |

See [the output folder guide](docs/deliverables.md#find-one-recordings-results) for the
folder tree and each result's purpose.

## Repository layout

| Location | Purpose |
| --- | --- |
| `notebooks/object_pipeline.ipynb` | Main object outline, stereo and position calculation. |
| `tools/object_runs.csv` | Settings for each object run. |
| `tools/` | Helpers for setup, pose calculation, figures and reports. The [running guide](docs/running.md#tool-map) maps them. |
| `outputs/original/` | Earlier pipeline results, grouped by task and recording. |
| `outputs/fixed_grasp/` | Wrist-carried-point comparisons, using the same task and recording structure. |
| `outputs/summaries/` | Tables and plots comparing recordings. |
| `outputs/diagnostics/` | Shared diagnostic pictures. |
| `docs/` | These guides. |
| `reports/` | Earlier weekly reports, kept as project history. |
| `recordings/` | Local raw recordings, excluded from Git. |
| `cache/` | Intermediate frames, videos and masks that can be reused. |
| `models/` | SAM 2 weights used by the notebook. |
| `vendor/` | Extracted Meta SDK samples for device work. |

To begin with the saved results, read the guides and watch the videos. To run code,
use the [setup instructions](docs/running.md). Most reporting and drawing commands
write files, so the running guide distinguishes inspection from regeneration.
