# Tracking objects with Meta Aria

We recorded four tasks while wearing Meta Aria Gen 2 glasses: pouring from a jug, scooping with a spoon, picking up a tin and changing the grip on a spoon. We want to describe how the object moves while the person performs each task.

For example, when we lift the jug and pour from it, we want to follow where it goes and how it turns. The project saves that movement as positions and orientations over time. A position tells us where the object is. An orientation describes which way it faces. Together, they make a **pose**.

The output is a video with the recording on the left and a moving graph on the right. The graph shows the estimated route of a point on the object. A separate file saves the same poses so another person can read the results and use them in their own work.

## What the glasses give us

The recording contains more than the colour video. It also includes the views from the left and right cameras, hand-tracking readings and the movement of the glasses themselves.

Meta's hand tracker tells us where the wrist is and which way it faces. Meta's glasses tracking tells us how the person's head moved. Our code uses these readings together with the camera pictures to estimate the object's movement.

We first choose the part of the recording where the task happens. The settings for each recording are already saved in the repository. The [recording list](docs/recordings.md) shows those times and links to the results.

## Why we use the wrist

When someone holds a jug firmly, the jug moves with their hand. We use that relationship to follow it.

First, the cameras help us estimate a point on the jug in 3D. We then save where that point sits compared with the wrist at the same time. This saved relationship is the **wrist offset**. It describes the point's distance and direction from the wrist using the wrist's own directions.

At the next video frame, Meta gives us the wrist's new position and orientation. Our code carries the saved point with that wrist. If the wrist moves forward, the point moves with it. If the wrist turns, the offset turns too. Repeating this gives us a predicted route for that object point.

The starting point comes from the cameras. The later wrist readings tell us how to move it. For the three pouring recordings and Pick 1 and 2, we keep this starting offset throughout the selected holding interval.

We also use the glasses' movement to account for the person moving their head. The saved path describes motion in the recording's room reference, so turning the head does not simply become object movement.

## Why some recordings also use the camera

A spoon can roll or slide between the fingers. When that happens, keeping its starting relationship to the wrist can put the predicted point in the wrong place. Wrist tracking alone cannot tell us how the spoon moved inside the hand.

For the six spoon recordings and Pick 3, the code also follows a detail on the object in the colour video. It first predicts the position using the wrist, then checks whether camera information can adjust it.

| What we can use at that frame | What the code does |
| --- | --- |
| The image point and fresh depth pass the checks | Use both to update the position |
| The image point is usable but fresh depth is missing or rejected | Combine that image location with depth predicted from wrist movement |
| The image update cannot be used | Keep following the wrist with the last accepted offset |

After an accepted image update, the code saves the new offset. The next wrist prediction uses that updated relationship. If an update fails, the previous offset stays in use.

Finding a point in the picture and calculating its depth are separate jobs. The colour picture can tell us where the detail appears. Calculating depth needs a usable comparison of the left and right camera views. That comparison can fail even while the detail can still be followed in the colour picture.

We choose whether to enable camera correction for each recording. The code does not automatically make that choice for a new task. The [running guide](docs/running.md#choose-the-position-method) explains the settings and review steps.

## How we get the turning angle

Meta records the wrist's orientation. Our code compares its current orientation with the chosen starting orientation and reports the change as an angle.

We use that change to estimate how the held object turns, assuming it stays fixed in the grip. The image corrections above change position only. Object orientation still comes from the wrist.

The starting angle is zero because we compare the starting orientation with itself. The code keeps the angle it calculates at the end. Some recordings finish with a nonzero angle, and we have not established that as the object's true physical rotation. See [current status](docs/status.md) for the checks and remaining limits.

## Watch the result

Open the [pouring video](outputs/pouring/pour_02/pose.mp4) to see the fixed wrist offset or the [scooping video](outputs/scooping/scoop_01/pose.mp4) to see a run with camera correction.

The black dot shows the estimated object point. The growing line joins its earlier positions. The coloured arrows show the wrist's directions at that point, and the displayed angle comes from wrist turning.

In corrected runs, a solid dot has visible-feature and accepted stereo-depth support. A hollow dot means some information is predicted. The source of each saved position is recorded in the pose file.

The bowl in Scoop 1 gives us a different check because it stays on the table. We keep its camera positions and look at how much they vary. We leave its object orientation blank because no hand carries it.

## Read the code

Start with the [code walkthrough](docs/code-walkthrough.md). It follows one pouring recording from the raw input to the final video, then explains the extra camera-correction steps using a spoon recording. It also explains every Python file and shows which files pass information to the next step.

Use the other guides when you need them:

| Guide | What it helps you do |
| --- | --- |
| [Running guide](docs/running.md) | Set up Python, run the project and understand the output columns |
| [Recording list](docs/recordings.md) | Find a recording, its chosen times and its results |
| [Current status](docs/status.md) | See what was checked and what the results establish |
| [Glasses guide](docs/glasses_runbook.md) | Connect the glasses, make a recording and download it |

## Find the outputs

Results are grouped by task, then recording. There are twelve held-object runs and one stationary bowl control.

| Task | Recording folders |
| --- | --- |
| Pouring | [pour_01](outputs/pouring/pour_01), [pour_02](outputs/pouring/pour_02), [pour_03](outputs/pouring/pour_03) |
| Scooping | [scoop_01](outputs/scooping/scoop_01), [scoop_02](outputs/scooping/scoop_02), [scoop_03](outputs/scooping/scoop_03) |
| Picking | [pick_01](outputs/picking/pick_01), [pick_02](outputs/picking/pick_02), [pick_03](outputs/picking/pick_03) |
| Gripping | [grip_01](outputs/gripping/grip_01), [grip_02](outputs/gripping/grip_02), [grip_03b](outputs/gripping/grip_03b) |
| Bowl control | [bowl](outputs/scooping/scoop_01/objects/bowl) |

Start with `pose.mp4`, `pose.png` and `pose.csv` in one recording folder. The [output guide](docs/running.md#reading-the-results) explains the other files. The [video review](outputs/diagnostics/video_review/README.md) records the checks on each run.

## Run the project

With the project Python environment active, run these commands from the repository root:

```bash
python tools/test_pose.py
python tools/object_pose.py --check
```

To rebuild the poses, figures and videos:

```bash
python tools/run_project.py
```

Rebuilding needs the raw `.vrs` recordings in `recordings/`. The repository includes saved camera measurements, masks and image tracks. Raw recordings and model weights are kept outside Git. Follow the [running guide](docs/running.md) before rebuilding or adding a new recording.

The tests check calculations and whether the saved files agree with the code. We have not measured physical position or rotation error against a separate known reference. The [current status](docs/status.md) explains that distinction. The existing recordings and code are the scope of this handover.
