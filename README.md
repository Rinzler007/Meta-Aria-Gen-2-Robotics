# Following an object with Meta Aria Gen 2 glasses

Pick up a jug, pour from it and put it down. This project estimates the path of one point on that jug using the recording from the glasses. It also reports turning inferred from the wrist while the grip is assumed to stay fixed.

The current pipeline combines a wrist prediction with object-image corrections where the fixed relationship failed. The six spoon runs and Pick 3 use those corrections. The pouring runs and Pick 1 and 2 retain the wrist method. The [task-by-task video review](outputs/diagnostics/video_review/README.md) records the checks and remaining limits.

Scoop 1, Scoop 3, Grip 1 and Grip 2 use denser points on the spoon material to choose a clearer track. Each spoon run also checks whether the red material is still visible before keeping a model point marked visible. The [tracking trial results](outputs/diagnostics/tracking_improvement_results.csv) explain which settings were retained.

## Start with the video

Watch the [pouring example](outputs/pouring/pour_02/pose.mp4) or the [picking example](outputs/picking/pick_01/pose.mp4). The recording is on the left. The graph on the right shows the estimated object point moving through the room.

The dot is the estimated object point. In corrected runs, a solid dot has visible-feature and stereo support. A hollow dot is a prediction. When an image correction is unavailable, the wrist keeps predicting the point and the video labels that continuation. A genuine missing wrist sample remains unavailable. The three coloured arrows and turning angle describe the wrist. They do not independently measure the object's physical rotation.

## How the current pipeline works

The original method calculated a new position from the object's visible surface at each time. Changing the view could change which surface was being averaged.

The wrist method takes one camera-estimated position near the selected grasp reference and saves its relationship to the wrist. Later wrist poses predict where that point moves. This works only while the relationship stays fixed.

The spoon can move within the fingers. In the corrected runs, CoTracker follows several candidate image points. The code chooses a persistent point on object material, excluding cereal from the red-spoon candidates. It checks that point against plausible SAM outlines and obtains stereo depth at the tracked image location. Accepted evidence updates the local wrist relationship.

When depth is missing, the code can predict it using the wrist. A hidden surface point is also a prediction. When an image correction is rejected or missing, the last accepted wrist-to-point relationship continues predicting the object point through the reviewed held interval. These rows are explicitly labelled wrist predictions. Missing camera observations stay blank and the original uncorrected prediction remains saved. The chosen point is not necessarily the object's physical centre. All these decisions are made by repository code from recorded inputs.

## What is included?

There are three selected recordings each for pouring, scooping, picking and gripping. One runner processes all twelve. The stationary bowl in the first scooping recording is an additional camera control and stays independent of the wrist.

Each task has one output folder. Inside each recording folder are the final pose CSV, pose video, pose plot, camera measurements and a surface diagnostic. The [output guide](docs/running.md#reading-the-results) explains the files and the tracking inputs needed to reproduce them.

| Task | Recording folders |
| --- | --- |
| Pouring | [pour_01](outputs/pouring/pour_01), [pour_02](outputs/pouring/pour_02), [pour_03](outputs/pouring/pour_03) |
| Scooping | [scoop_01](outputs/scooping/scoop_01), [scoop_02](outputs/scooping/scoop_02), [scoop_03](outputs/scooping/scoop_03) |
| Picking | [pick_01](outputs/picking/pick_01), [pick_02](outputs/picking/pick_02), [pick_03](outputs/picking/pick_03) |
| Gripping | [grip_01](outputs/gripping/grip_01), [grip_02](outputs/gripping/grip_02), [grip_03b](outputs/gripping/grip_03b) |
| Stationary control | [bowl](outputs/scooping/scoop_01/objects/bowl) |

## Read the project in this order

1. [Code walkthrough](docs/code-walkthrough.md): the process in plain English, then the files and functions in execution order.
2. [Running and reading results](docs/running.md): environment, regeneration commands, output files and their columns.
3. [Current status](docs/status.md): what was checked and which limitations remain.

The [recording list](docs/recordings.md) explains the configured action intervals. The [glasses runbook](docs/glasses_runbook.md) is for setting up and operating the device. Weekly documents in `reports/` are historical progress reports.

## Run the checks

From the repository root, with the project environment active:

```bash
python tools/test_pose.py
python tools/object_pose.py --check
```

These checks work with the saved files. To rebuild the final outputs, the local raw recordings and saved camera measurements are also needed:

```bash
python tools/run_project.py
```

Raw recordings and model weights stay outside Git. Exported SAM masks and checked object-image tracks are included with the results. Missing tracking inputs can be generated by the runner using the pinned model. See [running](docs/running.md) for setup and the optional camera-stage rebuild.

## What the result establishes

The code exports estimates with explicit sources and missing-data states. Image corrections address position departures from a fixed wrist relationship. Physical 3D accuracy has not been measured against an independent reference. Rotation remains inferred from the wrist, so correcting position does not resolve a physical object-rotation mismatch. No ending angle is forced to zero.

The handover covers the existing recordings and this implementation. New recordings are not a prerequisite for completing that handover.
