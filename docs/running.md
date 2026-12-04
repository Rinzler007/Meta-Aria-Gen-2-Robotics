# Run the project

[Start here](../README.md) | [Understand the code](code-walkthrough.md) | [Find a recording](recordings.md)

The saved videos let you see what the project produces. To make those results yourself, you need the raw recording, the saved camera inputs and the project environment. This guide takes you through that setup and the commands to run.

There are two stages. The camera notebook finds the object and saves camera measurements. The final runner uses those files with wrist and glasses tracking to build the pose and video. For the current recordings, the first stage is already saved, so you can start by rebuilding the final outputs.

If you want to understand why those stages exist before running them, start with the [code walkthrough](code-walkthrough.md).

Run commands below from the repository root unless a step says otherwise.

## Set up Python

The environment used for the saved results is available on the project laptop:

```bash
source ~/projectaria_gen2_python_env/bin/activate
```

On a new computer, create a Python environment, activate it and install the pinned packages:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` records the working project environment. It also identifies packages used by optional tools. Setup on another operating system or accelerator has not been verified.

### What you need

| Goal | Required inputs |
| --- | --- |
| Watch videos or read figures and CSVs | Repository outputs only |
| Run synthetic tests and saved-pose checks | Project Python environment and repository files |
| Rebuild final poses and videos | Environment, raw VRS recordings and the saved camera/tracking inputs |
| Rerun the full camera notebook | The inputs above plus the notebook's SAM weights and model environment |
| Generate missing image tracks | The inputs above plus the pinned CoTracker model, downloaded on first use |

Put the original `.vrs` recordings in `recordings/`. Each `recording` prefix in `tools/object_runs.csv` must match exactly one file ending in `_<date suffix>.vrs`.

Raw recordings, local model weights and private caches are ignored by Git. A repository clone does not include them. If the glasses are needed, follow the [glasses guide](glasses_runbook.md).

## Check saved results

```bash
python tools/test_pose.py
python tools/object_pose.py --check
```

The first command tests calculations using constructed motions with known answers. The second checks saved poses, sources and timing. These do not require a new recording and do not measure physical object accuracy.

With the raw recordings available:

```bash
python tools/check_pose.py
```

This rebuilds each pose in a temporary folder, compares every saved CSV value and writes `audit.json` beside the result. It also checks the turning angle with a separate quaternion calculation. It leaves the reviewed pose CSV unchanged. A missing or changed depth cache can still be rebuilt by the correction stage.

## Rebuild final outputs

```bash
python tools/run_project.py
```

For one recording:

```bash
python tools/run_project.py pour_02
```

For poses and figures without rebuilding videos:

```bash
python tools/run_project.py --skip-videos
```

The runner performs these stages in order:

1. Check or create image tracks for runs with camera correction.
2. Build the pose CSVs and summaries, replacing existing final pose outputs.
3. Check those pose files.
4. Make the pose and surface figures.
5. Make the pose videos.
6. Update the project summary when all configured pose files exist.

It stops if a stage fails. It reuses the saved camera-stage results rather than rerunning SAM and the full camera notebook.

`--jobs 2` allows two independent videos to render at once. It does not run wrist prediction and camera correction in parallel for one frame. `--skip-videos` leaves old videos unchanged, so rebuild videos after changing poses before sharing them.

A corrected run reuses `object_tracks.npz` when its model and input fingerprints match. A fingerprint is a checksum used to detect changed files. Otherwise, the tracker runs the pinned CoTracker model through PyTorch. It uses MPS when available or CPU otherwise. The model source revision and weight checksum are in `tools/track_object.py`.

To rerun just a particular stage:

```bash
python tools/object_pose.py pour_02 --overwrite
python tools/render_pose.py pour_02
python tools/animate_pose.py pour_02
python tools/render_object_cloud.py pour_02
python tools/object_summary.py
```

## Choose the position method

The choice is manual. `tracking_mode` in `tools/object_runs.csv` controls it.

| Setting | What happens |
| --- | --- |
| `wrist_prediction` | Initialise from the camera, then keep the starting wrist offset |
| `object_image_stereo` | Predict with the wrist, then accept supported image-position corrections |
| `camera_control` | Keep camera positions for an unheld control object |

Every held-object run uses wrist position and orientation. Turning is wrist-derived in both held-object methods. Enabling correction changes position, not the rotation method.

### Current choices

- Pour 1, 2 and 3 plus Pick 1 and 2 use `wrist_prediction`.
- Scoop 1, 2 and 3, Grip 1, 2 and 3b plus Pick 3 use `object_image_stereo`.
- The stationary bowl uses `camera_control`.

These choices came from the reviewed trials. They are not an automatic rule such as “all pouring must use wrist-only.” See the reasons and limits in [current status](status.md).

### For a new task

1. Inspect the full pickup, movement and placement in the real recording.
2. Choose a holding interval and starting reference. Write the reason in `pose_note`.
3. Consider whether the object stays fixed in the grip. Wrist-only is a possible starting method for a firm grip. Camera correction may help when the object moves within the fingers and a detail can be tracked.
4. Review the output before accepting the setting. Check the intended material point, depth sources, jumps and unsupported spans. A continuous line alone does not prove correct tracking.
5. Record the chosen method and grip assumption in the run table.

These are review steps, not a proved way to choose the most accurate method. A wrong image correction can pass the gates. Wrist-only can also be wrong if the initial point is wrong, wrist tracking is wrong or the grip changes. The code does not automatically pick the better method for new footage.

For an isolated correction trial, use an empty folder:

```bash
python tools/object_evidence.py pour_02 --dense-trial /tmp/aria-pour-trial --videos
```

This copies inputs and tests denser material tracks separately from the final output folder. `--resume` reuses that trial folder. It also tests short neighbour-based image recovery; that recovery is not enabled in the standard final runs. A trial that produces more positions is not automatically better.

### Correction checks

These are implementation settings to look up when debugging. They do not measure physical accuracy.

| Check | Current rule |
| --- | --- |
| Image bounds and jumps | The point must be inside the colour picture. A change of at least 15 percent of the image width from the previous track location is rejected. |
| Plausible outline | Area must be 0.1 to 4 times the reference area. A spoon outline must also be elongated, with an axis ratio of at least 1.5. |
| Point and outline | A usable outline must contain the point or be within 3 native pixels of it. |
| No usable outline | Only a model-visible feature with at least 90 percent whole-clip agreement with usable masks can update the position. |
| Hidden spoon detail | A model-predicted location can still be used when supported by a plausible spoon outline. It remains labelled as predicted. |
| Stereo timing | Each selected stereo frame must be within 20 ms of the requested time. Left and right captures must be no more than 5 ms apart. |
| Stereo matches | Forward and reverse disparities must agree within 1.5 pixels. |
| Depth search | Search along the colour-camera viewing direction near the wrist depth prior, within 25 cm on either side and within the 0.10 to 2 m search range. |
| Later depth correction | Reject a measured depth more than 5 cm from the local wrist-predicted depth. Keep the raw reading. |

The first selected feature is initialised separately using supported stereo depth or the retained camera-depth prior. The later 5 cm correction rule is not applied as an independent ground-truth check on that starting point.

## Add a recording

1. Put the raw VRS file in `recordings/` and inspect it with `check_recordings.py` or Meta's viewer.
2. Add a row to `tools/object_runs.csv`, using a new label and the correct raw filename prefix.
3. Choose the camera window, clear prompt frame and pixel inside the intended object.
4. Choose the hand, reviewed holding interval and position method. Record the reasons.
5. Run the camera notebook stage for that label, then the final runner.
6. Inspect the resulting masks, point and video. Run the pose checks and record a current visual review before treating it as a reviewed result.

The existing twelve tasks do not require new recordings for this handover.

### Run-table fields

| Field | Meaning |
| --- | --- |
| `recording`, `label` | Raw filename prefix and output label; blank label means use the recording name |
| `start_s`, `duration_s` | Camera-window start and length, in seconds from the first colour frame |
| `prompt_s`, `prompt_x`, `prompt_y` | SAM prompt time and clicked image column/row |
| `note` | Context about the object prompt or camera window |
| `hand` | Working wrist; the selected dataset uses `right` |
| `pose_mode` | `wrist_offset` for a held object or `camera_control` for the unheld bowl |
| `tracking_mode` | Position method described above |
| `pose_from_s`, `pose_to_s` | Requested starting reference and end of the final pose interval |
| `interval_source` | How the interval was chosen; held runs require a value beginning with `video_reviewed` |
| `pose_note`, `grip_note` | Reasons for the boundaries and the grip assumption |
| `feature_seed` | `material_grid` adds spaced object-material points; blank uses the earlier corner selection |
| `material_check` | `red_patch` checks red material around spoon points before retaining visible status |

The current red-spoon rules are specific to this dataset. They are not a general object detector for every new colour or object. A new task may require code changes as well as a new run-table row.

### Time and reference rules

Held poses use actual colour-frame capture times. They are not joined to the earlier camera table using a frame number.

- The chosen reference must have a usable wrist sample within 50 ms.
- A starting camera observation must be within 50 ms of that reference.
- The camera point is paired with the wrist at the observation's own time, then carried to the reference.
- Meta wrist interpolation requires the selected hand in both neighbouring readings, no more than 80 ms apart.
- Glasses rotation and position can be interpolated across a short accepted bracket, no more than 120 ms. The nearest accepted support must still be within 50 ms. A nearest-only fallback is also limited to 50 ms.
- Interpolation across a room-tracking restart is rejected. Long hand or glasses gaps are not filled.

`summary.json` saves the actual observation and reference times. If the reference lacks support, the builder stops rather than silently choosing an old point.

## Rebuild the camera stage

This runs SAM and stereo across the camera window. It is separate from the shorter final-pose rebuild and can take much longer.

```bash
python tools/run_all_objects.py pour_02 --notebook notebooks/object_pipeline_local.ipynb
python tools/run_project.py pour_02
```

The first command uses a working notebook copy. Without `--notebook`, the batch tool changes the source notebook's settings and saves its executed outputs. The committed notebook has cleared cell outputs to avoid showing old results as a new run.

A new notebook run fingerprints the recording, prompt, window, weights and settings. It exports `trajectory.csv`, `clouds.npz`, `masks.npz`, `camera_source.json`, a local PLY and the surface figure. Camera sample times describe the requested 30 Hz grid; the SDK selects nearby recorded camera frames.

The current saved camera checkpoints were retained from the earlier camera workflow. Exporting their masks and source metadata does not mean that SAM and the full camera stage were rerun. These saved inputs are sufficient for the final-pose rebuild when the raw recordings are available. The corrected pose stage separately evaluates raw stereo at selected image locations.

`project_paths.mask_path()` checks exported masks and can export a matching older local mask cache. Changing camera settings without regenerating the matching source files causes an error. Rebuilding on a different platform is not assumed to produce identical floating-point results.

## Reading the results

Each task contains a folder for each recording:

```text
outputs/
  pouring/pour_02/
    recording.mp4
    pose.csv
    summary.json
    pose.png
    pose.mp4
    render.json
    audit.json
    trajectory.csv
    clouds.npz
    masks.npz
    camera_source.json
    cloud.png
  scooping/scoop_01/objects/bowl/
  picking/
  gripping/
  summaries/
  diagnostics/
```

Corrected run folders also contain image tracks and their depth cache. The bowl shares the raw colour export at `scooping/scoop_01/recording.mp4` with the spoon.

### File dictionary

| File | What it contains |
| --- | --- |
| `pose.csv` | Final object estimate, separate wrist pose, original prediction and camera evidence |
| `summary.json` | Settings, assumptions, reference times, saved offset, input fingerprints and source counts |
| `pose.mp4` | Real recording beside the final pose graph; this is the main task video |
| `pose.png` | Room-coordinate path seen from above and wrist-derived turning curve |
| `render.json` | Video timing and fixed display directions |
| `audit.json` | Result of rebuilding the pose from raw tracking and comparing it with the saved file |
| `trajectory.csv` | Earlier camera-derived positions; kept because the pose needs a starting camera observation |
| `clouds.npz` | Saved surface-point arrays and camera trajectories |
| `masks.npz` | Actual packed SAM output masks used as source inputs |
| `camera_source.json` | Camera settings, mask checksum and source information |
| `cloud.png` | One camera surface snapshot near the initial camera observation |
| `recording.mp4` | Earlier colour-video export with a visible clock |
| `object_tracks.npz` | CoTracker candidate image locations and visibility estimates for corrected runs |
| `tracking.json` | Model revision, weight checksum, starting-input details and source-file checksums |
| `tracked_depths.npz` | Raw selected-point stereo depth results, including missing or later rejected readings |
| `tracked_depths.json` | Inputs and code fingerprints for that depth cache |

An `.npz` file stores named numerical arrays. A `.json` file stores named settings and results. A `.csv` file is a table that can be opened in a spreadsheet or Python.

### Pose columns

The current final files share 59 columns. Read them in groups:

| Columns | Meaning |
| --- | --- |
| `time_s` | Seconds from the first colour frame; actual frame capture time for held poses and requested camera time for the bowl |
| `hand`, `wrist_time_s` | Selected hand and time used to evaluate its pose |
| `vio_time_s`, `vio_gap_s` | Nearest accepted glasses-tracking support time and its distance from the requested time |
| `source` | How the final object position was obtained; see the next table |
| `orientation_source` | `wrist_fixed_grip_proxy` for wrist-inferred orientation or `unavailable` |
| `stereo_time_s`, `stereo_gap_s`, `stereo_available` | Time and availability of an earlier camera-trajectory observation within 50 ms |
| `stereo_x`, `stereo_y`, `stereo_z` | That separate camera position in room metres, using the shared head-timing rule |
| `difference_cm` | Distance between the final object estimate and the nearby earlier camera estimate; it compares estimates and is not physical error |
| `turned_deg` | Full 3D turn from the chosen starting orientation, inferred from the wrist |
| `tilt_deg` | Change in the chosen frame's up direction; interpreting it as physical object tilt requires extra care |
| `object_m00` through `object_m23` | First three rows of the estimated object's room pose |
| `wrist_m00` through `wrist_m23` | First three rows of the separate wrist room pose |
| `image_u`, `image_v`, `image_visible` | Selected track's native colour-image location and checked visibility; hidden points can have predicted locations |
| `point_stereo_depth_m`, `point_stereo_time_gap_s` | Raw selected-point forward depth in the colour-camera frame and stereo capture-time gap |
| `prediction_m00` through `prediction_m23` | Original uncorrected wrist prediction for the same starting point |
| `wrist_turned_deg`, `wrist_tilt_deg` | Separate wrist-based angle readings |

In a complete 4 by 4 pose, the upper-left 3 by 3 block describes orientation and the last column gives position. The omitted fourth row is `[0, 0, 0, 1]`. The position cells are `object_m03`, `object_m13` and `object_m23`.

Blank numbers mean unavailable information. The bowl has positions but blank object orientation and angles, so its row is a position-only record rather than a complete SE(3) pose. Image fields are blank for the bowl and wrist-only runs.

`image_u` and `image_v` keep the tracker's location even when rejected. The video dot is projected from the final saved object position. `point_stereo_depth_m` can likewise retain a raw depth rejected by the 5 cm rule. Read `source` to see what the final estimate actually used.

For corrected runs, `initial_feature` in the summary describes the selected material point. The older surface-average positions stay in `trajectory.csv`. The old `m` and `room_m` column names are not the current schema.

### Position sources

| Source | Meaning |
| --- | --- |
| `fixed_wrist_offset_assumption` | Starting offset carried with the wrist; no ongoing image-position correction |
| `initial_object_feature_stereo`, `image_track_stereo` | Visible feature with supported stereo depth |
| `initial_object_feature_depth_prior`, `image_track_wrist_depth` | Image location is usable but depth uses a retained prior or wrist prediction |
| `image_prediction_stereo`, `image_prediction_wrist_depth` | The original detail is hidden; its image location is model-predicted and has passed the relevant outline checks |
| A name ending in `_without_mask` | Feature is model-visible but the current mask is unusable; the track needs at least 90 percent agreement with usable masks across the clip |
| `wrist_prediction_no_image_support` | Image correction is unavailable or rejected; continue the last accepted local offset with the wrist |
| `camera_position_only_control` | Separate camera position for the unheld bowl |
| `object_position_unavailable` | No final object position; preserve wrist and other evidence when available |

`short_wrist_prediction` appears in older exports and has been replaced by the continuation rule. It is not the current limit on wrist-only continuation.

The image gates check mask agreement, image bounds and sudden changes. Spoon masks also have shape and material rules. A fresh depth more than 5 cm from the local wrist-predicted depth is rejected. These are rejection rules, not measured accuracy bounds. Missing hand or glasses support is still rejected separately.

## Read the pictures

### Pose video

The graph uses centimetres relative to the first saved object point. X points to the wearer's right near the start of the camera window, Y points forward and Z points up. These display directions stay fixed. `render.json` records the conversion. CSV coordinates remain in the recording's room frame.

The pale line shows the full route. The dark line grows with time. In corrected runs, solid means visible-feature and accepted stereo support; hollow means some information is predicted. A wrist-only continuation is also labelled in the title.

The red, green and blue arrows are the SDK wrist X, Y and Z directions, drawn at the estimated object point. Their 7 cm length is a display choice. They do not establish the object's own physical axes.

The dot is projected into the real frame with the recorded calibration and glasses pose. Outside the saved tracking support, the current dot is hidden instead of held at an old location. A genuine hand or glasses gap can break the path.

### Static pose figure

The left panel shows room X and Y relative to the first point. The right panel shows wrist-derived full turning against seconds since the reference. The bowl has no turning curve.

The static figure and video use the same saved pose, but different fixed viewing directions. The path can therefore look rotated between them.

### Surface figure

Each dot in `cloud.png` is one retained 3D surface location calculated from stereo in one saved source frame. The left panel looks down from above and the right looks from the side. Units are centimetres from that snapshot's median point.

A darker area means many plotted points overlap. Gaps are areas with no retained measurements. The snapshot can look scattered because of depth noise, a wrong mask, a hidden surface or the object's actual shape. Its full width should not be read as a measured object size.

This figure helps inspect the camera stage. It does not drive the final route. There is no combined multi-frame object reconstruction in the standard workflow. Local PLY surface exports can be regenerated and are ignored by Git.

### Summaries and older timing evidence

`outputs/summaries/object_summary.csv` has one row per object run. Coverage compares available positions with the nominal 30 Hz count for the requested interval. Predicted positions count as available, so coverage does not measure camera support or accuracy. Missing beginning or ending positions leave displacement unavailable.

`grasp_intervals.csv`, `grasp_intervals.png`, `grip_from_object.csv` and `touch_release.csv` are earlier timing evidence. They suggest holding or contact periods. The final builder instead reads the reviewed times and notes in the run table.

`outputs/diagnostics/room_frame_bowl.png` is the earlier stationary-bowl scatter check. See [status](status.md#the-bowl-check) for the meaning of its numbers.

## Optional checks and tools

### Review all videos

```bash
python tools/audit_videos.py
```

This checks saved samples, fully decodes videos and makes chronological review pictures under `outputs/diagnostics/video_review/`. The [generated report](../outputs/diagnostics/video_review/README.md) combines these checks with human observations in `tools/video_review.csv`.

Notes are tied to the reviewed pose checksum. If the pose changes, the visual review needs updating. Full video decoding checks file readability. Inspecting selected pictures is a separate visual check, not a physical accuracy measurement.

### Compare position methods

```bash
python tools/compare_pose.py pour_02
python tools/animate_pose.py pour_02 --compare
```

These create optional internal comparison outputs. They are not part of the default final task video. The comparison tool can generate `docs/comparison.md` and a summary CSV when run.

### Test image-based rotation

```bash
python tools/object_evidence.py
```

This optional experiment uses several stereo-derived starting feature positions and later image locations to fit a pose with OpenCV PnP. It checks unused features, feature geometry and current stereo support. Glasses tracking puts the result in the room frame. Wrist orientation is not used in that rotation fit; wrist depth supplies a broad stereo search prior.

The experiment writes `object_evidence.csv`, `object_evidence.json` and `features.jpg` under `outputs/diagnostics/object_evidence/<label>/`. Black marks the selected track, green marks other visible material-supported tracks and orange marks predicted or unconfirmed points.

No complete current task has continuous supported object rotation from this experiment. It does not replace the final wrist-based orientation.

### Prepare or inspect inputs

The [file map](code-walkthrough.md#other-useful-tools) explains the remaining tools. They include hand-shape window proposals, prompt inspection, contact suggestions, raw-stream checks, the bowl check and video or PLY export.

For a separate raw-stream inventory, use `--output` so the machine report does not overwrite the hand-written recording guide:

```bash
python tools/check_recordings.py --manifest --output outputs/diagnostics/recording_inventory.md
```

The machine checks and videos cannot provide an independent physical reference that was never recorded. The agreed handover uses the existing recordings. The remaining limits are stated in [current status](status.md).
