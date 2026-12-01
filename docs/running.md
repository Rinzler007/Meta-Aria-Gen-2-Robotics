# Running the project

Use these commands from the repository root. Reading saved outputs does not require the raw recordings.

## Environment and local inputs

Activate a Python environment containing the packages in `requirements.txt`. The environment used for the current outputs is available locally as:

```bash
source ~/projectaria_gen2_python_env/bin/activate
```

On another computer, create an environment and install the pinned requirements. The pins preserve the project environment; setup on a different operating system has not been verified.

For rebuilding poses and videos, put the original `.vrs` files in `recordings/`. The prefix must match `recording` in `tools/object_runs.csv`, followed by the recording's date suffix. Exactly one matching VRS file is required per run.

The raw files, model weights and cache are local inputs and are ignored by Git. Sharing the repository alone does not share those inputs.

## Check the saved results

```bash
python tools/test_pose.py
python tools/object_pose.py --check
```

The first command checks known synthetic motions and missing-data rules. The second checks the saved poses against their recorded relationships, angle calculations and timing limits. Neither measures physical object accuracy.

With the raw recordings available, rebuild every saved pose in a temporary folder and compare it with the reviewed file:

```bash
python tools/check_pose.py
```

This also compares trace-based angles with a separate quaternion calculation. `audit.json` records the result for each run.

## Rebuild the standard outputs

The camera measurements, exported masks and object-image tracks are saved in each output folder. Use them with the raw recordings. This command rebuilds the final poses, figures and task videos:

```bash
python tools/run_project.py
```

For one run:

```bash
python tools/run_project.py pour_02
```

For numerical outputs and figures without videos:

```bash
python tools/run_project.py --skip-videos
```

The runner checks or creates the configured object-image tracks, builds poses, checks them and renders the results. It stops on an error. `--jobs 2` renders two independent videos at a time. `--skip-videos` leaves existing videos unchanged, so rerun the full command after numerical changes before sharing them. Comparison outputs are optional and are not part of the default submission workflow.

For a corrected run without saved image tracks, the first execution downloads CoTracker 3 through PyTorch. The repository commit and model-weight checksum are pinned in `track_object.py`. It uses the existing Torch dependency. Inference uses MPS when available or CPU otherwise. A matching `object_tracks.npz` and `tracking.json` avoids repeating that inference. Copied raw recordings are checked by content checksum rather than requiring the same filesystem modification time.

To regenerate only one stage:

```bash
python tools/object_pose.py pour_02 --overwrite
python tools/render_pose.py pour_02
python tools/animate_pose.py pour_02
python tools/render_object_cloud.py pour_02
python tools/object_summary.py
```

An optional camera comparison uses the same renderer:

```bash
python tools/compare_pose.py pour_02
python tools/animate_pose.py pour_02 --compare
```

## Settings that control the result

`tools/object_runs.csv` is the shared configuration.

| Setting | What it chooses |
| --- | --- |
| `recording`, `label` | Raw recording prefix and output object label. An empty label uses the recording name. |
| `start_s`, `duration_s` | Camera-processing window in seconds since the first colour frame. |
| `prompt_s`, `prompt_x`, `prompt_y` | Time and clicked pixel used to initialise SAM 2. |
| `hand` | Wrist to use. The selected task runs use the right hand. |
| `pose_mode` | `wrist_offset` for a held object or `camera_control` for the unheld bowl. |
| `tracking_mode` | `object_image_stereo` enables object-image position correction. `wrist_prediction` retains the fixed wrist method. The bowl uses `camera_control`. |
| `feature_seed` | `material_grid` adds spaced points on object material to the corner queries. Blank retains the earlier corner queries. Only the four reviewed spoon runs use the denser setting. |
| `material_check` | `red_patch` checks the current red-spoon patch before keeping a model point marked visible. It never turns a hidden point into a visible one. |
| `pose_from_s`, `pose_to_s` | Requested reference and end of the pose interval. |
| `interval_source`, `pose_note`, `grip_note` | Review of the held interval, the reason for choosing its boundaries and the grip assumption. |

The builder requires a recorded visual review for held intervals. It selects a usable colour-frame time within 50 ms of the configured reference and evaluates the wrist at that time using the SDK. Hand interpolation requires neighbouring present-hand samples no more than 80 ms apart.

Glasses rotation and translation use a short accepted VIO bracket, at most 120 ms. The nearest accepted support must be within 50 ms; a nearest-pose fallback is also bounded by 50 ms. Tracking restarts and long missing-hand gaps are not bridged.

The initial stereo observation is paired with the wrist at the observation's saved sample time, then carried to the chosen reference frame. Missing reference support causes an error. No old camera point or ending angle is silently substituted.

The reviewed interval is a configuration choice saved in the repository. Running the project does not require another person to reselect the reference. Contact-tool proposals remain optional evidence and cannot automatically become a final grasp reference.

## Rebuild camera measurements when needed

This earlier stage runs SAM 2 and stereo. It can take considerably longer than rebuilding poses. It needs the weights referenced in the notebook as well as raw recordings.

```bash
python tools/run_all_objects.py pour_02 --notebook notebooks/object_pipeline_local.ipynb
python tools/run_project.py pour_02
```

The first command creates or executes a working notebook copy beside the source notebook. Without `--notebook`, the batch tool changes the source notebook's settings and saves its executed outputs. The source notebook in this handover has cleared cell outputs so it does not display stale results as a recent execution.

New notebook runs fingerprint the exact camera window, prompt time and pixel, raw recording, model weights and relevant settings. Changed inputs get a different cache tag. The exported `camera_source.json` records the settings and mask checksum, while `masks.npz` contains the actual SAM output. The pose and comparison tools reject mismatched exported camera settings or source files.

The current camera checkpoints were retained from the previous workflow. Their legacy masks were exported with truthful source metadata. The shared `project_paths.mask_path()` helper now owns that export. This export does not claim that SAM or stereo was rerun. Those exported inputs allow the comparison to run without the private cache directory.

A fresh camera run writes `trajectory.csv`, `clouds.npz`, `masks.npz`, `camera_source.json`, the local PLY and the surface picture. The new notebook shares the pose builder's room-conversion timing. Camera sample times still describe the requested 30 Hz grid, with nearby recorded camera frames selected by the SDK.

## Reproducibility verified here

The raw-rebuild check compares every saved pose value with a fresh build using the checked tracking inputs and raw recordings. Model observations are saved with their provenance, so rebuilding the final outputs does not depend on private diagnostic scripts. Full video generation uses recorded calibration and the repository renderer. Exact numerical reproduction on a different operating system or accelerator is not assumed.

Reproducing the full camera stage from raw also needs SAM weights and the model environment. That expensive stage was not rerun for all recordings during the pose repair. Use the saved camera checkpoints to reproduce the current pose and comparison deliverables.

## Optional preparation tools

To audit every saved pose sample and decode every frame of all final videos, run:

```bash
python tools/audit_videos.py
```

This writes chronological object-dot pictures, samples from the actual rendered videos and per-sample review flags under `outputs/diagnostics/video_review`. The [task-by-task review](../outputs/diagnostics/video_review/README.md) combines those checks with the visual observations recorded in `tools/video_review.csv`. Each visual observation is tied to the reviewed pose file's checksum. A changed pose needs a fresh visual review. The audit leaves poses and videos unchanged. It is an internal quality check, not an additional tracking method or a physical accuracy certificate.

These support inspecting existing recordings or choosing settings. They are not extra steps in the standard final-pose rebuild:

- `auto_window.py` and `grasp_intervals.py`: hand-shape based action-window proposals.
- `find_prompt.py` and `check_tracking.py`: object-prompt and mask inspection.
- `grip_from_object.py` and `touch_release.py`: contact and interval proposals.
- `check_recordings.py`: raw stream inventory. For a separate inventory, use `--manifest --output outputs/diagnostics/recording_inventory.md`.
- `check_room_frame.py --figure`: stationary bowl scatter comparison.
- `export_video.py` and `export_ply.py`: colour video and raw surface exports.

New recordings are not required for the current handover. The remaining physical accuracy limits are stated in [status](status.md).

## Reading the results

Each recording has one folder containing its final pose results and the retained camera measurements.

### Find one recording's results

```text
outputs/
  pouring/pour_02/
    recording.mp4
    trajectory.csv
    clouds.npz
    masks.npz
    camera_source.json
    cloud.png
    pose.csv
    summary.json
    pose.png
    pose.mp4
    render.json
    audit.json
    object_tracks.npz        # corrected runs
    tracking.json           # corrected runs
    tracked_depths.npz      # corrected runs
    tracked_depths.json     # corrected runs
  scooping/scoop_01/objects/bowl/
    ... same object result names ...
  picking/...
  gripping/...
  summaries/
    object_summary.csv
    grasp_intervals.csv
    grasp_intervals.png
    touch_release.csv
    grip_from_object.csv
  diagnostics/
    room_frame_bowl.png
```

The bowl shares `scoop_01/recording.mp4` with the spoon. Its own pose video still shows the recording beside the bowl measurements. `cloud_world.ply` can be regenerated locally and is ignored by Git.

### The main files

| File | What it contains |
| --- | --- |
| `pose.csv` | Final object estimate, separate wrist pose and nearby camera observations at each saved time. |
| `summary.json` | Method, reference times, saved relationship, input hash and assumptions for one run. |
| `pose.mp4` | Recording beside the final pose graph. The black dot is the estimated object point. |
| `pose.png` | Path seen from above and the wrist-derived turning curve. |
| `render.json` | Video timing, display directions and rendering settings. |
| `masks.npz` | Actual packed SAM masks used to inspect and support object-image tracks. These are exported source inputs. |
| `camera_source.json` | Camera settings, exported mask checksum and source information. Existing measurements are labelled as retained inputs. |
| `object_tracks.npz` | Model-produced image tracks and visibility for the candidate object details. |
| `tracking.json` | Pinned model version, model checksum, camera-input checksums and initialisation provenance. |
| `tracked_depths.npz` | Raw stereo-depth results at the selected point. Unsupported values remain missing. |
| `tracked_depths.json` | Input and executing-code fingerprints for the depth cache. Missing caches can be rebuilt from raw. |
| `audit.json` | Whether rebuilding from raw wrist and glasses tracking reproduced the saved pose file. |
| `trajectory.csv` | Camera-derived positions across the larger camera window. Kept because these supply initialisation and comparison measurements. |
| `clouds.npz` | Recovered surface-point arrays and camera trajectories. |
| `cloud.png` | Two views of the source surface snapshot nearest the initial camera sample, used to inspect stereo results. |
| `recording.mp4` | Earlier exported colour video with its clock. |

The submission-facing video is `pose.mp4`. Comparison renderers remain optional internal diagnostics and are not run by the standard command.

### Pose CSV columns

There are 59 columns with the same header across the final outputs. Read them in groups. Image-tracking fields are blank for the bowl and for runs that retain the wrist-only method.

| Columns | Meaning |
| --- | --- |
| `time_s` | Seconds since the first colour frame. For a held object this is the actual colour-frame capture time at which the SDK wrist is evaluated. For the bowl it is the camera estimate's requested time. |
| `hand`, `wrist_time_s` | Selected hand and the time at which the wrist pose is evaluated. SDK hand interpolation is bounded by neighbouring present-hand measurements. A bowl row may have no nearby wrist sample. |
| `vio_time_s`, `vio_gap_s` | Nearest accepted VIO support timestamp and its time difference. The applied glasses pose is interpolated at the frame time when a short bracket is available. |
| `source` | Where this object estimate comes from, including image/stereo support, a prediction or an unavailable position. See the source guide below. |
| `orientation_source` | `wrist_fixed_grip_proxy` for the assumed object orientation or `unavailable`. A stereo-supported position does not mean object rotation was measured from images. |
| `stereo_time_s`, `stereo_gap_s`, `stereo_available` | Whether a camera estimate exists within 50 ms and when it was requested. |
| `stereo_x`, `stereo_y`, `stereo_z` | That separate camera position in room coordinates, in metres. Its saved stereo device point uses the same current head compensation as the wrist estimate. |
| `difference_cm` | Distance between the wrist prediction and nearby camera estimate. This compares two estimates and is not ground-truth error. |
| `turned_deg` | Full 3D change from the chosen initial orientation, inferred from the wrist. |
| `tilt_deg` | Change in the chosen frame's up direction. This diagnostic needs care when interpreting physical tilt. |
| `object_m00` through `object_m23` | First three rows of the estimated object's 4 by 4 room pose. |
| `wrist_m00` through `wrist_m23` | First three rows of the measured wrist's 4 by 4 room pose. |
| `image_u`, `image_v`, `image_visible` | Selected point's native colour-image coordinates and checked visibility. These retain the image tracker output even when the correction is rejected; the displayed dot is projected from the final object pose. Spoon runs also require visible red material in its local patch. Original model flags remain in `object_tracks.npz`. A hidden feature can have predicted image coordinates. |
| `point_stereo_depth_m`, `point_stereo_time_gap_s` | Supported forward depth at the tracked point, in the colour-camera frame, and the largest timing difference to the selected stereo frames. These fields are distinct from the earlier camera-centre observations. |
| `prediction_m00` through `prediction_m23` | Uncorrected wrist prediction for the same initial point. It remains saved when the final object position is unavailable. The bowl has no wrist-object prediction. |
| `wrist_turned_deg`, `wrist_tilt_deg` | Wrist-derived angle diagnostics preserved even when the object estimate is unavailable. |

The fourth row of a complete pose is `[0, 0, 0, 1]`. In each saved block, the first three columns describe orientation and the last column contains X, Y and Z position in metres.

The bowl has blank object orientation and angle columns because no object orientation is measured. Its position columns remain available. A bowl row is therefore a position-only record, rather than a complete SE(3) pose. Missing numeric cells mean unavailable data.

When `source` is `object_position_unavailable`, the object matrix and object angle fields are empty. The timestamp, measured wrist, raw prediction and image evidence remain in the row. This keeps important data without exporting an unsupported object pose as a measurement.

For corrected runs, `initial_feature` in `summary.json` identifies the selected material point and its depth source. It is a reference point on the object, not necessarily its centre. The earlier surface-average point remains in the retained camera trajectory.

#### Source guide: tell observations and predictions apart

- `initial_object_feature_stereo` and `image_track_stereo`: a visible object feature has supported stereo depth.
- `initial_object_feature_depth_prior` and `image_track_wrist_depth`: the image location is available while depth uses a prior or wrist prediction.
- `image_prediction_stereo` and `image_prediction_wrist_depth`: the original surface detail is hidden. Its image location is a model prediction supported by a plausible object outline.
- A source ending in `_without_mask`: the selected feature is model-visible but the current SAM mask is unusable. Its track must have at least 90 percent agreement with usable object masks across the clip.
- `wrist_prediction_no_image_support`: the image correction is rejected or missing. The last accepted local wrist relationship continues predicting the point through accepted wrist samples in the reviewed held interval. The video shows a hollow dot and explicitly labels the wrist-only prediction.
- `short_wrist_prediction`: a legacy label in older exports, replaced by the continuation rule above.
- `fixed_wrist_offset_assumption`: the configured wrist-only method, used for the retained pouring and Picking 1 and 2 outputs.
- `camera_position_only_control`: the stationary bowl's camera position.

The initial camera point is paired with the wrist at the observation time before being carried to the reference frame. Its first predicted position can therefore differ from a camera observation taken a few milliseconds earlier.

The old `m` and `room_m` schema has been replaced. Consumers should use the explicit `object_m` and `wrist_m` column groups.

### Reading the graph

The graph uses centimetres relative to its first saved object point. Its X and Y axes are fixed to the wearer's right and forward directions near the camera-window start. Z points up. `render.json` saves the display transform. Room coordinates in the CSV are unchanged.

The pale line shows the full route as context. The dark line grows with the action. In corrected runs a solid dot has model-visible and stereo support. A hollow dot is a prediction. Rejected or missing image corrections keep a continuous wrist-predicted route, with a hollow dot and a wrist-prediction label. Actual missing wrist or head support still produces a tracking gap.

The coloured arrows show wrist axes, with red for X, green for Y and blue for Z. Their 7 cm length is a drawing choice. They are not a measured object size or a calibrated set of object axes.

The title uses the current video's actual frame time. Before the reference or after available tracking, it says the pose is unavailable. It does not hold a stale dot on the video. The video dot is the saved 3D point projected using recorded camera calibration and a nearby glasses pose.

### Reading the surface diagnostic

One dot in `cloud.png` is one accepted stereo location from a saved source frame. The held-object figure chooses the snapshot nearest the camera observation used for initialisation. The bowl uses its configured prompt time. A large point count is not used to choose the snapshot, because a mask that drifted onto a bowl can contain more points. The left panel looks down from above. The right looks from the side. Both use centimetres relative to that snapshot's median point.

A wide or scattered snapshot can result from stereo noise, segmentation errors, occlusion or the surface itself. Its width is not a measured physical object dimension. There is no combined object reconstruction in the final workflow. Earlier attempted model outputs are superseded.

### Summary and interval files

`object_summary.csv` reports one row per object run. Coverage counts available object positions against the nominal 30 Hz count for the requested interval. Rows containing a final predicted object position count towards availability. This includes wrist-only continuations, so coverage is not a measure of visual support or physical accuracy. A row with no final object position does not count. A missing first or last position leaves the end-to-end displacement unavailable.

The per-run source counts and [video review](../outputs/diagnostics/video_review/README.md) help inspect predictions and unavailable intervals. They do not establish physical position or rotation accuracy.

The three contact files and `grasp_intervals.png` are retained as earlier interval-selection evidence. They are heuristic proposals. Those proposals caused premature references when previously treated as contact truth. The final pose builder now requires a recorded visual review and reads the explicit times in `tools/object_runs.csv` and does not silently change them when a contact tool is rerun.

`room_frame_bowl.png` is the earlier camera-frame versus room-frame scatter check. Its purpose and limits are described in [status](status.md).

The raw `point_stereo_depth_m` field can contain a reading rejected by the 5 cm depth-continuity rule. The row's position `source` says whether stereo was accepted for that estimate. `summary.json` records the rejection count and threshold. Rejected depths are preserved rather than silently converted into measurements.

### Trying the correction on another recording

The run table controls the method. A separate trial can now copy a recording's inputs and test denser material points without changing its final output folder:

```bash
python tools/object_evidence.py scoop_03 --dense-trial /tmp/aria-spoon-trial --videos
```

Choose an empty trial folder. `--resume` reuses a previous isolated trial and rebuilds it. The trial also tests a short local map from visible neighbouring features to the same hidden point. It requires enough well-spread neighbours and checks points left out of the fit. Recoveries remain predictions and are bounded to 0.20 seconds. This recovery is not enabled in the standard outputs. Completed trials across all twelve held recordings are summarised in [status](status.md). A trial with more saved positions is not automatically more accurate.

### Checking whether object features can supply rotation

This optional command uses raw recordings and the saved object tracks. It leaves every final pose and video unchanged:

```bash
python tools/object_evidence.py
```

The code uses stereo to estimate several starting feature positions. OpenCV's [PnP calculation](https://legacy-docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) fits that small shape to the current image locations. The code also checks features left out of the fit, sensitivity to the chosen points and agreement with current stereo. Glasses tracking converts the result into the room frame. Wrist orientation does not enter the image rotation fit. The wrist supplies only a broad search-depth prior to the stereo calculation.

Results go to `outputs/diagnostics/object_evidence/`, with a folder for each held recording. `object_evidence.csv` lists accepted rotation candidates and rejected or unsupported times. `object_evidence.json` records input checksums and counts. `features.jpg` draws the model's saved feature locations on actual frames: black is the selected image track, green marks other visible material-supported tracks and orange marks predictions or unconfirmed material.

These are experimental checks. The current footage did not provide stable object rotation throughout any complete task under these checks, so the standard pose files continue to identify orientation as a wrist proxy. The feature pictures are image-track diagnostics, not independent position or rotation measurements.
