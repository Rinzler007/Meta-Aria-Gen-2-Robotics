# Code walkthrough

This guide follows the execution order so you can connect each file to the result it produces.

## Part 1. The whole sequence in plain English

### 1. Choose the part of the recording

A VRS recording contains several timed channels, called streams. Camera streams are videos. The code reads one still frame from a video at each requested time. Other streams contain wrist and glasses measurements.

The run table chooses a camera-processing window and a smaller pose interval. These have different jobs. The camera window lets SAM 2 follow the object. The pose interval defines where the fixed wrist-to-object relationship is applied.

The held intervals are now reviewed in the raw footage. The reference is selected after the hand takes hold and the interval ends before release. Some actions first involve rolling the spoon between the fingers. The corrected spoon runs include this early held motion and use object-image evidence to update the point. First contact alone does not prove a fixed grip. The run table records each decision in `pose_note`. A visual review still does not prove a rigid grip throughout the action.

### 2. Find the object's image pixels

The run table stores a prompt time and a clicked pixel inside the object. SAM 2 uses that hint to select the object and follows its mask through the camera window.

The mask tells us which image pixels belong to the selected object. A good-looking mask still needs visual inspection because it can drift onto a bowl or cereal. The saved camera measurements are reused for this handover.

### 3. Estimate surface positions using the two front cameras

Calibration stored in the VRS file describes each camera's projection and mounting position. Project Aria Tools reads it. The code calculates the distance between the two camera centres and builds rectified images so corresponding details line up along rows.

OpenCV StereoSGBM searches for matching details in those views. Their horizontal separation is called disparity. The code uses focal length, camera separation and disparity to estimate how far a detail lies in front of the rectified camera.

It combines that depth with the detail's image row and column to calculate three coordinates in metres. X and Y are calculated distances, rather than the original pixel addresses. Calibration converts these points into the glasses frame.

The code projects them into the colour camera, keeps points inside the SAM mask and rejects distant outliers. Averaging the retained points gives one representative object position. This is an average of the visible recovered surface. It may differ from the physical centre of the object.

### 4. Account for glasses movement

The glasses' VIO stream supplies the pose of the device in the recording's room frame. VIO combines visual and inertial tracking. The code composes its recorded transforms and uses them to express positions and wrist poses in that room frame.

A point in front of a camera and a point above the room floor use different coordinate directions. Room Z is the vertical direction. Camera depth becomes part of the room position after rotation and translation.

The pose builder evaluates wrist motion at actual colour-frame capture times. Meta's hand interpolation is used only between neighbouring measurements containing the right hand, at most 80 ms apart. Missing hands and long gaps stay unavailable.

Both position methods use the same glasses-motion evaluation. Rotation and translation are interpolated across a short accepted VIO bracket, at most 120 ms. A nearby accepted pose within 50 ms is used when a short bracket is unavailable. Interpolation across a room-tracking restart is rejected. Different recordings still have their own room frames.

### 5. Save one wrist-to-object relationship

The code chooses a usable video-frame time within 50 ms of the configured reference. It then chooses a successful stereo observation within 50 ms of that reference.

The camera observation and wrist are paired at the camera observation's own time. This matters because even a short time difference can create a false offset while the hand is moving. The same point is then carried to the chosen reference time. The exact observation and reference times are saved in `summary.json`.

The initial object frame uses axes parallel to the room. Those axes are a chosen reference. Object shape does not provide a measured initial orientation here.

The resulting `object_in_wrist` transform stays fixed for the uncorrected wrist predictor. It includes both position and orientation. Corrected runs update the local position relationship as described below. The original camera-stage checkpoints remain unchanged. Their device-coordinate points are re-expressed using the common head-timing rule for the current pose and comparison files.

### 6. Predict the point, then correct it where object evidence is available

At every later usable wrist time, the code combines the current room-coordinate wrist pose with the saved relationship. The result is the predicted object pose.

This is why the new dot is near the object rather than on the wrist. The code carries the initial offset along as the wrist moves and turns. It does not repeatedly replace the point with a new surface average.

The relationship remains valid only while the object stays fixed relative to the wrist. In the spoon tasks the fingers can move the object independently, so the run table enables an object-image correction. Pick 3 also uses that correction. The pouring runs and Pick 1 and 2 retain their wrist predictions.

CoTracker follows several candidate image points from the recording. For these red spoons, initial candidates must lie on red spoon material within the SAM mask. The colour rule helps exclude cereal and skin-like pixels. Four reviewed spoon runs also use spaced points across that material, rather than relying only on corners. The code prefers a model-visible point whose track consistently agrees with plausible object outlines. It checks that red material remains visible in a small patch around that point. A covered point stays predicted. The selected point and its selection evidence are saved in the metadata. This processing uses the saved clip; the animated graph is a playback of processed estimates.

At that point, the code reads the raw stereo pair, rectifies the images and checks disparity in both directions. It searches for supported depth along the colour-camera ray. Glasses motion between the stereo and colour capture times is included. Image location plus depth gives the point in metres. Accepted evidence updates the local wrist-to-point relationship.

Before accepting a depth update, the code compares it with the local wrist-predicted depth. A difference above 5 cm is rejected as a sudden correction. The raw stereo reading remains saved and the replacement depth is explicitly predicted. This conservative rule can also reject real fast motion within the fingers, so it does not establish accuracy.

When depth is missing, the latest wrist relationship can predict depth. A hidden image detail is also a prediction. A usable object mask can veto a point that falls outside it. If a mask is unavailable, only a model-visible feature with strong whole-clip object agreement can update the point. When an image correction is rejected or missing, the last accepted local wrist relationship keeps predicting the point for the remaining accepted wrist samples in the reviewed held interval. The row is labelled `wrist_prediction_no_image_support`. A contradictory mask rejects the correction, rather than deleting the wrist prediction. Rejected image points never update the relationship.

The code never pushes a dot onto the outline. The marker comes from the saved 3D estimate projected with recorded calibration. A solid marker has visible-feature and stereo support. A hollow marker is a prediction.

### 7. Calculate turning

`turned_deg` compares the current predicted orientation with the initial orientation. It is a full 3D angle from 0 to 180 degrees and includes twisting. It is not the total rotation accumulated along the action.

`tilt_deg` compares the chosen frame's up direction at the two times. It is an optional diagnostic in the CSV. Interpreting it as physical object tilt also requires the chosen up direction to match the object's actual up direction.

Choosing different fixed starting axes would not remove a full-turn return mismatch. Under a fixed grip, the relative full turning angle is unchanged by that choice.

The initial reading is zero because the initial orientation is its own reference. The code never resets the ending to zero. The nonzero return readings remain unresolved as physical object measurements.

### 8. Save and display the results

`pose.csv` stores the object estimate, separate measured wrist transform, uncorrected wrist prediction, earlier camera observations, image evidence and source fields. Missing observations stay blank. A rejected object estimate does not erase the measured wrist. Missing wrist or VIO support is not filled across a long gap.

The pose video reads those saved values. It shows the real colour recording beside a growing object route, with centimetres on the graph. The black dot is the current estimated object point. Red, green and blue arrows are the SDK wrist X, Y and Z directions placed at that point. The video uses the same common-time projection as the pose builder.

For readability, display axes are fixed to the wearer's facing direction at the camera-window start. The display rotation stays fixed. CSV coordinates remain in the recording's room frame.

### 9. Keep the stationary bowl independent

The bowl is never carried. Its output keeps the successful camera positions and their scatter. Object orientation and turning remain unavailable. The code does not flatten the bowl path or attach it to a moving hand.

That scatter helps inspect the camera pipeline's repeatability. It does not establish the absolute position error of every object.


## Part 2. File-to-file flow

Each feature below begins with what it accomplishes.

### Configuration: choose the recording and interval

`tools/object_runs.csv` is the shared list of settings. `tools/project_paths.py` reads it and decides where every output belongs.

The notebook reads one row through `tools/run_all_objects.py` when running in a batch. The final pose builder reads the same table directly. There is no separate configuration for a second approach folder.

### Camera measurements: find an initial object position

```text
object_runs.csv
  -> run_all_objects.py
  -> notebooks/object_pipeline.ipynb
  -> outputs/<task>/<recording>/trajectory.csv and clouds.npz
```

This earlier stage can run independently. Its saved positions and masks cover a larger window than the reviewed pose interval. They provide initialisation and object-mask evidence for the final pipeline.

### Final pose: predict with the wrist and accept supported object-image corrections

```text
object_runs.csv + trajectory.csv + masks.npz + raw VRS
  -> track_object.py -> object_tracks.npz + tracking.json
  -> object_pose.py
       -> refine_object_pose.py + stereo_point.py for corrected runs
            -> object_evidence.material_visibility() for red-spoon checks
  -> pose.csv + summary.json
```

`object_pose.py` is the standard implementation for all held-object runs. It also handles the bowl control without attaching it to a hand.

### Outputs: make the saved result readable

```text
pose.csv + summary.json + raw VRS
  -> animate_pose.py -> pose.mp4 + render.json
pose.csv + summary.json
  -> render_pose.py -> pose.png
clouds.npz
  -> render_object_cloud.py -> cloud.png
all pose files + run settings
  -> object_summary.py -> summaries/object_summary.csv
```

`python tools/run_project.py` runs these final stages in order. It reuses matching camera and tracking inputs, then rebuilds poses, figures and videos. `--skip-videos` omits videos. Comparisons are optional internal diagnostics.

### Verification: check that the files follow the code

`test_pose.py` uses motions with known answers. `object_pose.py --check` checks saved files. `check_pose.py` rebuilds poses from the raw recordings into temporary folders and compares them with the saved files. These are separate questions from physical accuracy.

## Part 3. Walk through the main code

Open each source file alongside this guide. Read one function at a time in the sequence below.

### `project_paths.py`: keep every tool in the same folder structure

- `runs()` reads the CSV into a dictionary keyed by output label. An empty label uses the recording name.
- `run_dir()` maps prefixes such as `pour` to a task folder. An additional object such as the bowl gets `objects/bowl` inside its recording.
- `artifact()` adds a short filename to that folder. `camera_settings()` and `check_camera_source()` keep the exported inputs consistent with their configuration.
- `saved_labels()` finds configured runs with an existing output.
- `label_for()` recovers a configured label from an output file path.

### The notebook: recover visible surface points

The notebook runs from top to bottom. It is a camera-position stage rather than the final pose builder.

1. **Paths and settings.** Locate the repository, choose the recording and output label, set the camera window and set the prompt pixel. The notebook uses the shared path helper.
2. **Recorded channels.** Open the VRS file through Project Aria Tools. Find colour video, both front cameras, wrist tracking and VIO. Define elapsed time from the colour stream.
3. **Prompt inspection.** Read the selected colour frame and inspect the clicked object point before tracking.
4. **Video preparation.** Extract requested frames and encode forward and backward videos around the prompt. SAM's video predictor uses their frame order.
5. **Object masks.** SAM 2 follows the selected object forward and backward. The masks are cached with an input fingerprint that includes the recording, weights and prompt settings. The mask-size report flags changes for visual inspection.
6. **Calibration and stereo.** Read each camera's mounting transform and projection. Calculate the separation of camera centres. Build rectified views. StereoSGBM estimates disparity and the code converts it to depth.
7. **One frame's 3D points.** Combine pixel row, column and depth to get coordinates in metres. Convert them into the glasses frame. Project into the colour image and keep points inside the current object mask.
8. **Surface filtering.** Reject points too far from the local group and average the retained coordinates. Save an unavailable position when no points survive.
9. **Room conversion.** Use a nearby valid glasses pose to express each successful point group and its average in room coordinates. A long VIO gap leaves that room observation unavailable.
10. **Export.** Write the camera trajectory, per-frame cloud archive, packed SAM masks, source metadata and optional stacked PLY. Call the shared surface renderer. The final notebook note points to `run_project.py` for the wrist-offset stage.

The displayed cloud snapshot uses one successful frame. A stacked PLY contains points from different times along the action. It is not an aligned reconstruction of a stationary object model.

### `object_pose.py`: build and export the pose timeline

`build_run()` is the main function. Its order matters:

1. Read this run's settings. Reject an invalid hand or interval. Find exactly one raw recording.
2. Read the retained stereo device points and express them with the shared head evaluation through `camera_in_room()` and `camera_rows()`.
3. Evaluate the SDK wrist at actual colour-frame times with `read_wrist_samples()`. Only short brackets with the hand present at both ends are used. Missing-hand measurements remain unavailable.
4. Require a visually reviewed held interval. Select a usable frame reference within 50 ms. Keep the samples from that actual reference to the configured end.
5. Use `position_at_time()` to find a camera position within 50 ms of that wrist reference.
6. Pair the camera point and wrist at the camera sample time. Carry that point to the reference frame using `initial_frame_at_reference()`. Choose its initial axes parallel to the room.
7. Call `grasp_offset()` to express that starting object frame relative to the wrist.
8. Call `comparison_rows()` to build later predicted poses and keep separate nearby camera observations.
9. If `tracking_mode` enables image correction, call `refine_object_pose.apply()`. It accepts supported image corrections and otherwise continues the last corrected local wrist prediction with an explicit source label.
10. Preserve the uncorrected prediction and wrist angles. Write the CSV and metadata in a temporary folder, then replace the target files.

The helpers make the assumptions visible:

- `checked_pose()` checks a finite rigid transform with a small SDK numerical tolerance. It does not repair the tracker readings.
- `wrist_in_room()` composes the glasses pose and the wrist pose relative to the glasses.
- `read_wrist_samples()` reads raw hand support, uses Meta SDK wrist interpolation at RGB capture times and rejects a room-session restart. It counts missing hands, VIO gaps and invalid poses. It does not fill a tracking gap.
- `nearest_index()` returns no match when the closest timestamp exceeds the bound.
- `short_bracket()` prevents interpolation through long gaps or outside the recorded support.
- `read_vio_poses()` reads accepted glasses measurements. `vio_at_time()` uses a short rotation/translation interpolation or a bounded nearest support. The renderer calls the same function.
- `reviewed_interval()` rejects an unreviewed contact proposal and invalid boundaries.
- `position_at_time()` uses the matching camera point and records its timestamp. It cannot silently reuse a stale observation.
- `grasp_offset()` computes the initial object frame in wrist coordinates. Both its position and orientation are saved.
- `carried_pose()` applies that same relationship to the current wrist pose. This is the actual wrist-offset prediction.
- `comparison_rows()` calculates each object's predicted transform, full turning angle and up-direction change. Camera columns remain blank when no nearby observation exists.
- `control_rows()` keeps the unheld bowl's camera positions and leaves object orientation unavailable. A nearby wrist can be stored separately.
- `write_results()` writes the first three rows of each transform. Unavailable numbers become empty CSV cells.
- `check()` checks saved timing, sources, transforms and angles. In corrected runs it checks the fixed relationship in the raw prediction block, rather than incorrectly requiring the corrected object position to keep that relationship. Unsupported object blocks must remain empty while their wrist data stays available.
- `wrist_poses()` is a compatibility helper for the optional contact tool. It is not a second pose implementation.

### `track_object.py`: follow candidate details on the object

This stage produces image tracks, not 3D poses. CoTracker's source revision and weight checksum are pinned. The existing Torch environment runs the model.

- `seed_frames()` calls the production wrist builder in a temporary folder without applying corrections. It derives initialisation from raw data and leaves the final pose untouched.
- `material_queries()` finds image corners inside the object. With the denser setting it also spreads candidate queries across the visible material. The red-spoon test excludes cereal and skin-like colours before these extra queries are made.
- `track()` reads the actual colour frames. A fixed crop covers the configured object motion. Candidate spoon features must lie on red material inside the initial SAM mask. The model follows the candidates and records visibility separately from predicted coordinates.
- `export_tracks()` checks the seed and timestamps, then saves `object_tracks.npz` and `tracking.json`. The record includes raw recording content, mask and model checksums.
- `review()` draws the saved model tracks on real frames for inspection. These are internal input checks. The final pose video reads `pose.csv` instead.

Matching checked inputs are reused. A copied recording can retain its content identity even if its filesystem modification time changes.

### `refine_object_pose.py`: accept evidence without forcing the dot onto an outline

This stage connects the image observations to the wrist predictor.

- `object_outlines()` rejects implausible mask components. The spoon rule rejects round bowl-like masks and large area changes.
- `mask_support()` checks agreement with those outlines. It does not move a point.
- `select_track()` checks initial object material and agreement across usable masks. It prefers model-visible material features with strong agreement. The saved selection explains which candidate became the object reference point. It does not use an ending angle or ending position as a target.
- `accept_image_point()` lets a usable contradictory mask veto a point. Without a usable mask, only a model-visible feature with strong whole-clip agreement can update the point.
- `apply()` initialises the selected material point with supported stereo depth or a recorded depth prior. At later times it accepts supported image/depth evidence, updates the local wrist relationship and records each source. `local_wrist_point()` continues the last corrected relationship whenever the image cannot update it; missing wrist data is still rejected. `supported_depth()` rejects a sudden correction beyond 5 cm from the local wrist depth and preserves its raw reading. The measured wrist and original uncorrected prediction remain separately saved.

This is an offline processing stage using the saved clip. The animated video is a playback of the processed results.

### `stereo_point.py`: get depth at the tracked image location

- `point_on_ray()` combines a calibrated colour-camera ray with forward depth in metres.
- `depth_on_ray()` searches for a stereo-supported surface along that ray. Rectified-camera depth is converted into colour-camera depth through the calibrated geometry.
- `StereoPoint` reads the camera mounts, baseline and projection from Project Aria Tools. It builds the rectified stereo views.
- `measure()` selects nearby raw stereo frames, checks their timing, computes disparity in both directions and rejects inconsistent matches. It includes glasses motion between stereo and colour captures. A failed measurement returns no stereo depth.

The stereo pair is rectified once per time and shared when several features need depth. Each feature still uses its own calibrated image ray and depth search. A different time reads a new pair.

### `object_evidence.py`: test additional evidence without replacing final rotation

This is an optional experiment, rather than a step in the standard pose builder.

- `material_visibility()` checks the red patch around model-visible spoon points. It can downgrade a visibility claim and never upgrades a hidden point. The standard spoon correction calls this check too.
- `recover_image_point()` tests a short image map from neighbouring visible material features. `recover_track()` keeps the same selected point, bounds the gap and leaves recovered locations marked predicted. The standard configuration does not enable this recovery.
- `fit_image_pose()` fits a stereo-derived reference shape to current calibrated image rays. It rejects weak geometry, inconsistent features and unstable rotations. It checks withheld features separately from the fitted ones.
- `experiment()` checks the candidate rotation against current stereo, applies glasses motion and writes diagnostic results. It never replaces `pose.csv` or forces an ending angle to zero.

The isolated dense-trial command calls the existing tracker, pose builder and video renderer. It copies their inputs into a separate folder before running. The running guide explains the commands and the current status explains why experimental rotation has not replaced wrist-derived orientation.

`tracked_depths.npz` is a reproducible cache of raw supported or missing stereo readings, including readings later rejected by the continuity rule. Its source record fingerprints the input tracks, raw recording and executing numerical code.

### `shared.py`: small numerical operations

`turn_degrees()` converts the difference between two orientations into the shortest angle from 0 to 180 degrees. The trace calculation is one way of expressing an already estimated rotation as an angle. It does not recover rotation from images.

`kabsch()` fits a rigid alignment between corresponding point arrays for the optional room-frame diagnostic. The final pose comes from `object_pose.py`.

### `animate_pose.py`: show the saved prediction beside the recording

- `load()` reads the final pose file. It does not join it to a trajectory file using a frame counter.
- `draw_frame()`, `draw_empty()` and `equal_limits()` preserve the earlier graph style: grey full route, growing dark route, black current point and RGB wrist arrows.
- `broken_path()` inserts a line break when samples are separated by more than 50 ms. Empty object positions also break the plotted route.
- `draw_method()` applies those breaks, distinguishes predicted markers and hides current markers when the object position is unavailable. The bowl has no wrist arrows attached to it.
- `render()` chooses fixed display axes, opens real RGB frames and reads the saved poses near each actual frame time. It projects the saved point back into the video using camera calibration and nearby VIO. It writes the video and a small rendering report.

The graph uses centimetres. The stored pose uses room-coordinate metres. Displaying the route from another fixed viewing direction does not change the saved motion or angle.

### `render_pose.py`: inspect the path and angle without playing a video

Read the same CSV, subtract the first position for the path plot and show full turning against seconds since the reference. The bowl panel explains that its orientation is unavailable. The renderer does not infer a stationary result from small displacement.

### `render_object_cloud.py`: inspect one camera surface

Map the saved success-order cloud keys to their source frame numbers. Choose the snapshot nearest the initial camera observation, centre it for display and show top and side views. Every dot comes from the saved stereo points. This replaces the earlier attempted multi-frame model picture.

### `object_summary.py`: summarise availability and saved estimates

Read all final pose files and their metadata. Count available object positions against the nominal 30 Hz requested interval. Rows containing only wrist data do not inflate object coverage. A missing ending position leaves end-to-end displacement unavailable. Physical accuracy stays marked as unmeasured.

### `run_project.py`: run the final stages in order

Validate labels, check or generate the required image tracks, run the pose builder, check its outputs, make figures and make videos. Independent video processes can run in parallel with `--jobs`. Stop when a stage fails. Create the project summary when all pose files exist. It uses the running interpreter for every child process. `--comparison` is an optional internal diagnostic.

### `compare_pose.py`: compare both methods using the saved inputs

`project_paths.mask_path()` exports a matching legacy SAM mask or reads the exported mask from `camera_source.json`. It verifies camera settings and source checksums. The comparison no longer depends on a private cache after that export.

`compare()` reads object predictions and separate camera observations from the pose CSV. It projects both using the same recorded calibration and glasses-motion evaluation as the video. It checks their support in the saved visible outline on common frames and saves the numerical report and real-frame pictures. The marker coordinates are calculated from the saved 3D estimates, without moving them onto an outline.

`save_summary()` creates `method_comparison.csv` and `docs/comparison.md`. Mask support is an image-consistency check. It is not physical accuracy, and the camera method already uses those masks.

### `run_all_objects.py`: rerun the earlier camera notebook

`configure()` updates one notebook settings cell from a row in the run table. `run_one()` executes that notebook through Jupyter from the current environment. `main()` selects labels and stops the overall command with a failure status if a selected notebook fails.

## Part 4. Preparation and checks

These files remain because they support understanding or reproducing the original inputs. They do not silently control the final grasp relationship.

| File | Simple explanation |
| --- | --- |
| `grasp_intervals.py` | Uses hand-shape changes to propose when an action happens. |
| `auto_window.py` | Converts those proposals into camera windows after review. |
| `find_prompt.py` | Helps inspect candidate object pixels and masks. |
| `check_tracking.py` | Reviews mask changes across cached frames. |
| `grip_from_object.py` | Compares hand and recovered object points to propose contact. |
| `touch_release.py` | Suggests contact boundaries and reports grip diagnostics. Its output is evidence rather than the final pose configuration. |
| `check_recordings.py` | Inventories raw streams, quality and durations. Its acting-hand guess is a heuristic. |
| `check_room_frame.py` | Compares the stationary bowl's scatter before and after room conversion. |
| `view_frame.py` | Supplies fixed wearer-facing display axes. Its optional smoothing report is outside the standard workflow. |
| `export_video.py` | Exports real colour footage with its recording clock. |
| `export_ply.py` | Exports saved surface arrays for a 3D viewer. |
| `test_pose.py` | Checks motions with known synthetic answers and missing-data rules. |
| `check_pose.py` | Rebuilds every saved pose from raw tracking and checks exact reproducibility. |
| `audit_videos.py` | Decodes every final video and makes chronological pictures and per-sample review flags. |

## Part 5. Trace one value during the handover

Open `pour_02/summary.json` and find the actual reference wrist time and camera observation time. Then open the first row of `pose.csv`. The last column of each `object_m` row gives its initial object position.

Go to a later CSV row. Its `wrist_m` block is a new measured wrist pose. Its `object_m` block results from applying the same saved `object_in_wrist` relationship. `turned_deg` describes the change from the chosen starting orientation.

At that video's corresponding time, the graph reads this saved object position and angle. The black dot and route therefore have a traceable path back through the CSV, the pose builder, the raw wrist tracking and the initial camera measurement.

For a corrected example, open `scoop_01/summary.json` and read `object_track_selection`, `initial_feature` and `position_source_counts`. A later CSV row's `source` explains whether it used image/stereo evidence, a prediction or no accepted object position. Its `prediction_m` block preserves the wrist-only forecast for the same selected starting point. The final video projects the accepted `object_m` point and displays its prediction state.
