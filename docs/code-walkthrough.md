# How the code works

[Start here](../README.md) | [Run the project](running.md) | [Current status](status.md)

Start with Pour 2. In the recording, the person lifts a jug, pours from it and puts it down. In the final video, we see a dot and a growing line beside that action. This guide follows the information that lets the code draw that line.

We then follow a spoon recording. A spoon can move inside the fingers, so we also explain how camera information can update the point carried by the wrist. After the full sequence, the file map shows where each part happens in the code.

Jump to [the full sequence](#from-recording-to-result), [what happens together](#what-happens-together), [the file order](#the-actual-file-order), [two examples](#follow-two-examples) or [the source-file explanations](#open-the-main-files).

## The idea

When someone holds a jug firmly, the jug moves with their hand. Meta's tracker gives us the wrist's movement. We still need to tell the code where the jug sits compared with that wrist.

The cameras give us a starting point on the jug. At the same time, we read the wrist pose and save the point's position relative to it. This is the **wrist offset**. The code then carries that saved point with each new wrist pose.

The relationship can change if the object moves inside the fingers. For selected recordings, the code therefore also follows a detail in the pictures and uses accepted image information to update the position offset. The next wrist prediction uses the updated offset.

A **pose** combines position and orientation: where something is and which way it faces. **SE(3)** is the mathematical form for a complete 3D pose. Our pose is an estimate whose position and orientation come from the steps below.

## What comes from Meta

The saved `.vrs` recording contains several timed channels, also called streams. A camera stream contains a video. Reading a video frame means reading one still picture at a particular time.

| Input | What it gives us |
| --- | --- |
| Colour camera | Pictures in which we can find and follow the object |
| Left and right cameras | Two views from which our code calculates depth |
| Hand tracking | Meta's estimated wrist position and orientation, plus hand joints |
| Glasses tracking, called VIO | Meta's estimated glasses position and orientation |
| Camera calibration | Stored camera geometry, including how each camera is mounted on the glasses |

VIO uses camera and motion-sensor information to track the glasses. Project Aria Tools reads these recorded inputs. The glasses do not directly provide the final object pose used here.

## From recording to result

### 1. Choose the recording

We record pouring, scooping, picking or gripping. The current dataset has three selected recordings per task. The first scooping recording also contains the stationary bowl control.

`tools/object_runs.csv` stores the settings for each object run. A run means processing one selected object from one recording.

### 2. Choose the times and object

The settings name two time ranges:

- **Camera window:** the video section used to follow the object's outline.
- **Holding interval:** the section where the final held-object pose is exported.

The camera window can be wider than the holding interval. The final reference and end were chosen by reviewing the footage. Automatic hand-shape and contact tools can suggest times, but the pose builder uses the reviewed settings.

We also choose a clear picture and a pixel inside the intended object. This is the prompt for SAM 2. It is a human-selected hint saved in the run table.

### 3. Find the object's pixels

SAM 2 uses that hint to mark the object and follow its outline through the camera window. A **mask** is the set of picture pixels marked as belonging to the object.

A mask can be wrong. For example, it can start following the bowl instead of the spoon. The inspection tools help us check this.

### 4. Calculate camera positions

The code reads calibration and makes the left and right pictures line up for matching. This preparation is called **rectification**.

Using two camera views to estimate depth is called stereo. OpenCV's StereoSGBM looks for matching details. The horizontal shift between a matched detail in the two pictures is called **disparity**. The code combines that shift with camera geometry to calculate depth.

Depth is the forward distance in the camera coordinates being used. It is not automatically height in the room.

The code combines depth with a pixel's row and column to calculate X, Y and Z in metres. Pixel row and column are addresses in a picture; they become distances only after this calculation.

It keeps recovered points that project inside the object's colour-image mask and removes distant outliers. Averaging the remaining coordinates gives a representative object position. This is an average of recovered visible surface points, rather than a measured physical centre.

The notebook saves successful camera positions in `trajectory.csv` and surface points in `clouds.npz`. If a camera position cannot be calculated, it is not replaced with a wrist position in that source file.

### 5. Account for head movement

Moving your head changes where the object appears relative to the glasses. We use the recorded glasses pose to describe both the object and wrist relative to the same room.

A **coordinate frame** is a chosen origin and set of directions. The glasses frame moves with the glasses. The room frame is the recording's fixed reference. Room Z points up. Each recording has its own room frame; coordinates from different takes are not automatically registered together.

The code matches readings by time. When allowed, it estimates a value between two nearby readings. This is called interpolation. It rejects long gaps or a tracking-session restart. Exact limits are in the [running guide](running.md#time-and-reference-rules).

### 6. Save the starting offset

We now have a camera estimate of the object point and a wrist pose. We need to connect them so that later wrist movement can move the same point.

The code saves where the point sits relative to the wrist at the chosen starting time. That is the wrist offset. It includes the relationship between their chosen directions as well as the point's position.

The camera and wrist readings must describe the same time. Otherwise, we could attach an earlier jug point to a hand that has already moved. The builder pairs the camera point with the wrist at the observation time, then carries that point to the chosen reference frame. The exact times and allowed gaps are in the [running guide](running.md#time-and-reference-rules).

The starting object axes are chosen parallel to the room axes. We have not measured those directions from the object's shape.

For a corrected run, the image tracker selects a detail on the object and establishes its starting position. This selected detail becomes the point followed in the final pose. It can be a different point from the earlier surface average.

### 7. Predict the point using the wrist

Move forward by one usable video frame. We already have a saved offset. Meta now provides the wrist's position and orientation for that frame's time.

Our code uses that new wrist pose to carry the object point. Moving the wrist moves the point. Turning the wrist also turns the offset. This gives the point's predicted position in the room.

We repeat this for the later frames. In the fixed-offset method, every prediction uses the same starting relationship. The earlier camera positions stay in a separate source file.

### 8. Apply camera correction where enabled

Imagine rolling the spoon between the fingers. The spoon can move even if the wrist barely moves. Keeping the starting offset would miss that change. This is why selected recordings also use information from the object pictures.

CoTracker follows candidate details in the colour video. The code chooses a track based on the material where it starts and how well it stays within plausible object outlines across the clip. For red spoons, colour checks help avoid selecting cereal or skin.

For each later frame, the code first predicts the position using the wrist. It then checks whether the selected image point can update it:

| What the code can use | What happens next |
| --- | --- |
| Camera correction is off | Carry the starting point with the wrist using the same offset |
| The image point and fresh stereo depth pass the checks | Use both to calculate an updated position |
| The image point passes the checks but fresh depth is missing or rejected | Use the image location with depth predicted from wrist movement |
| No image update passes the checks | Continue using the wrist and the last accepted offset |

An accepted image update changes the saved position offset. The next wrist prediction uses that new offset. If the update is rejected, the previous offset stays in use.

A point in the picture tells us its viewing direction. It does not supply its distance in metres by itself. Stereo has to find usable matching information in the left and right views to calculate depth. If that fails, the wrist prediction can supply the object's estimated depth.

The checks reduce bad updates but cannot prove that a selected detail or depth is physically correct. The model can also predict a hidden detail's image location. Those rows remain labelled as predictions.

**Prediction and correction happen one after the other for each processed time.** The code checks the image update during processing. It does not wait for someone to notice a wrong dot in the finished video.

The six spoon runs and Pick 3 use this correction. The three pouring runs and Pick 1 and 2 keep the fixed wrist offset. A person chooses the setting for each recording. See [choosing a method](running.md#choose-the-position-method) for the recorded choices and review steps.

### 9. Calculate rotation separately

The code compares the current wrist-derived object orientation with its starting orientation. It converts that difference into a turning angle.

The displayed full turn is between 0 and 180 degrees. It includes twisting while upright. It is not the sum of every turn made during the action.

Camera correction changes position only. It does not independently measure the object's orientation. If the object moves within the fingers, the wrist and object can turn differently even when the position correction helps.

The first angle is zero because it compares the starting orientation with itself. The code never forces the final angle to zero. The nonzero return readings remain unresolved as physical object-rotation measurements.

### 10. Save the pose

The builder writes the estimated object pose, separate wrist pose, original wrist prediction and camera evidence to `pose.csv`. `summary.json` records the settings, reference times, assumptions and source counts.

A complete pose is stored as a 4 by 4 matrix. Its upper-left 3 by 3 block describes orientation. The last column contains X, Y and Z position. The CSV saves its first three rows because the last row is always `[0, 0, 0, 1]`.

Blank numeric cells mean that information is unavailable. A camera failure is not recorded as a successful camera measurement. Missing hand or glasses support is not bridged across a long gap.

### 11. Draw the video and figures

The video renderer reads the saved poses. It opens the real colour frames and projects the saved object point into those pictures using camera calibration and glasses tracking.

The graph shows the same point and route in centimetres. The arrows show wrist directions at that point. The angle remains wrist-derived. This is playback of already processed results, rather than tracking live from the glasses.

The static pose figure and summary also read the saved pose file. The point-cloud figure follows a separate branch: it reads one camera surface snapshot from `clouds.npz`. One cloud dot is one retained stereo surface location.

### 12. Check the result

Synthetic tests check calculations using motions with known answers. Saved-file checks verify timing, sources and pose calculations. A raw rebuild checks whether the saved result can be reproduced. The video audit decodes all frames and prepares pictures for visual review.

These checks answer different questions. None supplies an independent measurement of physical object accuracy.

## What happens together

The cameras, hand tracker and glasses tracker record different parts of the same action. Our code combines readings for matching times.

Position and orientation are two parts of the final pose:

```text
Camera starting point + wrist motion + optional image correction
                              |
                              v
                    Estimated position
                              |
                              +----> pose.csv ----> video and pose figure
                              |
                    Estimated orientation
                              ^
                              |
                   Wrist rotation from the reference
```

These arrows show data dependencies. They do not mean all calculations run at the same instant.

The standard runner executes its main stages one after another. It can render independent recording videos at the same time using `--jobs`. Making two videos together is separate from predicting and correcting one object's position.

## The actual file order

### Camera stage

This stage makes the source camera positions and masks. It runs before the final pose stage and its saved results can be reused.

```text
tools/object_runs.csv
  -> tools/run_all_objects.py
  -> notebooks/object_pipeline.ipynb
  -> trajectory.csv + clouds.npz + masks.npz + camera_source.json
```

### Final pose stage

For a corrected run, the tracker first makes or checks the image tracks. It uses a temporary wrist-only pose to choose its starting inputs, leaving the final pose untouched.

```text
Raw VRS + saved camera positions + masks + run settings
  -> tools/track_object.py                    [corrected runs only]
       -> object_tracks.npz + tracking.json
  -> tools/object_pose.py
       -> tools/refine_object_pose.py         [corrected runs only]
            -> tools/stereo_point.py
            -> material check from tools/object_evidence.py [red spoons]
       -> pose.csv + summary.json
```

### Output stage

```text
pose.csv + summary.json -> tools/render_pose.py -> pose.png
clouds.npz             -> tools/render_object_cloud.py -> cloud.png
pose.csv + raw video   -> tools/animate_pose.py -> pose.mp4 + render.json
all saved poses        -> tools/object_summary.py -> object_summary.csv
```

`tools/run_project.py` runs the final stages in that order. It does not rerun the full camera notebook. See the [running guide](running.md) for commands.

## Follow two examples

### Pour 2: fixed wrist offset

Read the `pour_02` row in `tools/object_runs.csv`. Its `tracking_mode` is `wrist_prediction`.

1. The earlier notebook provides the starting camera observation.
2. `object_pose.build_run()` reads the raw wrist and glasses tracking.
3. It saves the starting relationship and carries it with each wrist pose.
4. It saves position and wrist-derived orientation in `outputs/pouring/pour_02/pose.csv`.
5. The renderers read that file to make the figure and video.

There is no continuing image-position correction in this run. Nearby camera observations can still be saved in separate columns for inspection.

### Scoop 1: wrist prediction with correction

Read the `scoop_01` row. Its `tracking_mode` is `object_image_stereo`.

1. The notebook supplies the earlier camera positions and masks.
2. `track_object.py` makes or checks the colour-image tracks.
3. `object_pose.py` builds the wrist prediction.
4. `refine_object_pose.apply()` selects the object detail and adjusts position using the conditions above.
5. The final position and wrist-derived orientation are saved in `outputs/scooping/scoop_01/pose.csv`.
6. The same renderers make the figure and video.

The selected material point is described in `initial_feature` in the summary. `source` in each CSV row tells you how that position was obtained. `prediction_m` preserves the uncorrected wrist prediction for that same selected starting point.

### The bowl: camera positions only

The bowl is never carried. `control_rows()` keeps the successful camera positions. Its object orientation and angle stay blank. A nearby wrist reading can be saved separately, but it does not move the bowl estimate.

## Open the main files

Each subsection gives the purpose first, then the important functions or blocks to read.

### Paths and settings

`tools/project_paths.py` gives every tool the same settings and output locations.

| Function | What it does |
| --- | --- |
| `runs()` | Reads the run table into a lookup by label |
| `run_dir()`, `artifact()` | Choose the task, recording and object folder |
| `saved_labels()`, `label_for()` | Find saved runs or recover a label from an output path |
| `file_sha256()` | Calculates a file fingerprint to detect changed inputs |
| `camera_settings()`, `check_camera_source()` | Check that saved camera files match the chosen settings |
| `mask_path()` | Finds and checks exported masks; can export a matching older local mask cache |

### Camera notebook

`notebooks/object_pipeline.ipynb` runs from top to bottom:

| Notebook section | What happens |
| --- | --- |
| Paths and settings | Find the repository and choose the recording, times and prompt |
| Recorded channels | Open the VRS and identify camera and tracking streams |
| Prompt picture | Show the selected pixel on the real frame |
| Video preparation | Build forward and backward clips around the prompt |
| SAM tracking | Follow the mask and save reusable masks |
| Mask-size check | Flag size changes for inspection |
| Calibration and stereo | Read camera geometry, line up the pictures and calculate depth |
| Wrist-depth check | Compare some camera depth results with recorded hand information as a diagnostic |
| Per-frame loop | Make 3D surface points, keep object pixels and reject outliers |
| Room conversion and export | Account for glasses movement and write camera files |
| Surface figure | Call the shared renderer for one source snapshot |

Matching saved work is reused through a cache. Changed settings get a different input fingerprint. A stacked PLY export contains points from different action times; it is not an aligned 3D object model.

### Pose builder

`tools/object_pose.py` is the main pose implementation.

Read `build_run()` first. It loads settings, finds the raw recording, reads camera and wrist data, selects the reference, creates predictions, applies configured corrections and writes the result.

| Function or group | What it does |
| --- | --- |
| `checked_pose()` | Rejects invalid or non-rigid pose matrices without changing the tracker readings |
| `grasp_offset()` | Expresses the starting object frame relative to the wrist |
| `carried_pose()` | Applies that saved relationship to a later wrist pose |
| `wrist_in_room()` | Combines glasses movement with the wrist pose relative to the glasses |
| `nearest_index()`, `position_at_time()` | Find a nearby time and a valid starting camera position within the allowed gap |
| `short_bracket()` | Finds neighbouring readings without crossing long gaps |
| `read_vio_poses()`, `vio_at_time()` | Read accepted glasses poses and evaluate one at a requested time |
| `read_wrist_samples()` | Evaluate Meta's wrist pose at actual colour-frame times and reject missing support |
| `camera_rows()`, `camera_in_room()` | Read retained camera points and use the common head-timing rule |
| `reviewed_interval()` | Require valid times and a saved visual-review note |
| `initial_frame_at_reference()` | Pair the starting camera point with the wrist at the observation time, then carry it to the reference |
| `comparison_rows()` | Build wrist predictions, angles and separate nearby camera observations |
| `control_rows()` | Export the stationary bowl's positions without inventing orientation |
| `tilt_degrees()` | Compare the chosen frame's up direction at two times |
| `write_results()` | Write matrix blocks and source fields; unavailable numbers become blank cells |
| `check_refinement_sources()`, `check()` | Check saved sources, predictions, timing, matrices and angles |
| `wrist_poses()` | Supply wrist samples to the optional contact tool |
| `main()` | Handle command-line labels, overwrite and check modes |

### Image tracker

`tools/track_object.py` follows candidate details in the colour video. It produces image locations and visibility estimates, not final 3D poses.

| Function | What it does |
| --- | --- |
| `seed_frames()` | Build a temporary wrist-only result to initialise tracking |
| `material_queries()` | Choose candidate points inside the object; red-spoon checks restrict them to red material |
| `track()` | Check matching saved tracks or run the pinned CoTracker model on real frames |
| `export_tracks()` | Save the tracks with model, input and file fingerprints |
| `review()` | Draw model-produced locations on real frames for inspection |

The selected model version and weight fingerprint are pinned in the file. Four spoon runs use extra spaced points through `feature_seed=material_grid`. This differs from changing the final object position by hand.

### Position correction

`tools/refine_object_pose.py` connects image tracks with the wrist prediction.

| Function | What it does |
| --- | --- |
| `object_outlines()` | Keep plausible mask shapes; spoon masks must be elongated |
| `mask_support()` | Check whether the image point agrees with a plausible outline |
| `select_track()` | Choose a material point using evidence across the saved clip |
| `accept_image_point()` | Decide whether an image location can update the position |
| `supported_depth()` | Reject a depth correction more than 5 cm from the local wrist prediction |
| `local_wrist_point()` | Carry the last local offset or update it from an accepted position |
| `apply()` | Check inputs, establish the selected point, process all times and record sources |

The 5 cm rule limits sudden depth corrections. It can also reject real fast movement within the hand. It is not a promise of 5 cm accuracy. Raw rejected depth readings remain saved.

### Depth at one detail

`tools/stereo_point.py` calculates depth for the selected colour-image location.

| Function or class | What it does |
| --- | --- |
| `point_on_ray()` | Combine a camera viewing direction with forward depth |
| `depth_on_ray()` | Search stereo surface points along that viewing direction |
| `StereoPoint.__init__()` | Read camera mounts and build the lined-up stereo views |
| `StereoPoint._prepare()`, `StereoPoint.measure()` | Prepare nearby stereo frames once per time, check timing and matches, then return supported depth or no measurement |

“Viewing direction” means the line from the camera through the selected pixel into the scene. Knowing that line alone does not tell us how far along it the object is. The wrist prediction supplies that missing depth when stereo is unavailable.

### Small maths helpers

`tools/shared.py` holds two shared calculations. `turn_degrees()` converts an already estimated rotation difference into an angle. Its trace formula does not recover object orientation from pictures. `kabsch()` fits a rigid alignment between matching point sets for a diagnostic.

### Video and figures

| File | Main functions and purpose |
| --- | --- |
| `tools/animate_pose.py` | `load()` reads poses. `broken_path()` marks time gaps. `draw_method()` draws the route and marker state. `draw_frame()`, `draw_empty()` and `equal_limits()` support the graph. `render()` opens real frames, projects the point and writes the video. |
| `tools/render_pose.py` | `render()` makes a top view of the room-coordinate path and a wrist-turning curve. |
| `tools/render_object_cloud.py` | `render()` selects one source snapshot near initialisation and plots its surface points from above and the side. |
| `tools/view_frame.py` | `view_rotation()` supplies fixed display directions. Its separate `smooth()` and `run_one()` reports are optional and are not used by the standard pose renderer. |
| `tools/object_summary.py` | `main()` reads all saved poses to report availability, displacement and wrist-derived turning. |

The video uses fixed wearer-facing display axes. The static path figure uses room X and Y. Both come from the same saved positions but can look rotated relative to each other. The [running guide](running.md#read-the-pictures) explains units and markers.

### Runners and checks

| File | What it does |
| --- | --- |
| `tools/run_project.py` | `main()` runs the standard final stages in order and stops on an error. `--jobs` allows independent videos to render together. |
| `tools/run_all_objects.py` | `configure()` sets notebook parameters. `run_one()` executes it. `main()` chooses runs and reports a failure if any selected notebook fails. |
| `tools/test_pose.py` | Checks known synthetic motions, time matching, output paths, missing data and correction rules. Test classes group those cases. |
| `tools/check_pose.py` | `audit()` rebuilds poses from raw tracking, compares every CSV value and cross-checks trace angles with quaternion angles. It writes `audit.json`. |
| `tools/audit_videos.py` | `audit()` checks saved samples and makes review pictures. `video_check()` decodes the full video. `reference_context()` shows earlier footage. `intervals()` groups flags. `digest()` fingerprints files. `write_report()` combines current checks with saved human review notes. |

## Other useful tools

These support preparation or investigation. They are not extra required steps in the normal final-pose run.

| File | What it does and where it fits |
| --- | --- |
| `tools/check_recordings.py` | Inspect raw stream rates, missing hand readings and glasses tracking. Can create contact sheets and an inventory. |
| `tools/grasp_intervals.py` | Measure how the recorded hand shape changes and propose holding periods. It smooths the spread of the 21 hand joints and separates lower open-hand-like scores from higher curled-hand-like scores. A proposed period does not prove contact. |
| `tools/auto_window.py` | Turn those proposals into suggested camera windows. `--write` changes the run table, so review the proposals first. |
| `tools/find_prompt.py` | Try candidate times and pixels near the working hand and make pictures for choosing a SAM prompt. |
| `tools/check_tracking.py` | Draw cached SAM outlines on selected real frames for inspection. |
| `tools/grip_from_object.py` | Compare recovered object points with hand points to suggest contact and check how much their wrist-relative positions vary. |
| `tools/touch_release.py` | Use camera motion and hand information to propose pickup and release times. These proposals do not replace the reviewed interval automatically. |
| `tools/check_room_frame.py` | Compare stationary-bowl scatter before and after accounting for glasses movement. |
| `tools/export_video.py` | Export the real colour stream to a timestamped MP4. |
| `tools/export_ply.py` | Export saved surface arrays into PLY files for a 3D viewer. |
| `tools/compare_pose.py` | Project camera and wrist-based positions at matching times and make optional comparison outputs. `save_summary()` can also generate `docs/comparison.md`; that page is not part of the standard handover guides. |
| `tools/object_evidence.py` | Experiment with several object features for image-based rotation and separate dense-tracking trials. `material_visibility()` is also used by standard red-spoon correction. The experimental rotation does not replace final wrist-based rotation. |

In `object_evidence.py`, `recover_image_point()` and `recover_track()` test short recovery from neighbouring features. `fit_image_pose()` fits a starting 3D feature pattern to later pictures. `experiment()` checks and exports the candidates. `red_material_visible()`, `material_visibility()`, `feature_candidates()` and `spread()` support material and feature checks. The current run table does not enable the neighbour-recovery experiment.

## Every other tracked file

The source-file tables above cover every Python file in `tools/` and the notebook. These are the remaining file groups:

| File or folder | Purpose |
| --- | --- |
| `README.md` | Entry point and reading order |
| `docs/code-walkthrough.md` | This explanation and source-file map |
| `docs/running.md` | Setup, commands, new-run choices and output fields |
| `docs/recordings.md` | Selected recordings, intervals and result links |
| `docs/status.md` | Completed checks, decisions and limits |
| `docs/glasses_runbook.md` | Device recording and connection commands |
| `requirements.txt` | Pinned packages for the project environment; optional uses are noted in the file |
| `.gitignore` | Keeps raw recordings, local caches, weights and other local files out of Git |
| `LICENSE` | Repository licence |
| `tools/object_runs.csv` | Shared object, time, hand and method settings |
| `tools/video_review.csv` | Human review notes tied to the pose file that was reviewed |
| `tools/video_links.csv` | Earlier external video links; current result links are in the recording guide |
| `outputs/<task>/<recording>/` | Final results and their saved camera/tracking inputs; see the output dictionary in the running guide |
| `outputs/summaries/` | Project summary and earlier interval-selection evidence |
| `outputs/diagnostics/` | Video-review evidence, tracking trials and experimental image-rotation checks |
| `outputs/diagnostics/video_review/README.md` | Generated review report, not an extra project tutorial |

Local `recordings/`, `cache/`, `weights/` and extracted `vendor/` files may also exist. They are not shared just by cloning the repository. No hidden processing step outside the repository is required to create the standard output; the raw inputs and model dependencies are still needed.
