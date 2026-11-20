# Code walkthrough from recording to pose video

[Start here](../README.md) | [Method guide](how-it-works.md) | [Run the project](running.md) | [Read
the outputs](deliverables.md) | [Current limitations](status.md)

This guide follows the data through the project, then explains the files involved in each feature.
Use it beside the code when learning the implementation or giving a walkthrough. The excerpts and
source links were checked against main on 11 November 2026. The source remains the authority when
code changes.

Read Part 1 for the complete story. Part 2 follows each feature through its files and saved
handoffs. Part 3 explains the notebook cells and every Python function, with links to their source.
Part 4 explains the final outputs using a real pouring example.

Each feature starts with a simple sentence explaining its purpose. The file sequence and
calculation details follow that sentence.

We use `pour_02` as the running example. The notebook currently contains the bowl settings. The
batch runner applies a selected registry row before execution.


## Part 1: The whole process in plain language

We will follow a jug being picked up, tipped over a bowl and put down elsewhere. By the end, we want
a video showing the recorded action beside an estimated path and wrist-direction arrows.

### First we record what happened

The glasses save one recording containing several channels. The colour camera shows the action. The
two front cameras provide two views of the scene. Other channels contain tracked hand positions,
wrist orientation and the glasses' own movement. Camera calibration describes how those cameras form
images and where they sit on the glasses.

The recording is our input. We process its saved measurements after recording.

### We check the recording and choose the action

We inspect whether the required channels exist and whether the working hand was tracked. We also
look at pictures from across the recording to see whether the jug and action stay in view.

The hand-shape calculation proposes when the hand is curled around something. We use that proposal
to choose a processing window containing the action. The chosen window is saved with the run
settings.

### We identify the jug once

We choose a clear picture from the video and a pixel inside the jug. A helper tries possible pixels
near the hand and shows candidate outlines. We inspect them and save the chosen pixel and its time.

SAM 2 then follows the selected region through the processing window. It produces a mask for each
colour frame. A mask identifies which pixels belong to the selected region. We inspect the outlines
across time to check that they stay on the jug.

### We calculate one position at a time

At a chosen moment, the left and right front cameras see the jug from slightly different places. The
code compares the pictures to estimate how far away visible details are.

The image location and estimated distance together place each usable detail in three dimensions. The
code keeps the locations that project inside the jug's colour-image outline and pass its distance
checks. It averages their X, Y and Z coordinates into one representative jug position for that
moment.

Repeating the calculation through the window gives an ordered sequence of positions. That sequence
is the estimated trajectory, which means the path the jug followed.

### We account for head movement

The first positions are relative to the glasses. If you turn your head while the jug stays still,
that relative position changes.

The code reads where the glasses were and which way they faced at the relevant time. It uses that
pose to express the calculated jug position in the recording's room coordinates. This gives a path
in a fixed reference frame for that recording.

The positions and recovered surface locations are saved. Later tools can read them without
calculating stereo again.

### We estimate the held interval and turning

Once object positions exist, another tool examines how the object sits relative to the wrist. It
combines this with hand proximity and object movement to estimate pickup and release.

Meta supplies the wrist's orientation relative to the glasses. The code combines it with the
glasses' pose to obtain wrist orientation in the room. During a steady grip, we use changes in this
wrist orientation as an estimate of the jug's turning.

The pose tool saves position and orientation together. It also compares each retained orientation
with the starting reference to calculate the turning angle.

### We draw the final results

The pose-video tool reads the saved positions and orientations. For each playback time, it shows a
nearby recorded picture and draws the matching estimates.

The black dot marks the current object position. The growing line joins earlier positions. The
coloured arrows show the wrist's directions at the object position. Separate tools draw still graphs
and cloud views from the same saved result families.

Reporting tools summarise movement and compare repeated takes. A stationary-bowl diagnostic helps
inspect how much a motionless object's calculated position wanders.

### The sequence to keep in mind

    Recording
      -> recording checks
      -> chosen action window and object prompt
      -> tracked object masks
      -> stereo surface locations
      -> averaged object positions in room coordinates
      -> saved trajectory and clouds
      -> estimated held interval
      -> wrist-based pose and turning angle
      -> pose video and graphs

The surface-model attempt and reporting tools branch from the saved results. They are additional
consumers of the data. The next part shows the exact files and handoffs for each feature.


## Part 2: The files used by each feature

Each feature below gives its purpose, inputs, file sequence and saved result. Read the files in the
order described for that feature. The detailed-source links open the corresponding explanation in
Part 3.

There are three kinds of connection. A separately run tool starts through its own command entry
point. A function call executes a helper inside the same Python process. A saved-file handoff means
one tool writes a file that another tool reads during a later run. The project uses all three.

### Feature 1: Check the raw recording

We check that the recording contains the video and tracking data needed for this project.

The input is a local file under recordings/. It contains the videos and timed measurements saved by
the glasses.

1. Run tools/check_recordings.py for the raw file. Its main function chooses the check mode and calls check.
2. check calls measure for each file. measure opens it through Project Aria Tools and calls rate_of, hand_report and vio_report to inspect timing, hand detections and glasses-pose quality.
3. verdict turns those measurements into conditions needing inspection. contact_sheet saves pictures from across the recording so a person can check visibility.
4. Optionally, the same script's --manifest mode calls manifest to replace docs/recordings.md with an inventory. It reads tools/video_links.csv for fallback video links.

The result is a report and contact sheet. The optional inventory records which raw files were found.
Nothing here chooses the jug's mask or calculates its trajectory.

    Raw VRS -> check_recordings.py -> printed report and contact sheet
    Optional manifest mode -> docs/recordings.md

The next feature uses the raw hand measurements to propose an action window. It runs separately from
this recording check.

Detailed source: [check_recordings.py](#file-check_recordings) and
[video_links.csv](#config-video_links).

### Feature 2: Choose the action window

We choose the stretch of the recording that contains the action we want to analyse.

1. Run tools/grasp_intervals.py. It opens the selected raw recordings and reads the hand landmarks.
2. spread_series calculates and smooths a hand-shape score. two_levels finds a threshold separating the score levels. intervals identifies sustained proposed holds. The main function selects the longest interval and writes outputs/summaries/grasp_intervals.csv with a plot.
3. Run tools/auto_window.py separately. It reads that interval CSV. recording_seconds reads recording lengths from docs/recordings.md. proposals turns each interval into a suggested start and end time.
4. In --action mode, the proposal includes time before and after the hold. Review the proposal. Adding --write updates existing rows in tools/object_runs.csv.

The result is a saved processing window. The registry also carries the object prompt, which is
chosen in the next feature. Its prompt time must remain inside the processing window.

    Raw hand landmarks
      -> grasp_intervals.py
      -> outputs/summaries/grasp_intervals.csv
      -> auto_window.py
      -> tools/object_runs.csv when --write is used

This is a saved-file handoff between two separately run tools. The main object runner later reads
the registry.

Detailed source: [grasp_intervals.py](#file-grasp_intervals), [auto_window.py](#file-auto_window)
and [object_runs.csv](#config-object_runs).

### Feature 3: Choose which object to follow

We tell the tracker which object to follow by choosing one pixel inside it.

1. Run tools/find_prompt.py for the recording and a suitable time range. It reads the raw colour video, hand measurements, camera calibration and model weights.
2. acting_hand estimates the working hand. moving_moments chooses candidate times. hand_pixels projects recorded landmarks into the colour image. candidate_points builds candidate pixels near the hand.
3. The main function tries a single-frame SAM mask at each candidate pixel. score ranks plausible regions. The script saves a contact sheet of candidates.
4. Inspect the sheet and save the chosen time and pixel coordinates in tools/object_runs.csv. This choice is a human step. find_prompt.py does not automatically write the selected registry row.

The result is a prompt: a recording time plus a colour-image column and row inside the intended
object. The next feature gives that prompt to the video tracker.

    Raw colour and hand data -> find_prompt.py -> candidate pictures
    Human inspection -> chosen prompt in tools/object_runs.csv

Detailed source: [find_prompt.py](#file-find_prompt) and [object_runs.csv](#config-object_runs).

### Feature 4: Calculate the object trajectory

We calculate a sequence of object positions to estimate its path through the room.

1. Run tools/run_all_objects.py for the chosen label, such as pour_02. Its main function reads tools/object_runs.csv and selects the matching row.
2. run_one calls configure to apply that row to notebooks/object_pipeline.ipynb. It then starts Jupyter to execute the selected notebook. This is a launched notebook process. The default execution updates the main notebook's settings and saved outputs.
3. The notebook reads the raw recording and calibration. Its prompt and tracking cells create a mask for each colour frame. Its stereo cells recover 3D surface locations. Its main loop selects object points and averages them into one position per successful step.
4. The notebook applies the recorded glasses pose to express positions and surface points in room coordinates. It writes the trajectory CSV, cloud NPZ, stacked PLY and an initial cloud figure.
5. Run tools/check_tracking.py separately to inspect saved masks over cached colour frames. It helps check that the tracker stayed on the intended object.

The result is the saved trajectory and frame-grouped surface points. Touch/release, pose, cloud
figures and reports all use these outputs. The growing line in the final video is drawn from the
trajectory saved here.

    tools/object_runs.csv
      -> run_all_objects.py
      -> object_pipeline.ipynb
      -> outputs/original/<task>/<recording>/trajectory.csv
      -> outputs/original/<task>/<recording>/clouds.npz

The notebook's internal sequence is prompt, two-direction mask propagation, mask inspection, stereo
calibration, depth, object-point selection, averaging, room conversion and export. Those operations
take place in notebook cells. They are not separate Python scripts.

Detailed source: [run_all_objects.py](#file-run_all_objects), [the notebook](#notebook) and
[check_tracking.py](#file-check_tracking).

### Feature 5: Estimate the held interval and pose

We estimate when the object is held and save its position together with wrist-based orientation.

1. Run tools/touch_release.py after the trajectory and cloud archive exist. It reads those outputs plus the raw recording.
2. It imports helper functions from tools/grip_from_object.py to convert hand data into room coordinates and measure surface proximity. It imports wrist_poses from tools/object_pose.py to read wrist transforms. These are function calls inside the touch/release process. Importing object_pose.py does not run its pose-building command entry point.
3. Its find function calculates object-in-wrist offsets, local spread, closeness and movement conditions. It bridges qualifying gaps, selects an interval and writes outputs/summaries/touch_release.csv.
4. Run tools/object_pose.py separately. It reads the registry, touch/release table, raw wrist/VIO measurements and saved trajectory. wrist_poses provides room-coordinate wrist transforms. The main function combines them with nearby object positions and creates the room and relative matrices.
5. The pose tool calls turn_degrees from tools/shared.py to calculate the angle from the relative rotation. It writes outputs/original/<task>/<recording>/pose.csv.

The result is a pose table with times, relative turning, relative matrices and room matrices. The
graph renderers read this table next.

    Trajectory + clouds + raw hand/VIO data
      -> touch_release.py using imported helpers
      -> outputs/summaries/touch_release.csv
    Trajectory + touch/release times + raw wrist/VIO data
      -> object_pose.py using shared.py
      -> outputs/original/<task>/<recording>/pose.csv

grip_from_object.py also has its own optional contact-report command. Running that command is not a
prerequisite for importing its helpers. The pose builder's wrist-position fallback and
stationary-pose assignment need care when interpreting results. Part 4 explains those limits.

Detailed source: [touch_release.py](#file-touch_release),
[grip_from_object.py](#file-grip_from_object), [object_pose.py](#file-object_pose) and
[shared.py](#file-shared).

### Feature 6: Draw the pose graphs and video

We turn saved estimates into pictures and video that we can compare with the recorded action.

1. tools/view_frame.py provides a helper that defines fixed display axes using the glasses' facing direction near the window start. The renderers import it when needed. Its standalone command can print coordinate ranges.
2. Run tools/render_pose.py to make a static pose figure. It reads the pose table, converts the display basis when possible and draws turning angle, rotation-axis components, displacement and selected matrices. It uses shared.py for turning and carry selection.
3. Run tools/animate_pose.py separately to make the pose video or selected still moments. Its load function reads trajectory positions and pose rotations and matches them by time. animate reads raw colour frames for playback and calls draw_frame through a per-frame callback.
4. draw_frame draws the saved route up to the current moment, places the dot at the selected object position and draws the three wrist directions. The writer encodes the completed frames as an MP4.

The static renderer and video renderer are parallel consumers of saved results. The static figure
does not supply data to the video.

    Saved pose table -> render_pose.py -> static pose figure
    Saved trajectory + pose table + raw video
      -> animate_pose.py using view_frame.py
      -> pose video or selected still moments

The result is the moving graph shown in the slides. It plays previously calculated estimates
alongside the recording.

Detailed source: [view_frame.py](#file-view_frame), [render_pose.py](#file-render_pose),
[animate_pose.py](#file-animate_pose) and [shared.py](#file-shared).

### Feature 7: Inspect surface clouds and their attempted combination

We inspect reconstructed surface points and the attempt to combine different views into one shape.

1. tools/object_model.py reads cloud groups, their trajectory centres and pose rotations. Its build function attempts to centre and rotate the surface groups before stacking them.
2. Running object_model.py as a command compares the original stack's extent with the attempted model. It saves a model NPZ only when the attempted cloud is narrower under that measure.
3. Run tools/render_object_cloud.py to create the four-panel figure. It imports object_model and calls build directly. It does not load the model NPZ produced by the optional standalone model command.
4. The renderer reads the original cloud archive and trajectory. It draws one surface snapshot, the attempted pooled density, the route from above and height over time. It also uses view_frame.py for the usual display axes.

The result is a diagnostic figure. A snapshot dot is one retained surface location. A dark hexagon
contains many projected locations from the attempted combination.

    Clouds + trajectory + pose table
      -> object_model.build called by render_object_cloud.py
      -> four-panel cloud and path figure
    Optional standalone object_model.py -> model archive when its width rule passes

The current model alignment mixes coordinate bases. Read that limitation before interpreting the
pooled cloud as a physical object model. The trajectory was calculated earlier and does not depend
on this model-building attempt.

Detailed source: [object_model.py](#file-object_model),
[render_object_cloud.py](#file-render_object_cloud) and [view_frame.py](#file-view_frame).

### Feature 8: Summarise and inspect the results

We summarise estimated movement and inspect how consistently the pipeline behaves.

1. Run tools/object_head_motion.py to summarise glasses movement within each registry window. It reads raw accepted VIO positions and writes outputs/summaries/object_head_motion.csv.
2. Run tools/object_summary.py to summarise the saved trajectories. It calculates position counts, surface-point counts, net displacement, path length and coordinate-box extent. It includes the saved head-motion report when available.
3. Run tools/repeatability.py to compare the takes. It reads trajectory and pose files directly, with hand-shape intervals for optional phase selection. It does not read object_summary.csv. Its helper calculations include shared.py.
4. Run tools/check_room_frame.py separately for the bowl diagnostic. It reads the bowl trajectory, clouds and raw glasses poses to compare scatter before and after room conversion.
5. object_pose.py --check reads saved pose tables and checks their mathematical consistency. This check mode writes no new pose estimates.

The outputs are reports and figures describing the current estimates. Agreement between takes
includes how similarly the tasks were performed. Scatter around the bowl's own calculated centre
measures stability. Matrix checks measure numerical consistency.

    Raw VIO -> object_head_motion.py -> optional head-motion CSV
    Trajectories + optional head-motion CSV -> object_summary.py -> summary table and figure
    Trajectories + poses + optional hand-shape intervals -> repeatability.py -> take comparison
    Bowl data + raw VIO -> check_room_frame.py -> scatter diagnostic

Detailed source: [object_head_motion.py](#file-object_head_motion),
[object_summary.py](#file-object_summary), [repeatability.py](#file-repeatability),
[check_room_frame.py](#file-check_room_frame) and [object_pose.py](#file-object_pose).

### Feature 9: Export files for viewing

We save videos and surface-point files in formats that ordinary viewers can open.

1. Run tools/export_video.py for ordinary colour footage. It reads the raw colour stream, adds elapsed timestamps, optionally resizes pictures and sends them to ffmpeg. It writes outputs/original/<task>/<recording>/recording.mp4.
2. Run tools/export_ply.py for a 3D viewer. It reads the saved cloud NPZ and stacks its frame groups. write_ply writes the XYZ header and coordinate rows to a PLY file.

These exports run independently. The pose-video renderer reads the raw recording directly, so it
does not need export_video.py to run first. The object pipeline already writes a PLY too;
export_ply.py provides a way to rebuild that format from the saved NPZ.

    Raw colour stream -> export_video.py -> ordinary colour MP4
    Cloud NPZ -> export_ply.py -> stacked XYZ PLY

Detailed source: [export_video.py](#file-export_video) and [export_ply.py](#file-export_ply).

### A route through the files during the meeting

Open the saved pose video first. Then follow the registry, run_all_objects.py and the notebook. Show
the saved trajectory, then touch_release.py and object_pose.py. Finish the core story with
animate_pose.py. Use the other feature sections when discussing preparation, cloud pictures, reports
and exports.

This route explains why each file is present. Part 3 gives the separate detailed reference you can
open when someone asks about a particular function or line.


## Part 3: Follow the calculations in the code

We open each relevant file and connect its calculations to the feature it supports.

### Read the Python notation

These notes explain the Python operations that appear throughout the project.


#### Python syntax used throughout


- An assignment such as x = value stores a reference to a value. A comparison such as x == value tests equality.
- A function is defined with def. Its body runs when called. A return sends a value to its caller. Several returned values can be unpacked into several variable names.
- A for loop repeats over an iterable. enumerate supplies an index and an item. zip pairs items from multiple iterables and stops at the shortest one.
- An if statement chooses a branch. continue advances to the next loop iteration. break leaves the loop. None represents no returned object or unavailable result.
- A list comprehension builds a list from repeated expressions. A generator expression produces values on demand. A dictionary stores values by keys such as column names.
- with opens a managed resource and closes it on leaving the block. CSV readers supply rows whose values are usually strings until converted.
- A NumPy array stores numerical values with dimensions. N by 3 means N rows containing X, Y and Z. reshape(-1, 3) groups values into XYZ rows with the row count inferred.
- axis=0 operates down the rows, so points.mean(axis=0) returns one mean per coordinate. axis=1 operates across each row, so a row-wise norm gives one distance per point.
- [:3, :3] selects the top-left rotation block. [:3, 3] selects the position column. [:, 2] selects the third coordinate of every row. [::-1] reverses order.
- A boolean mask selects entries whose condition is True. NumPy uses & and | to combine elementwise conditions, with parentheses around each condition.
- @ performs matrix multiplication. For arrays, * multiplies corresponding values with broadcasting where compatible. .T swaps array axes for the 2D matrices used here.
- Broadcasting lets a three-value position be subtracted from every XYZ row. points[:, None, :] introduces a dimension so every surface point can be compared with every hand landmark.
- NaN represents a missing numerical reading. NaN does not equal itself. Missing values must be handled before many summary calculations.
- An f-string inserts values into text. Formatting such as :.2f displays two decimal places. Formatting changes printed precision.
- __file__ identifies a script's path. __name__ == '__main__' runs the command entry point when the file is executed directly. Importing a module defines its helpers and runs its top-level statements.
- argparse reads command-line options. subprocess starts another process such as Jupyter or ffmpeg. A zero return code normally signals successful process completion.
- Sorting frame names with leading zeros preserves their numerical order. np.argmin(np.abs(times - t)) selects the nearest saved time. A separate condition is needed to reject matches that are too far away.


#### Recurring variable names


Variable names are local to their function or notebook session. The same short name can mean
different things in different files, so check the assignment that created it.

- provider or p is often the Project Aria recording interface. In other functions, p can be a position array or a file path.
- rgb_id, left_id, right_id, hid and vid identify recording streams. They identify channels rather than containing image pixels themselves.
- first_ns is the recording time origin in nanoseconds. t_s usually describes elapsed seconds. t_ns usually describes an absolute device timestamp in nanoseconds.
- H and W describe image height and width. Pixel arrays use row then column. Prompt lists use column then row.
- masks is a list of boolean colour-image regions. sizes counts selected pixels in each mask. m_k is the current frame's mask.
- lr and rr are the rectified left and right images. disp or disparity holds image shifts in pixels. dep or depth holds calculated forward distances in metres.
- ui and vi are usable pixel columns and rows. zi holds their forward depths. cx and cy are the rectified image's centre coordinates.
- p_rect contains surface locations relative to the rectified camera. p_dev contains surface locations relative to the glasses. p_rgbcam contains locations relative to the colour camera for projection into its mask.
- pts usually means a group of XYZ surface locations. Each row is one point. c or centre usually means a representative object position calculated from a group or read from the trajectory.
- traj and world are intermediate trajectory arrays in the notebook. clouds stores successful frame indices with their surface arrays. world_clouds stores the transformed room-coordinate groups.
- R variables contain rotation matrices. t variables sometimes contain translations and sometimes timestamps. Read the local assignment and shape before interpreting a short name.
- Tw is a wrist pose in room coordinates in the pose calculation. Td is a wrist pose in device coordinates. Each is a 4 by 4 transform.
- ct and cx hold object-position times and XYZ positions in object_pose.py. The local cx array here has a different role from the notebook's image-centre scalar cx.
- obj holds pose candidates before export. rel holds those candidates expressed relative to the first retained pose. inv0 is the inverse reference pose.
- lo and hi often select an inclusive interval of retained rows. They can also mean coordinate percentile bounds in plotting code.
- offsets holds object-centre positions expressed relative to the wrist. lock measures their local box spread in touch_release.py. wander measures a median-distance spread under another interval rule.
- pt and pR commonly hold pose timestamps and rotations in the rendering tools. tt and tx hold trajectory timestamps and positions in animate_pose.py. idx maps one series' samples to indices in another series.
- V is a room-to-display rotation. W in render_pose.py combines the initial wrist orientation with that display rotation. The role differs from image width W in the notebook.
- fig is a figure and ax is a plot panel. A plotting function changes the picture. A numerical array calculation changes the values used to draw it.


<a id="notebook"></a>

### The main notebook

This notebook calculates the object positions and surface points that later tools consume.

Open [object_pipeline.ipynb](../notebooks/object_pipeline.ipynb). Read its code cells from top to
bottom. The code-cell numbers below count only code cells. Execution counters displayed by Jupyter
can differ.

The code blocks below reproduce the current cells so their calculation and explanation can be read
together. The notebook's saved text output still shows names from before the folder
change. Its source uses the current folders. Rerunning refreshes that saved text.
The example settings shown in the source select `scoop_01_bowl`. The registry provides the
`pour_02` settings described earlier. Code comments explain the adjacent operations. The paragraphs
before each cell explain how its values move to the next step.


#### Code cell 1: Folders

We tell the notebook where to find inputs and where to save its results.

Path.cwd() reads the notebook's current working directory. The code expects that to be the notebooks
folder. Its parent is used as the repository root. Joining a Path with / and a folder name
constructs a child path.

The cell builds paths for recordings, models, cache and outputs. mkdir creates cache and outputs if
needed. The assertions require the recordings and models directories to exist. They do not inspect
every required file yet. The print statement lets you inspect which repository path was found.

```python
from pathlib import Path

# Run the notebook from notebooks/. Its parent folder is used as the repository root.
NOTEBOOKS = Path.cwd()
REPO      = NOTEBOOKS.parent

RECORDINGS = REPO / "recordings"
MODELS     = REPO / "models"
CACHE      = REPO / "cache"
OUTPUTS    = REPO / "outputs"
for d in (CACHE, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

assert RECORDINGS.is_dir(), f"no recordings folder at {RECORDINGS}"
assert MODELS.is_dir(), f"no models folder at {MODELS}, the SAM weights live there"
print("repo:", REPO)
```


#### Code cell 2: Run settings

We select the recording, time window and pixel that identifies the object.

RECORDING chooses the raw filename prefix. LABEL chooses the tracked object and its output folder. START_S and DURATION_S
select the processing window. PROMPT_S identifies the colour frame containing the prompt. PROMPT
gives its pixel column and row.

MAX_DEPTH is two metres. SEARCH_RADIUS is 0.25 metres, which is 25 centimetres. These are processing
thresholds. N_FRAMES converts window duration into a count at 30 requested samples per second.
PROMPT_I converts the prompt's time offset into an index inside that window.

TAG identifies cached intermediates using the label and the start, duration and prompt times
truncated to tenths of a second. run_dir selects the task, recording and optional additional-object folder. TAG omits the
prompt pixel and several processing settings, so changing those settings can reuse old cache data.
This is a current limitation to understand before rerunning.

```python
# Choose the raw recording by its filename prefix.
RECORDING  = "scoop_01"
# Choose the output label. A separate label lets us track the spoon and bowl from the same
# recording.
LABEL      = "scoop_01_bowl"
# Process this start time and duration, in seconds from the first colour frame.
# auto_window.py --action can propose these settings from the hand-shape hold.
START_S    = 0.00
DURATION_S = 15.04

# Use one colour-image pixel inside the object as the prompt. PROMPT_S identifies its video
# time; PROMPT gives column and row. Forward and reversed passes cover the rest of the
# window.
PROMPT_S = 7.6
PROMPT = [1112, 749]

# Keep stereo depths below two metres. Larger depths are excluded by this project's distance
# rule.
MAX_DEPTH = 2.0

# Search within 25 cm of the previous centre when available. Use the same radius later to
# reject points far from the current group's median.
SEARCH_RADIUS = 0.25

N_FRAMES = int(DURATION_S * 30)
# Convert the prompt time to its requested frame index within the 30 Hz processing window.
PROMPT_I = int(round((PROMPT_S - START_S) * 30))
# Name caches using the label and start/duration/prompt times truncated to tenths of a
# second. The tag omits the prompt pixel, model and depth settings, so those changes need
# deliberate cache rebuilding. Output names use one current result per label.
TAG = f"{LABEL}_{int(START_S * 10)}_{int(DURATION_S * 10)}_{int(PROMPT_S * 10)}"
import sys
sys.path.insert(0, str(REPO / "tools"))
from project_paths import run_dir
OUTPUTS = run_dir(LABEL, create=True)
print(f"{RECORDING}, {START_S} to {START_S + DURATION_S} s, {N_FRAMES} frames")
print(f"prompt at {PROMPT_S} s, which is frame {PROMPT_I} of the window")
print(f"cache tag {TAG}, outputs in {OUTPUTS}")
```


#### Code cell 3: Open the recording

We open the raw recording and choose the channels used by the calculation.

The cell imports NumPy for arrays, Matplotlib for plots and Project Aria Tools for recording and
calibration access. SO3 represents a 3D rotation in the calibration calls.

glob searches for raw filenames beginning with the configured recording name. sorted puts matches in
a deterministic order and [0] selects the first one. No match would raise an indexing error at that
point. create_vrs_data_provider opens the selected file.

The provider obtains identifiers for camera-rgb, slam-front-left, slam-front-right and vio. A stream
identifier is how later requests name the channel to read. first_ns records the colour stream's
first device-time timestamp. The code adds requested elapsed seconds to that origin when selecting
images.

```python
import numpy as np
import matplotlib.pyplot as plt
from projectaria_tools.core import data_provider, calibration
from projectaria_tools.core.sensor_data import (
    TimeDomain, TimeQueryOptions, VioStatus, TrackingQuality)
from projectaria_tools.core.sophus import SO3

# Open the recording and select its colour, stereo and glasses-motion streams. A stream is
# one timed channel in the VRS file.
vrs_path = sorted(RECORDINGS.glob(f"{RECORDING}_*.vrs"))[0]
provider = data_provider.create_vrs_data_provider(str(vrs_path))

rgb_id   = provider.get_stream_id_from_label("camera-rgb")
left_id  = provider.get_stream_id_from_label("slam-front-left")
right_id = provider.get_stream_id_from_label("slam-front-right")
vio_id   = provider.get_stream_id_from_label("vio")
first_ns = provider.get_first_time_ns(rgb_id, TimeDomain.DEVICE_TIME)

print(f"{vrs_path.name}")
print(f"colour frames {provider.get_num_data(rgb_id)}, vio samples {provider.get_num_data(vio_id)}")
```


#### Code cell 4: Inspect the SAM prompt

We check the object region that SAM produces from the chosen pixel.

The requested prompt timestamp is first_ns plus PROMPT_S multiplied by one billion. This converts
seconds to nanoseconds. The provider returns the nearest colour frame. to_numpy_array makes its
pixels available to the model and plotting code.

SAM loads models/sam2_b.pt. The model call receives the image, the prompt pixel and a positive label
indicating the desired object. Its first returned mask is moved to CPU memory, converted to a NumPy
array and thresholded at 0.5. A mask is an image-sized grid of True and False values. True pixels
belong to the selected region.

The crop plot displays the frame, prompt and outline for inspection. Its crop bounds are fixed in
this code. It does not choose the prompt automatically. The mask pixel count describes image area.

```python
from ultralytics import SAM

# Read the colour frame nearest the prompt time using device-clock timestamps.
t_prompt_ns = first_ns + int(PROMPT_S * 1e9)
frame_prompt = provider.get_image_data_by_time_ns(
    rgb_id, t_prompt_ns, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0].to_numpy_array()
# Keep this image under frame0 because later cells use its dimensions.
frame0 = frame_prompt

sam = SAM(str(MODELS / "sam2_b.pt"))
mask0 = sam(frame_prompt, points=[PROMPT], labels=[1],
            verbose=False)[0].masks.data[0].cpu().numpy() > 0.5
print(f"mask at the prompt: {int(mask0.sum()):,} pixels")

# Show a crop around the configured object region, retaining original pixel coordinates on
# the axes.
X0, X1, Y0, Y1 = 900, 1300, 700, 1000
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, overlay in zip(axes, (False, True)):
    ax.imshow(frame_prompt[Y0:Y1, X0:X1], extent=[X0, X1, Y1, Y0])
    if overlay:
        ax.contour(np.arange(X0, X1), np.arange(Y0, Y1), mask0[Y0:Y1, X0:X1],
                   levels=[0.5], colors="lime", linewidths=2)
        ax.set_title(f"SAM mask, {int(mask0.sum()):,} px", fontsize=12)
    else:
        ax.set_title(f"frame at t = {PROMPT_S} s, prompt marked", fontsize=12)
    ax.plot(*PROMPT, "x", color="red", markersize=14, markeredgewidth=3)
    ax.grid(color="white", alpha=0.35, linewidth=0.7)
plt.tight_layout()
plt.show()
```


#### Code cell 5: Encode both time directions

We prepare videos that let the tracker cover times before and after the prompt.

The notebook exports colour frames as numbered JPEG files at requested 30 Hz times. Zero-padded
names keep alphabetical order aligned with time. Cached frames can be reused.

FWD_ORDER lists indices from the prompt to the end. BACK_ORDER lists indices from the prompt down to
zero. encode writes each ordering as an MP4. The reverse ordering allows a forward-running video
predictor to cover the earlier frames too. These are temporary videos for tracking. The final pose
video is produced later by another tool.

```python
import cv2
from PIL import Image

fwd = CACHE / f"frames_{TAG}"
fwd.mkdir(parents=True, exist_ok=True)

if len(sorted(fwd.glob("*.jpg"))) >= N_FRAMES:
    print(f"frames already exported to {fwd.name}")
else:
    n, t = 0, START_S
    while n < N_FRAMES:
        d, _ = provider.get_image_data_by_time_ns(
            rgb_id, first_ns + int(t * 1e9), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        if d.is_valid():
            # Use zero-padded filenames so alphabetical order follows video time.
            Image.fromarray(d.to_numpy_array()).save(fwd / f"{n:05d}.jpg", quality=92)
            n += 1
        t += 1.0 / 30.0
    print(f"exported {n} frames")

# Build two frame orders starting at the prompt: normal order for later frames and reversed
# order for earlier frames. Run a fresh SAM 2 predictor on each video.
paths = sorted(fwd.glob("*.jpg"))
VH, VW = cv2.imread(str(paths[0])).shape[:2]

FWD_ORDER = list(range(PROMPT_I, len(paths)))
BACK_ORDER = list(range(PROMPT_I, -1, -1))


def encode(order, name):
    """Encode the selected frame order as a video for the SAM 2 pass."""
    dest = CACHE / f"{name}.mp4"
    if dest.exists():
        print(f"{dest.name} already encoded")
        return dest
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (VW, VH))
    for i in order:
        # Pass OpenCV's BGR image directly to its video writer.
        writer.write(cv2.imread(str(paths[i])))
    writer.release()
    print(f"encoded {dest.name}, {len(order)} frames")
    return dest


video_fwd = encode(FWD_ORDER, f"{TAG}_fwd")
video_back = encode(BACK_ORDER, f"{TAG}_back")
print(f"prompt is frame {PROMPT_I} of {len(paths)}: "
      f"{len(BACK_ORDER)} frames backwards and {len(FWD_ORDER)} forwards")
```


#### Code cell 6: Propagate and cache masks

We follow the selected object through the window and save its masks.

The code either unpacks cached mask bits or runs SAM2VideoPredictor. A fresh predictor is created
for each direction. stream=True lets results arrive one at a time. For each returned result, the
code stores its mask under the original frame index. An empty result gets an empty mask so indices
stay aligned.

The forward and backward results are combined. setdefault keeps the forward value at the shared
prompt frame. Every requested frame gets a mask array, including empty arrays represented as
all-False images. packbits compresses boolean mask values into bits for the cache.

```python
FORCE_PROPAGATION = False

mask_cache = CACHE / f"masks_{TAG}.npz"
H, W = frame0.shape[:2]

if mask_cache.exists() and not FORCE_PROPAGATION:
    z = np.load(mask_cache)
    # Unpack saved mask bits into one boolean image per frame.
    masks = [np.unpackbits(z[k])[:H * W].reshape(H, W).astype(bool) for k in sorted(z.files)]
    print(f"loaded {len(masks)} cached masks, set FORCE_PROPAGATION to run it again")
else:
    from ultralytics.models.sam import SAM2VideoPredictor

    def propagate(video, order, what):
        """Run SAM 2 along one video and return masks keyed by the original frame indices.

        stream=True yields one result at a time, reducing the need to keep full
        prediction results for the whole video in memory.
        """
        overrides = dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                         model=str(MODELS / "sam2_b.pt"), save=False, verbose=False)
        # Use a fresh predictor so each pass starts its own tracking memory at the prompt.
        predictor = SAM2VideoPredictor(overrides=overrides)
        out = {}
        for k, r in enumerate(predictor(source=str(video), points=[PROMPT], labels=[1],
                                        stream=True)):
            # Keep an empty mask when no object is returned, preserving the frame index.
            out[order[k]] = (np.zeros((H, W), bool)
                             if (r.masks is None or len(r.masks) == 0)
                             else r.masks.data[0].cpu().numpy() > 0.5)
        print(f"  {what}: {len(out)} frames")
        return out

    found = propagate(video_fwd, FWD_ORDER, "forwards from the prompt")
    # Combine both passes by original frame index. Keep the forward result where they meet
    # at the prompt.
    for i, m in propagate(video_back, BACK_ORDER, "backwards from the prompt").items():
        found.setdefault(i, m)
    masks = [found.get(i, np.zeros((H, W), bool)) for i in range(len(paths))]
    np.savez_compressed(mask_cache, **{f"m{i:04d}": np.packbits(m) for i, m in enumerate(masks)})
    print(f"propagated {len(masks)} frames in two passes and cached them")

sizes = np.array([int(m.sum()) for m in masks])
print(f"mask size: min {sizes.min():,}  median {int(np.median(sizes)):,}  max {sizes.max():,}")
```


#### Code cell 7: Inspect mask area and frames

We inspect the outlines to see whether the tracker stays on the intended object.

The code counts True mask pixels at each time. It takes the median area near the inspected prompt as
the reference. Areas below half or above 2.5 times that reference are marked suspect. A change in
camera distance can also change image area, so this is a cue for inspection.

The area graph and four example frames show how the masks behave through the window. A mask can
follow the wrong object while retaining a plausible area. The pictures are needed to judge that
case.

```python
# Use the median mask area in up to eleven frames around the checked prompt as the reference
# size.
lo, hi = max(0, PROMPT_I - 5), min(len(sizes), PROMPT_I + 6)
baseline = np.median(sizes[lo:hi])

# Flag areas above 2.5 times or below half the reference for inspection. Size changes can
# also come from object motion relative to the camera.
suspect = np.nonzero((sizes > 2.5 * baseline) | (sizes < 0.5 * baseline))[0]
print(f"baseline from the frames around the prompt: {baseline:,.0f} px")
print(f"frames whose mask area looks wrong: {len(suspect)} of {len(sizes)}")
if len(suspect):
    print(f"  first at frame {suspect[0]} = t {START_S + suspect[0]/30:.1f} s")
    # Print the first area warning so it is easy to locate in the video. Inspect the outline
    # before deciding whether tracking failed.
    run = suspect[0]
    print(f"  if the tracking did fail there, frames 0 to {run-1} are the usable stretch")
    print(f"  check it first: python3 tools/check_tracking.py {RECORDING}")
else:
    print("  the mask held its size across the whole window")

fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(np.arange(len(sizes)) / 30 + START_S, sizes, lw=1.2, color="#1f77b4")
ax.axhline(baseline, color="#6b6b6b", ls="--", lw=1,
           label=f"baseline near the prompt, {baseline:,.0f} px")
ax.set_xlabel("time (s)"); ax.set_ylabel("mask area (px)")
ax.set_title("Mask area over the tracked window", loc="left", fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=0.25)
plt.tight_layout(); plt.show()

# Show four moments across the window to inspect which object the masks follow.
idx = [0, len(masks)//3, 2*len(masks)//3, len(masks)-1]
fig, axes = plt.subplots(1, 4, figsize=(22, 6))
for ax, i in zip(axes, idx):
    img = np.array(Image.open(fwd / f"{i:05d}.jpg"))
    ys, xs = np.nonzero(masks[i])
    if len(xs):
        cx, cy = int(xs.mean()), int(ys.mean())
    else:
        cx, cy = W // 2, H // 2
    x0, x1 = max(0, cx-250), min(W, cx+250)
    y0, y1 = max(0, cy-200), min(H, cy+200)
    ax.imshow(img[y0:y1, x0:x1], extent=[x0, x1, y1, y0])
    if len(xs):
        ax.contour(np.arange(x0, x1), np.arange(y0, y1), masks[i][y0:y1, x0:x1],
                   levels=[0.5], colors="lime", linewidths=2)
    ax.set_title(f"frame {i}, t = {START_S + i/30:.1f} s, {sizes[i]:,} px", fontsize=11)
    ax.axis("off")
plt.tight_layout(); plt.show()
```


#### Code cell 8: Build stereo calibration

We read the camera geometry and prepare the two views for depth calculation.

The provider reads calibration for the two front cameras and the colour camera. Each camera mounting
transform contains a rotation and translation describing that camera in device coordinates.

R_LR = R_l.T @ R_r expresses the right camera orientation relative to the left. t_LR = R_l.T @ (t_r
- t_l) expresses the gap between camera centres in left-camera coordinates. The norm of that vector
is the baseline B in metres.

The code builds shared rectified axes with the horizontal direction along the baseline. It supplies
rotations to Meta's image-warp function so the two fisheye views can be resampled into a common
pinhole-camera view. In that view, stereo looks for matches along corresponding image rows.

RECT_FOCAL uses the calibrated left-camera focal length. The new rectified view is 512 by 512
pixels. Its calibration supplies the image-centre coordinates cx and cy. The saved notebook reports
about 246.7 pixels of focal length and 0.1423 metres of baseline for this rig.

StereoSGBM is configured with a five-pixel block, 128 disparity candidates and penalties controlling
how neighbouring disparity estimates can differ. The remaining settings reject ambiguous or isolated
matches. These are algorithm settings used by the implementation. Their presence alone does not
validate every recovered depth.

```python
# Read camera projection and mounting calibration stored with this recording through
# Project Aria Tools.
dev_cal  = provider.get_device_calibration()
left_c   = dev_cal.get_camera_calib("slam-front-left")
right_c  = dev_cal.get_camera_calib("slam-front-right")
rgb_c    = dev_cal.get_camera_calib("camera-rgb")

T_l, T_r = left_c.get_transform_device_camera(), right_c.get_transform_device_camera()
R_l = np.asarray(T_l.rotation().to_matrix()); t_l = np.asarray(T_l.translation()).reshape(-1)
R_r = np.asarray(T_r.rotation().to_matrix()); t_r = np.asarray(T_r.translation()).reshape(-1)

# Express the right camera's mounting rotation and position relative to the left camera.
# Later transforms explicitly convert recovered points into device coordinates.
R_LR = R_l.T @ R_r
t_LR = R_l.T @ (t_r - t_l)
baseline = np.linalg.norm(t_LR)

angle = np.degrees(np.arccos(np.clip((np.trace(R_LR) - 1) / 2, -1, 1)))
print(f"baseline {baseline*100:.2f} cm, optical axes {angle:.2f} degrees apart")
print(f"off axis: y {t_LR[1]*100:.2f} cm, z {t_LR[2]*100:.2f} cm")

# Build a shared rectified view with its horizontal x direction along the camera baseline.
# This makes stereo matching a search along corresponding image rows.
new_x = t_LR / baseline
new_y = np.cross(np.array([0.0, 0.0, 1.0]), new_x); new_y /= np.linalg.norm(new_y)
new_z = np.cross(new_x, new_y)
R_rect_l = np.vstack([new_x, new_y, new_z])
R_rect_r = R_rect_l @ R_LR

print(f"\northonormality error: left {np.abs(R_rect_l @ R_rect_l.T - np.eye(3)).max():.1e}, "
      f"right {np.abs(R_rect_r @ R_rect_r.T - np.eye(3)).max():.1e}")
print(f"determinants: {np.linalg.det(R_rect_l):.6f}, {np.linalg.det(R_rect_r):.6f}")
# Check how much of the baseline remains outside the rectified x direction. A near-zero
# residual checks this part of the geometry.
print(f"baseline off axis residual after rectification: "
      f"{np.abs((R_rect_l @ t_LR)[1:]).max():.2e} m")

# Supply the inverse rotations because the image warp maps rectified directions back into
# each source camera.
so3_l, so3_r = SO3.from_matrix(R_rect_l.T), SO3.from_matrix(R_rect_r.T)

# Read focal length f in pixels from the left camera calibration. Build the 512 by 512
# rectified view and read its image-centre coordinates cx and cy.
RECT_FOCAL = float(left_c.get_focal_lengths()[0]); RECT_SIZE = 512
rect_cal = calibration.get_linear_camera_calibration(RECT_SIZE, RECT_SIZE, RECT_FOCAL, "rect")
cx, cy = [float(v) for v in rect_cal.get_principal_point()]

BLOCK = 5
stereo = cv2.StereoSGBM_create(
    minDisparity=0, numDisparities=128, blockSize=BLOCK,
    # Penalise disparity changes between neighbouring pixels, with separate costs for small
    # and larger changes.
    P1=8 * BLOCK ** 2, P2=32 * BLOCK ** 2, disp12MaxDiff=1, uniquenessRatio=10,
    speckleWindowSize=100, speckleRange=32, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

T_rgb = rgb_c.get_transform_device_camera()
R_rgb = np.asarray(T_rgb.rotation().to_matrix())
t_rgb = np.asarray(T_rgb.translation()).reshape(-1)
print(f"\nrectified camera {RECT_SIZE}x{RECT_SIZE}, focal {RECT_FOCAL:.1f}, "
      f"field of view {2*np.degrees(np.arctan(RECT_SIZE/2/RECT_FOCAL)):.1f} degrees")
```


#### Code cell 9: Inspect stereo depth

We calculate how far visible details lie in front of the cameras.

The two front-camera frames nearest the prompt time are warped into the rectified view. StereoSGBM
returns an image of horizontal shifts, called disparities. Its fixed-point results are divided by 16
to express shifts in pixels.

For a positive disparity d, the code calculates Z = f × B / d. Z is forward distance from the
rectified camera in metres. For illustration, f = 246.7 pixels, B = 0.1423 metres and d = 59 pixels
give about 0.595 metres. The 59-pixel value is an illustrative input here. Each actual usable pixel
gets its own estimated disparity.

The diagnostic projects recorded hand landmarks into the rectified camera and compares their forward
coordinate with nearby stereo depths. Both readings come from the recording and its tracking system.
This is a useful comparison, with no independent ground-truth position supplied by this step.

```python
hand_id = provider.get_stream_id_from_label("handtracking")
hand = provider.get_interpolated_hand_pose_data(hand_id, t_prompt_ns, TimeDomain.DEVICE_TIME)

ld = provider.get_image_data_by_time_ns(left_id,  t_prompt_ns, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0]
rd = provider.get_image_data_by_time_ns(right_id, t_prompt_ns, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0]
lr = calibration.distort_by_calibration_and_apply_rotation(ld.to_numpy_array(), rect_cal, left_c, so3_l)
rr = calibration.distort_by_calibration_and_apply_rotation(rd.to_numpy_array(), rect_cal, right_c, so3_r)

# Divide SGBM's fixed-point output by 16 to obtain disparity in pixels.
disparity = stereo.compute(lr, rr).astype(np.float32) / 16.0
valid = disparity > 0
depth = np.full_like(disparity, np.nan)
# Calculate forward distance Z = f times baseline divided by disparity. Baseline is in
# metres, so each valid depth is in metres.
depth[valid] = RECT_FOCAL * baseline / disparity[valid]
clean = valid & (depth < MAX_DEPTH)
print(f"pixels with a disparity: {valid.mean()*100:.1f}%, within {MAX_DEPTH} m: {clean.mean()*100:.1f}%")
print()

def check(name, p_device):
    """Compare nearby stereo depth with a projected Meta hand landmark.

    Both are estimates from this recording. This comparison is a useful diagnostic
    rather than independent ground truth.
    """
    p = np.asarray(p_device).reshape(-1)[:3]
    p_rect = R_rect_l @ (R_l.T @ (p - t_l))
    if p_rect[2] <= 0:
        print(f"  {name}: behind the camera"); return
    px = rect_cal.project(p_rect)
    if px is None:
        print(f"  {name}: outside the rectified image"); return
    u, v = int(round(float(px[0]))), int(round(float(px[1])))
    if not (0 <= u < RECT_SIZE and 0 <= v < RECT_SIZE):
        print(f"  {name}: projects off the image"); return
    # Use valid depths in an 11 by 11 pixel neighbourhood around the projected hand point.
    win = depth[max(0, v-5):v+6, max(0, u-5):u+6]
    win = win[np.isfinite(win) & (win < MAX_DEPTH)]
    if win.size == 0:
        print(f"  {name}: truth {p_rect[2]:.3f} m, no stereo depth nearby"); return
    m = float(np.median(win))
    print(f"  {name}: truth {p_rect[2]:.3f} m, stereo {m:.3f} m, error {m - p_rect[2]:+.3f} m")

if hand is not None:
    for side, lab in ((hand.left_hand, "left"), (hand.right_hand, "right")):
        if side is None:
            print(f"  {lab} hand not tracked here"); continue
        check(f"{lab} wrist", side.get_wrist_position_device())
        check(f"{lab} palm ", side.get_palm_position_device())
```


#### Code cell 10: Calculate object positions

We calculate one representative object position from the usable surface points.

This is the main per-frame loop. Read each operation in this order:

1. Build the requested timestamp for processing index k.
2. Read the nearest left and right images and rectify them.
3. Compute disparity and retain positive shifts whose calculated depth is below MAX_DEPTH.
4. Find each retained pixel's row v and column u. Read its depth Z.
5. Calculate X = (u - cx) × Z / f and Y = (v - cy) × Z / f. Together with Z, these describe one surface location in rectified-camera coordinates.
6. Undo the rectification and apply the left camera's mounting transform to obtain device-coordinate points.
7. If a previous centre exists, limit the search to points within SEARCH_RADIUS of it.
8. Express candidate points relative to the colour camera and project them into colour-image pixels.
9. Keep points whose projected colour pixels lie inside the current object mask.
10. Find the current point group's median XYZ location. Drop points more than SEARCH_RADIUS from that median.
11. Average the retained X values, Y values and Z values. Save this as c, the representative object position.
12. Save its frame index, coordinates, point count and retained surface points.

If no group survives, the intermediate trajectory gets NaN coordinates and zero points. Some
empty-search paths also reset the previous centre so the next frame searches more broadly.

The average describes the recovered visible surface. When different sides become visible, their
average can shift. This project has not established that c is a fixed physical centre of the object.

```python
vio_t, vio_M = [], []
for i in range(provider.get_num_data(vio_id)):
    v = provider.get_vio_data_by_index(vio_id, i)
    # Keep VIO measurements whose status is valid and whose pose quality is good.
    if v.status != VioStatus.VALID or v.pose_quality != TrackingQuality.GOOD:
        continue
    vio_t.append(v.capture_timestamp_ns)
    vio_M.append(np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                            .to_matrix()).reshape(4, 4))
vio_t = np.array(vio_t, dtype=np.int64); vio_M = np.stack(vio_M)
print(f"usable poses {len(vio_t)} of {provider.get_num_data(vio_id)}")

traj, clouds, last_centre = [], [], None

for k in range(min(N_FRAMES, len(masks))):
    tk = first_ns + int((START_S + k / 30.0) * 1e9)

    ld = provider.get_image_data_by_time_ns(left_id,  tk, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0]
    rd = provider.get_image_data_by_time_ns(right_id, tk, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0]
    lr = calibration.distort_by_calibration_and_apply_rotation(ld.to_numpy_array(), rect_cal, left_c, so3_l)
    rr = calibration.distort_by_calibration_and_apply_rotation(rd.to_numpy_array(), rect_cal, right_c, so3_r)

    disp = stereo.compute(lr, rr).astype(np.float32) / 16.0
    ok = disp > 0
    dep = np.full_like(disp, np.nan); dep[ok] = RECT_FOCAL * baseline / disp[ok]
    ok &= dep < MAX_DEPTH

    vi, ui = np.nonzero(ok); zi = dep[vi, ui]
    # Combine pixel column, row and depth to calculate XYZ in the rectified camera frame.
    # Then apply camera mounting rotations and translation to express the points relative to
    # the glasses.
    p_rect = np.stack([(ui - cx) * zi / RECT_FOCAL, (vi - cy) * zi / RECT_FOCAL, zi], axis=1)
    p_dev = (p_rect @ R_rect_l) @ R_l.T + t_l

    idx = (np.arange(len(p_dev)) if last_centre is None
           else np.nonzero(np.linalg.norm(p_dev - last_centre, axis=1) < SEARCH_RADIUS)[0])
    if idx.size == 0:
        # If the local search is empty, record a missing position and reset the previous
        # centre so the next frame can search all points.
        last_centre = None
        traj.append((k, np.nan, np.nan, np.nan, 0)); continue

    # Project device-coordinate points into the colour camera. Keep those whose image pixels
    # lie inside this frame's object mask.
    p_rgbcam = (p_dev[idx] - t_rgb) @ R_rgb
    m_k = masks[k]
    hits = [j for j, q in zip(idx, p_rgbcam)
            if q[2] > 0 and (lambda px: px is not None and 0 <= int(px[0]) < W
                             and 0 <= int(px[1]) < H and m_k[int(px[1]), int(px[0])])(rgb_c.project(q))]

    if not hits:
        last_centre = None
        traj.append((k, np.nan, np.nan, np.nan, 0)); continue

    pts = p_dev[np.array(hits)]
    # Reject points more than 25 cm from the current group's median before averaging. This
    # reduces distant depth outliers but cannot establish which surface is physically
    # correct.
    keep = np.linalg.norm(pts - np.median(pts, axis=0), axis=1) < SEARCH_RADIUS
    if not keep.any():
        traj.append((k, np.nan, np.nan, np.nan, 0)); continue
    pts = pts[keep]
    # Average the retained X, Y and Z coordinates to obtain this frame's representative
    # object position, in metres.
    c = pts.mean(axis=0)
    # Use this position to limit the next frame's search. Save it with the requested frame
    # index and retained point count.
    last_centre = c
    traj.append((k, c[0], c[1], c[2], len(pts)))
    clouds.append((k, pts))

    if k % 20 == 0:
        print(f"  frame {k:>3}: {len(pts):>4} points, centre [{c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}]")

traj = np.array(traj, dtype=float)
found = ~np.isnan(traj[:, 1])
print(f"\nframes with a 3D position: {int(found.sum())} of {len(traj)}")
print(f"points per frame: min {int(traj[found,4].min())}, "
      f"median {int(np.median(traj[found,4]))}, max {int(traj[found,4].max())}")
```


#### Code cell 11: Convert to the room and export

We express the results in room coordinates and save them for the other tools.

Before the tracking loop, the notebook collected accepted VIO matrices. Each matrix is the
composition of transform_odometry_bodyimu and transform_bodyimu_device. Its top-left 3 by 3 block
gives room-from-device orientation R. Its top-right column gives the device position t.

For every successful frame, the notebook chooses the accepted VIO sample closest in time and applies
p_room = R × p_device + t. It applies the same transform to every retained surface point. This
lookup has no maximum-gap rejection in the current notebook.

For column-vector notation, rotation is written R @ p. The surface arrays store one row per point,
so the equivalent code is points @ R.T + t. The transpose comes from storing points as rows.

The trajectory CSV saves successful requested frames with time, point count, device XYZ and world
XYZ. Its times are the requested processing times. The cloud NPZ saves per-successful-frame arrays
and the two trajectory arrays. Cloud keys count successful groups consecutively. trajectory_world
retains requested frame indices. After missing frames, those counters can differ.

The ASCII PLY contains every successful room-coordinate surface group stacked together. A viewer can
open it, but the export has no per-frame grouping.

```python
world, world_clouds = [], []
for k, pts in clouds:
    tk = first_ns + int((START_S + k / 30.0) * 1e9)
    # Use the nearest accepted glasses pose for the room conversion. This lookup has no
    # maximum-gap check, so rejected VIO samples can leave a larger time difference.
    M = vio_M[int(np.argmin(np.abs(vio_t - tk)))]
    # Apply p_room = R times p_device plus t using the glasses pose. Apply the same
    # conversion to all surface points for this frame.
    world.append((k, *(M[:3, :3] @ traj[k, 1:4] + M[:3, 3])))
    world_clouds.append(pts @ M[:3, :3].T + M[:3, 3])
world = np.array(world)

def span(a):
    return np.ptp(a, axis=0) * 100

print(f"device frame span: {span(traj[found][:, 1:4])} cm")
print(f"room frame span:   {span(world[:, 1:4])} cm")
print()

import csv
with open(OUTPUTS / "trajectory.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "time_s", "n_points", "device_x", "device_y", "device_z",
                "world_x", "world_y", "world_z"])
    wb = {int(r[0]): r[1:4] for r in world}
    for k in range(len(traj)):
        if np.isnan(traj[k, 1]):
            continue
        wp = wb.get(k)
        w.writerow([k, round(START_S + k / 30.0, 4), int(traj[k, 4])]
                   + [round(v, 5) for v in traj[k, 1:4]]
                   + ([round(v, 5) for v in wp] if wp is not None else ["", "", ""]))

# Keep one cloud array per successful frame. Cloud keys count successes consecutively;
# trajectory_world retains the requested frame numbers.
np.savez_compressed(OUTPUTS / "clouds.npz",
                    trajectory_device=traj, trajectory_world=world,
                    **{f"frame_{i:03d}": c for i, c in enumerate(world_clouds)})

allp = np.vstack(world_clouds)
# Also export the stacked room-coordinate surface points as a PLY for a 3D viewer.
with open(OUTPUTS / "cloud_world.ply", "w") as fh:
    fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(allp)}\n")
    fh.write("property float x\nproperty float y\nproperty float z\nend_header\n")
    for p_ in allp:
        fh.write(f"{p_[0]:.5f} {p_[1]:.5f} {p_[2]:.5f}\n")

print(f"accumulated cloud: {len(allp):,} points")
for f in ("trajectory.csv", "clouds.npz", "cloud_world.ply"):
    print(f"  wrote {f}")
```


#### Code cell 12: Draw the original stacked cloud

We draw the recovered points and the estimated path for inspection.

The notebook centres all stacked surface points and expresses the figure in centimetres. It draws
perspective, side and top views with the estimated centre route overlaid. Point colour indicates the
successful-frame group index. This stack includes the object's route through the room, so its
overall width also reflects carrying motion.

The separate four-panel renderer later draws a snapshot, an attempted aligned model and two
trajectory plots. Those are different pictures built from related saved data.

```python
centre_all = allp.mean(axis=0)
P = (allp - centre_all) * 100
T = (world[:, 1:4] - centre_all) * 100
frame_of = np.concatenate([np.full(len(c), i) for i, c in enumerate(world_clouds)])

fig = plt.figure(figsize=(17, 5.5))

ax = fig.add_subplot(1, 3, 1, projection="3d")
ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=frame_of, cmap="viridis", s=1, alpha=0.6)
ax.plot(T[:, 0], T[:, 1], T[:, 2], color="crimson", lw=2)
ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)"); ax.set_zlabel("z (cm)")
ax.set_title("in perspective", fontsize=11)

ax = fig.add_subplot(1, 3, 2)
ax.scatter(P[:, 0], P[:, 2], c=frame_of, cmap="viridis", s=1, alpha=0.6)
ax.plot(T[:, 0], T[:, 2], color="crimson", lw=2, label="object centre, frame by frame")
# Use equal distance scales so the side-view shape is not stretched.
ax.set_aspect("equal")
ax.set_xlabel("x (cm)"); ax.set_ylabel("z, height (cm)")
ax.set_title("from the side", fontsize=11); ax.legend(fontsize=9); ax.grid(alpha=0.25)

ax = fig.add_subplot(1, 3, 3)
sc = ax.scatter(P[:, 0], P[:, 1], c=frame_of, cmap="viridis", s=1, alpha=0.6)
ax.plot(T[:, 0], T[:, 1], color="crimson", lw=2)
ax.set_aspect("equal")
ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")
ax.set_title("from above", fontsize=11); ax.grid(alpha=0.25)

cb = fig.colorbar(sc, ax=fig.axes, fraction=0.015, pad=0.02)
cb.set_label("frame number")
# Save the figure before displaying it.
fig.savefig(OUTPUTS / "cloud.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show()
print(f"wrote {OUTPUTS / 'cloud.png'}")
```


### The Python tools

Each file below supports one or more of the features in Part 2.

The source links open the actual functions. Start with the function used by the feature, then follow
the helper calls inside it. `main()` is the command entry point. Function definitions become
available when a module is imported; their bodies run when called. The line links refer to the
reviewed source snapshot.


<a id="file-check_recordings"></a>

#### check_recordings.py

This file helps us inspect a raw recording.

Open [check_recordings.py](../tools/check_recordings.py).

Input: Raw VRS files.

Output: A printed report, optional contact sheets beside raw files and an optional replacement
docs/recordings.md.

rate_of examines timing. hand_report gathers detections and wrist movement. vio_report checks
glasses poses. measure assembles the report and verdict applies thresholds. check prints it.
manifest inventories local raw files and builds Markdown. Its acting-hand choice is a motion
heuristic. Some timing summaries assume 30 hand samples per second.


- [`rate_of()`](../tools/check_recordings.py#L46) covers source lines 46 to 57. Estimate a stream's sample rate and duration from its first and last timestamps.

- [`hand_report()`](../tools/check_recordings.py#L60) covers source lines 60 to 104. Summarise detections, internal gaps and accumulated wrist travel for each hand. These measurements help choose an acting hand and flag recordings for inspection.

- [`vio_report()`](../tools/check_recordings.py#L107) covers source lines 107 to 136. Count accepted glasses poses and locate rejected samples within the recording.

- [`contact_sheet()`](../tools/check_recordings.py#L139) covers source lines 139 to 162. Save twelve video frames so a person can check whether the task stays in view.

- [`measure()`](../tools/check_recordings.py#L165) covers source lines 165 to 188. Collect stream, hand and VIO measurements for one raw recording.

- [`verdict()`](../tools/check_recordings.py#L191) covers source lines 191 to 224. Apply the recording checks and return explanations for any flagged conditions.

- [`check()`](../tools/check_recordings.py#L227) covers source lines 227 to 275. Print each recording's report and return whether all files pass the checks.

- [`manifest()`](../tools/check_recordings.py#L287) covers source lines 287 to 419. Replace docs/recordings.md with an inventory of the local raw recordings.

- [`main()`](../tools/check_recordings.py#L422) covers source lines 422 to 443. Choose between rebuilding the inventory and checking named raw files. Print help when neither is requested.

<a id="file-grasp_intervals"></a>

#### grasp_intervals.py

This file helps us propose holds from hand shape.

Open [grasp_intervals.py](../tools/grasp_intervals.py).

Input: Raw hand landmarks and the run-table labels.

Output: outputs/summaries/grasp_intervals.csv and outputs/summaries/grasp_intervals.png.

spread_series centres the 21 landmarks and uses the smallest covariance eigenvalue divided by their
sum as a shape score. two_levels chooses a histogram threshold. intervals uses separate entry/exit
thresholds and a minimum duration. main selects the longest interval and draws the signals. The
chosen comparison-window dictionary is empty in this checkout, so its optional comparison markers
are not populated.


- [`spread_series()`](../tools/grasp_intervals.py#L42) covers source lines 42 to 82. Return the selected hand's times, raw hand-shape scores and smoothed scores.

- [`two_levels()`](../tools/grasp_intervals.py#L85) covers source lines 85 to 102. Find a histogram threshold separating two score levels and return their means.

- [`intervals()`](../tools/grasp_intervals.py#L105) covers source lines 105 to 124. Find sustained intervals using separate thresholds to enter and leave a proposed hold.

- [`main()`](../tools/grasp_intervals.py#L127) covers source lines 127 to 213. Read selected labels, extract shape scores, choose intervals and write the interval CSV and score figure.

<a id="file-auto_window"></a>

#### auto_window.py

This file helps us choose a processing window.

Open [auto_window.py](../tools/auto_window.py).

Input: Saved hand-shape intervals, the recording inventory and existing run-table rows.

Output: Printed proposals and an updated object_runs.csv only with --write.

proposals either trims the hold, selects a percentage or adds an action margin. recording_seconds
reads durations from the Markdown inventory. main compares proposals and optionally rewrites
existing registry rows. Its comparison uses a four-second interval even when duration_s differs.
Check that the independently timed prompt remains inside a changed window.


- [`recording_seconds()`](../tools/auto_window.py#L35) covers source lines 35 to 43. Read recording durations from the Markdown inventory to bound the proposed windows.

- [`proposals()`](../tools/auto_window.py#L46) covers source lines 46 to 79. Return proposed start and end times for each separable hand-shape hold. Use action to add a margin, phase to choose a percentage or the default to trim both ends. All times are seconds from the first colour frame.

- [`main()`](../tools/auto_window.py#L82) covers source lines 82 to 151. Calculate window proposals, print overlap summaries and update registry rows only when --write is present.

<a id="file-find_prompt"></a>

#### find_prompt.py

This file helps us choose a pixel on the object.

Open [find_prompt.py](../tools/find_prompt.py).

Input: Raw colour video, hand landmarks, camera calibration and SAM 2 weights.

Output: A ranked candidate list and a contact sheet under cache/ unless --out changes it.

acting_hand chooses the wrist with greatest device-coordinate travel. moving_moments favours
sustained movement. hand_pixels projects landmarks into colour pixels. candidate_points builds a
grid around the hand. score rejects implausible mask area, edge contact and poor rectangle
occupancy. main runs single-frame SAM predictions and keeps up to twelve candidates for a person to
inspect.


- [`acting_hand()`](../tools/find_prompt.py#L32) covers source lines 32 to 46. Estimate the acting hand from accumulated wrist movement.

- [`moving_moments()`](../tools/find_prompt.py#L49) covers source lines 49 to 95. Choose separated moments with sustained hand movement for prompt candidates. For each moment, use the lowest speed nearby as its score. These are candidate frames to inspect; movement alone does not establish a clear object view.

- [`hand_pixels()`](../tools/find_prompt.py#L98) covers source lines 98 to 127. Project the recorded hand landmarks into the colour camera's pixel coordinates.

- [`candidate_points()`](../tools/find_prompt.py#L130) covers source lines 130 to 145. Create a grid of candidate pixels over and beyond the projected hand region.

- [`score()`](../tools/find_prompt.py#L148) covers source lines 148 to 165. Score a candidate mask by area and compactness. Return None for a rejected mask.

- [`main()`](../tools/find_prompt.py#L168) covers source lines 168 to 261. Open the chosen recording, try SAM masks at candidate pixels and save the ranked candidate sheet.

<a id="file-run_all_objects"></a>

#### run_all_objects.py

This file helps us apply the run settings.

Open [run_all_objects.py](../tools/run_all_objects.py).

Input: tools/object_runs.csv and the notebook template.

Output: An executed notebook and the position/cloud outputs written by its cells.

main reads rows and optional label filters. run_one applies a row using configure, starts Jupyter
nbconvert and reads selected report lines from the saved notebook. Execution overwrites the chosen
notebook. --notebook can select a working copy beside the original. JUPYTER is a fixed environment
path in this version.


- [`configure()`](../tools/run_all_objects.py#L37) covers source lines 37 to 64. Update the notebook's settings assignments while preserving its explanatory comments.

- [`run_one()`](../tools/run_all_objects.py#L67) covers source lines 67 to 99. Execute the steps shown in this function's source and return the values identified by its return statements.

- [`main()`](../tools/run_all_objects.py#L102) covers source lines 102 to 134. Read command-line choices, select registry rows and execute each one through run_one. Return a failure code when a requested run fails.

<a id="file-check_tracking"></a>

#### check_tracking.py

This file helps us inspect the propagated outlines.

Open [check_tracking.py](../tools/check_tracking.py).

Input: Cached mask bits and exported colour frames.

Output: A contact sheet under cache/ unless --out changes it.

find_tag chooses the newest matching ordinary mask cache. main unpacks selected masks and draws
their contours over the corresponding frames. --zoom uses a shared crop. Choosing the newest cache does not itself establish which settings produced
committed outputs.


- [`find_tag()`](../tools/check_tracking.py#L26) covers source lines 26 to 36. Find the newest ordinary mask-cache tag matching this recording name.

- [`main()`](../tools/check_tracking.py#L39) covers source lines 39 to 91. Choose cached frames, unpack masks, draw overlay panels and save the inspection sheet.

<a id="file-grip_from_object"></a>

#### grip_from_object.py

This file helps us measure hand contact with the recovered surface.

Open [grip_from_object.py](../tools/grip_from_object.py).

Input: Raw hand/VIO measurements and saved object clouds/trajectories.

Output: outputs/summaries/grip_from_object.csv or a printed wander sweep.

room_from_device and hand_points_in_room put tracked hands in room coordinates. nearest_distances
queries a KD-tree of the object surface with hand landmarks. smooth_median reduces isolated distance
changes. stretches uses contact thresholds. wrist_frame_offsets and wander_cm add a wrist-relative
diagnostic. run_one gathers one report. This contact calculation can also respond to a stationary
object being touched.


- [`room_from_device()`](../tools/grip_from_object.py#L60) covers source lines 60 to 77. Read accepted VIO times and device-to-room transforms once for later nearest-time matching.

- [`hand_points_in_room()`](../tools/grip_from_object.py#L80) covers source lines 80 to 113. Convert detected hand landmarks and wrist poses into room coordinates. Return entries at hand-sample times, using a nearby accepted glasses pose. This gives the hand and object points a common coordinate frame for distance calculations.

- [`wrist_frame_offsets()`](../tools/grip_from_object.py#L116) covers source lines 116 to 134. Express each object centre in the selected wrist's coordinates. A steady grip is compatible with a stable offset. Other cases, such as a still hand beside a still object, can also give a stable offset.

- [`wander_cm()`](../tools/grip_from_object.py#L137) covers source lines 137 to 152. Measure median distance from the median object-in-wrist offset in a local time window. Report centimetres. This local statistic uses a different interval from object_pose.py's whole-held-interval wander.

- [`nearest_distances()`](../tools/grip_from_object.py#L155) covers source lines 155 to 179. Find the nearer hand's shortest distance to the recovered object surface at each frame. Return distances in centimetres and the associated hand labels, using nearby hand times.

- [`smooth_median()`](../tools/grip_from_object.py#L182) covers source lines 182 to 191. Apply a running median while leaving missing input samples missing.

- [`travel_span()`](../tools/grip_from_object.py#L194) covers source lines 194 to 207. Measure the diagonal of the position box between its 5th and 95th percentiles. Return centimetres and exclude missing samples. This is a trimmed spatial extent; it differs from the distance accumulated along the path.

- [`stretches()`](../tools/grip_from_object.py#L210) covers source lines 210 to 230. Convert the smoothed distance signal into contact intervals. Touching a stationary object can satisfy this rule. Intervals use separate entry and exit thresholds and a minimum duration.

- [`drift_frame()`](../tools/grip_from_object.py#L233) covers source lines 233 to 253. Return the first mask-area warning from the matching cache, if available. The check is optional because an object moving away can shrink its mask while tracking remains correct. Inspect the frames before interpreting a warning as tracker failure.

- [`run_one()`](../tools/grip_from_object.py#L256) covers source lines 256 to 316. Read one object result, optionally limit it at a drift warning, calculate surface contact and wrist-offset diagnostics and return its summary dictionary.

- [`sweep()`](../tools/grip_from_object.py#L319) covers source lines 319 to 346. Print wrist-offset wander for several time-window lengths to inspect its sensitivity.

- [`main()`](../tools/grip_from_object.py#L349) covers source lines 349 to 400. Select project rows, run the optional sweep or contact reports and write the contact summary.

<a id="file-touch_release"></a>

#### touch_release.py

This file helps us estimate the held interval.

Open [touch_release.py](../tools/touch_release.py).

Input: Raw wrist/hand/VIO samples and saved object positions/clouds.

Output: outputs/summaries/touch_release.csv.

rolling_spread measures a local coordinate-box diagonal. find combines wrist-relative spread,
surface proximity and room motion, then bridges qualifying gaps. Wrapping near hand landmarks can
trim the interval ends. The candidate with greatest object-position extent is selected. Stationary
classifications leave the touch fields empty. main writes reports for selected runs.


- [`rolling_spread()`](../tools/touch_release.py#L70) covers source lines 70 to 86. Measure a local XYZ bounding-box diagonal around each row, in centimetres. Use valid samples only and leave NaN where too few are available. Callers apply it to room centres and object-in-wrist offsets.

- [`bridge()`](../tools/touch_release.py#L89) covers source lines 89 to 127. Fill qualifying internal gaps in the held-sample flags. Bridge short gaps directly. For longer mostly missing gaps, also require similar observed offsets on either side. This assumes continuity and needs visual validation.

- [`find()`](../tools/touch_release.py#L130) covers source lines 130 to 260. Estimate one object's hold interval and return its times, trajectory frame indices and diagnostics.

- [`carried()`](../tools/touch_release.py#L245) covers source lines 245 to 251. Measure the valid centres' box diagonal inside a candidate hold so the largest-motion candidate can be selected.

- [`main()`](../tools/touch_release.py#L263) covers source lines 263 to 298. Call find for selected registry rows and write the resulting interval report.

##### Touch and release


The initial hand-shape interval helps choose what to process. After object positions exist,
touch_release.py estimates a held interval using object and hand measurements together.

First it measures the object's trimmed room-position span. A span below 10 cm is classified as
stationary. For the remaining interval calculation, it expresses each object centre in the right
wrist's frame: offset = R_wrist.T @ (p_object - p_wrist).

With a steady grip, that offset should stay roughly fixed. The code measures its local bounding-box
spread over an approximately half-second group of rows. A candidate held sample requires offset
spread below 18 cm and either hand proximity below 10 cm or room movement above 3 cm. These are
heuristic rules. The calculation uses retained trajectory rows, so missing measurements can change
the real time covered by a row-based window.

The code bridges short internal gaps. It can also bridge a longer mostly missing gap when offsets on
both sides agree under its threshold. It keeps candidate intervals lasting at least 0.4 seconds.
Recovered surface coverage near the hand can trim their ends by up to 0.3 seconds. It selects the
interval with the greatest object-position extent and writes its endpoints to touch_release.csv.


<a id="file-object_pose"></a>

#### object_pose.py

This file helps us build the pose table.

Open [object_pose.py](../tools/object_pose.py).

Input: The run table, raw wrist/VIO measurements, trajectory CSVs and optional touch/release times.

Output: outputs/original/<task>/<recording>/pose.csv or a printed numerical check report.

wrist_poses composes device-to-room and device-relative wrist transforms. main matches object
positions to wrist times, applies stationary/fallback rules, selects an interval and writes room and
relative matrices. check validates nine algebraic properties of existing files. Its success cannot
establish physical object-pose accuracy.


- [`turn_axis()`](../tools/object_pose.py#L43) covers source lines 43 to 49. Return a unit rotation-axis vector or NaNs when this formula cannot determine it.

- [`wrist_poses()`](../tools/object_pose.py#L52) covers source lines 52 to 88. Read wrist poses in room coordinates inside the window. The default hand is right.

- [`check()`](../tools/object_pose.py#L92) covers source lines 92 to 254. Check saved matrices, angles and reference-frame relations against numerical tolerances. These checks establish arithmetic consistency. They do not test physical object position, object orientation or grip accuracy.

- [`four()`](../tools/object_pose.py#L135) covers source lines 135 to 139. Rebuild a 4 by 4 matrix from one row of either the relative or room CSV columns for the consistency checks.

- [`rel()`](../tools/object_pose.py#L201) covers source lines 201 to 204. Calculate the transform between two saved relative poses while checking composition.

- [`touch_release()`](../tools/object_pose.py#L257) covers source lines 257 to 270. Read estimated touch and release times keyed by object label. Rows without both times are omitted. The caller then keeps the full processing window for that label.

- [`main()`](../tools/object_pose.py#L273) covers source lines 273 to 413. Check existing poses with --check or build new pose files from raw wrists and saved object positions.

##### Position and wrist orientation in one pose


object_pose.py reads recorded right-wrist transforms relative to the device and combines them with
nearby VIO transforms. This gives wrist orientation in the room. It starts each candidate matrix as
the wrist pose and replaces its translation with a nearby object position when available.

The current fallback matters: if no valid object position is within 50 milliseconds, the wrist
translation stays in the exported pose. There is no source column distinguishing that row. The
trajectory CSV remains the direct record of successful stereo object positions.

For the stationary classification, the code assigns the median object position and identity rotation
to every candidate matrix. This is an assigned pose. Position staying in one place cannot rule out
an object rotating about that place.

The detected held interval chooses retained wrist rows. Missing or very short intervals fall back to
the whole window. Grip wander is a repeated summary of object-in-wrist offset spread. A large value
prints a warning and still exports rotations.

The relative matrix is inverse(T_start) @ T_now. Its first row of poses is identity because the
reference is compared with itself. The room matrix preserves room position and wrist directions for
moving objects. Relative translation is expressed in the initial reference axes.


##### The turning angle


The relative rotation is R_start.T @ R_now. The trace is its three diagonal entries added together.
The code calculates angle = arccos((trace - 1) / 2), clips the arccos input to its valid range and
converts radians to degrees.

In the saved pour_02 pose at recording time 7.0033 seconds, the diagonal entries are 0.720211,
-0.111088 and 0.072758. They sum to 0.681881. The resulting angle is about 99.15 degrees, matching
turned_deg in that row.

Zero means the current wrist orientation matches the first retained reference. Pausing at a tipped
orientation preserves that nonzero angle. Returning to the start brings it near zero. The angle is
between 0 and 180 degrees. Accumulated turning is a separate sum over consecutive orientation
changes.


##### The nine matrix checks


The check mode reads saved poses and verifies rotation orthogonality, determinant +1, initial
identity, angle agreement, unit axes, inverse consistency, transform composition, angle invariance
under a fixed change of basis and consistency between room and relative columns. These are numerical
checks on the exported representation. Physical pose accuracy needs independent reference
measurements.


<a id="file-shared"></a>

#### shared.py

This file helps us reuse the numerical calculations.

Open [shared.py](../tools/shared.py).

Input: Arrays supplied by other tools and the run table for label lookup.

Output: Returned angles, point-alignment transforms, cloud extent, labels or carry indices.

turn_degrees converts trace to a shortest rotation angle. kabsch estimates a rigid alignment of
corresponding points using SVD with a determinant correction. width_cm measures a trimmed
coordinate-box diagonal. our_labels reads registry names. carry_stretch selects the first and last
rows beyond a displacement threshold. This module is imported by other tools.


- [`turn_degrees()`](../tools/shared.py#L16) covers source lines 16 to 22. Return the shortest angle represented by a rotation, from 0 to 180 degrees. Add its three diagonal entries to obtain the trace, apply the rotation-angle formula and convert radians to degrees. Clip the arccos input to its valid range.

- [`kabsch()`](../tools/shared.py#L25) covers source lines 25 to 37. Find the rigid rotation and translation best aligning corresponding point arrays a and b. Subtract their centres and use singular-value decomposition to fit a rotation. Correct the determinant if the result would be a reflection, then recover translation.

- [`width_cm()`](../tools/shared.py#L40) covers source lines 40 to 48. Measure the XYZ bounding-box diagonal between the 1st and 99th coordinate percentiles. Inputs are in metres and the returned spread is centimetres. This describes the cloud's extent; it has not been validated as physical object size.

- [`our_labels()`](../tools/shared.py#L51) covers source lines 51 to 54. Read this project's output labels from tools/object_runs.csv.

- [`carry_stretch()`](../tools/shared.py#L62) covers source lines 62 to 73. Return the first and last rows whose reference displacement exceeds the carry threshold. The input contains distances in centimetres. At least two rows must cross the threshold; otherwise return None. The interval can include a later return towards the starting position.

<a id="file-view_frame"></a>

#### view_frame.py

This file helps us define the display directions.

Open [view_frame.py](../tools/view_frame.py).

Input: A raw recording, a reference time and saved trajectories for its command mode.

Output: A fixed rotation into right/forward/up display axes and an optional printed range report.

view_rotation combines a nearby accepted glasses pose with the colour-camera mounting transform. It
projects camera forward onto the horizontal plane and builds perpendicular right/forward/up axes.
smooth applies a Savitzky-Golay filter. run_one reports movement ranges. Missing recordings return a
bare None in one branch, while callers commonly unpack two values; avoid assuming no-recording
rendering always works.


- [`view_rotation()`](../tools/view_frame.py#L38) covers source lines 38 to 80. Return a room-to-display rotation and the time gap to the selected glasses pose. Use the nearest accepted VIO pose within reach seconds of t_s. Combine it with camera mounting calibration, project camera forward onto the floor and build right/forward/up directions. Return an unavailable result when the data cannot define those axes.

- [`smooth()`](../tools/view_frame.py#L83) covers source lines 83 to 96. Smooth each position coordinate with a local quadratic Savitzky-Golay filter. Use an odd window fitting the sample count. This can make a display easier to follow but can also change curves and movement measures.

- [`run_one()`](../tools/view_frame.py#L99) covers source lines 99 to 118. Calculate one trajectory's ranges along the display axes and return them for printing.

- [`main()`](../tools/view_frame.py#L121) covers source lines 121 to 156. Calculate and print coordinate ranges with optional display smoothing.

<a id="file-render_pose"></a>

#### render_pose.py

This file helps us draw the turning and movement.

Open [render_pose.py](../tools/render_pose.py).

Input: Saved pose CSVs, the run table and raw recordings when display axes are requested.

Output: outputs/original/<task>/<recording>/pose.png and optionally outputs/diagnostics/se3_formula.png.

load rebuilds matrix arrays from CSV columns. wearer_frame converts the initial-reference basis into
display axes. render draws angle, rotation-axis components, displacement and selected matrices.
matrix_text formats a matrix. formula draws the pose layout and every column group in the current
CSV schema. main selects labels and layout.


- [`window_of()`](../tools/render_pose.py#L39) covers source lines 39 to 46. Find the recording and processing-window start for an object label.

- [`wearer_frame()`](../tools/render_pose.py#L49) covers source lines 49 to 64. Build a rotation from the pose's initial-reference axes to the display axes. A0 expresses the initial wrist directions in the room. The view rotation then expresses room directions across the wearer, away from them and up. Return None if that display frame is unavailable.

- [`formula()`](../tools/render_pose.py#L67) covers source lines 67 to 136. Draw the pose matrix and all 32 columns grouped by their role in the saved CSV. Show the relative and room matrix groups separately. The first retained pose supplies the relative reference, which can fall back to the window start.

- [`load()`](../tools/render_pose.py#L139) covers source lines 139 to 159. Read pose times, relative matrices, angles and axes, plus the initial room rotation.

- [`matrix_text()`](../tools/render_pose.py#L162) covers source lines 162 to 168. Format one 4 by 4 matrix as four aligned text rows.

- [`render()`](../tools/render_pose.py#L171) covers source lines 171 to 279. Load saved poses, transform their display basis where possible and draw turning, rotation axis, displacement and selected matrix panels.

- [`main()`](../tools/render_pose.py#L282) covers source lines 282 to 316. Draw either the formula illustration or selected object pose figures.

<a id="file-animate_pose"></a>

#### animate_pose.py

This file helps us play the recording beside its estimates.

Open [animate_pose.py](../tools/animate_pose.py).

Input: Raw colour frames, saved trajectory/pose CSVs, the run table and stationary flags.

Output: outputs/original/<task>/<recording>/pose.mp4 or outputs/original/<task>/<recording>/pose_moments*.png.

load matches saved times and converts display axes. settled trims the display interval. equal_limits
sets equal coordinate scales. draw_frame draws route and wrist arrows. animate creates a frame
callback and writes an MP4. still draws selected moments. The displayed clock and saved angle can
have different starting references. Optional smoothing affects displayed positions.


- [`load()`](../tools/animate_pose.py#L57) covers source lines 57 to 121. Load object positions and wrist rotations, then match them by time. Return the recording path, trajectory times, display positions, rotations, angles and display flags. Unless room is requested, use fixed wearer-facing axes. Optional smoothing affects positions only.

- [`draw_frame()`](../tools/animate_pose.py#L124) covers source lines 124 to 149. Draw the current object position, route so far and three wrist-direction arrows.

- [`settled()`](../tools/animate_pose.py#L152) covers source lines 152 to 163. Trim the display interval at both ends when enough samples remain. The saved pose data is unchanged. Short intervals keep their original samples.

- [`draw_empty()`](../tools/animate_pose.py#L166) covers source lines 166 to 173. Draw the empty graph and a message when no pose is being displayed.

- [`equal_limits()`](../tools/animate_pose.py#L176) covers source lines 176 to 182. Give all three graph axes the same scale and leave room for the path and arrows.

- [`animate()`](../tools/animate_pose.py#L190) covers source lines 190 to 255. Set playback times, match them to saved samples, create the image and graph panels and encode each drawn moment with ffmpeg.

- [`step()`](../tools/animate_pose.py#L230) covers source lines 230 to 246. Update the colour frame and either draw the matched saved pose or display the waiting message. This is called once per output video frame.

- [`still()`](../tools/animate_pose.py#L258) covers source lines 258 to 306. Save selected recording moments beside their pose graphs in one picture.

- [`main()`](../tools/animate_pose.py#L309) covers source lines 309 to 356. Read selected run settings and choose video output or still-moment output.

##### The pose video


animate_pose.py loads the saved trajectory and room rotations. Each trajectory time uses its nearest
pose time. A time difference below 0.05 seconds controls whether that sample has a nearby pose for
display. The stationary flag causes a flat median-position path.

view_frame.py uses the camera's facing direction near the window start to define fixed horizontal
display axes. It projects forward onto the floor. Right is perpendicular to forward and up. The path
is shifted to its first position and rotated once into these axes. Wrist directions receive the same
frame conversion. These axes stay fixed during playback.

draw_frame draws the whole displayed route in grey, the travelled portion darker and the current
position as a black dot. Each column of the wrist rotation supplies one coloured direction. The
displayed arrows have a chosen length of 7 cm. For the right hand in these recordings, red is
roughly towards the forearm, green is out of the back of the hand and blue is towards the thumb
side.

Playback reads the raw colour frame nearest each output time. It advances at 30 frames per second. A
0.2-second settling trim can shorten the displayed hold. The caption clock begins at the trimmed
trajectory time, while the angle still uses the original pose reference. Exact comparisons need the
saved time columns. Optional smoothing changes the displayed path and leaves the CSV untouched.


<a id="file-object_model"></a>

#### object_model.py

This file helps us attempt to combine the surface snapshots.

Open [object_model.py](../tools/object_model.py).

Input: Saved cloud archives, trajectory centres and relative pose matrices.

Output: A model NPZ only when its trimmed extent is smaller than the original stack.

load_pose reads relative pose arrays. build matches times and appends centred points multiplied by
relative rotations. This checkout mixes room-coordinate point offsets with initial-wrist-relative
rotation axes, so alignment needs review. main compares spread and conditionally writes a model. A
smaller spread alone does not validate shape.


- [`load_pose()`](../tools/object_model.py#L30) covers source lines 30 to 45. Read relative rotations and translations from a saved pose table. The m columns are measured from the first retained pose. Their translations use the initial reference axes; room_m holds the room-coordinate version.

- [`build()`](../tools/object_model.py#L48) covers source lines 48 to 87. Return the attempted combined cloud and pose arrays or None if required inputs do not match.

- [`main()`](../tools/object_model.py#L90) covers source lines 90 to 129. Build each attempted combined cloud, compare its extent with the original stack and save qualifying models.

##### The two cloud pictures


One snapshot contains many retained locations on the visible surface. Each dot represents one
estimated XYZ location. It can be partial because stereo and masking retain only usable visible
details.

object_model.py attempts to combine snapshots by subtracting each frame's centre and applying its
relative rotation. In this checkout, the centred points use room axes while that rotation uses
initial-wrist axes. These bases need to be made consistent before interpreting the operation as
correct motion removal. The pooled picture should be treated as an alignment diagnostic.

render_object_cloud.py projects the combined points into a side view and counts them in small
hexagons. Higher counts are darker. A dark patch means many projected estimates overlap in that
area. It is not independent evidence that the shape is accurate. The output guide explains the
plot's trimmed bounding-box width.


<a id="file-render_object_cloud"></a>

#### render_object_cloud.py

This file helps us draw surfaces and the path separately.

Open [render_object_cloud.py](../tools/render_object_cloud.py).

Input: Saved clouds, trajectories, poses and the model builder; raw recordings for the usual display
frame.

Output: outputs/original/<task>/<recording>/cloud.png.

frame_to_show picks the snapshot with most retained points. render calls object_model.build
directly, centres the surface views and draws four panels: one snapshot, pooled density, path from
above and height over time. The pooled panel uses dark hexagons for high projected point counts.
main limits default results to project labels.


- [`window_of()`](../tools/render_object_cloud.py#L43) covers source lines 43 to 48. Find the recording and window start associated with this output label.

- [`frame_to_show()`](../tools/render_object_cloud.py#L51) covers source lines 51 to 56. Choose the successful frame containing the most surface points for the snapshot panel.

- [`render()`](../tools/render_object_cloud.py#L59) covers source lines 59 to 183. Save the four-panel figure and return the measurements printed in the report.

- [`main()`](../tools/render_object_cloud.py#L186) covers source lines 186 to 222. Choose labels and output layout, render each figure and print its measured values.

<a id="file-object_head_motion"></a>

#### object_head_motion.py

This file helps us measure glasses movement.

Open [object_head_motion.py](../tools/object_head_motion.py).

Input: Raw accepted VIO poses and configured windows.

Output: outputs/summaries/object_head_motion.csv.

vrs_for locates recordings for labels including the extra bowl. head_motion extracts device-origin
positions during a window and measures start-to-end and accumulated travel in centimetres. main
writes the per-run table. This supplies optional context for object_summary.


- [`vrs_for()`](../tools/object_head_motion.py#L31) covers source lines 31 to 38. Find the raw recording for a result label, trying shorter prefixes for additional objects.

- [`head_motion()`](../tools/object_head_motion.py#L41) covers source lines 41 to 70. Calculate start-to-end and accumulated glasses travel within one time window.

- [`main()`](../tools/object_head_motion.py#L74) covers source lines 74 to 101. Find each recording, measure the glasses during the registry window and write its summary row.

<a id="file-object_summary"></a>

#### object_summary.py

This file helps us summarise position results.

Open [object_summary.py](../tools/object_summary.py).

Input: Saved trajectory CSVs and optional object_head_motion.csv.

Output: outputs/summaries/object_summary.csv and outputs/summaries/object_summary.png.

measures reads device/world positions and surface-point counts. Its nested reduce calculates net
displacement, summed path length and box diagonal. main adds optional head measures, groups tasks
and writes a table/figure. Additional objects are excluded from take comparisons using the label
naming convention.


- [`measures()`](../tools/object_summary.py#L34) covers source lines 34 to 61. Calculate saved-frame counts, surface-point counts and movement measures for one trajectory.

- [`reduce()`](../tools/object_summary.py#L43) covers source lines 43 to 52. Calculate net displacement, accumulated path length and bounding-box diagonal for a series of XYZ positions.

- [`main()`](../tools/object_summary.py#L65) covers source lines 65 to 167. Read saved result families, add optional head-motion values and write the comparison table and figure.

<a id="file-repeatability"></a>

#### repeatability.py

This file helps us compare the three takes.

Open [repeatability.py](../tools/repeatability.py).

Input: Saved trajectories, poses, run settings and optional hand-shape intervals.

Output: outputs/summaries/repeatability.csv, repeatability_phase.csv or repeatability.png.

measures applies optional phase selection and calculates movement/turning measures. grips reads
hand-shape intervals. window_alignment reports where windows start within them. task_values groups
takes. draw compares full and phase windows. main reports percentage spreads. Nearest-pose lookups
here have no distance-in-time bound. Carry turning uses its own full-pose interval.


- [`measures()`](../tools/repeatability.py#L30) covers source lines 30 to 87. Calculate position and turning measures for one demonstration. Phase limits select trajectory samples and their nearest poses. Carry turning is calculated separately from the full pose file.

- [`grips()`](../tools/repeatability.py#L90) covers source lines 90 to 99. Read hand-shape hold start times and durations from grasp_intervals.csv.

- [`window_alignment()`](../tools/repeatability.py#L102) covers source lines 102 to 119. Express each processing-window start as a percentage of its estimated hand-shape hold.

- [`task_values()`](../tools/repeatability.py#L122) covers source lines 122 to 134. Collect the requested movement measure for each selected take, grouped by task.

- [`draw()`](../tools/repeatability.py#L137) covers source lines 137 to 180. Plot the takes using full windows beside the phase-selected comparison. Nearby dots indicate similar measures. Differences can reflect action variation, window selection and measurement error.

- [`main()`](../tools/repeatability.py#L183) covers source lines 183 to 251. Choose full-window, phase or figure mode and report the spread of measures across takes.

##### Movement reports


Net displacement is the straight distance from the first position to the last. Path length adds
distances between consecutive positions. Bounding-box diagonal measures the spatial extent. Height
range is the difference between the largest and smallest vertical coordinate. All can be affected by
measurement noise and missing samples.

object_summary.py compares device-coordinate and room-coordinate movement and includes optional
head-motion results. repeatability.py compares the three takes of each task using spread = (maximum
- minimum) / abs(mean) × 100. Similar actions can still be physically different, so this is
repeatability of demonstrations and estimates together.

The phase option selects a fraction of the hand-shape hold for trajectory-based measures. Carry
turning is computed from its own interval in the full pose file. Some pose matching in this report
has no maximum time-gap check. Treat the precise interval and matching choices as part of
interpreting its numbers.


<a id="file-check_room_frame"></a>

#### check_room_frame.py

This file helps us inspect the stationary bowl.

Open [check_room_frame.py](../tools/check_room_frame.py).

Input: The bowl trajectory/clouds and raw glasses poses.

Output: A printed scatter report and optional outputs/diagnostics/room_frame_bowl.png.

main compares device and room estimates around their own median positions. It also correlates
residual spread with glasses movement and tries local surface alignment between neighbouring frames.
draw shows equal-scale top views. The measured scatter is an internal stability measure with no
independent absolute-position reference in this calculation.


- [`correlation()`](../tools/check_room_frame.py#L35) covers source lines 35 to 37. Subtract each series mean and divide their dot product by the product of their lengths to obtain Pearson correlation. Zero variation makes this expression undefined.

- [`draw()`](../tools/check_room_frame.py#L40) covers source lines 40 to 71. Draw the bowl estimates from above using the same scale before and after conversion.

- [`name_of()`](../tools/check_room_frame.py#L74) covers source lines 74 to 75. Choose the display title for the device-coordinate or room-coordinate panel.

- [`main()`](../tools/check_room_frame.py#L78) covers source lines 78 to 164. Read the stationary-object data, calculate scatter and optional alignment diagnostics and draw the comparison when requested.

##### The stationary bowl check


check_room_frame.py compares the same 451 successful bowl positions before and after room
conversion. It finds the median XYZ position, calculates every sample's 3D distance from it and
takes the median distance. In the saved data, this is about 6.96 cm in device coordinates and 1.47
cm in room coordinates.

Those values describe scatter around each estimate group's own centre. The graph shows top views on
the same scale. A fixed bias can remain, so this internal check does not establish absolute position
accuracy. The assigned fixed bowl pose is separate from the original noisy trajectory used for this
check.


<a id="file-export_video"></a>

#### export_video.py

This file helps us export ordinary colour footage.

Open [export_video.py](../tools/export_video.py).

Input: Raw colour video from selected VRS files.

Output: outputs/original/<task>/<recording>/recording.mp4 with a visible elapsed timestamp.

annotate draws timestamp text. export reads frames in index order, optionally resizes them and sends
raw RGB bytes to ffmpeg. main selects the default twelve takes or requested names. The output frame
rate is estimated from the source count and time span. This export contains colour footage, separate
from the pose-video renderer.


- [`annotate()`](../tools/export_video.py#L39) covers source lines 39 to 52. Draw the elapsed recording time on a dark background in the top-left corner.

- [`export()`](../tools/export_video.py#L55) covers source lines 55 to 99. Export one colour stream as an MP4 and return the output size in bytes.

- [`main()`](../tools/export_video.py#L102) covers source lines 102 to 134. Choose recordings and export size/quality, locate ffmpeg and write each requested colour MP4.

<a id="file-export_ply"></a>

#### export_ply.py

This file helps us open the surface points in a 3D viewer.

Open [export_ply.py](../tools/export_ply.py).

Input: Saved object cloud NPZ archives.

Output: outputs/original/<task>/<recording>/cloud_world.ply.

write_ply writes the ASCII XYZ header and point rows. main stacks all successful frame groups before
calling it. Frame identity and grouping remain available in the original NPZ, while this PLY is one
combined list of surface points.


- [`write_ply()`](../tools/export_ply.py#L22) covers source lines 22 to 30. Write XYZ points as an ASCII PLY with no mesh faces or colour attributes.

- [`main()`](../tools/export_ply.py#L33) covers source lines 33 to 57. Choose saved archives, stack each archive's frame groups and export their XYZ coordinates.

### Configuration files

These files store choices and supporting settings used by the tools.

<a id="config-object_runs"></a>

[object_runs.csv](../tools/object_runs.csv) stores the recording, optional output label, window and
prompt for each object run. A blank label uses the recording name. The prompt coordinates are
colour-image column and row. The prompt time is measured from the first colour frame.

<a id="config-video_links"></a>

[video_links.csv](../tools/video_links.csv) stores existing fallback video links for the inventory
generator. Local exported videos take precedence when they exist.

[requirements.txt](../requirements.txt) pins the Python environment packages. Its comments explain
each package family. Some commands also need the separate system ffmpeg executable.

[.gitignore](../.gitignore) specifies patterns Git ignores for untracked files. It keeps raw
recordings and rebuildable intermediates out of routine additions.


## Part 4: Read the final outputs

We will use pour_02 for the filenames. Replace it with another label when inspecting another run.

### The trajectory answers where the object went

outputs/original/pouring/pour_02/trajectory.csv contains one row for each successful requested position
sample. time_s identifies its requested recording time. n_points tells how many retained surface
locations supplied the average. device_x, device_y and device_z are relative to the glasses.
world_x, world_y and world_z express that average in the recording's room frame. Coordinates are in
metres.

The route in the final video comes from these successive saved positions. A missing measurement
leaves a gap in the saved times. A line connecting available samples can cross that gap.

### The cloud archive preserves the surface measurements

outputs/original/pouring/pour_02/clouds.npz stores one XYZ array per successful surface group. Each dot comes
from a usable stereo pixel whose recovered location survived the mask and distance checks. Its
coordinates are in metres. A single group describes visible recovered surface at one moment.

The frame_ keys number successful groups consecutively. The trajectory's frame column retains
requested processing indices. Match the ordered cloud groups to the successful trajectory rows.
After a failure, the two counters can differ.

### The pose table combines position and wrist orientation

outputs/original/pouring/pour_02/pose.csv stores pose times, turned_deg, rotation-axis entries, grip wander
and the two matrix groups. room_m describes the assigned pose in room coordinates. m describes
change relative to the first retained pose. Their final matrix column gives position or relative
displacement in metres.

The rotation blocks originate from the wrist for moving objects. Using their change for the object
assumes a steady grip. We have not measured the fixed orientation offset between wrist and object
axes.

The first relative pose is identity because the reference is compared with itself. A zero turning
angle means the current orientation matches that reference. Holding still at a tipped orientation
keeps a nonzero angle. Returning to the reference returns the angle near zero.

In this checkout, the pose builder retains wrist translation when no object position is close enough
in time. It assigns a median position and identity rotation to objects classified as stationary.
These are implementation rules to identify when interpreting a pose file.

### The pose video puts the saved estimates beside the action

outputs/original/pouring/pour_02/pose.mp4 shows the raw colour view and the renderer's graph. The black dot is the
selected object position. The dark route shows the displayed positions reached so far. The grey
route gives background context. The red, green and blue arrows are the wrist's three directions
placed at the object position.

The graph's outer display axes remain fixed. The arrows move inside them. Read the caption to check
the display frame. The usual axes are across the wearer, away from them and up. All graph distances
are in centimetres.

The video can use smoothing and a short settling trim. Its displayed elapsed clock and the angle's
reference can have different start times. Compare saved time columns when checking an exact moment.

### The still figures show different views of the same results

outputs/original/pouring/pour_02/pose.png shows turning, rotation-axis direction, displacement and matrices.
The axis curve describes the relative turn direction and can be unstable where the angle formula has
no well-defined axis.

outputs/original/pouring/pour_02/pose_moments.png shows selected recording moments beside pose drawings. A
non-default number of moments can appear in the filename.

outputs/original/pouring/pour_02/cloud.png shows a surface snapshot, an attempted combined cloud, a top-view
path and height over time. In the combined-cloud panel, darker hexagons contain more projected
points. The width describes that reconstructed cloud's spread. The current alignment needs review
before treating it as the object's physical dimensions.

### The reports describe behaviour that still needs interpretation

object_summary.csv summarises saved position results. repeatability.csv compares measures between
takes. object_head_motion.csv supplies glasses movement. touch_release.csv records estimated held
intervals. grasp_intervals.csv records the earlier hand-shape proposals.

room_frame_bowl.png compares a stationary bowl's calculated positions before and after room
conversion. In the current saved results, the median distance from each group's own median falls
from about 6.96 cm to 1.47 cm. This describes scatter around a calculated centre. It has no
independent absolute-position reference.

The pose checks establish consistency among saved matrices and angles. Physical tracking accuracy
requires comparison with independently known positions and orientations. The worked example below
shows how to read one saved moment without introducing a new accuracy claim.




### One saved pouring moment from input table to angle

This example reads existing CSVs. It does not rerun the recording or invent a measurement. The
trajectory and pose both have a sample at recording time 7.0033 seconds. The trajectory calls it
frame 187 and the pose calls it frame 186. This is a concrete example of why the frame counters
should be matched by time.

At this time the trajectory reports 1088 retained surface points. Their representative device
position is [0.39961, -0.02695, 0.33127] metres. Its room position is [0.21618, 0.13494, -0.40592]
metres. These are saved positions after the point-selection and coordinate-conversion calculations.
The original individual disparity values are not stored in these CSV columns.

The first retained pose time is 2.5366 seconds. Its room rotation R_start is:

    -0.917743  0.366695  0.152588
    -0.332885 -0.919719  0.208099
     0.216647  0.140187  0.966132

The room rotation R_now at 7.0033 seconds is:

    -0.385510  0.323288 -0.864215
    -0.782562  0.381668  0.491861
     0.488855  0.865919  0.105856

The saved relative rotation, calculated from R_start.T @ R_now before export rounding, is:

     0.720211 -0.236148  0.652327
     0.646903 -0.111088 -0.754437
     0.250625  0.965346  0.072758

The three diagonal values sum to 0.681881. arccos((trace - 1) / 2), converted to degrees, gives
about 99.15 degrees. The saved turned_deg is 99.15 degrees. since_touch_s is 4.4667 seconds because
the pose reference is earlier than the processing time.

The room position appears in the room_m position column. The m position column is displacement
expressed in the initial reference axes. These two position columns answer different coordinate
questions. The wrist supplied the rotation blocks.


### The route through a code meeting

We follow one result back through the files that produced it.

1. Open the pouring pose video and identify the dot, line and wrist arrows.
2. Show the `pour_02` row in the run table.
3. Follow `run_all_objects.py` into the notebook.
4. Explain masks, stereo depth, XYZ points, averaging and room conversion in notebook order.
5. Open the saved trajectory to show where those positions are stored.
6. Follow `touch_release.py` and `object_pose.py` to the pose table and turning angle.
7. Open `animate_pose.py` to connect saved values to the graph.
8. Use the other feature sections for cloud views, reports and export questions.

For each block, explain its input, calculation, output and assumption. The [status guide](status.md)
records known limitations and what has been validated.

## Shared output locations

This helper puts each result in the right task and recording folder.

[project_paths.py](../tools/project_paths.py) defines the output layout used by the
notebook and reporting tools. `run_dir` selects the approach, task and recording.
For an additional tracked object it adds a child folder, such as `objects/bowl`.
`artifact` appends a short filename, such as `pose.csv`, and creates its folder.
`saved_labels` selects configured runs whose requested file exists. `label_for`
connects an existing file back to the run table.

The [output guide](deliverables.md#find-one-recordings-results) shows the complete
folder structure. Both approaches export a `pose.csv`. Their columns are explained
in that guide and the [fixed-grasp guide](fixed-grasp.md). The original camera
measurements remain in `trajectory.csv` alongside the pose.
