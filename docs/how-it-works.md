# How a recording becomes an object path

[Start here](../README.md) | [Read the outputs](deliverables.md) | [Run it](running.md)

For each feature's file sequence and the code behind it, read the
[code walkthrough](code-walkthrough.md).

We will follow one example: a jug lifted, tipped over a bowl and carried elsewhere.
The main notebook finds the jug's position repeatedly. Separate tools read the
wrist's orientation and put the two estimates together for the pose video.

## 1. Read the channels inside the recording

Project Aria Tools opens the `.vrs` file. The code asks it for the colour camera,
the two front cameras, hand tracking and VIO. A stream is one of these channels
saved over time. Camera streams supply video frames. Hand tracking supplies joint
positions and wrist poses. VIO supplies where the glasses are and which way they face.

The hand dots seen in the Aria viewer are drawn from Meta's recorded landmarks.
Our object pipeline reads the measurements rather than detecting those dots in an image.

Times in the saved object files are measured in seconds from the recording's
first colour frame. Different streams have their own sample times, so the code
selects nearby measurements when combining them.

## 2. Choose the part containing the action

A window is a start time and a duration inside the recording. We process that
part rather than every frame in the full clip. The chosen settings are saved in
`tools/object_runs.csv`.

The initial proposal comes from the hand landmarks. An open hand usually has a
different shape from a hand curled around the jug. The code centres the 21 joint
positions, measures their spread in three directions and divides the smallest
spread by the total. This gives a hand-shape score. It smooths the score over
nine samples, finds two levels and marks sustained periods above the threshold.

In the hand-shape plot, blue is the score, red is the separating threshold and
green marks proposed holding periods. These periods are clues about when the
action happens. A closed hand can exist without an object, so we inspect the video too.

`auto_window.py --action` proposes a window beginning 1.5 seconds before the
detected hold and ending 1.5 seconds after it, within the recording's bounds.
Later, once object positions exist, a separate calculation estimates touch and release.

## 3. Tell SAM 2 which object to follow

We select one clear video frame and one pixel inside the jug. The prompt helper
tries candidate pixels and shows the resulting outlines. A person checks the
picture and records the selected time and pixel coordinates in the run table.

SAM 2 uses that hint to label the jug's pixels. That set of pixels is the mask.
The notebook follows it forwards from the prompt. It also runs on reversed frames
to cover the earlier part of the window. The result is one mask per colour frame.

The notebook compares mask area with frames near the prompt. A large change raises
a warning for inspection. We also look at the outlines themselves because an area
check can miss a switch from a spoon to its bowl.

## 4. Calculate how far away visible details are

The two front cameras see the same jug from slightly different places. A visible
detail, such as a label edge, therefore appears at different image positions.
The code first warps the two fisheye images into a shared camera view so it can
search along corresponding rows. This preparation is called rectification.

OpenCV StereoSGBM compares small image patches and estimates their horizontal
shift. The shift is called disparity. The code divides SGBM's returned numbers by
16 to express the shift in pixels, then calculates:

```text
Z = f × B / d
```

| Symbol | Meaning | Where this code obtains it |
| --- | --- | --- |
| `Z` | Distance forward from the rectified camera, in metres. | Calculated with this formula. |
| `f` | Focal length of the rectified view, in pixels. | The notebook uses the left camera's focal length read through Meta's calibration API. |
| `B` | Gap between the two camera centres, in metres. | Calculated from their mounting transforms in the recording's calibration. |
| `d` | Horizontal image shift, in pixels. | Estimated by StereoSGBM from the two rectified images. |

The saved notebook reports about 246.7 pixels for `f` and 0.1423 metres for `B`.
For illustration, a disparity of 59 pixels would give about 0.595 metres forward.
The 59-pixel value here explains the calculation; it is not a saved measurement
of a particular jug detail. Each usable pixel gets its own disparity in the real run.

Calibration is supplied with the recording and read using
`provider.get_device_calibration()`. It describes camera projection and mounting.
The notebook uses it to build the rectified view and to convert between cameras.

## 5. Give each usable detail a 3D location

A video frame is a grid of pixels. A pixel's column `u` counts across the image
and its row `v` counts down. Depth supplies how far forward its visible detail is.
Combining the image address with depth gives a location beside, above or below
and in front of the camera:

```text
X = (u - cx) × Z / f
Y = (v - cy) × Z / f
```

`cx` and `cy` are the image centre coordinates supplied by the rectified camera
calibration. Together, `X`, `Y` and `Z` describe one estimated location on a visible
surface. All three are in metres. This calculation is called back projection.

The code uses the camera mounting transforms to express the location relative to
the glasses. It also projects it into the colour camera so it can ask whether the
location lands inside the jug's mask. This connects the front-camera depth with
the colour-video outline.

## 6. Average the retained jug locations

The code keeps positive disparities with depth below 2 metres. Once it has a
previous object position, it searches within 25 cm of that position. It keeps
points that project inside the colour mask and rejects points more than 25 cm
from the current group’s median location.

It averages the retained X values, Y values and Z values. That gives one
representative object position for this video frame. If no usable group remains,
the trajectory file has no row for that frame.

This position describes the visible surface points that survived the checks.
As the jug turns, different parts can be visible and their average can shift.
We have not established that this average tracks one fixed physical point on the jug.

## 7. Account for the movement of the glasses

If the jug stays on the table while you turn your head, its position relative to
the glasses changes. To describe it in the room, the notebook reads the recorded
VIO pose through Project Aria Tools and combines its body-IMU and device transforms.
It uses the nearest accepted VIO sample for each processed frame.

```text
p_room = R × p_glasses + t
```

`p_glasses` is the averaged position from the previous step. `R` describes which
way the glasses face in the room. `t` describes where the glasses are relative to
the recording's coordinate origin at that time. The formula expresses the same
estimated object location in room coordinates.

The room frame belongs to that recording. Another take starts its own frame.
We can compare distances and turning amounts between takes, but their raw room
coordinates have not been registered to the same physical room origin.

## 8. Repeat to obtain the trajectory

Pause the video, calculate one position and write it down. Move forward by one
frame and repeat. The notebook requests frames at 30 times per second throughout
the chosen window. The ordered successful positions form the trajectory.

The pose-video renderer reads these saved positions and draws the route up to
the current playback time. This is how the growing line is produced. Missing
measurements leave gaps in the saved times; a connecting line can span such a gap.

## 9. Estimate touch, release and wrist orientation

The touch tool asks whether the object's calculated location stays roughly fixed
relative to the wrist over a short period. It also checks closeness to the hand
or movement of the object to reduce the chance of mistaking a nearby still hand
for a grip. The thresholds are rules used for these recordings and need visual checking.

Meta supplies the wrist pose relative to the glasses. The pose tool combines it
with VIO to express the wrist orientation in the room. Under a steady grip, we
use changes in that wrist orientation as an estimate of the object's turning.

We have not measured the fixed alignment between wrist axes and the jug's own
axes. The coloured arrows therefore describe the wrist. For the right hand in
these recordings, red points roughly towards the forearm, green out of the back
of the hand and blue towards the thumb side. They are drawn at the object position.

## 10. Compare the current orientation with the start

`R_start` is the first retained wrist orientation in room coordinates. `R_now`
is a later one in that same frame. The code calculates:

```text
R_relative = transpose(R_start) × R_now
trace = R_relative[0,0] + R_relative[1,1] + R_relative[2,2]
angle = arccos((trace - 1) / 2)
```

Transpose swaps rows and columns. For a rotation it undoes the starting
orientation, leaving the change from start to now. The trace adds the three
entries running from the top-left of that 3 by 3 matrix to the bottom-right.
The code limits the arccos input to its valid range and converts the answer to degrees.
It saves the result as `turned_deg`.

For example, `pour_02` saves this relative rotation at recording time 7.0033 seconds:

```text
 0.720211  -0.236148   0.652327
 0.646903  -0.111088  -0.754437
 0.250625   0.965346   0.072758
```

The diagonal entries are 0.720211, -0.111088 and 0.072758. Their sum is
0.681881. Substituting that trace gives a turning angle of about 99.15 degrees,
which is the value saved beside the matrix. These numbers come from the saved
pose file. They describe the wrist's change from the reference time.

Zero means the current orientation matches the reference. The first relative
rotation is identity because we compare the start with itself. The room rotation
still retains the wrist's initial orientation for moving objects. Returning to
the starting orientation returns the angle near zero. Holding at 60 degrees keeps
it near 60. This angle runs from 0 to 180 degrees and describes orientation change.

## 11. Save the pose and draw the video

A pose combines position and orientation in one 4 by 4 matrix:

```text
    [ r00 r01 r02 tx ]
T = [ r10 r11 r12 ty ]
    [ r20 r21 r22 tz ]
    [   0   0   0  1 ]
```

The top-left nine entries describe three directions. The last column gives
position. The pose file stores both a room version and a version measured from
its first retained pose. Read [the output guide](deliverables.md) before using
these columns: this checkout has fallback and stationary-object rules that need care.

The renderer chooses saved positions and orientations near each playback time.
The outer graph axes stay fixed during that run. Its usual display is turned
once to show across the wearer's body, away from them and up. The wrist arrows
turn inside those axes. The renderer can also smooth the position line for display.

## Follow the calculation in the code

| Part to open | What to look for |
| --- | --- |
| `tools/object_runs.csv` | The recording, label, window and prompt time/pixel. |
| `tools/grasp_intervals.py`, `tools/auto_window.py` | Hand-shape score and proposed action window. |
| Notebook settings and SAM cells | Frame extraction, prompt and forward/backward masks. |
| Notebook calibration and stereo cells | Camera transforms, rectification, disparity and XYZ calculation. |
| Notebook tracking loop and save cells | Mask selection, filters, averaging, VIO conversion and trajectory export. |
| `tools/touch_release.py` | How the estimated held interval is chosen. |
| `tools/object_pose.py`, `tools/shared.py` | Wrist/VIO composition, relative pose and turning angle. |
| `tools/animate_pose.py`, `tools/view_frame.py` | Playback matching, line, arrows and display axes. |
| `tools/object_model.py`, `tools/render_object_cloud.py` | Attempted combination of clouds and the four-panel picture. |

For each part, ask: what goes in, what is calculated, what comes out and what
assumption connects the result to the physical object? That is enough structure
to explain the implementation without walking through every line during a meeting.
