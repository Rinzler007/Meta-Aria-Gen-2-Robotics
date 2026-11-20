# What we can say about the current results

[Start here](../README.md) | [How it works](how-it-works.md) | [Read the outputs](deliverables.md)

The baseline result checks below describe the saved position and pose files
on `main`. They were recorded on 7 November 2026. This branch also adds the
fixed wrist-to-object comparison described below.
The documentation and inspection tools were reviewed again on 11 November 2026.

The project produces estimated paths from stereo and wrist-based turning from
the recorded hand tracker. It is an experimental pipeline. We can inspect its
behaviour and check its matrix arithmetic. Physical object-pose accuracy remains
unmeasured against an independent position and angle reference.

## Output organization

Results are grouped by approach, task and recording.

The original pipeline and fixed-grasp comparison have separate folders under
`outputs`. Each recording keeps its pose CSV, videos and other available results
together. The original trajectory CSVs are retained because they also contain
camera positions outside the pose interval. The
[output guide](deliverables.md#find-one-recordings-results) shows the folder tree.

The folder change preserves the recorded measurements and existing result values.
The notebook and tools share their location rules through `tools/project_paths.py`.
This organization does not resolve the rotation accuracy questions below.

## Fixed wrist-to-object comparison

The [comparison guide](fixed-grasp.md) describes this branch's right-hand can
and pouring experiments. Both match the initial camera position to the wrist
reference time and compare the camera path with a fixed wrist-to-object prediction.
The source poses, both angle measures and matching timestamps are retained.

The return-to-start rotation remains unresolved. The wrist-derived full turn
ends around 35 degrees for the can and 17 degrees for the jug. The initial
object axes are chosen references, not measured object-specific axes. These
results are experimental and do not establish physical object-pose accuracy.

## What the saved counts mean

| Saved result | Meaning |
| --- | --- |
| Twelve selected recordings | Three takes each of pouring, scooping, picking and gripping. |
| Thirteen object runs | Those twelve plus the stationary bowl in `scoop_01`. |
| 4,826 trajectory rows | Processed video frames with a saved object position. |
| 3,697 pose rows | Retained wrist-time samples with a pose written by the current rules. |
| Nine pose checks passing | The saved matrices and angle calculations agree to their stored precision. |

These counts were read from the current files. They can change after a rerun.
In particular, the pose-row count includes assigned stationary poses and wrist
position fallbacks described below.

## What the stationary bowl tells us

The red bowl stays on the table while the glasses move. The pipeline calculates
its position in 451 video frames, covering about 15 seconds. If every estimate
agreed, all 451 positions would land at one place.

To summarise the spread, the code takes the median X, Y and Z coordinates as a
central position. It measures each estimate's 3D distance from that position,
sorts the 451 distances and takes the middle one, number 226.

| Coordinates used | Middle distance from the calculated central position |
| --- | --- |
| Relative to the glasses | 6.96 cm |
| After conversion into the room | 1.47 cm |

The room conversion makes the positions group more closely. The graph shows
top views of those same estimates, centred separately and drawn at the same
scale. The quoted distances use all three coordinates.

The full XYZ bounding-box diagonal falls from 33.2 cm to 14.9 cm. This is the
extent of the estimates, rather than distance travelled along a path. The
1.47 cm value measures scatter around the pipeline's own median. A fixed bias
could remain, so it cannot establish absolute position error. A carried object
also changes visibility and has no equivalent independent check in these recordings.

`check_room_frame.py` can regenerate the diagnostic with the raw recording.
The source also compares remaining scatter with glasses movement. Such a
correlation can suggest an issue worth investigating, but it does not identify
its cause by itself.

## Implementation limitations confirmed in this checkout

### Pose positions can fall back to the wrist

The pose builder starts with each wrist transform and replaces its position
only when a stereo object position is within 50 milliseconds. If none is close
enough, the wrist position remains. The file has no source flag distinguishing it.

Comparing saved pose times with trajectory times found 114 such rows: 56 in
`scoop_02`, 53 in `grip_03b` and 5 in `grip_02`. This follows the production code's
fallback path. A downstream calculation can therefore treat a wrist position as
an object position. The trajectory CSV remains the place to inspect successful
camera-derived object positions.

### Stationary-object orientation is assigned

When the trimmed position span is below 10 cm, the pose builder treats the
object as stationary, fixes its position at the median and assigns identity
rotation. This produces a stable pose by construction. Position staying in one
place alone cannot establish that an object did not turn about that place.

### The frame counters differ

Trajectory `frame` counts requested video frames. Pose `frame` counts wrist
samples. Match these files using their times and a stated tolerance. The output guide
also explains the different numbering inside the cloud archive.

### The combined cloud needs an alignment review

The cloud builder subtracts room-coordinate object centres from room-coordinate
points, then applies the relative rotation from the pose file. That rotation
is expressed relative to the initial wrist axes. These are different bases.
The point offsets and rotation need to use consistent coordinates before that
operation can be interpreted as undoing the object's orientation.

The resulting picture is useful for inspecting the attempted combination.
Its width has yet to be validated as the object's physical size. Keeping a
model because it is narrower than the original moving stack also cannot
establish that its shape is right. Transparent surfaces, changing visible
patches and outline errors are additional possible sources of spread.

### The displayed clock has a different start

The pose video waits 0.2 seconds at each end of a sufficiently long detected
hold. Its caption clock begins at the trimmed trajectory time. The angle still
uses the pose file's first row as its reference. Compare the saved times when
checking an exact video moment against the angle graph.

### Reruns depend on the environment and cache

The batch runner expects Jupyter under `~/projectaria_gen2_python_env/bin/`.
An environment at another path needs a runner change or direct notebook use.
The notebook cache tag uses the label and tenths-of-a-second start, duration
and prompt time. It omits the prompt pixel, model and depth settings. Changing
these can reuse stale intermediates unless the affected cache is rebuilt.

## What needs visual checking

An outline can switch to the bowl or cereal while keeping a plausible area.
Inspect frames across the whole window. Transparent jugs can give poor stereo
matches. Thin spoons can provide only a few usable points. The visible-surface
average can move even when a fixed physical point on the object stays still.

Touch and release are estimated using thresholds. Check them against the video.
A small object-in-wrist spread is evidence compatible with a steady grip, but
the code's assumptions still need testing. This checkout prints a warning for
large grip wander; it continues writing rotations.

## What the three takes tell us

`repeatability.csv` reports differences in duration, displacement, path length,
bounding-box diagonal, height range and turning measures. For example, its
grip bounding-box spread is about 4 percent. That describes agreement among
three recorded actions. The wearer can perform those actions differently, so
agreement alone does not measure tracking accuracy.

Selecting the same fraction of each estimated hold makes the comparison more
consistent. It remains a comparison of demonstrations and processing choices.
The code also computes carry turning over its own detected carry interval, so
phase selection does not give every reported measure an identical time interval.

## Possible next steps to discuss

For the code meeting, first agree on the objective: estimating an object's path
and estimating its turning under a steady-grip assumption. Then decide which
implementation issues above to repair and which evidence is needed for the claims.

My suggestion is a short controlled recording of one opaque object at known
positions and angles, with pauses and a return to the starting orientation.
The pauses show whether the estimates settle. An independent position and angle
reference lets us measure how close they are. Returning near zero checks return
behaviour; an angle guide or another reference is needed to check angle accuracy.

A separate 3D scan could support a future method that matches a known object
shape to camera observations. That requires adding a matching method and
testing it. A scan would supply reference geometry. It would not by itself
provide the object's true pose throughout the recording. Treat this as a
proposal for discussion with Dasharadhan and the professors.
