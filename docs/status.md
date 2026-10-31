# Where this project stands

*Start with [the README](../README.md). For how the pipeline works, read `docs/how-it-works.md`.*

What works, how good it is, what is still open and what we tried that failed.

## What we were asked for

Dasharadhan set the scope and it is narrow on purpose:

> What we need is the trajectory the object goes through while the user moves it around
> and the point cloud corresponding to the objects.

Two things per recording. Everything runs offline on saved files, so real time performance
is a question for a later phase.

## What works today

| | |
| --- | --- |
| Object path in room coordinates | 12 of 12 recordings |
| Object point cloud | 12 of 12 recordings |
| Hand path in room coordinates | 12 of 12 recordings |
| SE(3) pose while an object is carried | 12 of 12 recordings |
| One 3D model of the object built from many views | 13 of 13 windows |
| Choosing the window automatically | Working |
| Spotting when the hand touches the object | 67.2% agreement on somebody else's recording |
| Choosing which object to track | Right in 10 of 13 |

There are twelve recordings, made on 8 October. Four tasks with three takes each: pouring
from a jug, scooping with a spoon, picking up a tin and gripping a spoon three ways.
Thirteen objects get tracked, because `scoop_01` carries a second one. Each window runs
from 87 to 324 frames, covering one demonstration from grasp to release.

The pipeline produced both deliverables for every recording while holding on to its object.

## The flaw that review caught and what fixed it

This is written down because it was the most serious thing wrong with the project and
because somebody outside it found it.

**What was wrong.** The pose was stored measured from the window's first frame only. That
makes the first frame the identity matrix by construction, so every recording claimed to
start with the object perfectly square to the room. The turning after that was real. The
orientation it started from was thrown away.

**Why that matters.** A robot told a jug turned 94 degrees still has to be told which way
the jug was pointing when the pouring began. Without it, the instruction is unusable. It
also made two takes of one task impossible to compare, since both were written from their
own separate starting points while both read as the identity.

**How much was being discarded.** This is measurable, because the room frame data was there
all along. Here is how far apart the three takes of each task really begin.

| Task | How far apart the three takes actually start |
| --- | --- |
| Scooping | 113.9 degrees |
| Picking | 85.3 degrees |
| Gripping | 70.5 degrees |
| Pouring | 23.1 degrees |

Every one of those was being written as zero.

**The fix.** `tools/object_pose.py` now writes both. The `room_m` columns are the pose as it
stands in the room, keeping the starting orientation. The `m` columns are the old relative
block, which is still the right thing to read for "how far has it turned since". A ninth
property was added to `tools/object_pose.py --check`, confirming that measuring the room
block from its own first frame reproduces the relative block, which holds to 1.8e-06 across
all 3,035 frames.

**One thing it explained.** The repeatability numbers below were looser than they should
have been partly for this reason. Three takes of scooping that begin 113.9 degrees apart,
every one recorded as the identity, cannot agree about rotation.

## How good the numbers are

| | |
| --- | --- |
| Frames with a 3D position | 2,909 |
| Points recovered per object | 63,889 to 555,816 |
| Position error, measured on a still object | 0.69 cm typical |
| Depth, against Meta's depth ground truth | 3.46 cm median over 53,842 points |
| Hand movement, room against glasses | 1.41 times, range 1.26 to 1.78 |
| SE(3) pose, every property verified | 3,035 frames |
| The wrist rotation assumption, against motion capture | 0.26 degrees median, 1,661 frames |
| Object model width, on a 25 to 77 cm range of real sizes | 14 to 24 cm, jugs 47 to 52 |

### Where the error bar comes from

One of the recordings contains a bowl that nobody touches. It should measure zero movement,
so every centimetre it appears to travel is our error, laid bare.

Through the glasses it appears to travel **13.9 cm**, purely because the wearer's head
moves. Converting to room coordinates brings that down to **6.1 cm**, with a typical frame
out by **0.69 cm**. That 0.69 cm is the honest error on every object position in this
project.

Two things are worth saying about it. The room conversion removes about 70 per cent of the
head and stops there. And what is left still follows the head, correlating **+0.85** with
how far the head has moved. So this error will average away slowly. It will be larger
in a recording where somebody walks about more.

We checked the obvious explanations. Timing is innocent: the position stream runs at 10 Hz
while a 750 Hz stream also exists. Swapping them changed nothing measurable. A shifting view
of the bowl is only part of it: a method that ignores the centre entirely still finds 78
per cent of the jump. `tools/check_room_frame.py` runs all of this.

## The honest weak spot: three takes of one task disagree

Seven different measures were tried across the whole window of each run. The spread is how
far apart the three takes land as a percentage of their own average, so lower is better.

| Measure | scoop | pour | pick | grip | worst |
| --- | --- | --- | --- | --- | --- |
| How long it lasted | 14% | 26% | 43% | 33% | 43% |
| Total turn | 35% | 28% | 48% | 47% | 48% |
| Box diagonal | 66% | 14% | 40% | 3% | 66% |
| Path length | 28% | 36% | 79% | 35% | 79% |
| Height range | 110% | 41% | 67% | 8% | 110% |
| Largest turn | 95% | 25% | 48% | 45% | 95% |
| Net displacement | 111% | 99% | 32% | 130% | 130% |

**The measurement is steady. The windows are the problem.** Three takes of grip agree to 3
per cent on the box diagonal, which shows that the measuring works fine when the windows
line up. The window start is currently chosen by where a usable prompt point exists, which
has nothing to do with the phase of the task, so three takes of one job can be cut at a
stir, a lift and a carry. The two tasks whose windows start furthest apart inside their
grip, scoop at 13 points and pick at 10, are exactly the two with the worst box diagonal
spread.

Cutting every take to the same share of its grip roughly halves it. The box diagonal's
worst case goes from 66 per cent to 42. Scoop drops from 66 to 16. Run
`tools/repeatability.py --phase 21 84` to see it.

So the best this project currently has is the box diagonal over a phase aligned window, at
42 per cent. That is good enough to tell one task from another and too loose to tell two
takes of the same task apart.

## Checked against somebody else's labels

Meta's Aria Gen 2 Pilot Dataset was recorded on these same glasses in somebody else's
kitchen. Its labels owe this project nothing, which makes it the only truly independent
test here.

| | Ours | Best possible |
| --- | --- | --- |
| Grip, read from the hand's shape | 46.9% agreement | 100% |
| Grip, read from distance to the object | 67.2% agreement | 100% |
| Placing the prompt from the hand | 39.6% on the object | 54% |
| Placing the prompt from hand and gaze | 46.3% on the object | 54% |

Reading the shape of the hand performs at chance. `tools/grip_features.py` shows that
every shape readable from 21 landmarks does about as badly. Measuring the distance from the
hand to the object reaches 67.2 per cent and catches 93.8 per cent of the frames their
labels mark.

The prompt ceiling sits at 54 per cent because the hand's own centre only lands on the
labelled hand that often. Hand tracking and hand labels disagree, mostly because a hand is
usually half hidden behind whatever it is holding.

## What is still open, in order

**1. Telling one object from the object next to it.** `tools/propose_prompt.py` finds the
right place in almost every window, then picks the wrong object out of that place whenever
the target is a spoon sitting inside a bowl. A caregiver's kitchen is clusters of touching
objects all the way down, so this is the single thing keeping a person in the loop.

**2. The jug comes out too wide.** A spoon pools to 14 to 22 cm and a tin to 14 to 16,
which are their real sizes. A jug pools to 47 to 52 cm, which is two to three times too
big. The cause is measured and it is glass. In a single frame the points recovered inside
the jug's outline span 43 to 45 cm for an object about 20 cm tall, spread over 30 cm of
depth. Stereo matching sees straight through the walls and brings back the rim, the cereal
inside, the table seen through the jug and the table around it, all mixed together.

**3. Contact detection over-calls, because the outline drifts.** It marks 73.7 per cent of
frames where their labels mark 46.7. We tracked down which of two explanations is right.
Over the frames we over-call, the object moves 8.0 cm while the wrist moves 8.1, a ratio of
0.99. Over the frames where we agree with their labels, the object moves 16.0 cm while the
wrist moves 8.8, a ratio of 1.81, because an object held at the end of a hand swings
further than the wrist does. A ratio of 0.99 means the outline has climbed onto the hand
itself. Stopping the comparison where our own area alarm fires takes agreement from 67.2
per cent to 85.4, so the contact rule is sound and the repair belongs upstream in keeping
the outline on the object.

**4. Cut three takes at the same phase inside the pipeline.** Slicing existing paths after
the fact proves the idea, as the table above shows. Doing it properly means
`tools/auto_window.py` choosing the window by phase, which `--phase 21 84` now does, giving
every one of the twelve a window between 2.6 and 8.6 seconds long. Moving the window moves
the prompt, since the prompt is a pixel in the window's first frame. The hand chosen start
keeps a usable prompt in 9 windows of 12 and the phase aligned start keeps one in 7. So
switching over costs three recordings their prompt. Those three will need one found
another way first.

## Things we tried that did not work

These are written down because knowing what has been ruled out is worth as much as knowing
what works.

### Reading the rotation off the object's own shape

Every orientation we report comes from the wrist. HOT3D shows objects carrying their own
axes, which raises the obvious question of why we cannot do the same. The answer is that
HOT3D knows its objects in advance: each one belongs to a fixed set of about thirty that
were 3D scanned before any recording, in a room fitted with motion capture that follows
those particular objects. We have an ordinary kitchen, objects nobody scanned and one pair
of glasses.

What we could try without any of that is reading the turn off the object's own
reconstructed shape, which `tools/object_rotation.py` does with no input from the hand at
all. Over the twelve recordings the turn it reports differs from the wrist's by 8 to 51
degrees.

**The bowl settles it.** `scoop_01_bowl` is never touched and never turns, so the correct
answer is zero for every frame. The shape method reads **24.4 degrees**. A round bowl
carries no feature that could record a rotation, so the fit lines the patches up in
whatever way is most comfortable and calls the difference a turn.

**The fits look excellent while being wrong**, which is the part worth remembering. Before
any guard was added, the median gap between a frame and the model was 0.09 cm while the
turn was out by 82 degrees. A thin patch of a smooth surface lines up beautifully in many
positions. A good fit is weak evidence that the fit is the right one.

So the wrist stays, because the surface our stereo recovers is too thin and too noisy to
pin an orientation down. Doing this properly needs a model of the object from somewhere
other than the recording itself.

### Re-pointing the outline when it slips

The outline sliding off its object is the fault behind most of what is still open, so
`tools/retrack.py` tries the obvious repair. It watches the area. At the first frame where
the area says the outline has left, it works out where the object should be from the hand
and the eyes, then points SAM 2 there.

**Where it can be judged, the tracker was already nearly right.** Over the 38 frames where
Meta's labels cover the avocado, our outline is on it in 92 per cent of them. Re-pointing
takes that to 100 per cent. Three frames is a real improvement and a small one.

**Where the tracker actually fails cannot be judged at all.** Their labels only mark objects
a hand is touching. The avocado gets put down partway through and disappears from the
labels completely, which is exactly the stretch where our outline wanders off.

**On that unjudgeable stretch the repair made things worse.** All four re-points were taken
from the right hand and the gaze. The avocado is in the left hand. Once it is put down the
wearer looks at the knife in the right hand, so the rule pointed there and the outline
became the knife. The repair followed the hand to a different object, which is the original
fault wearing a disguise.

The same thing happens on our own recordings. `grip_02` is a spoon in a bowl of cereal. Its
outline starts at 6,285 pixels on the spoon and shrinks to 950 by frame 60 and
`tools/retrack.py` then puts it on the bowl's rim at 11,940. The area reads far healthier
afterwards while the outline is on the wrong object. `outputs/outline_story.png` draws the
three moments.

**Two numbers reported earlier in this work were wrong and are corrected here.** The first
version of the scorer compared our outline against whichever labelled object it matched
best, so switching to the knife scored perfectly: 33 per cent before and 100 per cent
after. The second version followed one object while letting the chain hop to a neighbour,
which did the same thing more quietly. Only the third version, which stops when the truth
stops, gives the 92 and 100 above.

So the idea is unproven. Two things would settle it. One is an anchor on where the object
was last seen in place of one on where the hand is now. The other is a recording where the
object stays labelled after it has been put down.

### Repairing the jug's position afterwards

The jug's reported centre is the average of a mixture that changes every frame, so its
centre jumps 1.4 to 2.3 cm against 0.4 to 1.0 for everything else. Three repairs were tried
and all three are worse.

| What was tried | What happened |
| --- | --- |
| A median or trimmed centre in place of the mean | Worse. `pour_03` goes from 2.25 cm to 3.56 |
| Keeping only points near the front surface | Fixes the size, 43 cm down to 20. The jump rises to 2.63 cm |
| Matching each frame's surface onto the next | Much worse. It drifts, ending 249 cm out on `scoop_01` |

The depth gate is the interesting one. Cutting to the near face does recover the jug's real
size, which confirms the stray points really are behind the glass. The jump still rises,
because what is left is a thin sliver of a transparent surface whose membership changes
from frame to frame.

The conclusion is that picking a better average of these points cannot work, because the
points themselves are wrong. Fixing it properly means depth that copes with glass.

### Fitting each frame to the model more than once

`tools/object_model_refine.py` fits each frame to the model built so far, which brings all
three jugs from 47 cm to about 45. Running more passes makes it worse on eight of the
thirteen objects. `pour_03` goes from 44.0 cm to 51.8 over six passes. A blurred model
gives every frame somewhere comfortable to slide to. Each pass blurs it further.
`tools/object_model_refine.py --passes 6` reproduces it.

## Two things that look like problems and are solved

**Smoothing the line in the videos.** The object's centre jumps 0.55 cm between neighbouring
frames, because that centre is the middle of whatever patch of surface stereo recovered and
the patch changes. Fitting a short quadratic through each 9 frames halves the jump and costs
about 5 per cent of the box the object stayed inside, so `--smooth 9` makes a video far
easier to watch. It is a drawing choice and the committed columns stay unsmoothed, because
the underlying error is slow and follows the head, so filtering barely touches it.

**The axes in the graphs had no meaning.** The room frame's vertical is gravity, which we
confirmed by watching one device axis hold to it across a whole recording with a spread of
0.012. The two horizontal axes were whatever the odometry picked when the session started,
so an arm sweeping left and right landed on `world_x` in one recording and `world_y` in the
next. `tools/view_frame.py` turns the room about the vertical to face the way the wearer
was facing when the window opened, giving x to the wearer's right, y away from them and z
up. The three grip takes are one spoon carried across a table three times. All three
now put that travel on `right`, at 31.4, 32.0 and 31.3 cm. Every measurement is unchanged,
checked at 6e-13 degrees.

## The gaze interface belongs to the next phase

Two different things get called gaze here and only one of them is ours.

**Gaze as a way of placing the prompt** is finished work sitting inside the pipeline.
`tools/gaze_prompt.py` measured it on Meta's labels and `tools/propose_prompt.py` uses the
winning rule, which starts at the middle of the hand and steps towards the point the eyes
converge on. It reaches 46.3 per cent against 39.6 for the hand alone.

**The gaze driven interface** is the thing where somebody who cannot move looks at an
object and a robot fetches it. The Week 1 report records how it was put to us:

> This was presented as the phase that follows the initial exploration.

It was asked for. It was also asked for later. A robot arm has to do the fetching, which
puts it outside this project. The two deliverables are independent of it, so it stays off
the open list until somebody says the next phase has started.

## What has never been checked

**The object's position against outside ground truth.** HOT3D settles the rotation. The
position is untouched, because checking it means running our stereo on their recordings
and HOT3D uses the older glasses with one RGB camera and two monochrome where ours has
four. Our depth code would not run on it unchanged.

Depth has its own check instead. `tools/check_depth_against_pilot.py` compares our
reconstruction of the avocado against Meta's depth map for the same frames, agreeing to a
median of 3.46 cm over 53,842 points in 120 frames. Treat that as an upper bound: the
avocado is small, held and moving, which is the hardest thing in the frame for either
method. Our outline also takes in some pixels at the object's edge where the true depth
jumps to whatever sits behind it.

Two things came out of building that check and both are worth knowing. Meta's depth maps
store range along the ray and not depth along z, which is written down nowhere we could
find and shows up as an error growing to 9 cm at the edge of the image. And their camera
poses disagree with ours by 13 cm over five seconds, because theirs are globally optimised
while ours come from the on-device VIO. The check therefore uses no pose at all and works
entirely inside the camera frame.

## Working with the Pilot Dataset

| Data group | What it settles |
| --- | --- |
| `hand_object_interaction/` | Grip detection, plus where to place the prompt coordinate |
| `scene/3d_bounding_box.csv` | Static object poses only |
| `depth/depth` | Stereo depth, checked above |

Twelve sequences exist and four of them handle objects: `cook_0`, `clean_0` and `eat_0`
through `eat_3`. One costs about 2.1 GB, almost all of it the recording. `cook_0` is the one
downloaded, into `reference/pilot_cook_0/`, which `.gitignore` keeps out of the repository.

To get another, go to Meta's Aria Gen 2 Pilot Dataset page, accept the terms and download
the manifest of file links. The links are signed and they expire, so grab one when you are
ready to use it. `docs/running.md` has the commands for running our pipeline on one.
