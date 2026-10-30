# Where this project stands

What works, how good it is and what is still open.

## The scope

Dasharadhan set it and it is narrow on purpose:

> What we need is the trajectory the object goes through while the user moves it around
> and the point cloud corresponding to the objects.

Two things per recording and nothing about understanding the rest of the scene. Everything
runs offline on saved files. Nothing has to run in real time.

## What works today

| | |
| --- | --- |
| Object trajectory in room coordinates | 12 of 12 recordings |
| Object point cloud | 12 of 12 recordings |
| Hand path in room coordinates | 12 of 12 recordings |
| SE(3) pose, carried objects | 12 of 12 recordings |
| SE(3) pose, objects at rest | One fixed pose each |
| One 3D model of the object from many views | 13 of 13 windows |
| Choosing the window | Automatic |
| Finding when the hand touches the object | From the object, 67.2% on an outside recording |
| Choosing which object to track | Proposed automatically, right in 10 of 13 |

There are twelve recordings, made on 8 October. They cover four tasks with three takes
each: pouring from a jug, scooping with a spoon, picking up a tin and gripping a spoon
three ways. Thirteen objects are tracked, because `scoop_01` carries a second one.

The pipeline has produced both deliverables for every recording without losing its object.
Windows run from 87 to 324 frames, covering one demonstration from grasp to release.

## How good the numbers are

| | |
| --- | --- |
| Frames with a 3D position | 2,909 |
| Points per object | 63,889 to 555,816 |
| Position error, measured on a still object | 0.69 cm typical, 6.1 cm box |
| Depth, against Meta's depth ground truth | 3.46 cm median over 53,842 points |
| Hand movement, room against glasses | 1.41 times, range 1.26 to 1.78 |
| SE(3) pose, every property verified | 3,035 frames |
| The rotation assumption, against motion capture | 0.26 deg median, 1,661 frames |
| Object model width, against a 25 to 77 cm stack | 14 to 24 cm, jugs 47 to 52 |

**The error bar comes from a bowl nobody touched.** It should measure zero movement.
Through the glasses it appears to travel 13.9 cm, purely because the wearer's head moves.
In room coordinates that falls to 6.1 cm, with a typical frame out by 0.69 cm. That 0.69 cm
is the error on every object position here.

**The room conversion removes 70 per cent of the head and no more.** What is left still
follows the head, correlating +0.85 with how far the head has moved, so the error bar is
not pure noise. Part of it is driven by the wearer, which means it will not average away
and it will be worse in a recording where somebody moves about more.

It is a real position error. The object's position is the centre of whatever points stereo
recovered that frame. A different part of the bowl is visible from each angle, so that
centre moves on its own. That could have explained all of it. Sliding one frame's surface
onto the next, which ignores the centre, still finds 78 per cent of the jump. Timing is not
the cause either: the odometry arrives at 10 Hz and the high frequency stream at 750 Hz. Swapping
them changed nothing. `tools/check_room_frame.py` runs all of this.

**No measure of a demonstration holds across three takes.** Seven were tried, over the
whole window each run tracked. The spread
is how far apart the three takes land, as a percentage of their own average, so lower is
better. The worst column is the worst of the four tasks.

| Measure | scoop | pour | pick | grip | worst |
| --- | --- | --- | --- | --- | --- |
| How long it lasted | 14% | 26% | 43% | 33% | 43% |
| Total turn | 35% | 28% | 48% | 47% | 48% |
| Box diagonal | 66% | 14% | 40% | 3% | 66% |
| Path length | 28% | 36% | 79% | 35% | 79% |
| Height range | 110% | 41% | 67% | 8% | 110% |
| Largest turn | 95% | 25% | 48% | 45% | 95% |
| Net displacement | 111% | 99% | 32% | 130% | 130% |

The measure is not the main problem. Three takes of grip agree to 3 per cent on the box
diagonal, so when the windows line up the measurement is steady. The window start is chosen
by where a usable prompt point exists, which has nothing to do with the phase of the task,
so three takes can be cut at a stir, a lift and a carry. The two tasks whose windows start
furthest apart inside their grip, scoop at 13 points and pick at 10, are the two with the
worst box diagonal spread.

Cutting every take to the same share of its grip, which all twelve cover between 21 and
84 per cent, roughly halves it. The box diagonal's worst case goes from 66 per cent to 42
and scoop drops from 66 to 16. Measures that depend on where the window stops get worse,
which is what chopping the ends off should do.

So the best this project has is the box diagonal over a phase aligned window, at 42 per
cent. Good enough to tell one task from another. Too loose to tell two takes apart.

## Checked against somebody else's labels

Meta's Aria Gen 2 Pilot Dataset was recorded on these same glasses in somebody else's
kitchen. Its labels owe nothing to this project, which makes it the only honest test here.

| | Ours | Ceiling |
| --- | --- | --- |
| Grip from the hand's shape | 46.9% agreement | 100% |
| Grip from the distance to the object | 67.2% agreement | 100% |
| Placing the prompt from the hand | 39.6% on the object | 54% |
| Placing the prompt from hand and gaze | 46.3% on the object | 54% |

The two grip rows are two methods on the same sequence. Reading the shape of the hand
performs at chance. `tools/grip_features.py` shows no shape you can read off 21 landmarks
does better. Measuring the distance from the hand to the object reaches 67.2 and
catches 93.8 per cent of the frames their labels mark.

The prompt ceiling is 54 per cent because the hand's own middle only lands on the labelled
hand that often. Hand tracking and labels disagree. A hand is often half hidden behind
what it holds.

## What is open, in order

**1. Telling one object from another.** `tools/propose_prompt.py` finds the right place in
almost every window. It picks the wrong object out of that place whenever the target is a
spoon sitting inside a bowl. A caregiver's kitchen is clusters of objects all the way down,
so this is what keeps a person in the loop.

**2. The jug comes out too wide.** A spoon pools to 14 to 22 cm and a tin to 14 to 16,
which are the right sizes. A jug pools to 47 to 52, which is two to three times too big. A
jug turns most while carried. The rotation comes from the wrist, which is too rough to lay
two views of a surface on top of each other. `tools/object_model_refine.py` brings all
three jugs to about 45 cm by fitting each frame to the model so far. Not enough.

Fitting each frame more than once was tried and it makes things worse, on eight of the
thirteen objects. `pour_03` goes from 44.0 cm to 51.8 over six passes. A blurred model
gives every frame somewhere comfortable to slide to and each pass blurs it further.
`tools/object_model_refine.py --passes 6` reproduces that.

So more fitting of this kind is a dead end. What is left to try is a rotation that does not
come from fitting surfaces at all, since a smooth surface carries no information about how
far it has turned about its own axis.

**3. Contact detection over-calls, because the tracker drifts.** It marks 73.7 per cent of
frames where their labels mark 46.7. Two explanations were tested and the second one is
right.

The first explanation is that the rule holds on while the hand lingers beside an object it
has already let go of. That would show up as the hand moving while the object stays put.
`tools/check_contact_against_pilot.py` measures both. Over the 41 frames we over-call the
object gets 8.0 cm from where it started and the wrist gets 8.1 cm, a ratio of 0.99. Over
the 60 frames where we and their labels agree the object gets 16.0 cm and the wrist 8.8, a
ratio of 1.81, because an object held at the end of a hand swings further than the wrist
does. So on the frames we over-call the object is following the wrist exactly, which is
what happens when the mask has climbed onto the hand.

It is the tracker losing the avocado. The pipeline's own mask area check fires at frame 41,
which is 64.67 s. Their labels stop marking contact at 64.57 s, a tenth of a second
apart. `tools/check_contact_against_pilot.py --stop-at-drift` compares only up to that
point and the agreement goes from 67.2 per cent to 85.4.

So the contact rule is sound and the fix belongs upstream, in keeping the mask on the
object. `--stop-at-drift` honours the area check and is off by default, because on our own
recordings it fires without the tracker having failed: a tin carried away from the camera
halves its mask while being tracked perfectly.

**4. Cut three takes at the same phase inside the pipeline.** Seven measures were tried
and none holds. The windows are most of the reason. Slicing the existing trajectories to
the same share of each grip proves it: the box diagonal's worst case halves from 66 per
cent to 42. Scoop drops from 66 to 16. `tools/repeatability.py --phase 21 84` runs it.

That slicing happens after the fact. Doing it properly means `tools/auto_window.py`
choosing the window by phase, which `--phase 21 84` now does. Every one of the twelve comes
out between 2.6 and 8.6 seconds long, so none of them is too short to be a demonstration.

Moving the window moves the prompt, since the prompt is a pixel on the object in the
window's first frame. `tools/propose_prompt.py --phase 21 84` proposes at the new start and
scores it against the object as the tracker had it at that same moment. Over the same twelve
windows the hand chosen start keeps a usable prompt in 9 and the phase aligned start keeps
one in 7. Three windows lose their prompt and one gains it.

So the cost of phase alignment is two windows out of twelve. It is worth paying. It
leaves those three recordings needing a prompt found some other way before the pipeline can
be switched over.

## Reading the rotation off the object itself

Every orientation this project reports comes from the wrist. HOT3D shows objects carrying
their own axes, which invites the question of why we cannot do the same. The answer is that
HOT3D knows its objects in advance. Each one is from a fixed set of about thirty that were
3D scanned before any recording. The room is fitted with motion capture that follows those
particular objects. We have an ordinary kitchen, objects nobody scanned and one pair
of glasses.

What we can do without any of that is read the turn off the object's own reconstructed
shape. `tools/object_rotation.py` lays each frame's patch of surface onto the shape built
from the frames before it, takes the turn that lines them up and adds the patch to the
shape. Nothing in it comes from the hand, which is what makes it a fair test of the wrist.

**It does not work on our data.** Over the twelve recordings the turn from the shape differs
from the turn from the wrist by 8 to 51 degrees, median per recording. The best are the
pours at 8.4 and 10.9 degrees. The worst are a soup tin at 51.4 and a spoon at 47.5.

**The bowl settles it.** `scoop_01_bowl` is never touched and never turns, so the right
answer is nought for every frame. The shape reads 24.4 degrees. A round bowl carries no
feature that could say it had rotated, so the fit lines the patches up in whatever way is
most comfortable and calls the difference a turn. That 24 degrees is the method's noise
floor on an object that is doing nothing at all.

**The fits look excellent while being wrong**, which is the thing worth remembering. Before
any guard was added the median distance left between a frame and the shape was 0.09 cm,
while the turn was out by 82 degrees. A thin patch of a smooth surface lines up beautifully
in many positions. The quality of a fit says nothing about whether it found the right one.

A limit on how far an object may turn between neighbouring frames, 15 degrees at thirty
frames a second, stops the catastrophic slips. It took `scoop_01` from a runaway 179 degrees
to 117 against a true 42, so it converts a collapse into an ordinary wrong answer.

So the wrist stays. Not because nobody looked for an alternative, but because the surface
our stereo recovers is too thin and too noisy to pin an orientation down. Doing this
properly needs a model of the object from somewhere other than the recording, which is
exactly what HOT3D has and we do not.

## Re-pointing the outline when it slips

The outline sliding off its object is the fault behind most of what is still open, so
`tools/retrack.py` tries the obvious repair. It watches the outline's area the way the
pipeline already does. At the first frame where the area says the outline has left, it works
out where the object should be from the hand and the eyes, points SAM 2 there and carries
on.

`tools/score_masks.py` was written to judge it. It is the first thing here that measures the
outline itself against Meta's labels, which mark the object a hand is touching frame by
frame. Everything else we score measures a consequence of the outline being right.

**On the stretch that can be judged, the tracker was already nearly right.** Over the 38
frames where their labels cover the avocado, the pipeline's outline is on it in 92 per cent
and lost in 3 frames. Re-pointing takes that to 100 per cent and no frames lost. Three
frames is a real improvement and it is a small one.

**The stretch where the tracker actually fails cannot be judged at all.** Their labels only
mark objects a hand is touching. The avocado is put down partway through and vanishes from
them completely, which is exactly where our outline wanders. So `cook_0` can say whether we
hold on to an object while somebody is holding it. It cannot say whether we hold on after
they let go.

**The same thing happens on our own recordings.** `grip_02` is a spoon in a bowl of cereal.
Its outline starts at 6,285 pixels on the spoon and shrinks to 950 by frame 60.
`tools/retrack.py` then puts it on the bowl's rim at 11,940. The outline area reads far
healthier afterwards, with the median going from 3,191 to 12,091 and the frames under half
the opening size falling from 108 to 8, while the outline is on the wrong object. Area says
nothing about identity, which is the point `tools/check_tracking.py` has always made.
`outputs/outline_story.png` draws the three moments.

**Re-pointing made that unjudgeable stretch worse.** All four re-points were taken from the
right hand and the gaze. The avocado is in the left hand. Once it is put down the wearer
looks at the knife in the right hand, so the rule pointed there and the outline became the
knife. The repair followed the hand to a different object, which is the fault it was meant
to cure wearing a different hat.

**Two numbers reported earlier in this work were wrong and are corrected here.** The first
version of the scorer compared our outline against whichever labelled object it matched
best, so switching to the knife scored perfectly: it read 33 per cent on the object before
and 100 per cent after. The second version followed one object but let the chain hop to a
neighbour when the first one vanished, which did the same thing more quietly. Only the
third version, which stops when the truth stops, gives the 92 and 100 above.

So the idea is unproven. It needs two things. One is an anchor on where the object was last
seen, in place of one on where the hand is now. The other is a recording where the object
stays labelled after it is put down, which `cook_0` is not.

## Why the line in the video moves the way it does

Two things about the moving graph beside each recording were raised and both turned out to
be real.

**The jug is the worst object we have and it is the glass that does it.** The line beside a
pouring clip wanders far more than any other. The cause is measurable. In a single frame the
points recovered inside the jug's outline span 43 to 45 cm, where a jug is about 20 cm tall.
They are spread over 30 cm of depth. Every other object comes out at 10 to 18 cm, which
is its real size. The jug is transparent, so the stereo matches through it and brings back
the rim, the cereal inside, the table seen through the walls and the table around it. The
reported position is the average of that mixture. The mixture changes every frame, so
the centre jumps 1.4 to 2.3 cm against 0.4 to 1.0 for everything else.

Three ways of repairing it afterwards were tried and all three are worse.

| What was tried | What happened |
| --- | --- |
| A median or trimmed centre in place of the mean | Worse. `pour_03` goes from 2.25 cm to 3.56 |
| Keeping only points near the front surface | Fixes the size, 43 cm to 20. The jump rises to 2.63 cm |
| Matching each frame's surface onto the next | Much worse. It drifts, ending 249 cm out on `scoop_01` |

The gate is the interesting one. Cutting to the near face does recover the jug's real size and
it takes the pooled model from 47 to 41 cm, so the stray points really are behind the jug. The
jump still rises, because what is left is a thin sliver of a transparent surface whose
membership changes from frame to frame. Picking a better average of these points cannot work.
The points themselves are wrong. Fixing that means depth that does not see through glass.

Smoothing helps the picture. Over 9 frames the pour jump falls from 1.45, 1.39 and 2.25 cm to
0.62, 0.59 and 0.92, keeping 95 to 97 per cent of the box. The pours stay the noisiest of the
four tasks by about half again.

**The axes had no meaning.** The room frame's vertical is gravity, which we checked by
watching one device axis hold to it across a whole recording with a spread of 0.012. The
two horizontal axes are whatever the odometry picked when the session started, from
wherever the wearer was facing. So an arm sweeping left and right lands on `world_x` in one
recording and `world_y` in the next. A viewer comparing the graph with the video has
nothing to check it against. `tools/view_frame.py` turns the room about the vertical to
face the way the wearer was facing when the window opened, which points x to the
wearer's right, y away from them and z up. The three grip takes are one spoon carried across a table three times.
All three now put that travel on `right`, at 31.4, 32.0 and 31.3 cm. Nothing measured
changes, since a turn about the vertical leaves every distance alone and conjugating the
rotation leaves every angle alone, which was checked at 6e-13 degrees.

**The wobble is slow, so filtering barely touches it.** The object's centre jumps 0.55 cm
between neighbouring frames on average, because that centre is the middle of whatever patch
of surface the stereo recovered and the patch changes from frame to frame. Fitting a short
quadratic through each 9 frames halves that jump and costs about 5 per cent of the box the
object stayed inside, so a video made with `--smooth 9` is far easier to watch.

It does not make the position more accurate. The still bowl sits 0.85 cm from where it
belongs on an average frame. Smoothing over 15 frames brings that to 0.81. The error is
slow and it follows the head, correlating +0.85 with how far the head has moved. A filter
removes the fast part of an error. This error has very little fast part. So the
smoothing is a drawing choice and the committed columns stay unsmoothed.

## The gaze interface belongs to the next phase

Two different things get called gaze in this project and only one of them is ours.

**Gaze as a way of placing the prompt** is done. `tools/gaze_prompt.py` measured it on
Meta's labels and `tools/propose_prompt.py` uses the winning rule, which starts at the
middle of the hand and steps towards the point the eyes converge on. It reaches 46.3 per
cent against 39.6 for the hand on its own. That is finished work sitting inside the
pipeline.

**The gaze driven interface** is the thing where somebody who cannot move looks at an
object and a robot fetches it. The Week 1 report records how it was put to us:

> This was presented as the phase that follows the initial exploration.

So it was asked for and it was asked for later. It also needs the robot to do the
fetching. No robot arm is part of this project. Nothing here is blocked on it and the
two deliverables do not touch it. It stays off the open list until somebody says the next
phase has started.

## The assumption under every carried pose, now checked

The glasses never say how an object is turned. They say how the wrist is turned.
`tools/object_pose.py` reports that as the object's. The algebra behind it is sound. The
assumption underneath is physical, that a grip is rigid. Nothing here could test it.
Our own recordings carry no truth for a held object. The Pilot Dataset poses 42 objects in
`cook_0` and every one is static furniture.

HOT3D settles it. It tracks hands and objects together with optical markers and motion
capture, so it knows how far each really turned. Over 1,661 frames of firm grip across
eight sequences, the object turns by the same amount as the wrist to a median of **0.26
degrees**. Ninety nine per cent are within 5 degrees and none is beyond 10. It holds better
the more the wrist turns, which is the case that matters: 1.32 degrees out below 15 degrees
of wrist turn, 0.45 degrees out between 45 and 90.

**How firm the grip is decides how well it holds.** Allow the object to shift 3 cm inside
the hand and 13 per cent of frames are more than 5 degrees out. Hold it to 0.8 cm and that
falls to 1 per cent. That is what `grip_wander_cm` measures in our own pose files, so the
column earns its place. `tools/check_pose_against_hot3d.py --sweep` shows it.

## What has never been checked

**The object's position.** HOT3D settles the rotation above. The position is untouched.
Checking it means running our stereo on their recordings. HOT3D is the older glasses, one
RGB camera and two monochrome where ours has four SLAM cameras. Our depth
code would not run on it unchanged.

Depth has its own check. `tools/check_depth_against_pilot.py` compares our
reconstruction of the avocado against Meta's depth map for the same frames. Our depth
agrees to a median of 3.46 cm over 53,842 points in 120 frames.

Treat that as an upper bound. The avocado is small, held and moving, which is the hardest
thing in the frame for either method. Our mask also takes in some pixels at the object's
edge, where the true depth jumps to whatever is behind it. Checking a static part of the
scene would need the stereo stage pulled out of the notebook, which has not been done.

Two things came out of building that check. Their depth maps store range along the ray and
not depth along z, which is written down nowhere we could find and shows up as an error
growing to 9 cm at the edge of the image. And their camera poses disagree with ours by
13 cm over five seconds, because theirs are globally optimised while ours come from the
on-device VIO. The check therefore uses no pose at all and works inside the camera frame.

## Working with the Pilot Dataset

| Data group | What it settles |
| --- | --- |
| `hand_object_interaction/` | Grip detection. Also where to place the prompt coordinate |
| `scene/3d_bounding_box.csv` | Static object poses only |
| `depth/depth` | Stereo depth. Checked, see above |

Twelve sequences exist and four handle objects: `cook_0`, `clean_0` and `eat_0` through
`eat_3`. One costs about 2.1 GB, almost all of it the recording. `cook_0` is the one
downloaded, into `reference/pilot_cook_0/`, which `.gitignore` keeps out of the repository.

**To get another.** Go to Meta's Aria Gen 2 Pilot Dataset page, accept the terms and
download the manifest of file links. The links are signed and they expire, so grab one when
you are ready to use it. Put it in `reference/`.

**To run our pipeline on one of theirs.** Link the recording into `recordings/` under a
name the notebook can find, add a row to `tools/pilot_runs.csv`, then run the driver
against a scratch copy of the notebook so their outputs stay out of the committed one.

```bash
ln -s "$PWD/reference/pilot_cook_0/cook_0.vrs" recordings/cook0_pilot.vrs
python3 tools/run_all_objects.py --runs tools/pilot_runs.csv \
    --notebook notebooks/_pilot_scratch.ipynb
python3 tools/check_contact_against_pilot.py cook0_avocado reference/pilot_cook_0
```
