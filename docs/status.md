# Where this project stands

*Start with [the README](../README.md). For how the pipeline works, read `docs/how-it-works.md`.*

What works, how good it is, what is still open and what was measured then set aside.

## The two deliverables

The path the object travels through the room while somebody moves it about, plus the point
cloud of that object. Two files per object. Everything runs offline on saved files, so real
time performance belongs to a later phase.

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
Thirteen objects get tracked, because `scoop_01` carries a second one. Each window now runs
from 191 to 451 frames, because we watch from the first frame of the recording. Inside that,
the held stretch that becomes the pose runs from 4.57 to 14.30 seconds.

The pipeline produced both deliverables for every recording while holding on to its object.

## How the pose is anchored

Every pose file holds two blocks of numbers for each frame.

| Block | What it answers |
| --- | --- |
| `room_m` | Which way the object was facing, as it stands in the room |
| `m` | How far it has turned since the hand closed on it |

A robot arm needs both. Told only that a jug turned 94 degrees, an arm still has to be told
which way the jug was pointing when the pouring began. The room block is also what lets two
takes be compared, since both are written in one shared frame. Here is how far apart the
three takes of each task begin, measured at the touch from the room block.

| Task | How far apart the three takes start |
| --- | --- |
| Gripping | 140.3 degrees |
| Scooping | 129.9 degrees |
| Picking | 39.8 degrees |
| Pouring | 17.8 degrees |

The `m` block is measured from the moment the hand closes on the object. That instant is
the one with a physical meaning. The only reason the object's rotation can be read off the
wrist is that gripping locks the two together. Before the touch the wrist says nothing
about the object. After the release it says nothing again. So `tools/auto_window.py
--action` opens the window 1.5 s before the hand closed and shuts it 1.5 s after it let go,
`tools/touch_release.py` finds the touch and the release inside that window and
`tools/object_pose.py` writes the held stretch.

A ninth property in `tools/object_pose.py --check` confirms that measuring the room block
from its own first frame reproduces the relative block. It holds to 1.8e-06 across all
3,697 frames.

## How the touch is found

While you hold something, that thing sits still inside your hand. So we measure where the
object is from the wrist's point of view and watch how much that reading moves about over
half a second. Reaching for a jug it swings by 22 to 42 cm. The instant the fingers close
it drops to between 3 and 16 cm and stays there until the release.

**Why not simply measure how close the hand is.** A spoon reconstructs thinly, so the one
point of it that is really inside your fingers is usually missing from its cloud. The
distance never drops low enough to count and the answer comes out quietly wrong.

| Run | What the frames show | What a distance test gives |
| --- | --- | --- |
| grip_01 | held from 2.2 s to 13.4 s | 11.22 s to 12.45 s |
| scoop_01 | held for the whole window | 1.13 s to 2.97 s |
| grip_03b | held from 3.3 s past 16.5 s | 7.03 s to 15.03 s |

Two guards sit around the lock test. A still hand beside a still object also looks locked,
so a frame only counts if the hand is within 10 cm or the object moved more than 3 cm over
that same half second. And `grip_03b` has 1.86 s where the tracker lost the object
completely, from 11.97 s to 13.83 s, which has to be bridged, because having no measurement
is a different thing from having one that says the object was put down. We bridge it only
when the object comes back in the same place inside the hand.

Changing the thresholds by a quarter in either direction leaves all twelve carried objects
unchanged, so the line is not sitting on a knife edge.

**Checked against the frames themselves.** Seven of the thirteen runs were checked by
pulling the frames out and looking at the hand.

| Run | Answer | Against the frames |
| --- | --- | --- |
| scoop_01 | 0.30 to 14.60 s | right, the spoon is held throughout |
| scoop_02 | 4.09 to 15.76 s | about 0.4 s early and 0.8 s late |
| scoop_03 | 6.09 to 13.02 s | the release is right, the touch is 2.3 s late |
| pour_02 | 2.54 to 11.40 s | right to 0.17 s |
| grip_01 | 1.69 to 13.42 s | the release is right, the touch is 0.5 s early |
| grip_02 | 3.09 to 11.16 s | the touch is right, the release is 1 s late |
| grip_03b | 3.53 to 15.87 s | right at both ends |

So it is honest to about half a second at each end on the spoons, with `scoop_03` the one
clear miss. On the jugs and the tins it is right to within a couple of frames.
`tools/animate_pose.py` pulls the drawn line in by a further fifth of a second at each end,
which is a drawing choice and changes nothing in the data.

**Where the prompt sits.** A prompt carries its own second, `prompt_s`, so it does not have
to sit on the window's first frame. At the first frame a spoon is often lying in a bowl of
cereal, where SAM 2 reads it as part of the bowl. The tracker reaches the earlier frames by
carrying the outline backwards from the prompt, which works: on `grip_02` the outline held from the
prompt all the way back to the recording's first frame, staying between 4,328 and 6,406
pixels against the prompt frame's 6,285.

## How good the numbers are

| | |
| --- | --- |
| Frames with a 3D position | 4,826 |
| Points recovered per object | 128,553 to 1,011,167 |
| Position error, measured on a still object | 1.47 cm typical |
| Depth, against Meta's depth ground truth | 3.46 cm median over 53,842 points |
| Hand movement, room against glasses | 1.41 times, range 1.26 to 1.78 |
| SE(3) pose, every property verified | 3,697 frames |
| The wrist rotation assumption, against motion capture | 0.26 degrees median, 1,661 frames |
| Object model width, on a 25 to 77 cm range of real sizes | 14 to 24 cm, jugs 47 to 52 |

### The source of the error bar

One of the recordings contains a bowl that nobody touches. It should measure zero movement,
so every centimetre it appears to travel is our error, laid bare.

Through the glasses it appears to travel **33.2 cm**, purely because the wearer's head
moves. Converting to room coordinates brings that down to **14.9 cm** and to **5.8 cm**
once the worst frame in twenty at each end is dropped. A typical frame is out by **1.47 cm**.
That 1.47 cm is the honest error on every object position in this project.

The bowl is watched for the whole fifteen seconds of the recording. A longer sit means more
head movement to survive, so this is the error bar measured under the hardest conditions
the recordings offer.

Two things follow. The room conversion removes 55 per cent of the head by the plain box
and 80 per cent once the worst frames are dropped, then it stops there. What is left still
follows the head, correlating **+0.85** with how far the head has moved. So this error will
average away slowly. It will be larger in a recording where somebody walks about more.

We checked the obvious explanations. Timing is innocent: the position stream runs at 10 Hz
while a 750 Hz stream also exists. Swapping them changed nothing measurable. A shifting view
of the bowl is only part of it: a method that ignores the centre entirely still finds 78
per cent of the jump. `tools/check_room_frame.py` runs all of this.

## Three takes of one task disagree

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

## Checked against outside labels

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

## What is still open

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

**4. One spoon starts its pose 2.3 seconds late.** `scoop_03` is the only run where the new
touch test is clearly wrong. The frames show the hand on the spoon from about 3.8 seconds
and it reports 6.09. Everything else lands within about half a second at each end. The
object sits still inside the hand from the moment the fingers close, so what is failing is
our measurement of where the spoon is during those first seconds and not the idea itself. A
spoon lying in a bowl of cereal reconstructs so thinly that its reported position jumps
around, which breaks the lock.

**5. Cut three takes at the same phase inside the pipeline.** Slicing existing paths after
the fact proves the idea, as the table above shows. Doing it properly means
`tools/auto_window.py` choosing the window by phase, which `--phase 21 84` now does, giving
every one of the twelve a window between 2.6 and 8.6 seconds long. Moving the window moves
the prompt, since the prompt is a pixel in the window's first frame. The hand chosen start
keeps a usable prompt in 9 windows of 12 and the phase aligned start keeps one in 7. So
switching over costs three recordings their prompt. Those three will need one found
another way first.

## Approaches set aside

Each of these was built and measured. Knowing what has been ruled out is worth as much as
knowing what works, so the numbers are here.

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

**The fits look excellent while being wrong.** Before
any guard was added, the median gap between a frame and the model was 0.09 cm while the
turn was out by 82 degrees. A thin patch of a smooth surface lines up well in many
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
was last seen, replacing the one on where the hand is now. The other is a recording where the
object stays labelled after it has been put down.

### Taking the head out of a still object's wobble

The bowl nobody touches still draws a small wiggle. That wiggle follows the head, so the
obvious repair is to fit the object's reported position against the head's pose and
subtract whatever the fit explains.

**On the bowl it works.** The typical frame goes from 0.69 cm out to 0.24 cm, so 65 per cent
of the wobble disappears. Those two numbers and the table below them, were measured on the
earlier four second windows. The conclusion does not depend on the window length and the
experiment has not been run again on the full recordings.

**On anything carried it eats the demonstration.**

| Recording | Travel in the room | After the head is fitted out | Change |
| --- | --- | --- | --- |
| pick_01 | 60.0 cm | 4.7 cm | −92% |
| grip_01 | 35.8 cm | 9.7 cm | −73% |
| pour_02 | 31.7 cm | 13.6 cm | −57% |
| scoop_01 | 28.7 cm | 12.3 cm | −57% |

The tin really did travel 60 cm across the table. The fit threw away 55 of them.

The cause sits in the method itself. Reaching for something turns
your head to follow your hand, so the head's movement and the object's movement genuinely
march together. Least squares cannot tell which of them it is looking at. It attributes
the object's own travel to the head and removes it.

So this is a dead end for a carried object. What we do instead is honest about being a
drawing choice: `tools/animate_pose.py` detects an object that never moved and draws it as a
flat line, while the trajectory csv keeps the real 1.47 cm. That number is the error bar the
whole project quotes, so it stays in the data.

### Repairing the jug's position afterwards

The jug's reported centre is the average of a mixture that changes every frame, so its
centre jumps 1.4 to 2.3 cm against 0.4 to 1.0 for everything else. Three repairs were tried
and all three are worse.

| What was tried | What happened |
| --- | --- |
| A median or trimmed centre, with the mean dropped | Worse. `pour_03` goes from 2.25 cm to 3.56 |
| Keeping only points near the front surface | Fixes the size, 43 cm down to 20. The jump rises to 2.63 cm |
| Matching each frame's surface onto the next | Much worse. It drifts, ending 249 cm out on `scoop_01` |

Cutting to the near face does recover the jug's real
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

## How the pictures are drawn

**One set of axes for every recording.** The room frame's vertical is gravity, which we
confirmed by watching one device axis hold to it across a whole recording with a spread of
0.012. The two horizontal axes are whatever the odometry picked when the session started,
so they point a different way in every recording. `tools/view_frame.py` turns the room
about the vertical to face the way the wearer was facing when the window opened, giving x
to the wearer's right, y away from them and z up. Every figure and every video is drawn in
those axes. The three grip takes are one spoon carried across a table three times and all
three put that travel on `right`, at 31.2, 28.9 and 32.7 cm. A turn about the vertical
leaves every distance and every angle alone, checked at 6e-13 degrees.

The pose figures take one extra step to get there. Their own columns are measured from the
touch, so the axes inside them are the wrist's axes at the instant the hand closed. The
wrist sits at a different angle in each take. `tools/render_pose.py` undoes the touch
with the room rotation of the file's first frame, then faces the wearer. All three grip
takes then show the carry on `across the body`, reaching 29.5, 25.3 and 28.0 cm from the
touch. `tools/render_object_cloud.py` draws its path panel the same way.

The odometry needs about a second before it calls a pose good and four of our windows open
before that, for eg. `grip_01` opens at 0.42 s while its first good pose lands at 1.12 s.
Those four take the facing from the earliest good pose and the tool prints how far it
reached. The wearer is standing at a table in that opening second, turning 0.0 to 8.6
degrees in the first half second and 0.5 to 12.0 degrees in the first whole one, so the
longest reach we use costs about ten degrees of yaw.

**The arrows show which way the object faces.** The three arrows in each video come from the
`room_m` block, so the first frame shows how the hand was really holding the object when it
closed. The matrix panel of `object_<name>_pose.png` prints that above the three
relative matrices.

Whose axes are those arrows ? The hand's, carried to the object's place. The glasses report
the wrist and they never report which way a spoon faces, so while the grip holds we treat
the object as rigidly attached to the wrist. Every pose here is the object's pose up to one
fixed offset between the hand's axes and the object's own, which nothing in a video can
measure. The offset is constant while the object is held, so it changes none of the turning
and none of the path. `tools/check_pose_against_hot3d.py` is where that argument is tested
against somebody else's ground truth.

**Smoothing the line in the videos.** The object's centre jumps 0.55 cm between neighbouring
frames, because that centre is the middle of whatever patch of surface stereo recovered and
the patch changes. Fitting a short quadratic through each 9 frames halves the jump and costs
about 5 per cent of the box the object stayed inside, so `--smooth 9` makes a video far
easier to watch. It is a drawing choice and the committed columns stay unsmoothed, because
the underlying error is slow and follows the head, so filtering barely touches it.

## Two numbers for the turning

A demonstration has two parts. You pick the object up. You may hold it still for a while.
Then you carry it somewhere. The wrist turns during both parts.

The holding part is not the same length every time. In `grip_01` the spoon was stirred in
the bowl for 4.0 seconds before it went anywhere. In `grip_02` it was 0.6 seconds. In
`grip_03b` it was 2.1 seconds. So one number covering both parts cannot be used to compare
two takes.

The turn panel of `object_<name>_pose.png` shades the carry in green and prints two
numbers. The first is how far the wrist turned since the touch. The second is how far it
turned once the object was actually moving. `tools/repeatability.py` reports the second one
as `carry_turn_deg` and both tools read the same rows, so they cannot disagree.

| Take | since the touch | while carrying |
| --- | --- | --- |
| scoop_01 | 117 degrees | 100 degrees |
| scoop_02 | 160 degrees | 98 degrees |
| scoop_03 | 71 degrees | 97 degrees |

How far apart the three takes of a task land, as a share of their own average:

| Task | one number for both parts | the carry number |
| --- | --- | --- |
| Scooping | 61 % | 3 % |
| Pouring | 35 % | 23 % |
| Picking | 39 % | 30 % |
| Gripping | 69 % | 67 % |

**What is still open.** Gripping barely improves, because `grip_02` really did turn about
half as far as the other two takes. The frames show the same action in all three and the
hand tracker was fully confident on every frame of all three, so this is the hand. The line
for "actually moving" is set at 5 cm. Moving it between 3 and 10 cm moves the scooping
spread between 3 and 20 per cent, so 3 per cent is the best case.

## The gaze interface belongs to the next phase

Two different things get called gaze here and only one of them is ours.

**Gaze as a way of placing the prompt** is finished work sitting inside the pipeline.
`tools/gaze_prompt.py` measured it on Meta's labels and `tools/propose_prompt.py` uses the
winning rule, which starts at the middle of the hand and steps towards the point the eyes
converge on. It reaches 46.3 per cent against 39.6 for the hand alone.

**The gaze driven interface** lets somebody who cannot move look at an object so that a
robot fetches it. A robot arm has to do the fetching, which puts it outside
this project. The two deliverables are independent of it, so it stays off the open list
until the next phase starts.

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

Two things came out of building that check. Meta's depth maps
store range along the ray and not depth along z, which is written down nowhere we could
find and shows up as an error growing to 9 cm at the edge of the image. And their camera
poses disagree with ours by 13 cm over five seconds, because theirs are worked out over the whole recording at once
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
