# How accurate it is and what is unsolved

*Start with [the README](../README.md). For what each output holds, read
[docs/deliverables.md](deliverables.md).*

## What the project does today

Twelve recordings go in. Thirteen objects come out, each with a path through the room and a
cloud of 3D points. Every number below is measured on those recordings.

| | |
| --- | --- |
| Frames with a 3D position | 4,826 |
| Points recovered per object | 128,553 to 1,011,167 |
| Position error, measured on an object that never moves | 1.47 cm typical |
| SE(3) pose, every property verified | 3,697 frames |

## The source of the error bar

One recording contains a red bowl that nobody touches. It should measure no movement at
all, so whatever movement it appears to have is our error.

Seen through the glasses it appears to travel **33.2 cm**, purely because the wearer's head
moves. Converting into room coordinates brings that down to **14.9 cm**. It falls to **5.8 cm**
once the worst frame in twenty at each end is dropped. A typical frame is out by **1.47 cm**.

That figure comes from one object in one recording. A carried object has no equivalent
check, because nobody knows where it truly was. Treat 1.47 cm as the best case.

The bowl is watched for the whole fifteen seconds of the recording, so it survives more
head movement than a shorter window would give it.

**What is left still follows the head.** The room conversion removes most of the head
movement and then stops. The remainder correlates **+0.85** with how far the head has
moved, so a recording where the wearer walks about more will have a larger error.

`tools/check_room_frame.py` reproduces all of this.

## Three takes of one task disagree

Each task was performed three times. If the measurement were steady, the three takes would
agree. The spread below is how far apart the three land as a percentage of their own
average, so lower is better.

| Measure | scoop | pour | pick | grip | worst |
| --- | --- | --- | --- | --- | --- |
| How long it lasted | 9% | 17% | 30% | 28% | 30% |
| Box diagonal | 56% | 22% | 11% | 4% | 56% |
| Path length | 15% | 40% | 55% | 16% | 55% |
| Height range | 91% | 56% | 29% | 8% | 91% |
| Largest turn | 61% | 35% | 39% | 69% | 69% |
| Total turn | 61% | 21% | 69% | 56% | 69% |
| Net displacement | 184% | 122% | 56% | 106% | 184% |

Three takes of gripping agree to **4 per cent** on the box diagonal, which shows the
measuring works when the windows line up. The window start is chosen by where a usable
click point exists, which has nothing to do with the phase of the task, so three takes of
one job can be cut at a stir, a lift and a carry.

Cutting every take to the same share of its grip improves most measures.
`tools/repeatability.py --phase 21 84` reproduces that.

**So the best this project has is the box diagonal over a phase aligned window.** That is
good enough to tell one task from another. It is too loose to tell two takes of the same
task apart.

## What is still open

**The jug comes out too wide.** A spoon pools to 14 to 22 cm and a tin to 14 to 16, which
are their real sizes. A jug pools to 47 to 52 cm, which is two to three times too big. The
stereo matcher sees through the glass and returns the surface behind it as well as the
front, so the cloud is deep along the line of sight. Its position jitters about 0.6 to 0.95
cm per frame as a result.

**The touch is late on one recording.** `scoop_03` has its touch detected 2.3 seconds after
the frames show the spoon being held. The other twelve are right to within half a second.

**The outline can slide onto the wrong object.** A spoon and the bowl it sits in cover a
similar number of pixels, so the outline can move from one to the other while the area
check stays quiet. Watching the frames is the only reliable guard, which
`tools/check_tracking.py` makes easy.

## What has never been checked

**The object's rotation against anything outside this project.** The rotation is the
wrist's, carried to the object on the assumption that the grip holds the two together.
Nothing in these recordings can confirm that, because nobody knows the true angle of a
spoon in a kitchen.

**A recording made to test the turning would settle it.** Hold an opaque object still, turn
it by about 30 degrees and pause, then 60, then 90, then bring it back to where it started,
all without carrying it anywhere. The angle should sit still during each pause, climb
between them and return near zero at the end. That single recording would be the first end
to end check of the glasses, the hand and this code together.

**The object's position against outside ground truth.** The 1.47 cm comes from our own
bowl. Nothing independent has confirmed it.
