# How a recording becomes a path through the room

*Start with [the README](../README.md). This document is step 2 of the three in its "Start here".*

This is the story of what happens to one recording. Read it before you read any code.
`docs/running.md` tells you which commands to type. This tells you what those commands are
actually doing.

## The problem, in one picture

Imagine you are watching a video of somebody pouring from a jug. You can see the jug. You
can point at it on the screen. Now answer this: how far was the jug from the camera, in
centimetres, in that frame ?

You cannot. The glasses cannot either. A video is flat. It tells you where things are
left to right and up and down. The third direction, how far away, is simply missing.

There is a second problem hiding behind the first. The camera is on somebody's head and
heads move. Suppose you did know the jug was 50 cm in front of the glasses. The wearer then
turns to look at the sink. Now the same motionless jug is 80 cm away and off to the
left. The jug has gone nowhere. A robot given those numbers would chase a jug that was
never moving.

So the whole project is two questions. **How far away is the object ?** And **where is it
in the room, once the wearer's own head movement has been taken back out ?** Everything below answers one of
those two.

## Step 1: somebody points at the object, once

A person types one pixel coordinate. For eg. `[1036, 761]`, which is a spot on the spoon in
the first frame of the window we care about.

That is the only moment a human is involved. One click, one recording.

**In the code:** the number lives in `tools/object_runs.csv` as the `prompt` column and
the notebook picks it up as `PROMPT` in cell 3. `tools/find_prompt.py` is what helps you
find one.

## Step 2: the computer draws around it and keeps drawing

That single point goes to **SAM 2**, which is Meta's segmentation model. Segmentation means
deciding which pixels belong to one thing. Give it a point and it hands back an outline
around whatever object that point landed on.

The useful part is that SAM 2 understands video. It carries the outline forward frame by
frame on its own, so the spoon stays outlined while the hand moves it across the table.
This is the slow step, so the outlines are saved to `cache/` and reused.

**In the code:** notebook cell 10 runs the tracking. Cell 12 is the drift alarm that
watches the outline's area.

We now know **which pixels** are the object in every frame. We still have no idea how far
away it is.

## Step 3: two cameras, like two eyes

Here is the trick that solves distance. Hold a finger up and close one eye, then swap eyes.
The finger jumps sideways. A finger held at arm's length jumps a little. A finger held near
your nose jumps a lot. Your brain turns that jump into distance without being asked.

The glasses have two forward facing cameras for the same reason. They sit **14.23 cm
apart** and their optical axes point outward from each other by **40.05 degrees**. Two
cameras looking at one scene from two positions is called a **stereo pair**. The jump
of a point between the two images is called the **disparity**.

Two jobs have to be done before the jump can be measured.

**Straighten the images first.** Both cameras are fisheye and they point outward, so a
spoon lands in a different place and a different shape in each image. Searching the whole
of the second image for every point of the first would be slow and full of mistakes. So
both images are warped onto one shared orientation, chosen so that the line between the two
cameras runs exactly left to right. This is called **rectification**. Once it is done, a
point sitting on row 300 of the left image is guaranteed to sit on row 300 of the right
one. The search for a match becomes a search along one row.

**Then measure the jump and turn it into distance.** A block matcher slides a small patch
of the left image along that row of the right image until it finds the best fit. How far it
had to slide is the disparity. Distance follows from similar triangles:

    distance = focal length × 14.23 cm ÷ disparity

A near point jumps a lot and comes out close. A far point barely jumps and comes out far.
This one formula is the entire reason two cameras can measure depth and one camera cannot.

**In the code:** notebook cell 14 builds the rectified frame. Look for `R_LR`, `t_LR`,
`baseline` and `R_rect_l`, which are the same symbols used above. The block matcher is
`cv2.StereoSGBM_create` in the same cell. The line `dep = RECT_FOCAL * baseline / disp` in
cell 18 is the formula itself.

## Step 4: a pixel with a distance becomes a point in space

A pixel is two numbers. A pixel plus its distance is three numbers, which is a real point
floating in space. Running the camera's projection backwards gives it x, y and z in
centimetres.

At this moment the point is measured **from the glasses**. Its coordinates say "32 cm to
the right of the wearer's nose and 48 cm in front". That frame of reference is called the
**device frame**. It rides along on the wearer's head.

**In the code:** cell 18, the two lines reading `p_rect = ...` then `p_dev = ...`. That
second line is the whole of step 4.

## Step 5: keeping only the points that are on the object

Step 3 produced a point for most of the image, including the table, the wall and the
wearer's own sleeve. Two filters cut it down to the object.

**The first filter is distance.** A point has to be near where the object was in the
previous frame. An object cannot teleport between two frames 33 milliseconds apart.

**The second filter is the outline from step 2.** A point is kept when it falls inside the
outline. There is a wrinkle worth knowing, because it trips people up: the outline was
drawn on the **colour** camera's image while the 3D points came from the **two forward**
cameras, which are mounted elsewhere on the frame. So each point is first projected into
the colour camera to find out which pixel it would land on. That pixel is then tested
against the outline.

What survives is a patch of 3D points sitting on the object's surface. Their average is the
object's position, in the device frame. One last trim happens first: any point sitting far
from the middle of the others is thrown away, because stereo matching tends to fail along
an object's silhouette and on anything shiny. It fails by placing points far behind
where they belong.

**In the code:** cell 18. The first filter is the `SEARCH_RADIUS` test against
`last_centre`. The second is the projection into the colour camera using `R_rgb` and
`t_rgb`, followed by the lookup into the outline.

## Step 6: getting out of the wearer's head and into the room

This is the step the whole project turns on. It is the one worth understanding properly.

The glasses track their own position and orientation in the room the whole time, using
their cameras and their motion sensors. That technique is called **VIO**, for visual
inertial odometry. Think of it as the glasses keeping a running note of where they have
walked and which way they are facing.

So we have two facts about the same instant. The glasses know where the object is relative
to themselves. The glasses also know where they are relative to the room. Chain the two
together and the head cancels out:

    where the object is in the room  =  where the glasses are in the room
                                        ∘ where the object is from the glasses

The room frame stays still while people walk about in it. Everything we deliver is in it.

**In the code:** cell 18 collects the glasses' own poses into `vio_M` and cell 20 is
where a point becomes a room coordinate. `tools/check_room_frame.py` measures whether it
worked.

**How much does this matter ?** We measured it. Across the twelve recordings the hand
covers **1.41 times more ground** in the room than the glasses alone report. The reason is
that during a reach the head turns to follow the hand, so the raw recording only ever
captured the *difference* between two moving things. A robot copying the raw numbers would
reach short on every single demonstration.

## Step 7: which way is the object facing ?

Position is now solved. Orientation is a harder problem, because our cloud of points says
where the object's surface is while saying little about which way is its front.

We take the orientation from **the wrist**. The glasses' own hand tracker reports a full
wrist pose. While somebody is gripping an object firmly, the object and the wrist turn
through exactly the same angle. Turn your wrist 30 degrees and the spoon in it turns 30
degrees.

There is a proper argument underneath that. It is short. While the grip holds, the
object sits at some fixed offset from the wrist. We have no idea what that offset is and
it turns out we do not need to know, because the mathematics of rotations says the turn
angle survives an unknown offset untouched. The formal name for this is that the angle is
**invariant under conjugation**. The practical meaning is that the wrist's turn angle is
the object's turn angle whatever way the object happens to be held.

The assumption underneath is physical: the grip has to be firm. We tested it against
HOT3D, a dataset with real motion capture on both hands and objects. Over 1,661 frames of
firm grip the object's turn matched the wrist's turn to a median of **0.26 degrees**.

This is also why `grip_wander_cm` is a column in the output. It reports how much the object
slid inside the hand, so a reader can see when the assumption was under strain.

**In the code:** `tools/object_pose.py`, the function `wrist_poses`.
`tools/check_pose_against_hot3d.py` is the test against motion capture.

## Step 8: writing it down as one matrix

Each frame ends up as a 4 by 4 matrix, which is the standard way robotics writes down "an
object is here, turned this way". The set of all such matrices is called **SE(3)**.

    T = [ R  t ]     R is 3 by 3, which way the object is turned
        [ 0  1 ]     t is 3 by 1, where the object is

Packing both into one matrix is a convenience with a real payoff. Moving a point through
several frames of reference becomes one multiplication after another. Undoing a
movement becomes one inverse. That is what makes a chain like step 6 a single line of code.

`tools/object_pose.py` writes two copies of this per frame. The `room_m` columns are the
pose as it stands in the room, so they keep how the object was held at the very start. The
`m` columns are measured from the window's first frame, so they answer "how far has it
turned since the demonstration began". `tools/object_pose.py --check` proves both sets are
real rigid body transforms on all 3,035 frames.

**In the code:** `tools/object_pose.py`. The function `main` assembles the matrix and the
function `check` holds the nine proofs.

## So which numbers come from the object and which from the hand ?

This is the question people ask first, so here it is in one table.

| What you read in the output | Where it came from |
| --- | --- |
| `world_x, world_y, world_z` | **The object**, measured by the two forward cameras |
| `m03, m13, m23` and `room_m03, room_m13, room_m23` | **The object**, the same position |
| `m00` … `m22` and `room_m00` … `room_m22` | **The wrist**, from the hand tracker |
| `turned_deg` | **The wrist**, which equals the object while the grip holds |
| The 3D points in `_clouds.npz` | **The object** |
| The moving line in the videos | **The object** |
| The three moving arrows in the videos | **The wrist** |

The short version worth remembering: **position is measured, orientation is borrowed.**

## How accurate is all of this

| What | How accurate | How we know |
| --- | --- | --- |
| Position | 0.69 cm on a typical frame | A bowl nobody touched, which should read zero movement |
| Depth | 3.46 cm median | Compared against Meta's own depth maps, 53,842 points |
| Orientation | 0.26 degrees median | Compared against motion capture, 1,661 frames |
| Timing | up to 50 ms | Position arrives 10 times a second while frames arrive 30 times |

`docs/status.md` has the full story on each of these, including where they come from and
where they go wrong.

## The parts to be suspicious of

Being straight about the weak points is more useful than a clean summary.

**The outline is followed and never re-checked.** Once SAM 2 is tracking, the only alarm is
the outline's area. Area is a weak signal: a spoon and the bowl it is sitting in can cover
a similar number of pixels, so the outline can quietly move from one to the other while the
alarm stays silent.

**The orientation belongs to the wrist.** For an object being carried in a hand, that is
measured and sound. For an object sitting on a table it carries no meaning at all, because
the wrist has stopped being attached to it.

**Three takes of the same task still disagree.** Most of that came from the window being
cut at a different point in the action each time, which `tools/auto_window.py --phase` now
fixes. `docs/status.md` has the numbers.

## The formulas, collected

Everything above in symbols, for anyone who wants to check the algebra. The code comments
carry the reasoning line by line.

| Step | Formula |
| --- | --- |
| Rectify the stereo pair | `R_LR = R_leftᵀ R_right`, `t_LR = R_leftᵀ (t_right − t_left)`, `baseline = ‖t_LR‖ = 14.23 cm` |
| Disparity to depth | `z = f · B / d` |
| Pixel to 3D point | `p_rect = ((u − cx)z/f, (v − cy)z/f, z)` |
| Rectified to device frame | `p_device = (p_rect R_rect_left) R_leftᵀ + t_left` |
| Test a point against the mask | `p_rgb = (p_device − t_rgb) R_rgb`, then project |
| Device frame to room frame | `M = T_odometry_bodyimu · T_bodyimu_device`, `p_room = M_rot p_device + M_trans` |
| The wrist in the room | `T_room_wrist = M · T_device_wrist` |
| Turn angle from a rotation | `θ = arccos((tr R − 1) / 2)` |
| Why the unknown grip offset drops out | `angle(X⁻¹ R X) = angle(R)`, since conjugation preserves the trace |
