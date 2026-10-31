# How a recording becomes a pose

`docs/running.md` says which commands to type. This says what happens inside them, in order.
It names every transform applied on the way. It is the document to read before changing
anything. It is also the one to hand somebody who asks where a number came from.

## What the glasses give us

Four streams matter. `camera-rgb` is the colour video a person watches. `slam-front-left`
and `slam-front-right` are the two forward cameras. They are the only reason we can
measure distance. `handtracking` gives 21 landmarks per hand plus a wrist pose. `vio` gives
the glasses' own pose in the room about ten times a second.

Objects appear in none of them. There is no depth sensor and no object detection anywhere
on the device. Everything this project does about objects is built from the two forward
cameras and the mask.

## The chain, step by step

**1. One pixel.** Somebody types a coordinate on the object in the window's first frame.
This is the one manual step left. `tools/find_prompt.py` helps find a workable one and
`tools/propose_prompt.py` proposes it automatically, landing on the right object in 10 of
13 windows.

**2. The mask, carried through the window.** SAM 2 turns that pixel into an outline and
propagates it frame by frame. The outlines are cached, because this is the slow part.

**3. Rectifying the stereo pair.** The two forward cameras sit 14.23 cm apart with their
optical axes 40.05 degrees apart. Both are fisheye. Matching them needs both images on
one shared orientation with the baseline lying along the x axis, so that a point in one
image sits on the same row in the other.

    R_LR = R_left^T R_right            the right camera seen from the left
    t_LR = R_left^T (t_right - t_left)
    baseline = |t_LR| = 14.23 cm

The rectified frame is built straight from the baseline: its x axis is `t_LR` normalised,
its y axis is perpendicular to that and to the vertical, its z axis completes the set. Both
images are warped into it. The check that matters is that the baseline has no component
left on y or z afterwards, since otherwise rows do not correspond and every disparity
measured after it is meaningless.

**4. Disparity, then depth.** A block matcher compares the two rectified images and reports
how far each point shifted between them. That shift is the disparity. Depth follows
from similar triangles:

    depth = focal length * baseline / disparity

A nearer point shifts more. This is the entire reason two cameras can measure distance and
one cannot.

**5. A pixel plus a depth becomes a point in space.** Running the pinhole relation backwards
places every matched pixel in three dimensions, then two rotations carry it from the
rectified frame into the glasses' own frame:

    p_rect = ((u - cx) z / f,  (v - cy) z / f,  z)
    p_device = (p_rect R_rect_left) R_left^T + t_left

**6. Which of those points are on the object.** Two filters, in order. First the point has
to be near where the object was last seen, within `SEARCH_RADIUS`. Then it has to fall
inside the mask, which takes a projection, because the mask was drawn on the colour image
while the points came from the two forward cameras and those sit in different places on
the frame:

    p_rgb_camera = (p_device - t_rgb) R_rgb      then project to a pixel

**7. The object's position.** The surviving points are trimmed once more, keeping those
within `SEARCH_RADIUS` of their own median, because stereo fails along a silhouette edge
and on glass by putting points far behind the object. The mean of what is left is the
object's centre in the glasses' frame.

**8. Out of the head and into the room.** The glasses move, so a position measured from
them is useless on its own. The odometry gives the glasses' pose in the room and chaining
the two takes the head back out:

    M = T_odometry_bodyimu  T_bodyimu_device       from the vio stream
    p_room = M_rotation p_device + M_translation

This is the step the whole project turns on. Across the twelve recordings the hand covers
1.41 times more ground in the room than the glasses report, so a robot copying the raw
numbers would reach short every time.

**9. The rotation, which comes from the hand.** The glasses never report which way an object
is facing. The hand tracker does report the wrist, so we take that:

    T_room_wrist = M  T_device_wrist

While the object is gripped it sits at some fixed unknown offset X from the wrist, so its
rotation is X inverse times the wrist's rotation times X. Conjugating leaves the trace
alone. The turn angle comes from the trace, so the object turns through the same angle as
the wrist whatever X happens to be. `tools/check_pose_against_hot3d.py` measures that
against motion capture at 0.26 degrees over 1,661 frames of firm grip.

**10. The pose.** Rotation from the wrist, position from the object's own points:

    T = [ R_wrist   p_room ]
        [ 0  0  0      1   ]

`tools/object_pose.py` writes it twice. The `room_m` columns are that matrix as it stands,
so they keep how the object was held at the start. The `m` columns are the same thing
measured from the window's first frame, so they say how far it has turned since.

## Where each delivered number comes from

| What you read | Where it is from |
| --- | --- |
| `world_x, world_y, world_z` | The object, measured by the two forward cameras |
| `m03, m13, m23` and `room_m03, room_m13, room_m23` | The same position |
| `m00` … `m22` and `room_m00` … `room_m22` | The wrist, from the hand tracker |
| `turned_deg` | The wrist, which equals the object while the grip holds |
| The 3D points in `_clouds.npz` | The object |
| The line in the videos | The object |
| The three arrows in the videos | The wrist |

The short version: **position is measured, rotation is borrowed.** The depth is what makes
the position possible. It is also the answer to why we do any of this when the hand
tracker already reports hands.

## What is approximated

**Timing.** The odometry arrives at 10 Hz and frames at 30, so each frame takes the nearest
pose and can be out by up to 50 ms. A 750 Hz stream exists and swapping it in changed
nothing measurable.

**Position.** Measured on a bowl nobody touched, which should read zero movement. The
typical frame is 0.69 cm out. That error follows the head, correlating +0.85 with how far
the head has moved, so it will be worse in a recording where somebody moves about more.

**Depth.** Checked against Meta's own depth maps on their recording, agreeing to 3.46 cm
over 53,842 points.

**Rotation.** 0.26 degrees against motion capture while the grip is firm. It is undefined
once the object is put down, since the wrist stops being attached to it.

## The parts a reader should be suspicious of

The outline is followed, never re-checked. It shrinks and sometimes leaves the object. The
only alarm is its area, which cannot tell a spoon from a bowl of the same size.

The rotation is the wrist's. For a hand held object that is measured and sound. For an
object sitting on a table it says nothing at all.

Three takes of one task still disagree. Most of that was the window being cut at a
different point in the action each time, which `tools/auto_window.py --phase` now fixes.
Some of it was the starting attitude being thrown away, which the `room_m` columns now
keep.
