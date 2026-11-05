# How the method works

*Start with [the README](../README.md). For the commands themselves, read
[docs/running.md](running.md).*

One recording goes in. A path through the room and a cloud of 3D points come out. This is
every step in between.

## The problem

A video is flat. A frame of video says the spoon is at pixel 820, 640. It does not say
whether the spoon is thirty centimetres away or two metres. It does not say where the spoon
is in the room, because the camera is strapped to a head that moves.

So three things have to be solved. Which pixels are the object. How far away those pixels
are. And where that puts the object in the room, which is a different question from where it
sits in front of a face.

## Step 1: choosing the window

A recording lasts twenty seconds and the interesting part is shorter. The window is the
stretch that gets tracked.

`tools/grasp_intervals.py` finds when a hand is holding something by looking at how flat
the hand is. An open hand is nearly flat and a hand wrapped around a spoon is not.
`tools/auto_window.py` turns those stretches into a window and writes it into
`tools/object_runs.csv`. The window opens a little before the hand arrives, so the tracker
has a run up.

## Step 2: somebody points at the object

A person clicks one pixel on the object, once per recording. That pixel and the second it
belongs to are in `tools/object_runs.csv`.

This is the one human step. A kitchen is full of objects touching each other. A spoon
sitting in a bowl of cereal reads as part of the bowl to any automatic method.
`tools/find_prompt.py` searches for pixels that give a clean outline, so the person picks
from a short list.

## Step 3: drawing around the object

SAM 2 takes the clicked pixel and draws the outline of whatever it belongs to. It then
carries that outline forward through the video frame by frame. It also runs backwards from
the same frame to reach the beginning of the window.

The outline can slide off onto something else. The pipeline watches the area of the outline
and says so when it changes in a way an object cannot.

## Step 4: measuring distance with two cameras

Hold a finger up and close one eye, then swap eyes. The finger jumps sideways. A finger
near your nose jumps a lot and a finger at arm's length jumps a little. That jump is
distance.

The glasses have two forward facing cameras. They sit **14.23 cm apart** and point outward
from each other by **40.05 degrees**. Two jobs come before the jump can be measured.

**The images are straightened first.** Both cameras are fisheye and they point different
ways, so the same spoon lands in a different place and a different shape in each image.
Both images are warped onto one shared orientation, chosen so the line between the two
cameras runs left to right. This is called rectification. A point on row 300 of the left
image is then guaranteed to sit on row 300 of the right one, so the search for a match runs
along a single row.

**Then the jump becomes a distance.** A block matcher slides a small patch of the left
image along that row until it finds the best fit. How far it slid is the disparity.
Distance follows from similar triangles.

    distance = focal length × 14.23 cm ÷ disparity

## Step 5: a pixel with a distance becomes a point

A pixel is two numbers. A pixel with a distance is three, which is a real point in space.
Running the camera's projection backwards gives it x, y and z in centimetres.

At this moment the point is measured from the glasses. Its coordinates mean something like
thirty two centimetres right of the wearer's nose and forty eight in front. That frame of
reference rides on the wearer's head.

## Step 6: keeping only the object

The previous step produced points for most of the image, including the table and the wall.
The outline from step 3 says which pixels are the object, so only those pixels are kept.

Two filters then clean up what is left. Points too near or too far to belong are dropped,
and points far from the bulk of the others are dropped as well.

Averaging what remains gives one position for the object in that frame.

## Step 7: out of the head and into the room

The glasses report their own position and orientation in the room, ten times a second, from
their own tracking. Chaining that with the position from step 6 moves the object out of the
wearer's head and into the room.

This is what makes the path mean anything. Without it a spoon held still while the wearer
turns around would appear to fly across the room.

## Step 8: which way the object faces

The glasses report which way a hand is turned. They say nothing about which way a spoon is
turned.

So while the hand holds the object, the object's rotation is taken to be the wrist's
rotation. That holds for as long as the grip holds. `tools/touch_release.py` finds when the
hand closed on the object and when it let go, by watching where the object sits relative to
the wrist. A held object sits still in the wrist's frame. An object on a table does not.

Every pose in this project is therefore the object's pose up to one fixed offset between
the hand's directions and the object's own. That offset stays the same for as long as the
object is held, so it changes neither the amount of turning nor the path.

## Step 9: writing it down as one matrix

Each frame ends up as a 4 by 4 grid of numbers. This is the standard way robotics writes
down that an object is in one place and turned one way.

    T = [ R  t ]      R is 3 by 3 and says which way it is turned
        [ 0  1 ]      t is 3 by 1 and says where it is

Writing a point as four numbers ending in one turns a rotation and a shift into a single
multiplication. A chain of movements becomes a product of matrices and undoing one becomes
an inverse.

Each pose file holds two sets of these columns. The `room_m` set is the pose as it stands
in the room, which keeps which way the object was facing. The `m` set is measured from the
moment the hand closed, so its first row is all ones down the diagonal and every later row
answers how far the object has turned since it was picked up.

## Step 10: the video

`tools/animate_pose.py` writes an mp4 with the recording playing on one side and three
arrows turning on the other, drawn where the object is in the room.

The arrows are the hand's own directions. Red runs back along your arm towards your elbow,
green comes straight out of the back of your hand and blue points the way your thumb points.
Turn your wrist and all three turn with it.

## Which number comes from where

| What you read | Where it came from |
| --- | --- |
| `world_x`, `world_y`, `world_z` | The object, measured by the two forward cameras |
| The translation in the pose file | The object, the same position |
| The rotation in the pose file | The wrist, from the hand tracker |
| `turned_deg` | The wrist, which equals the object while the grip holds |
| The 3D points in the npz | The object |
