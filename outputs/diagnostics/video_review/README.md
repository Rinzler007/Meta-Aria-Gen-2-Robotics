# Video review

[Start here](../../../README.md) | [How to read the outputs](../../../docs/running.md#read-the-pictures) | [Current status](../../../docs/status.md)

This is the generated evidence report for the saved videos. `python tools/audit_videos.py` checks every saved pose row and reads every video frame. A pose row is one saved result at a particular time. The human notes below describe selected pictures inspected in time order. Reading all frames checks the video file; looking at selected pictures is a separate visual review.

The black dot shows the estimated object point. In corrected runs, a solid dot has visible-feature and accepted depth support. A hollow dot uses prediction. If an image update fails, the wrist carries the last accepted point and the video labels that prediction. A missing wrist or glasses reading can still leave a gap. Rotation is estimated from the wrist. These checks do not measure the exact physical position or angle.

| Run | Saved pose rows | Videos fully read | Visual review | Inspected times in recording (s) |
| --- | --- | --- | --- | --- |
| scoop_01 | 365 | 1 | denser handle point follows sampled motion; depth predictions remain | 1.10; 1.90; 3.53; 7.56; 13.23 |
| scoop_02 | 274 | 1 | continuous path; rejected image updates use labelled wrist prediction | 5.20; 6.40; 10.66; 12.46; 14.30 |
| scoop_03 | 295 | 1 | continuous path through the former visual gap; predictions remain | 3.50; 4.17; 5.37; 5.47; 6.76; 12.00; 13.30 |
| pour_01 | 302 | 1 | generally follows in sampled frames | 4.10; 7.43; 10.80; 14.13 |
| pour_02 | 265 | 1 | generally follows in sampled frames | 2.70; 6.23; 7.96; 11.50 |
| pour_03 | 251 | 1 | generally follows in sampled frames | 2.30; 5.63; 7.30; 10.63 |
| pick_01 | 129 | 1 | generally follows; placement needs care | 1.87; 3.87; 5.83; 6.13 |
| pick_02 | 147 | 1 | generally follows; placement needs care | 3.13; 5.40; 7.66; 8.00 |
| pick_03 | 179 | 1 | material point follows the can in sampled frames | 1.90; 2.79; 4.39; 5.95; 7.55; 7.83 |
| grip_01 | 326 | 1 | continuous wrist-predicted path through the former action gap | 2.40; 3.13; 3.57; 3.83; 4.03; 7.46; 13.23 |
| grip_02 | 254 | 1 | continuous path; wrist prediction bridges rejected image corrections | 3.10; 4.80; 6.16; 8.73; 10.96; 11.53 |
| grip_03b | 350 | 1 | continuous path through the action; wrist-only spans labelled | 4.30; 5.50; 9.73; 11.26; 12.83; 15.93 |
| scoop_01_bowl | 422 | 1 | camera control; scatter retained | 0.87; 4.13; 8.46; 15.00 |

## scoop_01

The denser material queries select a point near the spoon handle and face junction. The projected dot stays on the spoon in the reviewed lift, scooping and return samples. Some samples use wrist-predicted depth even though the model marks the image point visible. The file retains 0 unavailable object positions out of 365 rows. This is sampled image attachment, not an independent 3D or rotation accuracy measurement.

[Real pictures with the saved dot](scoop_01/object_dot.jpg), [pictures from the final video](scoop_01/pose_video.jpg) and [checks at each saved time](scoop_01/frames.csv).
[Pictures before the chosen starting time](scoop_01/reference_context.jpg).

## scoop_02

The selected spoon point follows the reviewed action and return. Around 10.66 s, rejected visual support now leaves the last corrected wrist relationship predicting the point, rather than deleting it. All 274 accepted wrist rows have a final object estimate. Hidden-feature and depth predictions remain explicitly labelled. The 5.20 s reference is unchanged; the earlier-start trial was rejected. Continuous prediction does not establish physical accuracy.

[Real pictures with the saved dot](scoop_02/object_dot.jpg), [pictures from the final video](scoop_02/pose_video.jpg) and [checks at each saved time](scoop_02/frames.csv).
[Pictures before the chosen starting time](scoop_02/reference_context.jpg).
The earlier camera-position table has no observation at these times: 10.36 to 12.20 s (56 samples). The final position may still use wrist prediction.

## scoop_03

The selected point follows the spoon near the handle and face junction in the reviewed action and return. The former missing interval around 5.33 to 5.47 s now has an explicitly labelled local wrist prediction. All 295 accepted wrist rows have an object estimate. Much of the scooping still uses predicted image location or depth. The 3.50 s held reference and measured wrist angles are unchanged.

[Real pictures with the saved dot](scoop_03/object_dot.jpg), [pictures from the final video](scoop_03/pose_video.jpg) and [checks at each saved time](scoop_03/frames.csv).
[Pictures before the chosen starting time](scoop_03/reference_context.jpg).

## pour_01

The dot broadly follows the jug through lifting, pouring and return in the reviewed frames. During pouring it can overlap the hand or rim, so an outline departure alone does not prove failure. The same physical surface point and 3D accuracy have not been independently verified.

[Real pictures with the saved dot](pour_01/object_dot.jpg), [pictures from the final video](pour_01/pose_video.jpg) and [checks at each saved time](pour_01/frames.csv).
[Pictures before the chosen starting time](pour_01/reference_context.jpg).

## pour_02

The dot broadly follows the jug in the reviewed frames. Some pouring views overlap the hand and mouth of the jug. There is no camera-position gap within the saved held interval. This supports visual plausibility, not exact depth or rotation accuracy.

[Real pictures with the saved dot](pour_02/object_dot.jpg), [pictures from the final video](pour_02/pose_video.jpg) and [checks at each saved time](pour_02/frames.csv).
[Pictures before the chosen starting time](pour_02/reference_context.jpg).

## pour_03

The dot broadly follows the jug in the reviewed frames, including return. During pouring it is close to the rim and hand, where precise attachment is difficult to judge. No independent physical accuracy claim is made.

[Real pictures with the saved dot](pour_03/object_dot.jpg), [pictures from the final video](pour_03/pose_video.jpg) and [checks at each saved time](pour_03/frames.csv).
[Pictures before the chosen starting time](pour_03/reference_context.jpg).

## pick_01

The dot follows the can through the reviewed lift and carry. Near placement it approaches the side of the can and the hand. The earlier gross offset is not apparent in these samples, but this does not certify every frame or the physical rotation.

[Real pictures with the saved dot](pick_01/object_dot.jpg), [pictures from the final video](pick_01/pose_video.jpg) and [checks at each saved time](pick_01/frames.csv).
[Pictures before the chosen starting time](pick_01/reference_context.jpg).

## pick_02

The dot follows the can in the reviewed lift and carry frames. At the end it is close to the can edge and hand. That view needs care when judging attachment. Position and angle accuracy remain unmeasured.

[Real pictures with the saved dot](pick_02/object_dot.jpg), [pictures from the final video](pick_02/pose_video.jpg) and [checks at each saved time](pick_02/frames.csv).
[Pictures before the chosen starting time](pick_02/reference_context.jpg).

## pick_03

The selected label detail follows the can through the reviewed lift, carry and placement. This removes the earlier gross fixed-offset departure visible near placement. The saved source distinguishes stereo-supported and predicted estimates. Image attachment is a visual check and does not independently verify metric depth or physical rotation. The file retains 0 unavailable object samples out of 179 saved wrist rows.

[Real pictures with the saved dot](pick_03/object_dot.jpg), [pictures from the final video](pick_03/pose_video.jpg) and [checks at each saved time](pick_03/frames.csv).
[Pictures before the chosen starting time](pick_03/reference_context.jpg).

## grip_01

The selected handle point follows the manipulated spoon in the reviewed samples. The former blank interval from about 3.57 to 4.03 s now continues the last corrected wrist relationship. The rebuilt video was inspected at the former break around 3.83 s: its graph and hollow object marker remain present and the title identifies wrist prediction without image correction. All 326 accepted wrist rows have an object estimate. These continuations can drift if the object moves inside the hand and remain predictions.

[Real pictures with the saved dot](grip_01/object_dot.jpg), [pictures from the final video](grip_01/pose_video.jpg) and [checks at each saved time](grip_01/frames.csv).
[Pictures before the chosen starting time](grip_01/reference_context.jpg).

## grip_02

The selected point follows the spoon near the handle and face junction in the reviewed scooping, transfer and return samples. Rejected image updates now keep the last local wrist prediction running, including the former gap around 8.73 s. All 254 accepted wrist rows have a final object estimate. Most of the action still uses image or depth predictions. Separate measured wrist data and missing camera readings are preserved.

[Real pictures with the saved dot](grip_02/object_dot.jpg), [pictures from the final video](grip_02/pose_video.jpg) and [checks at each saved time](grip_02/frames.csv).
[Pictures before the chosen starting time](grip_02/reference_context.jpg).
The earlier camera-position table has no observation at these times: 8.40 to 8.53 s (5 samples). The final position may still use wrist prediction.

## grip_03b

The selected handle point follows the reviewed spoon motion. The former blank action interval around 11.26 s now uses the last corrected local wrist relationship and is explicitly labelled as predicted. All 350 accepted wrist rows have a final object estimate. Earlier camera observations remain missing from 12.03 to 13.76 s; the continuation does not create new camera measurements. Rotation remains wrist-derived.

[Real pictures with the saved dot](grip_03b/object_dot.jpg), [pictures from the final video](grip_03b/pose_video.jpg) and [checks at each saved time](grip_03b/frames.csv).
[Pictures before the chosen starting time](grip_03b/reference_context.jpg).
The earlier camera-position table has no observation at these times: 12.03 to 13.76 s (53 samples). The final position may still use wrist prediction.

## scoop_01_bowl

The projected point remains on the red bowl in the reviewed frames. Its measured position scatter is retained. The video correctly has no object rotation or wrist arrows. This is one stationary control and does not validate moving-object accuracy.

[Real pictures with the saved dot](scoop_01_bowl/object_dot.jpg), [pictures from the final video](scoop_01_bowl/pose_video.jpg) and [checks at each saved time](scoop_01_bowl/frames.csv).
[Pictures before the chosen starting time](scoop_01_bowl/reference_context.jpg).

## Understand the checks

The checks mark missing camera positions, dots projected outside the picture and dots outside the saved object outline. These are reasons to inspect the real frame. An outline can be wrong and a hand can hide the object point. A dot inside the outline does not prove that its depth is correct.

The audit reads the saved results and leaves the poses and videos unchanged. It does not move the dot or reset the ending angle. Its report uses review notes from `tools/video_review.csv`. A note is current only when it matches the reviewed pose file. The report can find problems to inspect, but it cannot separate all causes of error or prove physical accuracy.
