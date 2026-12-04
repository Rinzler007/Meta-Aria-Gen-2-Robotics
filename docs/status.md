# What works now

[Start here](../README.md) | [How it works](code-walkthrough.md) | [Run and check](running.md)

We can now take the existing recordings, rebuild their saved poses and draw the task videos from those poses. The project follows twelve objects held in the right hand. We also follow the bowl that stays on the table to inspect how much its camera positions vary.

This page explains what we checked before handover and what those checks tell us. Position follows the wrist with camera corrections in selected runs. Rotation still comes from the wrist. Keeping those two parts separate matters when judging the result.

## Position

All held-object runs begin with a camera-based point and a wrist offset. The offset tells us where that point sits relative to the wrist.

The three pouring runs and Pick 1 and 2 keep that starting offset. The six spoon runs and Pick 3 also use image-position corrections. Those settings are saved per recording and chosen manually.

In corrected runs, the code follows a detail on the object, checks its image location and tries to obtain stereo depth. If depth is missing, the wrist can supply predicted depth. If the image correction is rejected, the last accepted local offset continues with the wrist. The output labels that position as a wrist-only prediction.

Missing camera information stays missing in its own fields. A continuous final path does not mean the camera successfully measured every point. Missing hand or glasses tracking is handled separately; long gaps are not filled.

The image gates can still accept a wrong detail or depth. A rejected depth correction more than 5 cm from the wrist prediction is a continuity rule, not a 5 cm accuracy guarantee. The chosen point is not necessarily the object's physical centre.

## Rotation

Final object orientation comes from wrist rotation under a fixed-grip assumption. Camera correction adjusts position only. It does not independently measure how the object turns.

The starting object axes are chosen parallel to the room. The first angle is zero because the starting orientation is compared with itself. The full angle includes twisting as well as tilting.

The code does not force the ending to zero. The remaining nonzero return readings are unresolved as physical object-rotation measurements. The present evidence does not isolate grip movement, tracker error, timing or reference choice as the cause. A smooth or reproducible curve does not settle that question.

An optional experiment fits several stereo-derived starting points to later images using OpenCV PnP. Some frames pass its checks, especially in Pick 3. No complete task has a continuous supported rotation result under those checks. The experiment is therefore kept in diagnostics and has not replaced wrist-derived orientation.

## Checks completed

The last completed full verification for the saved outputs reported:

| Check | Result | What that means |
| --- | --- | --- |
| Synthetic tests | 58 passed | Tested calculations and rejection rules give the expected answers on constructed cases |
| Raw pose rebuild | All 13 pose CSVs matched their saved values | Raw tracking and checked image inputs reproduce the exported poses |
| Saved-pose checks | 3,559 rows checked | Stored transforms, timing, sources and predictions agree with the implemented rules |
| Video decoding | All 4,982 frames across 13 videos decoded | Final video files can be read throughout |
| Visual review | Chronological samples and the reported Grip 1 failure span were inspected | Review notes are recorded separately from machine checks |

The [video review](../outputs/diagnostics/video_review/README.md) links the evidence for every run. Full decoding and sampled visual inspection are different checks. Neither measures physical 3D error.

The earlier graph breaks in five corrected recordings were caused by deleting object positions when image support failed despite usable wrist tracking. The repair continues the last corrected offset with the wrist and labels those spans as predictions. It filled 64 previously empty object positions. All twelve held-object exports have a finite position at every stored accepted wrist sample. Frames rejected before export are a separate matter, so this is not a claim of complete raw-video coverage.

The original wrist, camera and timing readings were preserved. The three pouring videos and Pick 1 and 2 retained their video bytes and shared pose values during the correction repair. The 38 retained camera trajectory, cloud and recording source files matched their earlier checksums.

## Why the settings differ

We tested denser candidate image points across all twelve held recordings. More candidate points do not automatically give a better selected point.

| Choice | Reason recorded in the trials |
| --- | --- |
| Denser points kept for Scoop 1, Scoop 3, Grip 1 and Grip 2 | The reviewed tracks gave better evidence for the chosen material point |
| Earlier tracks kept for Scoop 2 and Grip 3b | Denser trials lost support and left more unavailable positions |
| Wrist-only kept for Pour 1 and Pour 2 | The image-correction trials lost many positions |
| Wrist-only kept for Pour 3, Pick 1 and Pick 2 | Complete candidate paths did not establish better attachment to the same physical detail or better depth |
| Existing correction kept for Pick 3 | Denser queries did not establish an improvement |

Those trial outcomes came before the current wrist-continuation repair. Counts of missing positions from those older trials describe that trial version, not the repaired fallback rule. Their decisions are practical review choices, not proof of the best method for each task or a tested automatic rule for new footage.

All six red-spoon runs also check a small red patch before keeping a feature marked visible. This can downgrade a visibility claim but cannot make a hidden point visible. Its behaviour is tested.

The [trial table](../outputs/diagnostics/tracking_improvement_results.csv) keeps the counts, input fingerprints and reasons. Separate candidate outputs and earlier versions are archived outside the active repository. The standard result folders contain one retained final result per run.

Scoop 3 includes held motion from 3.50 s. Scoop 2 keeps its clearer 5.20 s reference. The rejected earlier-start Scoop 2 trial used a longer interval and lost its object feature; its row count cannot be compared directly with the retained shorter interval as an accuracy score.

## Time and room coordinates

The pose builder evaluates wrist and glasses tracking at the colour-frame times. Short allowed interpolation intervals are used. Long gaps and room-tracking restarts are rejected. The renderers share the same glasses-motion helper.

Selected-point stereo checks also account for camera capture-time differences. Earlier retained camera checkpoints keep their original requested 30 Hz timestamps. They are not rewritten as if they were newly captured measurements.

Each recording has its own room reference. Distances and angles can be compared between takes, but absolute coordinates cannot be compared as though all takes shared one registered room.

## The bowl check

The bowl stays on the table. We keep its camera positions and leave object orientation blank. Its position is not forced to a fixed value.

The earlier room-conversion figure used 451 successful camera positions. For each set of positions, the code found a central position, calculated the distance from every estimate to that centre and took the middle distance. The middle of 451 sorted distances is entry 226.

That middle distance was about 6.96 cm using glasses coordinates and 1.47 cm using room coordinates. The smaller room-coordinate spread is consistent with removing much of the apparent movement caused by the glasses.

**The 1.47 cm is scatter around the estimates' own centre.** It is not a measured distance from the bowl's true position and is not the error of every carried object.

The current bowl pose export requires accepted glasses support and contains 422 rows. It is not the same selection as the earlier 451-point figure. Original source measurements remain saved.

## Reproduce and hand over

`python tools/run_project.py` rebuilds final poses, figures and videos using the raw recordings and saved camera/tracking inputs. Input fingerprints help detect mismatched data or model settings. The full camera notebook is available separately, but the entire expensive camera stage was not rerun during the pose repair.

The standard workflow is offline processing of saved recordings. It is not a live deployment and the current red-spoon checks are specific to these objects.

The implementation and its reproducibility checks can be handed over using the existing recordings. No new recording is required for that agreed scope. Physical position and rotation accuracy remain unmeasured against an independent reference.
