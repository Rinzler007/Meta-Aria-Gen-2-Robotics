# Current project status

The pipeline processes twelve held-object runs and one stationary bowl control. One command builds the final pose files, figures and task videos. Output sources and unavailable states are explicit.

## Position repair: let object evidence correct the wrist prediction

A fixed wrist relationship cannot describe an object moving within the fingers. The six spoon runs and Pick 3 therefore use object-image correction. The pouring runs and Pick 1 and 2 retain the wrist method.

The correction follows model-produced image tracks. Initial spoon candidates are restricted to red material within the SAM mask. The selected feature must agree with plausible object outlines across the clip, and directly visible features are preferred. This avoids treating cereal or a background corner as the object point. The selection does not optimise an ending position or angle.

StereoSGBM is evaluated on the raw stereo pair at the tracked point. Left/right disparity consistency, camera calibration and capture timing are checked. Supported depth is converted along the colour-camera ray into the room. When depth is unavailable, a wrist-derived depth remains labelled as a prediction. A stereo correction more than 5 cm from the local wrist-predicted depth is also rejected. This addresses observed 15 to 22 cm single-frame jumps. The raw reading is retained, and the fallback stays predicted. The continuity rule can reject real rapid in-hand motion and is not an accuracy measurement.

A usable object mask can reject a conflicting point. A missing mask alone does not reject a model-visible feature with strong track agreement. Hidden image points require object-mask support. Rejected or missing image corrections now leave the last corrected wrist relationship running. Every accepted wrist sample in the reviewed held interval can therefore retain a predicted object point. The source is `wrist_prediction_no_image_support` and the video explicitly labels it as predicted. A mask veto rejects the image update and cannot erase that wrist prediction. Rejected image locations, missing camera readings and the original uncorrected wrist prediction remain saved separately. Actual missing hand or VIO support is still rejected.

These changes repair the implementation's inability to update a drifting wrist point. They do not prove perfect tracking or physical 3D accuracy. A model can still track the wrong detail, a mask can drift and stereo can return an incorrect surface.

## Tracking trials across all twelve held recordings

The same pinned model was rerun with denser object-material queries in an isolated output tree. The wrist reference times and camera inputs were retained. The trial also tested short recovery from visible neighbouring features, with withheld-point and geometry checks. None of those recoveries passed the configured gates, so that recovery is not enabled in the standard outputs.

Four denser settings were retained after checking chronological image tracks and the generated pose videos: Scoop 1, Scoop 3, Grip 1 and Grip 2. These improve the chosen image point. They are separate from the continuity repair, which keeps the wrist prediction running when visual corrections fail.

Scoop 1's selected handle point stays visible in the sampled action frames. Grip 2 has more model-visible, stereo-supported rows, although most of its action still uses predictions. These are improvements in available evidence and sampled attachment, not measurements of physical 3D error. A new selection can choose a different point on the object, so coordinate differences between selections are not tracking-error measurements.

The dense trial increased missing positions in Scoop 2 and Grip 3b, so their earlier feature inputs were retained. The pouring runs and Pick 1 and Pick 2 retain the wrist method. The dense Pour 1 and Pour 2 trials lost many positions. Pour 3 and the two picking trials had complete candidate paths, but that did not establish more reliable physical attachment or depth. The picking candidates reached or moved along the visible rim. Pick 3 retains its existing image correction because denser queries did not establish an improvement there.

The [trial decisions](../outputs/diagnostics/tracking_improvement_results.csv) preserve the counts, input fingerprints and reasons for every held recording. Detailed candidate outputs and older results are archived outside the active repository. The final folders contain one retained output per run.

All six spoon runs now check a small red-material patch before keeping a model point marked visible. This check never upgrades a hidden point. The current selected tracks passed that additional material check; its rejection behaviour is also covered by tests.

## Rotation: preserve the wrist reading and its assumption

Object orientation remains inferred from the wrist under a fixed-grip assumption. The image correction changes position and does not independently recover the object's physical orientation. The video labels the wrist directions and wrist-derived turn accordingly.

Object angles are unavailable when the object pose is unavailable. Separate wrist-angle fields remain saved. A nonzero return angle is never reset or fitted away. Reproducible arithmetic does not establish physical object rotation.

A separate experiment now uses several stereo-derived starting feature positions and OpenCV PnP to estimate orientation from the images. Wrist orientation does not enter the image rotation fit. The experiment checks feature geometry, withheld image points, sensitivity to feature subsets and current stereo support. Glasses tracking converts the result into the room frame. It requires at least twelve supported features for its subset checks.

Some frames pass those internal checks, especially in Pick 3, but no complete task has a continuous supported object-rotation result. The experiment therefore has not replaced the wrist proxy in final pose files. The [object-evidence diagnostics](../outputs/diagnostics/object_evidence/) record candidates and rejected times. These are consistency checks and do not measure physical angle error.


## Timing and frames: use the recorded clock consistently

Held wrist poses are evaluated at actual colour-frame times through Meta's bounded hand interpolation. Both neighbouring hand samples must contain the selected hand and be no more than 80 ms apart. Glasses rotation and translation use short accepted VIO brackets, with a bounded nearest fallback. Room-session restarts are rejected.

The new stereo-point stage records its capture-time difference and includes glasses motion between the stereo and colour times. The retained earlier camera checkpoints still use their original requested 30 Hz timestamps. Those source files have not been rewritten as if they were newly measured inputs.

## Verification: distinguish a working calculation from physical accuracy

`test_pose.py` covers known motions, head compensation, missing data, object-material selection, mask vetoes and calibrated ray/depth geometry. `object_pose.py --check` checks saved sources, timestamps, transforms and preserved predictions. `check_pose.py` rebuilds the saved results from the raw recordings and checked tracking inputs.

`audit_videos.py` decodes every final video frame and makes chronological pictures for visual review. Its report is [the task-by-task video review](../outputs/diagnostics/video_review/README.md). Sampled visual inspection is stated separately from full file decoding. A gap or prediction is not counted as an independently measured object position.

## Checks completed for this handover

All 58 tests passed. All thirteen saved pose files rebuilt with identical CSV values from the raw recordings and checked tracking inputs. The video audit decoded all 4,982 frames across the thirteen final task videos. Chronological samples were inspected separately and recorded in the task-by-task review.

The final exports contain 3,559 wrist or control rows. Each accepted held-object wrist sample now has an object estimate, including explicitly labelled wrist-only continuations. The earlier 64 empty object positions were caused by rejecting image corrections even though wrist tracking remained available. That failure is repaired by predicting from the last accepted local relationship. This continuity is not evidence of improved physical accuracy or new camera measurements.

The three pouring videos and Pick 1 and Pick 2 retain the same video bytes and original shared pose values as before the object-image repair. All nineteen local raw recordings retain their original sizes and modification times. The 38 retained camera trajectory, cloud and recording files match their earlier checksums.

Scoop 3 now includes the earlier held motion from 3.50 s. Scoop 2 retains its 5.20 s reference. The additional dense trial starting at 3.63 s lost the material feature and left 61 unsupported positions in its 321-row interval, so it was rejected. Its longer interval differs from the retained 274-row interval. Rejected trials are archived outside the repository. No result is accepted merely because it covers more frames.

## Reproduction and scope

Run `python tools/run_project.py` with the raw recordings and project environment. Tracked image inputs carry their model revision, weight checksum and source checksums. Raw recording content is checked independently of filesystem modification times. New model execution is optional when matching tracked inputs already exist.

The camera notebook remains available for a full SAM and stereo rebuild. The retained camera checkpoints were reused during this repair; they are not presented as a newly executed camera stage. The object-point correction does evaluate raw stereo at its selected image locations.

Earlier comparison outputs and rejected tracking experiments are preserved outside the active submission folders. The standard workflow produces one pose CSV and one task pose video per run. No commit or push is performed by the build tools.

## Stationary bowl: keep the original diagnostic in context

The bowl keeps camera positions and their scatter. Its object orientation remains unavailable. The earlier room-frame diagnostic used 451 retained source estimates and reported about 6.96 cm scatter in glasses coordinates and 1.47 cm in room coordinates. This is one stationary object's scatter, not absolute tracking error for the carried objects.

The current control export requires accepted head support and has fewer rows than that earlier source diagnostic. Raw source estimates remain retained. New recordings are not a prerequisite for completing the agreed handover, while independent physical accuracy remains unverified.
