# The recordings

[Start here](../README.md) | [Process a recording](running.md) | [Understand the outputs](deliverables.md)

A recording is a `.vrs` file containing camera videos and timed tracking
measurements. The table lists the raw files available when the inventory was
last generated. The current object runs select twelve October recordings and
also follow the stationary bowl in `scoop_01`.

`tools/check_recordings.py --manifest` rebuilds this entire file from the local
recordings, so it replaces this explanation too. The measurement rows below
were preserved during the documentation rewrite. Rebuild only when the local
files are the set you intend to inventory.

The raw recordings are excluded from Git. The exported October videos and pose
videos are in `outputs/original/`. Copies are also listed in the existing
[October recordings folder](https://drive.google.com/drive/folders/1L0lLAV54Fm30vN5Cqwuc7e3UM32n7d_4?usp=sharing).

## Read the columns first

| Column | What it means |
| --- | --- |
| Recording | Raw filename, including the recording date and time where present. |
| Task | Name inferred from the recording filename. |
| Duration | Length of the recorded colour-camera stream. The processing window can be shorter. |
| Acting hand | Hand the checker estimates was doing the work, using accumulated wrist movement. Check it in the footage. |
| Hand tracking | Percentage of samples containing that hand, followed by the largest missing gap between its first and last detection. |
| Pose | Accepted VIO glasses-pose samples divided by the total. This describes glasses tracking. |
| Head | Accumulated glasses travel. The checker calls it walking above 400 cm and stationary below that threshold. A stationary label can still include head movement. |
| Status | Whether the stream and tracking checks passed, need inspection or the take was excluded. |
| Video | Exported colour footage. |
| Pose video | Footage beside the calculated path and wrist-direction arrows. |

VIO can be rejected during the opening two-second settling period. A usable
status describes the recording checks. The object outline, stereo results and
pose assumptions still need their own inspection.

## Inventory

| Recording                                | Task                  | Duration | Acting hand | Hand tracking | Pose    | Head              | Status                                                                                                                                         | Video                           | Pose video                           |
| ---------------------------------------- | --------------------- | -------- | ----------- | ------------- | ------- | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | ------------------------------------ |
| `aria_gen2_sample_data_1.vrs`            | aria_gen2_sample_data | 39.9 s   | left        | 96%, gap 18   | 385/398 | 780 cm walking    | check: colour video at 10.0 fps, so not profile 10                                                                                             | -                               | -                                    |
| `cup_demo_01_20260918_140928.vrs`        | cup_demo              | 39.5 s   | left        | 100%, gap 4   | 380/393 | 416 cm walking    | usable                                                                                                                                         | -                               | -                                    |
| `cup_demo_02_20260918_143329.vrs`        | cup_demo              | 15.7 s   | right       | 100%, gap 0   | 147/156 | 94 cm stationary  | usable                                                                                                                                         | -                               | -                                    |
| `grip_01_20261008_150452.vrs`            | grip                  | 16.3 s   | right       | 100%, gap 0   | 151/162 | 47 cm stationary  | usable                                                                                                                                         | [watch](../outputs/original/gripping/grip_01/recording.mp4)  | [watch](../outputs/original/gripping/grip_01/pose.mp4)  |
| `grip_02_20261008_150535.vrs`            | grip                  | 13.5 s   | right       | 100%, gap 0   | 125/135 | 70 cm stationary  | usable                                                                                                                                         | [watch](../outputs/original/gripping/grip_02/recording.mp4)  | [watch](../outputs/original/gripping/grip_02/pose.mp4)  |
| `grip_03_20261008_150606.vrs`            | grip                  | 15.4 s   | left        | 100%, gap 0   | 141/154 | 75 cm stationary  | **excluded**                                                                                                                                   | -                               | -                                    |
| `grip_03b_20261008_152314.vrs`           | grip                  | 20.4 s   | right       | 89%, gap 0    | 192/203 | 93 cm stationary  | usable                                                                                                                                         | [watch](../outputs/original/gripping/grip_03b/recording.mp4) | [watch](../outputs/original/gripping/grip_03b/pose.mp4) |
| `pick_01_20261008_150305.vrs`            | pick                  | 10.6 s   | right       | 100%, gap 0   | 93/105  | 80 cm stationary  | usable                                                                                                                                         | [watch](../outputs/original/picking/pick_01/recording.mp4)  | [watch](../outputs/original/picking/pick_01/pose.mp4)  |
| `pick_02_20261008_150327.vrs`            | pick                  | 11.4 s   | right       | 100%, gap 0   | 103/114 | 73 cm stationary  | usable                                                                                                                                         | [watch](../outputs/original/picking/pick_02/recording.mp4)  | [watch](../outputs/original/picking/pick_02/pose.mp4)  |
| `pick_03_20261008_150350.vrs`            | pick                  | 10.1 s   | right       | 100%, gap 0   | 88/100  | 116 cm stationary | usable                                                                                                                                         | [watch](../outputs/original/picking/pick_03/recording.mp4)  | [watch](../outputs/original/picking/pick_03/pose.mp4)  |
| `pour_01_20261008_150022.vrs`            | pour                  | 21.9 s   | right       | 100%, gap 0   | 208/219 | 123 cm stationary | usable                                                                                                                                         | [watch](../outputs/original/pouring/pour_01/recording.mp4)  | [watch](../outputs/original/pouring/pour_01/pose.mp4)  |
| `pour_02_20261008_150106.vrs`            | pour                  | 15.1 s   | right       | 100%, gap 0   | 141/151 | 74 cm stationary  | usable                                                                                                                                         | [watch](../outputs/original/pouring/pour_02/recording.mp4)  | [watch](../outputs/original/pouring/pour_02/pose.mp4)  |
| `pour_03_20261008_150203.vrs`            | pour                  | 14.2 s   | right       | 100%, gap 0   | 132/142 | 63 cm stationary  | usable                                                                                                                                         | [watch](../outputs/original/pouring/pour_03/recording.mp4)  | [watch](../outputs/original/pouring/pour_03/pose.mp4)  |
| `pouring_scooping_1_20260918_160639.vrs` | pouring_scooping      | 67.0 s   | right       | 83%, gap 171  | 660/670 | 2748 cm walking   | check: right hand has a 171 frame gap mid recording, which is 5.7 s                                                                            | -                               | -                                    |
| `scoop_01_20261008_145654.vrs`           | scoop                 | 26.6 s   | right       | 100%, gap 0   | 256/265 | 129 cm stationary | usable                                                                                                                                         | [watch](../outputs/original/scooping/scoop_01/recording.mp4) | [watch](../outputs/original/scooping/scoop_01/pose.mp4) |
| `scoop_02_20261008_145750.vrs`           | scoop                 | 34.4 s   | right       | 92%, gap 0    | 331/343 | 135 cm stationary | usable                                                                                                                                         | [watch](../outputs/original/scooping/scoop_02/recording.mp4) | [watch](../outputs/original/scooping/scoop_02/pose.mp4) |
| `scoop_03_20261008_145900.vrs`           | scoop                 | 21.7 s   | right       | 100%, gap 0   | 205/216 | 151 cm stationary | usable                                                                                                                                         | [watch](../outputs/original/scooping/scoop_03/recording.mp4) | [watch](../outputs/original/scooping/scoop_03/pose.mp4) |
| `stream_capture_01.vrs`                  | stream_capture        | 10.0 s   | right       | 1%, gap 0     | 89/101  | 0 cm stationary   | check: missing streams: vio_high_frequency; colour video at 5.1 fps, so not profile 10; left hand never tracked, check it was meant to be idle | -                               | -                                    |

## Why `grip_03` is excluded

The camera footage shows the working right hand, but the tracker returned only
the idle left hand through this take. The project uses `grip_03b` as its replacement.
The original file stays in the inventory so the reason for excluding it remains
visible. The recording alone does not establish why the right-hand tracker failed.

The recording checks describe inputs. To understand the dot, line, wrist arrows
and cloud panels produced from those inputs, read [the output guide](deliverables.md).
