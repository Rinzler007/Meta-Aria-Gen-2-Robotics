# Recordings and selected intervals

The final results use three recordings each for pouring, scooping, picking and gripping. The first scooping recording also supplies the unheld bowl control. All selected task poses use the right wrist.

## Selected runs

The camera window follows the object mask. The reviewed pose interval defines the exported action segment. The run table's `tracking_mode` enables object-image correction for the six spoon runs and Pick 3. Other held runs retain the wrist prediction. Times are seconds from the first colour frame. Reviewed intervals are not independently measured grip boundaries.

| Run | Camera window (s) | Reviewed pose interval (s) | Results |
| --- | --- | --- | --- |
| scoop_01 | 0.00 to 15.04 | 1.10 to 13.25 | [pose CSV](../outputs/scooping/scoop_01/pose.csv), [video](../outputs/scooping/scoop_01/pose.mp4) |
| scoop_02 | 1.99 to 16.52 | 5.20 to 14.30 | [pose CSV](../outputs/scooping/scoop_02/pose.csv), [video](../outputs/scooping/scoop_02/pose.mp4) |
| scoop_03 | 1.92 to 15.72 | 3.50 to 13.30 | [pose CSV](../outputs/scooping/scoop_03/pose.csv), [video](../outputs/scooping/scoop_03/pose.mp4) |
| pour_01 | 1.81 to 15.95 | 4.10 to 14.15 | [pose CSV](../outputs/pouring/pour_01/pose.csv), [video](../outputs/pouring/pour_01/pose.mp4) |
| pour_02 | 0.77 to 13.70 | 2.70 to 11.50 | [pose CSV](../outputs/pouring/pour_02/pose.csv), [video](../outputs/pouring/pour_02/pose.mp4) |
| pour_03 | 0.62 to 12.52 | 2.30 to 10.65 | [pose CSV](../outputs/pouring/pour_03/pose.csv), [video](../outputs/pouring/pour_03/pose.mp4) |
| pick_01 | 0.00 to 8.46 | 1.85 to 6.15 | [pose CSV](../outputs/picking/pick_01/pose.csv), [video](../outputs/picking/pick_01/pose.mp4) |
| pick_02 | 3.13 to 10.26 | 3.13 to 8.00 | [pose CSV](../outputs/picking/pick_02/pose.csv), [video](../outputs/picking/pick_02/pose.mp4) |
| pick_03 | 1.22 to 9.92 | 1.90 to 7.85 | [pose CSV](../outputs/picking/pick_03/pose.csv), [video](../outputs/picking/pick_03/pose.mp4) |
| grip_01 | 0.42 to 15.48 | 2.40 to 13.25 | [pose CSV](../outputs/gripping/grip_01/pose.csv), [video](../outputs/gripping/grip_01/pose.mp4) |
| grip_02 | 0.99 to 13.46 | 3.09 to 11.55 | [pose CSV](../outputs/gripping/grip_02/pose.csv), [video](../outputs/gripping/grip_02/pose.mp4) |
| grip_03b | 1.70 to 18.30 | 4.30 to 15.95 | [pose CSV](../outputs/gripping/grip_03b/pose.csv), [video](../outputs/gripping/grip_03b/pose.mp4) |
| scoop_01_bowl | 0.00 to 15.04 | 0.00 to 15.04 | [pose CSV](../outputs/scooping/scoop_01/objects/bowl/pose.csv), [video](../outputs/scooping/scoop_01/objects/bowl/pose.mp4) |

The held intervals were reviewed in the raw colour footage. They are approximate visual boundaries, rather than contact-sensor measurements. `pose_note` in the run table explains each choice. The reference is a visibly held pose, which can be after the first fingertip contact. The interval stops before the hand withdraws.

The first scooping recording already starts with the spoon in hand. Its reference is chosen after usable tracking begins. Scoop 3 starts at 3.50 s, when the raw footage clearly shows the spoon held before lifting. Object-image correction covers its initial finger roll. Scoop 2 retains the clearer held reference at 5.20 s. Earlier-start trials for Scoop 2 lost the object feature and were rejected. The initial finger roll in that run is shown as context before the estimated interval.

The camera measurements cover a larger window and are retained. The pose videos keep that surrounding footage, with no wrist-carried prediction before the reviewed reference or after its end. The actual first saved frame and initial observation timestamps are in each summary.json.

## Earlier raw recording inventory

The table below preserves the prior stream inventory and raw recording durations. The acting-hand column is a motion heuristic from that inventory. Final pose hand selection is explicitly set in the run table. Hand-tracking coverage in this table describes the whole raw recording, while final pose coverage is reported in `outputs/summaries/object_summary.csv`.

| Recording | Task | Duration | Acting hand | Hand tracking | Pose | Head | Status |
| ---------------------------------------- | --------------------- | -------- | ----------- | ------------- | ------- | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `aria_gen2_sample_data_1.vrs` | aria_gen2_sample_data | 39.9 s | left | 96%, gap 18 | 385/398 | 780 cm walking | check: colour video at 10.0 fps, so not profile 10 |
| `cup_demo_01_20260918_140928.vrs` | cup_demo | 39.5 s | left | 100%, gap 4 | 380/393 | 416 cm walking | usable |
| `cup_demo_02_20260918_143329.vrs` | cup_demo | 15.7 s | right | 100%, gap 0 | 147/156 | 94 cm stationary | usable |
| `grip_01_20261008_150452.vrs` | grip | 16.3 s | right | 100%, gap 0 | 151/162 | 47 cm stationary | usable |
| `grip_02_20261008_150535.vrs` | grip | 13.5 s | right | 100%, gap 0 | 125/135 | 70 cm stationary | usable |
| `grip_03_20261008_150606.vrs` | grip | 15.4 s | left | 100%, gap 0 | 141/154 | 75 cm stationary | **excluded** |
| `grip_03b_20261008_152314.vrs` | grip | 20.4 s | right | 89%, gap 0 | 192/203 | 93 cm stationary | usable |
| `pick_01_20261008_150305.vrs` | pick | 10.6 s | right | 100%, gap 0 | 93/105 | 80 cm stationary | usable |
| `pick_02_20261008_150327.vrs` | pick | 11.4 s | right | 100%, gap 0 | 103/114 | 73 cm stationary | usable |
| `pick_03_20261008_150350.vrs` | pick | 10.1 s | right | 100%, gap 0 | 88/100 | 116 cm stationary | usable |
| `pour_01_20261008_150022.vrs` | pour | 21.9 s | right | 100%, gap 0 | 208/219 | 123 cm stationary | usable |
| `pour_02_20261008_150106.vrs` | pour | 15.1 s | right | 100%, gap 0 | 141/151 | 74 cm stationary | usable |
| `pour_03_20261008_150203.vrs` | pour | 14.2 s | right | 100%, gap 0 | 132/142 | 63 cm stationary | usable |
| `pouring_scooping_1_20260918_160639.vrs` | pouring_scooping | 67.0 s | right | 83%, gap 171 | 660/670 | 2748 cm walking | check: right hand has a 171 frame gap mid recording, which is 5.7 s |
| `scoop_01_20261008_145654.vrs` | scoop | 26.6 s | right | 100%, gap 0 | 256/265 | 129 cm stationary | usable |
| `scoop_02_20261008_145750.vrs` | scoop | 34.4 s | right | 92%, gap 0 | 331/343 | 135 cm stationary | usable |
| `scoop_03_20261008_145900.vrs` | scoop | 21.7 s | right | 100%, gap 0 | 205/216 | 151 cm stationary | usable |
| `stream_capture_01.vrs` | stream_capture | 10.0 s | right | 1%, gap 0 | 89/101 | 0 cm stationary | check: missing streams: vio_high_frequency; colour video at 5.1 fps, so not profile 10; left hand never tracked, check it was meant to be idle |

`grip_03` was superseded by `grip_03b` because usable tracking of the acting right hand was missing during the task.

The other raw recordings in this inventory are not additional final task runs. Weekly reports and earlier external video links describe historical work. Use the local result links above for the current outputs.
