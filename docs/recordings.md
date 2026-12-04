# Find a recording

[Start here](../README.md) | [Run the project](running.md) | [Glasses guide](glasses_runbook.md)

The final set has three recordings of each task: pouring, scooping, picking and gripping. We process each recording separately so its result can be opened and checked on its own. These give us twelve held-object runs, all using the right wrist.

We also followed the bowl in Scoop 1 because it stays on the table. That gives thirteen object results from twelve task recordings. The bowl and spoon use the same raw recording.

Use this page to find the right recording, see which part we processed and open its pose or video.

## Selected times

Times below are seconds from the recording's first colour frame.

- **Camera window:** the pictures used to follow the object's outline and calculate camera positions.
- **Holding interval:** the reviewed part where the final wrist-based pose is exported.

A video frame is one still picture in the recording. These windows select times, not different physical recordings. The video can show surrounding context before the first pose and after the last pose, with the current object pose marked unavailable there.

The table gives configured times. The actual first usable frame and starting camera observation are recorded in each `summary.json`.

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

## Position settings

| Runs | Method |
| --- | --- |
| Pour 1, 2 and 3; Pick 1 and 2 | Fixed wrist offset |
| Scoop 1, 2 and 3; Grip 1, 2 and 3b; Pick 3 | Wrist prediction with image-position correction |
| Bowl | Separate camera positions with no object orientation |

These are manual per-run settings in `tools/object_runs.csv`. The code does not infer the setting from the task name. The [running guide](running.md#choose-the-position-method) explains how to review a new task.

## Why these boundaries

The holding intervals were selected by looking at the raw colour footage. They are approximate visual choices, not contact-sensor measurements. `pose_note` in the run table explains every choice.

The reference is a visibly held pose. It can be later than the first fingertip contact. The end is chosen while the object is still held, before the hand withdraws. Some spoon actions include movement within the fingers, so a reviewed holding interval does not prove a fixed grip throughout.

Scoop 1 starts with the spoon already in the hand. Its reference follows the start of usable tracking. Scoop 3 uses 3.50 s to include its early held movement before lifting. Scoop 2 keeps 5.20 s because earlier-start trials lost the selected object feature. That earlier finger movement remains visible as context in the video.

Automatic hand-shape and contact tools provide suggestions saved under `outputs/summaries/`. They do not silently replace these reviewed times when rerun.

## Earlier raw-file inventory

The table below preserves the earlier raw-stream inspection. It includes files that are not final task runs. Its values describe whole recordings, not just the selected holding intervals.

- **Acting hand** is an automatic motion-based guess from that earlier check. The final hand is explicitly chosen in the run table.
- **Hand tracking** reports the estimated working-hand availability. A gap count refers to consecutive missing readings at the recording's nominal rate.
- **Glasses poses** gives the accepted glasses-pose count over the examined count. It does not count final object poses.
- **Glasses movement** is the earlier movement summary and rough stationary/walking label. It describes the glasses, not whether the object moved.
- **Inventory note** records stream or data checks. “Usable” does not certify object-pose accuracy.

| Recording | Task | Duration | Acting hand | Hand tracking | Glasses poses | Glasses movement | Inventory note |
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


`grip_03` was replaced by `grip_03b` because usable tracking of the acting right hand was missing during the task.

Use the result links in the first table for the current final files. `tools/video_links.csv` contains earlier external video links.

To generate a new machine inventory without replacing this guide:

```bash
python tools/check_recordings.py --manifest --output outputs/diagnostics/recording_inventory.md
```
