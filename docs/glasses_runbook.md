# Making a recording with the glasses

[Start here](../README.md) | [Process a recording](running.md) | [Recording inventory](recordings.md)

The object pipeline works on saved `.vrs` files. This guide records the device
commands used during the project. It covers recording first, then the optional
live-streaming experiments. Hardware commands have not been rerun during this
documentation review. Check command help against the installed SDK when using
a different version.

## 1. Open the project environment

From the repository root:

```bash
ARIA="$PWD"
mkdir -p "$ARIA/recordings"
source ~/projectaria_gen2_python_env/bin/activate
python3 -m pip install -r "$ARIA/requirements.txt"
```

`ARIA` stores this repository's path for the commands below. Set it again from
the repository root in each new terminal. The pinned requirements include the
Aria reader and client SDK used for the project.

If you need Meta's streaming sample scripts, extract them separately:

```bash
python3 -m aria.extract_sdk_samples --output "$ARIA/vendor"
```

These are Meta's samples. The extracted `vendor/` folder is excluded from Git.

## 2. Connect and check an already paired laptop

Connect the glasses and run:

```bash
aria_gen2 device list
aria_gen2 auth check
```

The first command checks whether the device is visible. The second checks the
stored authentication. If both work, go to recording.

On a new laptop, pairing needs approval through the Companion App:

```bash
aria_gen2 auth pair
```

Arrange that approval with the person holding the app. In this project's lab
setup, pairing again replaced the laptop's stored certificate and required
approval again. Check the existing pairing before starting a new one.

## 3. Record the demonstration

```bash
aria_gen2 recording start --profile profile10 --recording-name cup_demo_01
```

Perform the task, then stop and list recordings:

```bash
aria_gen2 recording stop
aria_gen2 recording list
```

The project used profile 10 for colour video and hand samples at about 30 per
second. Matching nominal rates still requires time alignment when the code
combines streams. The recording checker measures the actual streams in the file.

Leave a short still period at the beginning so the glasses' VIO has time to
settle. Keep the working hand and object visible through pickup, action and
put-down. For the current dataset, we recorded three takes of each task and
also followed a bowl that stayed on the table.

## 4. Download and inspect the file

Read the download options, then substitute the recording's UUID from the list:

```bash
aria_gen2 recording download --help
aria_gen2 recording download -u RECORDING_UUID -o "$ARIA/recordings"
```

Replace `RECORDING_UUID` with the actual value. The downloaded file usually
has a date and time appended to its recording name.

To watch an existing local recording:

```bash
aria_rerun_viewer --vrs "$ARIA/recordings/pour_02_20261008_150106.vrs"
```

Use your new filename when inspecting a new take. The viewer can show the
recorded hand joints over the camera view. Those positions come from Meta's
hand tracking. They are useful for checking which hand was tracked.

From the repository root, check the recording before processing it:

```bash
python3 tools/check_recordings.py recordings/*.vrs
```

Then follow [the running guide](running.md) to add a run-table row, select a
window and choose the object prompt. To inspect the notebook interactively:

```bash
cd "$ARIA/notebooks"
jupyter notebook
```

Open `object_pipeline.ipynb` and read its settings cell before running it. The
batch runner can apply settings from `tools/object_runs.csv` instead.

## Optional: live streaming

These commands were kept from earlier device experiments. The saved-recording
object pipeline has no dependency on streaming. Use the recording steps above
when the aim is to reproduce the current object results.

### Over USB

```bash
aria_gen2 recording stop
aria_gen2 streaming start
```

In another terminal with the environment active:

```bash
aria_streaming_viewer --real-time --interpolate --rerun-memory-limit 4GB
```

Stop the stream when finished:

```bash
aria_gen2 streaming stop
```

To receive the stream through Meta's sample code:

```bash
python3 "$ARIA/vendor/projectaria_client_sdk_samples_gen2/device_streaming.py"
```

The sample also supports saving a VRS file:

```bash
python3 "$ARIA/vendor/projectaria_client_sdk_samples_gen2/device_streaming.py" \
  --record-to-vrs "$ARIA/recordings"
```

### Recording while unplugged

The project used this sequence to check that recording continued after
disconnecting the cable:

```bash
aria_gen2 recording start --profile profile10 --recording-name untether_test
```

Unplug, perform a short test and reconnect. Stop, download and inspect its full
duration before relying on the setup for a longer session.

```bash
aria_gen2 recording stop
aria_gen2 recording list
```

### Streaming through a phone hotspot

Connect the glasses to the chosen hotspot, substituting its name and password:

```bash
aria_gen2 device wifi scan
aria_gen2 device wifi connect --ssid "HOTSPOT_NAME" --password 'HOTSPOT_PASSWORD'
```

Connect the Mac to the same network, then start:

```bash
aria_gen2 streaming start --interface wifi_sta --batch-period-ms 200
```

Open the streaming viewer as above. Check that it keeps receiving frames after
unplugging. To save a file, use the sample's `--record-to-vrs` option. Reconnect
and stop the stream after the test.

### Streaming through the glasses' hotspot

```bash
aria_gen2 device hotspot start
aria_gen2 device hotspot status
```

Join that network from the Mac and start:

```bash
aria_gen2 streaming start --interface wifi_sap --batch-period-ms 200
```

Use the viewer or recording sample above. Check a short test first, then finish with:

```bash
aria_gen2 streaming stop
```

## Troubleshooting notes from the project

If streaming fails, inspect device status and check whether a recording or
stream is already active:

```bash
aria_gen2 device status
```

Stop only the session you intend to stop before trying again. For network
streaming, this project used a phone or glasses hotspot. Check SDK network
requirements before trying a campus network.

If a terminal waits at `dquote>`, cancel with Ctrl+C and check for an unmatched
quote. Copy commands with straight quotes and replace every placeholder.

An SSL socket error can involve authentication. Check the cable, device listing
and `auth check` before changing certificates. In the recorded lab incident,
re-pairing had replaced certificates and the Companion App had to approve the
new pairing. Coordinate certificate removal and re-pairing with the device owner.

The recovery sequence used in that incident was:

```bash
aria_gen2 auth remove-certs
aria_gen2 auth pair
aria_gen2 auth check
```

This changes stored authentication, so use it as a deliberate recovery step.
The owner needs to be available to approve pairing.

Before deleting a recording from shared lab glasses, make sure its downloaded
copy opens and agree with the owner which recording can be removed. The command
for a single agreed recording is:

```bash
aria_gen2 recording delete -u RECORDING_UUID
```
