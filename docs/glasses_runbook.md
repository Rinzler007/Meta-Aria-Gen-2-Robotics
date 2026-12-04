# Use the glasses

[Start here](../README.md) | [Process a recording](running.md) | [Recording list](recordings.md)

The project starts with a recording saved by the Meta Aria Gen 2 glasses. That file contains the camera videos and the hand and glasses tracking used by the code.

This guide covers the steps before processing: connect the glasses, record the task and download the file. Once the file is on the computer, the pipeline can process it without keeping the glasses connected.

The commands below are the device commands used in this project. Hardware was not available to rerun them during this documentation edit. Use the installed command's `--help` if working with a different SDK version.

## 1. Open the environment

Open a terminal in the repository root:

```bash
ARIA="$PWD"
mkdir -p "$ARIA/recordings"
source ~/projectaria_gen2_python_env/bin/activate
python3 -m pip install -r "$ARIA/requirements.txt"
```

`ARIA` is a shortcut for the project folder in this terminal. Set it again if you open another terminal. On a new computer, create the Python environment first as described in the [running guide](running.md#set-up-python).

The device commands come from the Aria client SDK. Project Aria Tools is the separate library that reads saved recordings in our pipeline.

## 2. Connect the glasses

Connect the glasses to the laptop and check:

```bash
aria_gen2 device list
aria_gen2 auth check
```

The first command lists detected devices. The second checks the laptop's saved permission to use the glasses.

If the laptop is already paired and both checks work, continue to recording. On a new laptop:

```bash
aria_gen2 auth pair
```

The person holding the Companion App must approve the pairing. In this lab's setup, pairing again replaced the laptop's certificate and required approval again. Check an existing pairing before replacing it.

## 3. Record the task

Choose a useful recording name:

```bash
aria_gen2 recording start --profile profile10 --recording-name cup_demo_01
```

Perform the task, then stop:

```bash
aria_gen2 recording stop
aria_gen2 recording list
```

This project used profile 10 for colour video and hand readings at about 30 per second. The stream checker reads the actual rates from the file. Similar rates do not mean that all readings have exactly matching timestamps.

For a new recording, allow a short still period at the beginning so glasses tracking can settle. Keep the working hand and object visible during pickup, movement and placement. The current handover uses existing recordings and does not require another lab visit.

## 4. Copy the recording

List the recordings and use the identifier of the one you want. Read the download options first:

```bash
aria_gen2 recording download --help
aria_gen2 recording download -u RECORDING_UUID -o "$ARIA/recordings"
```

Replace `RECORDING_UUID` with the actual identifier from the list. It is a placeholder, not the recording's name. Downloaded filenames usually include the chosen name followed by a date and time.

## 5. Check the recording

Open the saved file in Meta's viewer. For an existing project file:

```bash
aria_rerun_viewer --vrs "$ARIA/recordings/pour_02_20261008_150106.vrs"
```

Use your actual downloaded filename for a new recording. The viewer can show hand-joint points over the footage. Those points come from Meta's recorded hand tracker.

Check the streams from the repository root:

```bash
python3 tools/check_recordings.py recordings/*.vrs
```

Now follow [adding a recording](running.md#add-a-recording). Choose a window, prompt, hand and reviewed holding interval in the run table. The code does not automatically choose the best camera-correction setting for new footage.

To open the notebook interactively:

```bash
cd "$ARIA/notebooks"
jupyter notebook
```

Open `object_pipeline.ipynb` and read the settings cell before running it. The batch tool can apply the run-table settings instead.

## Optional: record without a cable

The project tested starting a recording while connected, then unplugging:

```bash
aria_gen2 recording start --profile profile10 --recording-name untether_test
```

Unplug, perform a short test and reconnect. Then stop and list:

```bash
aria_gen2 recording stop
aria_gen2 recording list
```

Download the file and check its full duration before relying on this setup for a longer session.

## Optional: live streaming

Streaming sends current readings to the computer while the glasses are running. The final object pipeline instead processes saved VRS recordings. Streaming is not part of the standard pose rebuild.

To get Meta's sample scripts:

```bash
python3 -m aria.extract_sdk_samples --output "$ARIA/vendor"
```

These are Meta's scripts. The local `vendor/` folder is ignored by Git.

### USB

Stop any recording that you intend to finish, then start the stream:

```bash
aria_gen2 recording stop
aria_gen2 streaming start
```

In another terminal with the project environment active:

```bash
aria_streaming_viewer --real-time --interpolate --rerun-memory-limit 4GB
```

Stop when finished:

```bash
aria_gen2 streaming stop
```

Meta's sample can receive the stream:

```bash
python3 "$ARIA/vendor/projectaria_client_sdk_samples_gen2/device_streaming.py"
```

It can also save received data as a VRS file:

```bash
python3 "$ARIA/vendor/projectaria_client_sdk_samples_gen2/device_streaming.py" \
  --record-to-vrs "$ARIA/recordings"
```

### Phone hotspot

Replace the network name and password:

```bash
aria_gen2 device wifi scan
aria_gen2 device wifi connect --ssid "HOTSPOT_NAME" --password 'HOTSPOT_PASSWORD'
```

Connect the laptop to the same network, then start:

```bash
aria_gen2 streaming start --interface wifi_sta --batch-period-ms 200
```

Use the viewer or sample above. Check that frames still arrive after unplugging. Reconnect and stop streaming after the test.

### Glasses hotspot

```bash
aria_gen2 device hotspot start
aria_gen2 device hotspot status
```

Join that network from the laptop, then start:

```bash
aria_gen2 streaming start --interface wifi_sap --batch-period-ms 200
```

Use the viewer or sample above. Finish with:

```bash
aria_gen2 streaming stop
```

## If something fails

Check the cable, device list and saved authentication first. To see whether the device already has an active session:

```bash
aria_gen2 device status
```

Stop only the session you mean to stop. The network experiments used a phone or glasses hotspot. Campus-network behaviour was not established by this project.

If the terminal shows `dquote>`, it is waiting for a closing quotation mark. Press Ctrl+C, check the quotes and try again. Copy straight quotes and replace every placeholder.

An SSL socket error can involve authentication. In the lab incident, pairing again had replaced the laptop certificate. The device owner had to approve pairing through the Companion App.

The recovery commands used in that incident were:

```bash
aria_gen2 auth remove-certs
aria_gen2 auth pair
aria_gen2 auth check
```

These change saved authentication. Use them deliberately with the owner available to approve pairing, rather than as the first response to every connection issue.

## Remove a recording from the device

First confirm that its downloaded copy opens. Agree with the device owner which recording can be removed. For that one recording:

```bash
aria_gen2 recording delete -u RECORDING_UUID
```

This deletes from the shared glasses. It is not needed to process a downloaded file.
