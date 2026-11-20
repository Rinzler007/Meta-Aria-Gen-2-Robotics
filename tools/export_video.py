#!/usr/bin/env python3
"""Export a recording's colour video to MP4 with a visible timestamp.

Example: python3 tools/export_video.py scoop_01 pour_02 Use --full-res to keep the
original image dimensions.

The timestamp is seconds from the first colour frame, matching the project's saved
tables. Exports go beside each recording's other results in outputs/original/ and require the raw recordings.
"""

from project_paths import artifact

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import cv2

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain

# Default to the twelve selected October takes. The excluded grip_03 is replaced by
# grip_03b.
OCTOBER = ["scoop_01", "scoop_02", "scoop_03",
           "pour_01", "pour_02", "pour_03",
           "pick_01", "pick_02", "pick_03",
           "grip_01", "grip_02", "grip_03b"]

# Halve image width and height by default to make smaller video exports.
SCALE = 0.5

# Use ffmpeg's quality setting for the H.264 export. Lower CRF values request higher quality
# and usually larger files.
CRF = 23


def annotate(frame, seconds):
    """Draw the elapsed recording time on a dark background in the top-left corner."""
    out = frame.copy()
    label = f"t = {seconds:5.2f} s"
    h, w = out.shape[:2]
    # Size the dark timestamp background from the text dimensions.
    scale = max(0.6, w / 1400.0)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = int(8 * scale)
    cv2.rectangle(out, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(out, label, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def export(vrs_path, dest, scale=SCALE, crf=CRF):
    """Export one colour stream as an MP4 and return the output size in bytes."""
    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    rgb_id = provider.get_stream_id_from_label("camera-rgb")
    n = provider.get_num_data(rgb_id)
    first_ns = provider.get_first_time_ns(rgb_id, TimeDomain.DEVICE_TIME)
    last_ns = provider.get_last_time_ns(rgb_id, TimeDomain.DEVICE_TIME)
    duration = (last_ns - first_ns) / 1e9
    fps = n / duration if duration > 0 else 30.0

    # Read one colour frame to determine the image dimensions.
    probe = provider.get_image_data_by_index(rgb_id, 0)[0].to_numpy_array()
    h, w = probe.shape[:2]
    ow, oh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2   # Keep dimensions even for this video encoder.

    # Send raw frames directly to ffmpeg through a pipe.
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{ow}x{oh}", "-r", f"{fps:.4f}",
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        # Use a widely supported video pixel format.
        "-pix_fmt", "yuv420p",
        # Put playback metadata near the file start to support progressive playback.
        "-movflags", "+faststart",
        str(dest),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for i in range(n):
        data, rec = provider.get_image_data_by_index(rgb_id, i)
        if not data.is_valid():
            continue
        img = data.to_numpy_array()
        if (ow, oh) != (w, h):
            # Average image areas while shrinking to reduce sampling artefacts.
            img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA)
        img = annotate(img, (rec.capture_timestamp_ns - first_ns) / 1e9)
        proc.stdin.write(np.ascontiguousarray(img).tobytes())

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {vrs_path.name}")
    return dest.stat().st_size, n, duration, (ow, oh)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="recording names, default is the October set")
    ap.add_argument("--full-res", action="store_true", help="do not halve the resolution")
    ap.add_argument("--crf", type=int, default=CRF, help=f"quality, lower is bigger (default {CRF})")
    args = ap.parse_args()

    # Locate recordings and videos relative to this script's repository.
    repo = Path(__file__).resolve().parent.parent
    recordings = repo / "recordings"

    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        print("ffmpeg not found. brew install ffmpeg", file=sys.stderr)
        return 1

    names = args.names or OCTOBER
    scale = 1.0 if args.full_res else SCALE

    total = 0
    print(f"{'recording':12} {'frames':>7} {'seconds':>8} {'size':>10}  resolution")
    for name in names:
        found = sorted(recordings.glob(f"{name}_*.vrs")) or sorted(recordings.glob(f"{name}.vrs"))
        if not found:
            print(f"{name:12}  not found in {recordings}", file=sys.stderr)
            continue
        dest = artifact(name, "recording.mp4")
        size, n, dur, (ow, oh) = export(found[0], dest, scale=scale, crf=args.crf)
        total += size
        print(f"{name:12} {n:>7} {dur:>8.1f} {size/1e6:>8.1f} MB  {ow}x{oh}")

    print(f"\n{len(names)} videos, {total/1e6:.0f} MB total, in outputs/original/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
