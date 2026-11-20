#!/usr/bin/env python3
"""Measure glasses movement during each configured processing window.

Read accepted VIO positions and calculate straight start-to-end displacement and
accumulated travel in room coordinates.

Run: python3 tools/object_head_motion.py This requires raw recordings and writes
outputs/summaries/object_head_motion.csv for the summary tool to read.
"""

from project_paths import artifact, saved_labels, label_for, SUMMARIES

import csv
import re
from pathlib import Path

import sys

import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import VioStatus, TrackingQuality
from shared import our_labels

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
OUT = SUMMARIES
RECORDINGS = REPO / "recordings"


def vrs_for(name):
    """Find the raw recording for a result label, trying shorter prefixes for additional
    objects.
    """
    hits = sorted(RECORDINGS.glob(f"{name}_*.vrs"))
    if not hits and "_" in name:
        hits = sorted(RECORDINGS.glob(f"{name.rsplit('_', 1)[0]}_*.vrs"))
    return hits[0] if hits else None


def head_motion(vrs, t_from, t_to):
    """Calculate start-to-end and accumulated glasses travel within one time window."""
    provider = data_provider.create_vrs_data_provider(str(vrs))
    rgb_id = provider.get_stream_id_from_label("camera-rgb")
    vio_id = provider.get_stream_id_from_label("vio")
    # Use the first colour frame as the time origin, matching the object run settings.
    first_ns = provider.get_image_data_by_index(rgb_id, 0)[1].capture_timestamp_ns

    ts, ps = [], []
    for i in range(provider.get_num_data(vio_id)):
        v = provider.get_vio_data_by_index(vio_id, i)
        # Keep glasses poses that pass the same two quality checks used by the position
        # pipeline.
        if v.status != VioStatus.VALID or v.pose_quality != TrackingQuality.GOOD:
            continue
        t = (v.capture_timestamp_ns - first_ns) / 1e9
        if t < t_from or t > t_to:
            continue
        M = np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                       .to_matrix()).reshape(4, 4)
        ts.append(t)
        ps.append(M[:3, 3])
    if len(ps) < 2:
        return None
    p = np.stack(ps)
    return dict(
        poses=len(p),
        head_net_cm=float(np.linalg.norm(p[-1] - p[0]) * 100),
        head_path_cm=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() * 100),
    )



def main():
    mine = our_labels()
    rows = []
    for traj in sorted((artifact(label, "trajectory.csv") for label in saved_labels("trajectory.csv"))):
        name = label_for(traj)
        if name not in mine:
            continue
        vrs = vrs_for(name)
        if vrs is None:
            print(f"{name}: no recording, skipped")
            continue
        times = [float(r["time_s"]) for r in csv.DictReader(traj.open())]
        m = head_motion(vrs, min(times), max(times))
        if m is None:
            print(f"{name}: no usable poses in the window, skipped")
            continue
        rows.append(dict(recording=name, t_from=min(times), t_to=max(times), **m))
        print(f"{name:<12} window {min(times):5.2f} to {max(times):5.2f} s   "
              f"head moved {m['head_net_cm']:5.1f} cm net, {m['head_path_cm']:6.1f} cm travelled")

    if not rows:
        raise SystemExit("nothing to write")
    path = OUT / "object_head_motion.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
