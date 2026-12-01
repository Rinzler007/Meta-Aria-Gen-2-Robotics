#!/usr/bin/env python3
"""Rebuild saved poses from raw tracking and compare every saved value.

This tests reproducibility and arithmetic. It does not measure physical object accuracy.
"""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from object_pose import build_run,check
from project_paths import run_dir,runs


def audit(label):
    """Rebuild in a temporary folder, leaving the reviewed pose file untouched."""
    directory=run_dir(label)
    with (directory/'pose.csv').open() as stream:
        saved=list(csv.DictReader(stream))
    with tempfile.TemporaryDirectory() as scratch:
        metadata=build_run(label,Path(scratch),overwrite=True)
        with (Path(scratch)/'pose.csv').open() as stream:
            rebuilt=list(csv.DictReader(stream))
    if saved!=rebuilt:
        raise ValueError(f'{label}: raw reconstruction differs from saved pose.csv')
    # A quaternion implementation provides a separate check on the trace-based angle.
    # Finite precision in SDK matrices means the two formulas need a small tolerance.
    discrepancies=[]
    if metadata['mode']=='wrist_offset':
        initial=np.asarray(metadata['initial_object_pose_room'])[:3,:3]
        for row in saved:
            prefix='prediction' if metadata.get('position_method') else 'object'
            current=np.array([[float(row[f'{prefix}_m{i}{j}']) for j in range(3)] for i in range(3)])
            angle=np.degrees(Rotation.from_matrix(initial.T@current).magnitude())
            expected=row.get('wrist_turned_deg') or row['turned_deg']
            discrepancies.append(abs(angle-float(expected)))
        if max(discrepancies)>.01:
            raise ValueError(f'{label}: trace and quaternion angles disagree by more than 0.01 degrees')
    check([label])
    report=dict(label=label,rows=len(saved),raw_rebuild_identical=True,
        max_trace_quaternion_difference_deg=max(discrepancies) if discrepancies else None,
        orientation_reference='chosen room-aligned axes at reference',
        physical_object_accuracy='unmeasured',return_angle_forced_to_zero=False)
    (directory/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'{label}: raw rebuild identical',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('only',nargs='*',help='labels; default all')
    args=p.parse_args()
    for label in args.only or list(runs()):
        audit(label)
