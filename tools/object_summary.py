#!/usr/bin/env python3
"""Summarise the final pose outputs. Raw recordings are not required."""
import csv
import json
import numpy as np
from project_paths import runs,run_dir,SUMMARIES


def main():
    """Keep sample coverage and camera disagreement separate from physical accuracy."""
    result = []
    for label,config in runs().items():
        directory = run_dir(label)
        info = json.loads((directory/"summary.json").read_text())
        with (directory/"pose.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        times = np.array([float(r['time_s']) for r in rows])
        positions = np.array([[float(r[f'object_m{i}3'] or 'nan') for i in range(3)] for r in rows])
        available=np.isfinite(positions).all(axis=1)
        # Recordings use a nominal 30 Hz pose clock. Coverage uses the requested interval,
        # including missing beginning/end samples. Stored rows alone are not the denominator.
        start,end = float(config['pose_from_s']),float(config['pose_to_s'])
        expected = int(np.floor((end-start)*30+1e-6))+1
        result.append(dict(label=label,mode=info['mode'],hand=config['hand'],
            requested_from_s=start,requested_to_s=end,first_saved_s=times[0],last_saved_s=times[-1],
            rows=len(rows),valid_object_positions=int(available.sum()),unavailable_object_positions=int((~available).sum()),
            expected_rows_at_30hz=expected,coverage_pct=round(min(100,available.sum()/expected*100),2),
            camera_paired_rows=info['paired_camera_samples'],
            displacement_cm=float(np.linalg.norm(positions[-1]-positions[0])*100) if available[0] and available[-1] else '',
            final_wrist_derived_turn_deg=rows[-1].get('wrist_turned_deg') or rows[-1]['turned_deg'],
            median_camera_disagreement_cm=info['median_disagreement_cm'] if info['median_disagreement_cm'] is not None else '',
            interval_source=config['interval_source'],physical_object_accuracy='unmeasured'))
    SUMMARIES.mkdir(parents=True,exist_ok=True)
    with (SUMMARIES/'object_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,result[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(result)
    print(f"Saved {len(result)} runs to outputs/summaries/object_summary.csv")


if __name__ == '__main__':
    main()
