#!/usr/bin/env python3
"""Rebuild the final outputs from saved camera measurements and raw wrist tracking.

The camera notebook is an earlier stage. This runner does not repeat expensive
segmentation and stereo unless you explicitly run run_all_objects.py first.
"""
import argparse
import subprocess
import sys
from project_paths import REPO,runs,run_dir


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('only',nargs='*',help='run labels; default all')
    p.add_argument('--jobs',type=int,default=2,help='independent video processes; default 2')
    p.add_argument('--comparison',action='store_true',help='also regenerate the original-camera versus wrist comparison')
    p.add_argument('--skip-videos',action='store_true',help='rebuild numerical results and figures only')
    args=p.parse_args()
    labels=args.only or list(runs())
    unknown=set(labels)-set(runs())
    if args.jobs < 1:
        p.error('jobs must be positive')
    if unknown:
        p.error(f'unknown labels: {sorted(unknown)}')
    def run(tool,*options):
        subprocess.run([sys.executable,str(REPO/'tools'/tool),*options],cwd=REPO,check=True)
    corrected=[label for label in labels if runs()[label].get('tracking_mode')=='object_image_stereo']
    if corrected:
        run('track_object.py',*corrected)
    run('object_pose.py',*labels,'--overwrite')
    run('object_pose.py',*labels,'--check')
    run('render_pose.py',*labels)
    run('render_object_cloud.py',*labels)
    if not args.skip_videos:
        run('animate_pose.py',*labels,'--jobs',str(args.jobs))
    held=[label for label in labels if runs()[label]['pose_mode']=='wrist_offset']
    if held and args.comparison:
        run('compare_pose.py',*held)
        if not args.skip_videos:
            run('animate_pose.py',*held,'--compare','--jobs',str(args.jobs))
    # A project-wide summary is useful only when all configured pose files exist.
    if all((run_dir(label)/'pose.csv').is_file() for label in runs()):
        run('object_summary.py')


if __name__=='__main__':
    main()
