#!/usr/bin/env python3
"""Show one camera-recovered surface snapshot as a diagnostic picture.

Each dot is one accepted 3D location on the visible surface. This picture helps
inspect the stereo measurements used to initialise the wrist-offset method.
"""
import argparse
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from project_paths import artifact, runs, run_dir


def render(label):
    """Show the source snapshot nearest initialisation, rather than the largest mask."""
    config=runs()[label]
    target=float(config['prompt_s'])
    summary=run_dir(label)/'summary.json'
    if summary.is_file():
        info=json.loads(summary.read_text())
        if info['trajectory_sha256']==hashlib.sha256(artifact(label,'trajectory.csv').read_bytes()).hexdigest():
            observation=info.get('initial_observation')
            if observation is not None:target=observation['time_s']
    with np.load(artifact(label,"clouds.npz")) as archive:
        keys = sorted((k for k in archive.files if k.startswith("frame_")),key=lambda k:int(k.split('_')[1]))
        world=archive['trajectory_world']
        if len(keys)!=len(world):
            raise ValueError(f'{label}: source cloud-to-frame mapping is inconsistent')
        source_times=float(config['start_s'])+world[:,0]/30.
        index=int(np.argmin(abs(source_times-target)))
        key=keys[index];source_time=float(source_times[index])
        points=archive[key]
    points = points[np.isfinite(points).all(axis=1)]
    cm = (points-np.median(points,axis=0))*100
    fig,axes = plt.subplots(1,2,figsize=(10,4.5))
    for ax,(x,y,title) in zip(axes,((0,1,"Seen from above"),(0,2,"Seen from the side"))):
        ax.scatter(cm[:,x],cm[:,y],s=2,alpha=.4,color="#36454F")
        ax.set_aspect("equal",adjustable="datalim")
        ax.set(xlabel=f"room {'xyz'[x]} from snapshot median (cm)",ylabel=f"room {'xyz'[y]} from snapshot median (cm)",title=title)
        ax.grid(alpha=.2)
    fig.suptitle(f"{label}: {len(points):,} surface points near initialisation at {source_time:.2f} s")
    fig.text(.5,.015,"One dot is one accepted stereo measurement. Noise, occlusion and mask errors affect the recovered surface.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(artifact(label,"cloud.png"),dpi=140);plt.close(fig)
    print(f"{label}: cloud.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("only",nargs="*")
    for label in p.parse_args().only or list(runs()):
        render(label)
