#!/usr/bin/env python3
"""Plot a saved object path and its wrist-derived turning angle in one figure."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from animate_pose import load, broken_path
from project_paths import run_dir, runs


def render(label):
    """Read pose.csv directly so this figure agrees with the live video."""
    summary, times, positions, _, angles, _ = load(label)
    path = broken_path((positions-positions[0])*100,times)
    fig, axes = plt.subplots(1,2,figsize=(11,4.5))
    axes[0].plot(path[:,0],path[:,1],color="#555555")
    axes[0].scatter(0,0,color="green",label="start")
    if np.isfinite(path[-1,:2]).all():
        axes[0].scatter(path[-1,0],path[-1,1],color="black",label="end")
    else:
        axes[0].text(.02,.95,'Ending object position unavailable',transform=axes[0].transAxes,va='top')
    axes[0].set(xlabel="room x from start (cm)",ylabel="room y from start (cm)",title="Object point seen from above")
    axes[0].set_aspect("equal",adjustable="datalim");axes[0].legend()
    if summary["mode"] == "camera_control":
        axes[1].text(.5,.5,"Object orientation is unavailable.\nThis bowl is not held by the wrist.",ha="center",va="center",transform=axes[1].transAxes)
        axes[1].set_axis_off()
    else:
        clock = times-times[0]
        angle_path = broken_path(np.c_[clock,angles,np.zeros(len(clock))],times)
        axes[1].plot(angle_path[:,0],angle_path[:,1],color="#065A82")
        axes[1].set(xlabel="seconds since reference",ylabel="full 3D turn (degrees)",title="Turning inferred from the wrist")
        axes[1].grid(alpha=.25)
    fig.suptitle(f"{label}: "+("camera control" if summary["mode"]=="camera_control" else
        "object-image position correction; wrist-derived turning" if summary.get('position_method') else "fixed wrist-to-object relationship assumed"))
    fig.tight_layout();fig.savefig(run_dir(label)/"pose.png",dpi=140);plt.close(fig)
    print(f"{label}: pose.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("only",nargs="*")
    for label in p.parse_args().only or list(runs()):
        render(label)
