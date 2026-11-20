#!/usr/bin/env python3
"""Export saved per-frame clouds as PLY files for a 3D viewer.

Example: python3 tools/export_ply.py scoop_01 pour_02

The NPZ inputs already contain the points in room coordinates. This stacks them and
writes an ASCII PLY beside each archive. Raw recordings are not required.
"""

from project_paths import artifact, saved_labels, label_for, SUMMARIES

import argparse
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = SUMMARIES


def write_ply(path, pts):
    """Write XYZ points as an ASCII PLY with no mesh faces or colour attributes."""
    with path.open("w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x:.5f} {y:.5f} {z:.5f}\n")


def main():
    # Read optional object labels from the command line.
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to export; default is all of them")
    only = set(ap.parse_args().only)
    files = sorted((artifact(label, "clouds.npz") for label in saved_labels()))
    if not files:
        raise SystemExit("no cloud files in outputs/")

    n = 0
    for npz in files:
        name = label_for(npz)
        if only and name not in only:
            continue
        z = np.load(npz)
        # Stack the room-coordinate surface arrays into one list of XYZ points. The PLY
        # export loses their frame grouping; the NPZ preserves it.
        pts = np.vstack([z[k] for k in sorted(z.files) if k.startswith("frame_")])
        out = artifact(name, "cloud_world.ply")
        write_ply(out, pts)
        print(f"{out.name}: {len(pts):,} points")
        n += 1
    if only and not n:
        raise SystemExit(f"no cloud files matching: {', '.join(sorted(only))}")
    print(f"\nwrote {n} file{'s' if n != 1 else ''}")


if __name__ == "__main__":
    main()
