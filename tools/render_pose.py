#!/usr/bin/env python3
"""Draw saved pose angles, rotation axes, displacement and example matrices.

Example: python3 tools/render_pose.py pour_02 Use --row for four panels across or
--formula for the matrix illustration.

The angle compares wrist orientation with its first retained reference. Displacement
comes from pose translations, including this checkout's fallback rules. The axis plot
describes the relative rotation direction and can be unstable near angles where the
formula is undefined.

The usual figure expresses the relative data in fixed wearer-facing axes when the
recording is available. See docs/deliverables.md for units and interpretation.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use shared carry-selection and turning calculations so this figure and the repeatability
# report apply the same helper.
from shared import carry_stretch, turn_degrees

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
# Read the run table to locate each label's recording and display reference time.
RUNS = REPO / "tools" / "object_runs.csv"



def window_of(label):
    """Find the recording and processing-window start for an object label."""
    # Match the output label, which can differ from its recording name for an additional
    # object.
    for r in csv.DictReader(RUNS.open()):
        if (r.get("label") or r["recording"]) == label:
            return r["recording"], float(r["start_s"])
    return None, None


def wearer_frame(label, A0):
    """Build a rotation from the pose's initial-reference axes to the display axes.

    A0 expresses the initial wrist directions in the room. The view rotation then
    expresses room directions across the wearer, away from them and up. Return None if
    that display frame is unavailable.
    """
    recording, start_s = window_of(label)
    if recording is None:
        return None
    # Load the display-frame helper only after confirming the recording exists.
    from view_frame import view_rotation
    # The returned gap reports the time difference to the glasses pose used for the display
    # axes.
    V, _gap = view_rotation(recording, start_s)
    return None if V is None else V @ A0


def formula(dest):
    """Draw the matrix layout and the column explanations included in this illustration.

    The brackets and coloured blocks are plot elements. Refer to docs/deliverables.md
    for the complete current file schema.
    """
    fig = plt.figure(figsize=(16.5, 5.6))
    BLUE, RED, GREY = "#1C7293", "#B85042", "#808080"

    # Draw the 4 by 4 pose-matrix illustration on the left.
    ax = fig.add_axes([0.01, 0.06, 0.345, 0.88])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    ax.text(0.5, 5.2, r"$T$", fontsize=42, va="center", ha="center")
    ax.text(1.6, 5.2, r"$=$", fontsize=32, va="center", ha="center")

    # Draw the matrix brackets as lines so they scale with the figure.
    for x, side in ((2.5, 1), (9.7, -1)):
        ax.plot([x, x], [1.4, 9.0], color="black", lw=2.6)
        ax.plot([x, x + 0.32 * side], [9.0, 9.0], color="black", lw=2.6)
        ax.plot([x, x + 0.32 * side], [1.4, 1.4], color="black", lw=2.6)

    ax.plot([6.45, 6.45], [1.8, 8.6], color="#CCCCCC", lw=1, ls=(0, (4, 4)))
    ax.plot([2.8, 9.4], [3.6, 3.6], color="#CCCCCC", lw=1, ls=(0, (4, 4)))

    ax.text(4.6, 7.2, r"$R$", fontsize=38, va="center", ha="center", color=BLUE)
    ax.text(4.6, 5.6, "which way it\nis turned",
            fontsize=12, va="center", ha="center", color=BLUE)
    ax.text(8.1, 7.2, r"$t$", fontsize=38, va="center", ha="center", color=RED)
    ax.text(8.1, 5.6, "where it is",
            fontsize=12, va="center", ha="center", color=RED)

    ax.text(4.6, 2.5, r"$0\;\;\;0\;\;\;0$", fontsize=22, va="center", ha="center", color=GREY)
    ax.text(8.1, 2.5, r"$1$", fontsize=22, va="center", ha="center", color=GREY)
    ax.text(6.1, 0.5, "the bottom row never changes, which is what makes it 4 by 4",
            fontsize=10, va="center", ha="center", color=GREY, style="italic")

    # Draw the column explanations beside the matrix illustration.
    ax = fig.add_axes([0.375, 0.06, 0.62, 0.88])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(0.0, 9.8, "one row per frame, nineteen columns",
            fontsize=12.5, va="center", ha="left", style="italic", color="#444444")

    # List the column names, descriptions and formulas used by this illustration. See
    # docs/deliverables.md for the complete current CSV schema.
    entries = [
        ("frame, time_s", "which frame it is and when it happened", None),
        ("m00 ... m23", "the matrix above, its top three rows read across", None),
        ("turned_deg", "how far it has turned since the touch",
         r"$\theta = \arccos\left(\frac{\mathrm{tr}\,R - 1}{2}\right)$"),
        ("axis_x, axis_y, axis_z", "the axis it turned about, as a unit vector",
         r"$\mathrm{axis} \;\propto\; R - R^{T}$"),
        ("grip_wander_cm", "how far the object slid inside the hand", None),
    ]
    y = 8.6
    for name, what, maths in entries:
        ax.text(0.0, y, name, fontsize=13.5, va="center", ha="left",
                family="monospace", color="#1A1A1A")
        ax.text(3.3, y, what, fontsize=12.5, va="center", ha="left", color="#333333")
        if maths:
            ax.text(8.4, y, maths, fontsize=15, va="center", ha="left")
        y -= 1.35

    ax.plot([0, 10], [1.65, 1.65], color="#DDDDDD", lw=1)
    ax.text(0.0, 1.05, "every row is measured from the moment the hand closed on it",
            fontsize=12, va="center", ha="left", color="#333333")
    ax.text(6.0, 1.05, r"$T_{\mathrm{rel}}(k) = T(0)^{-1}\, T(k)$",
            fontsize=15, va="center", ha="left")
    ax.text(0.0, 0.25, "the hand is put into room coordinates first",
            fontsize=12, va="center", ha="left", color="#333333")
    ax.text(6.0, 0.25, r"$T_{\mathrm{room},\,\mathrm{wrist}} = "
                       r"T_{\mathrm{room},\,\mathrm{device}}\; T_{\mathrm{device},\,\mathrm{wrist}}$",
            fontsize=15, va="center", ha="left")

    fig.savefig(dest, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load(label):
    """Read pose times, relative matrices, angles and axes, plus the initial room rotation."""
    f = OUT / f"object_{label}_pose.csv"
    if not f.exists():
        return None
    t, R, p, deg, axis = [], [], [], [], []
    # Read the first saved room rotation to recover the initial reference orientation.
    first = None
    for row in csv.DictReader(f.open()):
        m = np.array([float(row[f"m{i}{j}"]) for i in range(3) for j in range(4)]).reshape(3, 4)
        if first is None:
            first = np.array([float(row[f"room_m{i}{j}"]) for i in range(3) for j in range(3)]
                             ).reshape(3, 3)
        t.append(float(row["time_s"]))
        R.append(m[:, :3])
        p.append(m[:, 3])
        deg.append(float(row["turned_deg"]))
        # Keep missing rotation axes as NaNs so the plot leaves those samples undefined.
        axis.append([float(row[f"axis_{a}"]) if row[f"axis_{a}"] else np.nan
                     for a in "xyz"])
    return (np.array(t), np.stack(R), np.stack(p), np.array(deg), np.array(axis), first)


def matrix_text(T_rot, T_pos):
    """Format one 4 by 4 matrix as four aligned text rows."""
    lines = []
    for i in range(3):
        lines.append("  ".join(f"{v:7.3f}" for v in T_rot[i]) + f"  |{T_pos[i]:8.3f}")
    lines.append("  ".join(f"{v:7.3f}" for v in (0.0, 0.0, 0.0)) + f"  |{1.0:8.3f}")
    return "\n".join(lines)


def render(label, dest, row=False):
    got = load(label)
    if got is None:
        return None
    t, R, p, deg, axis, A0 = got
    t0 = t - t[0]

    # Express relative positions and rotations in the fixed wearer-facing display axes when
    # available.
    W = wearer_frame(label, A0)
    if W is None:
        # If no display frame is available, retain the initial-reference axes and label them
        # accordingly.
        names = ("tx", "ty", "tz")
        frame_note = "the axes are the wrist's at the touch, which differs between takes"
    else:
        p = p @ W.T
        # Rewrite a relative rotation in the display basis using W times R times W
        # transpose.
        R = np.einsum("ij,kjl,ml->kim", W, R, W)
        # Express rotation-axis directions in the same display basis. Missing values stay
        # missing.
        axis = axis @ W.T
        names = ("across the body", "away from the body", "up")
        frame_note = "x across the body, y away from the wearer, z up"

    # Convert saved translations from metres to centimetres for the movement plot.
    pc = p * 100

    # Use a two-by-two layout by default or four panels across with --row.
    if row:
        fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    else:
        fig, grid = plt.subplots(2, 2, figsize=(13, 9))
        axes = grid.ravel()

    # Plot orientation change from the reference. Shade the selected carry interval and
    # report its turning separately.
    ax = axes[0]
    ax.plot(t0, deg, color="#6D2E46", lw=2)
    span = carry_stretch(np.linalg.norm(pc, axis=1))
    carry_deg = float("nan")
    if span is not None:
        a, b = span
        ax.axvspan(t0[a], t0[b], color="#84B59F", alpha=0.25, lw=0)
        # Compare orientations with the carry's own first sample to calculate carry turning.
        carry_deg = max(turn_degrees(R[a].T @ R[k]) for k in range(a, b + 1))
    second = ("" if np.isnan(carry_deg)
              else f", {carry_deg:.0f} of them while it was moving")
    ax.set_title(f"how far it has turned since the touch\nreached "
                 f"{deg.max():.0f} degrees{second}", fontsize=11)
    if span is not None:
        ax.text(0.02, 0.96, "the green band is the carry", transform=ax.transAxes,
                fontsize=8.5, va="top", color="#2C5F2D")
    ax.set_xlabel("seconds from the start of the window")
    ax.set_ylabel("degrees")
    ax.grid(alpha=0.25)

    # Plot the three components of the relative rotation axis.
    ax = axes[1]
    for k, name in enumerate(names):
        ax.plot(t0, axis[:, k], lw=1.6, label=name)
    ax.set_ylim(-1.1, 1.1)
    ax.set_title("which way it has turned, the axis as a unit vector\n"
                 "steady lines mean one consistent axis", fontsize=11)
    ax.set_xlabel("seconds from the start of the window")
    ax.set_ylabel("component")
    ax.legend(fontsize=9, ncol=3, loc="lower right")
    ax.grid(alpha=0.25)

    # Plot displacement along each displayed coordinate direction.
    ax = axes[2]
    for k, name in enumerate(names):
        ax.plot(t0, pc[:, k], lw=1.8, label=name)
    moved = float(np.linalg.norm(pc[-1] - pc[0]))
    ax.set_title(f"where it has moved, the translation t\nfinished {moved:.0f} cm "
                 f"from where it started", fontsize=11)
    ax.set_xlabel("seconds from the start of the window")
    ax.set_ylabel("centimetres")
    ax.legend(fontsize=9, ncol=3)
    ax.grid(alpha=0.25)

    # Show selected saved matrices beside the curves.
    ax = axes[3]
    ax.axis("off")
    picks = [0, len(t) // 2, len(t) - 1]
    # Show the initial orientation separately from the relative matrices, whose first pose
    # is identity by construction.
    blocks = []
    if W is not None:
        blocks.append("which way it was facing at the touch\n"
                      + "\n".join("  ".join(f"{v:7.3f}" for v in W[i]) for i in range(3)))
    for i in picks:
        blocks.append(f"t = {t0[i]:5.2f} s   turned {deg[i]:5.1f} deg\n"
                      + matrix_text(R[i], p[i]))
    head = ("where it started, then the matrix at three moments" if W is not None
            else "the matrix itself, at three moments")
    ax.text(0.0, 1.0, head + "\n\n" + "\n\n".join(blocks),
            family="monospace", fontsize=8.6, va="top", ha="left", transform=ax.transAxes)
    ax.set_title("T = [R t ; 0 1], measured from the touch", fontsize=11)

    # State the plotted reference axes in the figure caption.
    fig.suptitle(f"{label}:  the object's SE(3) pose, frame by frame\n{frame_note}",
                 fontsize=13, y=0.99)
    fig.tight_layout()
    fig.savefig(dest, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"frames": len(t), "max_deg": float(deg.max()), "moved_cm": moved,
            "carry_deg": carry_deg}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to draw; default is all of them")
    ap.add_argument("--formula", action="store_true",
                    help="draw the algebra to outputs/se3_formula.png and stop")
    ap.add_argument("--row", action="store_true",
                    help="one row, which is the shape a slide has room for. The default is a grid")
    args = ap.parse_args()

    if args.formula:
        dest = OUT / "se3_formula.png"
        formula(dest)
        print(f"wrote {dest.relative_to(REPO)}")
        return 0

    mine = [r.get("label") or r["recording"]
            for r in csv.DictReader((REPO / "tools" / "object_runs.csv").open())]
    drawn = 0
    print(f"{'object':<16} {'frames':>7} {'turned':>8} {'carrying':>9} {'moved':>8}")
    for label in mine:
        if args.only and label not in args.only:
            continue
        dest = OUT / (f"object_{label}_pose_row.png" if args.row
                      else f"object_{label}_pose.png")
        got = render(label, dest, row=args.row)
        if got is None:
            print(f"{label:<16} no pose file, run tools/object_pose.py first")
            continue
        drawn += 1
        carry = ("    none" if np.isnan(got["carry_deg"]) else f"{got['carry_deg']:>8.0f}d")
        print(f"{label:<16} {got['frames']:>7} {got['max_deg']:>7.0f}d {carry} "
              f"{got['moved_cm']:>7.0f}cm")

    print(f"\ndrew {drawn} figures into outputs/")
    print("Run tools/object_pose.py --check to verify these matrices are genuine rotations.")
    return 0 if drawn else 1


if __name__ == "__main__":
    sys.exit(main())
