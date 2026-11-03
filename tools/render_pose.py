#!/usr/bin/env python3
"""Draw the SE(3) pose, so the 4 by 4 matrices can be looked at.

`tools/object_pose.py` writes one matrix per frame. Sixteen numbers per row is the right
thing to hand a robot and the wrong thing to put in front of a person. This draws it.

    python3 tools/render_pose.py              # every recording, a two by two grid
    python3 tools/render_pose.py pour_02      # just this one
    python3 tools/render_pose.py --row        # the same four panels in one row, for a slide
    python3 tools/render_pose.py --formula    # the matrix and every column of the pose file

The four panels.

**How far it has turned** since your hand closed on it, in degrees. One number out of
nine, taken from the trace, because a rotation turns by a definite amount whatever axis it
turns about.

**Which way it has turned**, as the three components of a unit vector. Flat lines mean the
object kept turning about one axis, which is what pouring looks like. Scribble means the
turn is too small for its axis to mean anything, since an axis is undefined at zero.

**Where it has moved**, the three components of t, in centimetres.

**Which axes are these ?** The pose file measures every frame from the touch, so the axes
inside it are the wrist's own axes at the instant the hand closed on the object. The wrist
was held at a different angle in every take, so the same carry across a table came out on a
different axis in each picture and the three takes of one task could not be read against
each other. Here the picture is turned into the wearer's own axes before anything is drawn,
so x runs across the body, y runs away from the wearer and z runs up, in every recording.
`tools/view_frame.py` works that turn out and `tools/animate_pose.py` has always drawn the
videos this way. The file itself is untouched and still carries both.

**The matrix itself** at the start, the middle and the end, so the numbers a robot would
read sit beside the curves that describe them. Above those three sits the way the object
was already facing when the hand closed on it, taken from the `room_m` block. The three
blocks under it are measured from that moment, so the first of them is the identity by
construction and says nothing about how the object was being held. An arm told only that a
jug turned 94 degrees still has to be told which way the jug was pointing, so that goes
where a reader meets it first.

`--formula` writes `outputs/se3_formula.png`, which draws the matrix next to every column of
the pose file and the algebra each one came from.

To see the pose moving, `tools/animate_pose.py` plays the recording beside the object's axes
turning in the room.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One copy of the carry test, shared with tools/repeatability.py so the two can never
# disagree about which part of a demonstration is the carry.
from shared import carry_stretch, turn_degrees

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
# The view frame is built from where the wearer was facing when the window opened, so we
# need to know which recording a label came from and which second that was.
RUNS = REPO / "tools" / "object_runs.csv"



def window_of(label):
    """The recording a label was cut from and the second its window opened."""
    # One recording can carry two objects, for eg. the spoon being moved and the bowl it is
    # moved into, so the label is what we match on and the recording comes back beside it.
    for r in csv.DictReader(RUNS.open()):
        if (r.get("label") or r["recording"]) == label:
            return r["recording"], float(r["start_s"])
    return None, None


def wearer_frame(label, A0):
    """The rotation that carries this pose file's own axes into the wearer's axes.

    It is two turns applied one after the other. The pose file measures everything from the
    touch, so its axes are the wrist's axes at the moment the hand closed. The wrist sat
    at a different angle in every take. `A0` is the room rotation of that first frame, so
    multiplying by it undoes the first turn and puts us back in the room. The room's own
    horizontal directions were then picked by the odometry from wherever the wearer happened
    to be standing when the session began, so `view_rotation` turns those about the vertical
    until x runs across the body, y runs away from the wearer and z runs up.

    Both pieces are rotations, so every distance and every angle in the figure is exactly
    what it was. Only the names on the axes change. The first panel cannot move at all,
    since rewriting a rotation in other axes leaves its trace alone.

    We return None when the recording has no good pose at the moment the window opened. The
    caller then leaves the axes as they are and says so on the picture, because a frame we
    could not work out is worse than no frame if nobody is told.
    """
    recording, start_s = window_of(label)
    if recording is None:
        return None
    # Imported down here and not at the top, because view_frame pulls in the Aria libraries
    # and a person redrawing a figure should not have to wait for those to load when the
    # answer is going to be None anyway.
    from view_frame import view_rotation
    # The second value is how far it had to reach for a good pose, which view_frame explains.
    V, _gap = view_rotation(recording, start_s)
    return None if V is None else V @ A0


def formula(dest):
    """Draw what is actually inside a pose file, so the csv can be read without guessing.

    The file has nineteen columns and the names on their own say very little. This puts the
    matrix on the left and every column beside it, with the piece of algebra that produced
    it where there is one. A formula with no column next to it tells a reader nothing about
    the file they have been handed, so none are shown here on their own.

    Matplotlib's maths renderer has no matrix environment, so the brackets and the blocks
    inside them are drawn by hand.
    """
    fig = plt.figure(figsize=(16.5, 5.6))
    BLUE, RED, GREY = "#1C7293", "#B85042", "#808080"

    # ---- the matrix itself, on the left -------------------------------------------
    ax = fig.add_axes([0.01, 0.06, 0.345, 0.88])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    ax.text(0.5, 5.2, r"$T$", fontsize=42, va="center", ha="center")
    ax.text(1.6, 5.2, r"$=$", fontsize=32, va="center", ha="center")

    # The square brackets, three strokes each, drawn in axis coordinates so they scale
    # with the figure. Tying them to a font would break the moment the size changed.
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

    # ---- every column of the file, on the right ------------------------------------
    ax = fig.add_axes([0.375, 0.06, 0.62, 0.88])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(0.0, 9.8, "one row per frame, nineteen columns",
            fontsize=12.5, va="center", ha="left", style="italic", color="#444444")

    # Each entry is the column name, what it holds and the algebra behind it where there
    # is any. The name is set in a typewriter face so it matches the csv header exactly.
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
    """Time, the rotation, the translation and the stored angle, for every frame."""
    f = OUT / f"object_{label}_pose.csv"
    if not f.exists():
        return None
    t, R, p, deg, axis = [], [], [], [], []
    # The room rotation of the first frame. Every row of the file is measured from that
    # frame, so this is the one thing we need to be able to undo it again.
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
        # The axis is blank on the first frame, where there is no rotation to have an axis.
        axis.append([float(row[f"axis_{a}"]) if row[f"axis_{a}"] else np.nan
                     for a in "xyz"])
    return (np.array(t), np.stack(R), np.stack(p), np.array(deg), np.array(axis), first)


def matrix_text(T_rot, T_pos):
    """One 4 by 4 matrix as text, laid out so the four rows line up under each other."""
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

    # Into the wearer's axes, so that two takes of one task can be laid side by side. See
    # wearer_frame above for what the turn is made of and why nothing measurable moves.
    W = wearer_frame(label, A0)
    if W is None:
        # No view frame to be had. We draw the file exactly as it is and name the axes after
        # the matrix columns, so nobody reads a direction into a picture that has none.
        names = ("tx", "ty", "tz")
        frame_note = "the axes are the wrist's at the touch, which differs between takes"
    else:
        p = p @ W.T
        # Each frame's rotation rewritten in the new axes. R becomes W R W transposed, which
        # is one matrix multiply on each side, written as a single einsum over all frames.
        R = np.einsum("ij,kjl,ml->kim", W, R, W)
        # The axis of a turn is a direction like any other, so it rides along with the rest.
        # A blank axis on the first frame stays blank, since nan survives a multiply.
        axis = axis @ W.T
        names = ("across the body", "away from the body", "up")
        frame_note = "x across the body, y away from the wearer, z up"

    # Centimetres, because the translation is the one part of this a person can picture and
    # metres put every interesting number three decimal places down.
    pc = p * 100

    # Two by two to read on a screen. One row when it has to sit under the text on a slide.
    if row:
        fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    else:
        fig, grid = plt.subplots(2, 2, figsize=(13, 9))
        axes = grid.ravel()

    # --- how far it has turned ---------------------------------------------------------
    # Which part of this was the carry ? A demonstration has two parts. You pick the object
    # up, you may hold it still for a while, then you take it somewhere. The wrist turns
    # during both. Counting only from the touch mixes them, so two takes of one action come
    # out far apart when one of them held still for longer. We shade the carry and we print
    # both numbers, so nobody compares two takes using the mixed one by mistake.
    ax = axes[0]
    ax.plot(t0, deg, color="#6D2E46", lw=2)
    span = carry_stretch(np.linalg.norm(pc, axis=1))
    carry_deg = float("nan")
    if span is not None:
        a, b = span
        ax.axvspan(t0[a], t0[b], color="#84B59F", alpha=0.25, lw=0)
        # Measured from the first frame of the carry, so the holding before it is left out.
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

    # --- which way -----------------------------------------------------------------------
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

    # --- where it has moved --------------------------------------------------------------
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

    # --- the matrix itself ----------------------------------------------------------------
    ax = axes[3]
    ax.axis("off")
    picks = [0, len(t) // 2, len(t) - 1]
    # The way the object was already facing when the hand closed on it. Every block under
    # it is measured from this moment, so every one of them starts at the identity and says
    # nothing at all about how the object was being held to begin with. An arm told only
    # that a jug turned 94 degrees still has to be told which way the jug was pointing, so
    # this one goes at the top where a reader meets it first. Its three columns are the
    # object's own x, y and z written in the wearer's axes.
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

    # The caption says which axes the reader is looking at, because the picture is honest
    # only if the frame it is drawn in is written on it.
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
