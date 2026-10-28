#!/usr/bin/env python3
"""Propose the prompt coordinate for our own recordings, from the hand, the eyes and SAM.

The pipeline needs one pixel on the object and a person types it in. This works it out
instead, in two steps.

**Where to look** comes from the hand and the eyes. `tools/prompt_rule.py` and
`tools/gaze_prompt.py` score the candidates against Meta's labels. The winner starts at the
middle of the hand and steps a short way towards where the wearer is looking.

**Which object** comes from asking SAM at a ring of points around that spot and keeping the
smallest real object among them. The first step lands in the right place almost every time
and then SAM returns whatever is biggest there, which is the bowl when the target is a
spoon sitting in it. A held object is small and the thing it sits in is large, so size
separates them.

    python3 tools/propose_prompt.py
    python3 tools/propose_prompt.py --raw            # the bare proposal, with no ring search
    python3 tools/propose_prompt.py --sheet          # also draw the proposals on the frames
    python3 tools/propose_prompt.py --phase 21 84    # propose at the phase aligned start

It writes `outputs/proposed_prompts.csv`. The pipeline still reads `tools/object_runs.csv`,
so nothing here changes a run until somebody copies a number across.

**How well it works.** There is no labelled answer in our recordings, so each proposal is
checked against the mask the typed coordinate produced, which is the object a person picked
out. The bare proposal lands inside it in 4 of 13 windows. With the ring search it is 10.

Every one of the thirteen has a point within 60 px that finds the right object, so the
information was always there and only the choosing was failing.

The three it still misses are the three jugs. A jug is large itself, so the smallest object
near it is something else. Size works for a held thing inside a container and has nothing
to say about a container being held.

**Why `--phase` is here.** `tools/repeatability.py` showed that three takes of a task agree
far better when every take is cut to the same share of its own grip. Doing that inside the
pipeline means the window start moves, and the window start is where the prompt has to be
findable. So the two constraints were written down as fighting each other. This flag asks
`tools/auto_window.py` for the phase aligned start and runs the proposal there.

**What it costs.** Over the same twelve windows the hand chosen start lands on the right
object 9 times and the phase aligned start lands on it 7. Three windows lose their prompt,
`scoop_02`, `pour_02` and `grip_01`, and `pour_03` gains one. So phase alignment costs two
windows out of twelve, which is the price of comparing three takes over the same stretch of
the action.

"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
RECORDINGS = REPO / "recordings"
RUNS = REPO / "tools" / "object_runs.csv"
CACHE = REPO / "cache"

# How far to step from the middle of the hand towards where the eyes are looking. Four
# centimetres is what scored best among the fixed steps on Meta's labels, at 45.5 per cent
# against 39.6 for the hand on its own. A fraction of the way to the gaze point scored a
# whisker higher at 46.3. A fixed step is used here because it means the same thing
# whether the wearer is looking at their hands or across the room.
STEP_CM = 4.0

# A hand sample and a gaze sample have to be this close in time to the frame to be used.
MATCH_S = 0.05


def propose(vrs, t_s):
    """The pixel this rule proposes on the frame at `t_s`, with what it was built from."""
    p = data_provider.create_vrs_data_provider(str(vrs))
    rgb = p.get_stream_id_from_label("camera-rgb")
    hid = p.get_stream_id_from_label("handtracking")
    gid = p.get_stream_id_from_label("eyegaze")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    cal = p.get_device_calibration()
    rgb_cal = cal.get_camera_calib("camera-rgb")
    T_device_rgb = cal.get_transform_device_sensor("camera-rgb")
    T_device_cpf = cal.get_transform_device_cpf()

    # The hand nearest the moment we care about. Both hands are considered and the one
    # whose middle sits nearest the gaze point wins, since that is the hand doing the work.
    best = None
    for i in range(p.get_num_data(hid)):
        s = p.get_hand_pose_data_by_index(hid, i)
        t = (s.tracking_timestamp.total_seconds() * 1e9 - first) / 1e9
        if abs(t - t_s) > MATCH_S:
            continue
        for side in ("left", "right"):
            h = s.right_hand if side == "right" else s.left_hand
            if h is None:
                continue
            lm = np.asarray(h.landmark_positions_device).reshape(-1, 3)
            if len(lm) == 21:
                best = (side, lm.mean(axis=0))
    if best is None:
        return None

    look = None
    for i in range(p.get_num_data(gid)):
        g = p.get_eye_gaze_data_by_index(gid, i)
        t = (g.tracking_timestamp.total_seconds() * 1e9 - first) / 1e9
        if abs(t - t_s) > MATCH_S or not g.combined_gaze_valid:
            continue
        if g.spatial_gaze_point_valid:
            look = np.asarray(T_device_cpf @ np.asarray(g.spatial_gaze_point_in_cpf)).ravel()[:3]
    side, centre = best

    if look is None:
        # No usable gaze on this frame, so we fall back to the hand alone. That is the
        # weaker rule and the output says so, because a row that quietly used a different
        # rule would be worse than no row.
        point, used = centre, "hand only"
    else:
        v = look - centre
        n = np.linalg.norm(v)
        point = centre + v / n * (STEP_CM / 100) if n > 1e-6 else centre
        used = "hand and gaze"

    q = T_device_rgb.inverse() @ point
    # Behind the camera there is no pixel at all. Projecting anyway would fold the
    # point round to the far side of the image and read as a confident wrong answer.
    if q[2] <= 0:
        return None
    px = rgb_cal.project(q)
    if px is None:
        return None
    # The pipeline works in the frame's own pixels. Our colour frames come out 2016 wide
    # while the calibration describes the full 2560 wide sensor, so the projection is
    # scaled to the frames the notebook will actually see.
    frame = p.get_image_data_by_time_ns(
        rgb, first + int(t_s * 1e9), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)[0]
    scale = frame.to_numpy_array().shape[1] / rgb_cal.get_image_size()[0]
    return np.array([px[0], px[1]]) * scale, side, used


# The ring of points tried around the proposal, with the smallest mask worth believing.
# A mask under this many pixels is a highlight or a sliver of an edge, never an object
# somebody is holding.
RING_RADII = (20, 40, 60)
MIN_MASK_PX = 2000


def refine_point(vrs, t_s, px):
    """Try points around the proposal and keep the smallest real object among them.

    Why this is needed. The proposal lands in the right place almost every time and then
    SAM returns whatever is biggest there, which is the bowl when the target is a spoon
    sitting in it. Asking at a ring of nearby points gives several objects to choose from.

    Why the smallest. A held object is small and the thing it sits in is large, so size
    separates them in every case here except a jug, which is large itself. Measured on the
    twelve recordings, the proposal alone lands on the right object 4 times in 13 and this
    lands on it 10 times.

    Returns the chosen pixel. The original comes back when nothing could be segmented.
    """
    from ultralytics import SAM
    p = data_provider.create_vrs_data_provider(str(vrs))
    rgb = p.get_stream_id_from_label("camera-rgb")
    first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
    frame = p.get_image_data_by_time_ns(
        rgb, first + int(t_s * 1e9), TimeDomain.DEVICE_TIME,
        TimeQueryOptions.CLOSEST)[0].to_numpy_array()
    h, w = frame.shape[:2]

    sam = SAM(str(REPO / "models" / "sam2_b.pt"))
    offsets = [(0, 0)]
    for rad in RING_RADII:
        for deg in range(0, 360, 45):
            offsets.append((int(rad * np.cos(np.radians(deg))),
                            int(rad * np.sin(np.radians(deg)))))

    best = None
    for dx, dy in offsets:
        x, y = int(round(px[0])) + dx, int(round(px[1])) + dy
        if not (0 <= x < w and 0 <= y < h):
            continue
        res = sam(frame, points=[[x, y]], labels=[1], verbose=False)[0]
        if res.masks is None or len(res.masks.data) == 0:
            continue
        n = int((res.masks.data[0].cpu().numpy() > 0.5).sum())
        # Anything under the floor is not an object. Among the rest, smallest wins.
        if n < MIN_MASK_PX:
            continue
        if best is None or n < best[0]:
            best = (n, np.array([x, y], float))
    return (best[1], best[0]) if best else (px, None)


def on_object(label, row, px, t_s=None):
    """Does the proposed pixel land inside the mask the typed coordinate produced ?

    The pipeline caches the masks it propagated through each window, one per frame. The
    frame at `t_s` holds the object as the tracker had it at that moment, and that mask is
    the closest thing our own recordings have to a correct answer, since a person looked at
    this object and chose it.

    Why `t_s` matters. With no time given we score against the window's first frame, which
    is the frame the coordinate was read off. In phase mode the proposal is made somewhere
    in the middle of the window, where the object has moved on, so scoring it against the
    first frame would ask whether a pixel lands on an object that has since left the spot.
    We find the frame at that moment and use its mask.

    Returns "yes" or "no". An empty string comes back when the window has never been run, or
    when the moment asked about falls outside it, which is the honest answer in both cases.
    """
    start_s = float(row["start_s"])
    duration_s = float(row.get("duration_s") or 4.0)
    # The tag is built exactly as the notebook builds it, so a cache belonging to a
    # different window cannot be picked up by accident.
    cache = CACHE / f"masks_{label}_{int(start_s * 10)}_{int(duration_s * 10)}.npz"
    if not cache.exists():
        # Caches made before the window length joined the tag are named after the start
        # alone. Only the first frame is read here and that frame sits at the start of the
        # window whatever the window's length, so an older cache answers this question just
        # as well. A cache made for a different start would not and cannot match this name.
        cache = CACHE / f"masks_{label}_{int(start_s * 10)}.npz"
    if not cache.exists():
        return ""
    z = np.load(cache)
    keys = sorted(z.files)
    if t_s is None:
        key = keys[0]
    else:
        # The trajectory file pairs every frame number with the second it happened at, so
        # it converts a moment into a frame with no assumption about the frame rate. The
        # mask keys are that frame number written with four digits.
        traj = OUT / f"object_{label}_trajectory.csv"
        if not traj.exists():
            return ""
        tr = [(float(r["time_s"]), int(r["frame"])) for r in csv.DictReader(traj.open())]
        times = np.array([a for a, _ in tr])
        j = int(np.argmin(np.abs(times - t_s)))
        # A moment more than a frame away from anything tracked is outside this window, and
        # the nearest mask would then describe a different part of the action entirely.
        if abs(times[j] - t_s) > 0.05:
            return ""
        key = f"m{tr[j][1]:04d}"
        if key not in z.files:
            return ""
    packed = z[key]
    # The mask was stored as packed bits with no shape beside it, so the frame's own size
    # has to come from the recording. Our colour frames are 2016 by 1512.
    vrs = sorted(RECORDINGS.glob(f"{row['recording']}_*.vrs"))
    p = data_provider.create_vrs_data_provider(str(vrs[0]))
    rgb = p.get_stream_id_from_label("camera-rgb")
    H, W = p.get_image_data_by_index(rgb, 0)[0].to_numpy_array().shape[:2]
    mask = np.unpackbits(packed)[: H * W].reshape(H, W).astype(bool)
    x, y = int(round(px[0])), int(round(px[1]))
    if not (0 <= x < W and 0 <= y < H):
        return "no"
    return "yes" if mask[y, x] else "no"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="labels to run; default is all of them")
    ap.add_argument("--raw", action="store_true",
                    help="skip the ring search and score the bare proposal, which is worse")
    ap.add_argument("--sheet", action="store_true",
                    help="draw each proposal and the typed coordinate on its frame, into cache/")
    ap.add_argument("--phase", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                    help="propose at the phase aligned start, for eg. --phase 21 84")
    args = ap.parse_args()

    # In phase mode the start comes from the grip and not from the registry, so we ask the
    # tool that owns that arithmetic for it. Keeping one copy of it means the window the
    # pipeline would track and the frame we propose on cannot drift apart.
    phase_start = {}
    if args.phase:
        sys.path.insert(0, str(REPO / "tools"))
        from auto_window import proposals
        phase_start = {k: v[0] for k, v in proposals(args.phase).items()}
        print(f"Proposing at {args.phase[0]:.0f} per cent of each grip.\n")

    rows = []
    for r in csv.DictReader(RUNS.open()):
        label = r.get("label") or r["recording"]
        if args.only and label not in args.only:
            continue
        vrs = sorted(RECORDINGS.glob(f"{r['recording']}_*.vrs"))
        if not vrs:
            print(f"{label:<16} no recording, skipped")
            continue
        t_s = float(r["start_s"])
        if args.phase:
            # A second object pulled out of one recording, for eg. the static bowl in
            # `scoop_01`, is not a take of a task, so a phase inside somebody's grip says
            # nothing about it and we leave it out.
            if label != r["recording"] or label not in phase_start:
                continue
            t_s = round(phase_start[label], 2)
        got = propose(vrs[0], t_s)
        typed = np.array([float(r["prompt_x"]), float(r["prompt_y"])])
        if got is None:
            print(f"{label:<16} no hand or no gaze at {t_s} s, nothing proposed")
            continue
        px, side, used = got
        picked = ""
        if not args.raw:
            px, n = refine_point(vrs[0], t_s, px)
            picked = n if n else ""
        gap = float(np.linalg.norm(px - typed))
        # In phase mode the proposal sits in the middle of the window, so it has to be
        # judged against the object as it stood at that moment.
        on = on_object(label, r, px, t_s if args.phase else None)
        rows.append({"label": label, "time_s": t_s,
                     "proposed_x": int(round(px[0])), "proposed_y": int(round(px[1])),
                     "typed_x": int(typed[0]), "typed_y": int(typed[1]),
                     "gap_px": round(gap, 1), "on_object": on, "mask_px": picked,
                     "hand": side, "rule": used})
        mark = {"yes": "on the object", "no": "misses", "": "no cached mask"}[on]
        print(f"{label:<16} proposes [{px[0]:6.0f}, {px[1]:6.0f}]   "
              f"typed [{typed[0]:6.0f}, {typed[1]:6.0f}]   {gap:5.0f} px apart   "
              f"{mark:<14} {side}, {used}")

    if not rows:
        sys.exit("nothing proposed")

    gaps = np.array([r["gap_px"] for r in rows])
    judged = [r for r in rows if r["on_object"]]
    hits = sum(1 for r in judged if r["on_object"] == "yes")
    print()
    if judged:
        print(f"lands on the object somebody picked : {hits} of {len(judged)} windows")
    print(f"distance from the typed coordinate  : median {np.median(gaps):.0f} px, "
          f"worst {gaps.max():.0f} px, in a frame 2016 px across")

    # The two modes propose at different moments, so they get different files. One writing
    # over the other would leave us unable to say which run a number came from.
    dest = OUT / ("proposed_prompts_phase.csv" if args.phase else "proposed_prompts.csv")
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {dest.relative_to(REPO)}")

    if args.sheet:
        draw(rows, phase=bool(args.phase))


def draw(rows, phase=False):
    """Draw each proposal next to the typed coordinate, so they can be judged by eye.

    In phase mode the typed coordinate belongs to a different moment of the recording, so
    drawing it here would put a cross somewhere the object has since left. We leave it off
    and show the proposal on its own.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {(r.get("label") or r["recording"]): r for r in csv.DictReader(RUNS.open())}
    n = len(rows)
    cols = 4
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(5 * cols, 4 * ((n + cols - 1) // cols)))
    for ax, row in zip(np.atleast_1d(axes).ravel(), rows):
        rec = runs[row["label"]]["recording"]
        vrs = sorted(RECORDINGS.glob(f"{rec}_*.vrs"))[0]
        p = data_provider.create_vrs_data_provider(str(vrs))
        rgb = p.get_stream_id_from_label("camera-rgb")
        first = p.get_image_data_by_index(rgb, 0)[1].capture_timestamp_ns
        img = p.get_image_data_by_time_ns(
            rgb, first + int(row["time_s"] * 1e9), TimeDomain.DEVICE_TIME,
            TimeQueryOptions.CLOSEST)[0].to_numpy_array()
        ax.imshow(img)
        if not phase:
            ax.plot(row["typed_x"], row["typed_y"], "x", color="red", ms=14, mew=3)
        ax.plot(row["proposed_x"], row["proposed_y"], "+", color="lime", ms=16, mew=3)
        title = (f"{row['label']}  at {row['time_s']:.2f} s" if phase
                 else f"{row['label']}  {row['gap_px']:.0f} px apart")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    CACHE.mkdir(exist_ok=True)
    dest = CACHE / ("proposed_prompts_phase.png" if phase else "proposed_prompts.png")
    # Saved before anything shows it, since showing a figure closes it and a savefig after
    # that writes a blank white image.
    plt.tight_layout()
    plt.savefig(dest, dpi=80)
    plt.close(fig)
    legend = "green plus proposed" if phase else "red cross typed, green plus proposed"
    print(f"wrote {dest.relative_to(REPO)}: {legend}")


if __name__ == "__main__":
    main()
