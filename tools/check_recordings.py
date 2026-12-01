#!/usr/bin/env python3
"""Inspect raw recordings and optionally rebuild their Markdown inventory.

Report camera rates, hand detections, VIO quality and glasses movement. The acting hand
is estimated from wrist travel, so inspect the footage too.

Example: python3 tools/check_recordings.py recordings/scoop_*.vrs Use --manifest to
replace docs/recordings.md with a generated inventory.
"""

from project_paths import run_dir, runs

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
# Save contact sheets directly to files when running from a terminal.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import (
    TimeDomain, TimeQueryOptions, VioStatus, TrackingQuality)


# Check for the streams expected by this recording profile. Some, such as eyegaze, are
# checked here even though the object pipeline does not read them.
REQUIRED = ["camera-rgb", "handtracking", "vio", "vio_high_frequency",
            "eyegaze", "slam-front-left", "slam-front-right"]

# Flag an internal hand-tracking gap longer than 30 samples, about one second at 30 Hz.
MAX_INTERNAL_GAP = 30

# Treat the first two seconds separately when reporting rejected VIO poses.
VIO_SETTLE_S = 2.0

# Label accumulated glasses travel above 400 cm as walking. Smaller travel can still include
# head movement.
WALKING_CM = 400.0


def rate_of(provider, label):
    """Estimate a stream's sample rate and duration from its first and last timestamps."""
    sid = provider.get_stream_id_from_label(label)
    if sid is None:
        return None, None, None
    n = provider.get_num_data(sid)
    if n < 2:
        return n, 0.0, 0.0
    t0 = provider.get_first_time_ns(sid, TimeDomain.DEVICE_TIME)
    t1 = provider.get_last_time_ns(sid, TimeDomain.DEVICE_TIME)
    span = (t1 - t0) / 1e9
    return n, span, (n / span if span > 0 else 0.0)


def hand_report(provider):
    """Summarise detections, internal gaps and accumulated wrist travel for each hand.

    These measurements help choose an acting hand and flag recordings for inspection.
    """
    sid = provider.get_stream_id_from_label("handtracking")
    n = provider.get_num_data(sid)

    seen = {"left": [], "right": []}
    conf = {"left": [], "right": []}
    pos = {"left": [], "right": []}

    for i in range(n):
        s = provider.get_hand_pose_data_by_index(sid, i)
        for label, side in (("left", s.left_hand), ("right", s.right_hand)):
            # Skip this hand when the tracker returned no detection for the sample.
            if side is None:
                continue
            seen[label].append(i)
            conf[label].append(side.confidence)
            pos[label].append(np.asarray(side.get_wrist_position_device()).reshape(-1)[:3])

    out = {}
    for label in ("left", "right"):
        idx = np.array(seen[label], dtype=int)
        if idx.size == 0:
            out[label] = None
            continue
        p = np.array(pos[label])
        # Measure gaps between the first and last detections. Also retain the overall
        # detection fraction.
        internal = np.diff(idx) - 1
        out[label] = {
            "count": idx.size,
            "total": n,
            "frac": idx.size / n,
            "conf_min": float(np.min(conf[label])),
            "conf_max": float(np.max(conf[label])),
            "first_s": idx.min() / 30.0,
            "last_s": idx.max() / 30.0,
            "worst_internal_gap": int(internal.max()) if internal.size else 0,
            "travelled_cm": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() * 100),
            "span_cm": np.ptp(p, axis=0) * 100,
        }
    return out


def vio_report(provider):
    """Count accepted glasses poses and locate rejected samples within the recording."""
    sid = provider.get_stream_id_from_label("vio")
    if sid is None:
        return None
    n = provider.get_num_data(sid)
    t0 = provider.get_first_time_ns(sid, TimeDomain.DEVICE_TIME)

    good, bad_times, positions = 0, [], []
    for i in range(n):
        v = provider.get_vio_data_by_index(sid, i)
        if v.status != VioStatus.VALID or v.pose_quality != TrackingQuality.GOOD:
            bad_times.append((v.capture_timestamp_ns - t0) / 1e9)
            continue
        good += 1
        M = np.asarray((v.transform_odometry_bodyimu @ v.transform_bodyimu_device)
                       .to_matrix()).reshape(4, 4)
        positions.append(M[:3, 3])

    pos = np.array(positions)
    return {
        "good": good,
        "total": n,
        "bad_after_settle": sum(1 for t in bad_times if t > VIO_SETTLE_S),
        "last_bad_s": max(bad_times) if bad_times else 0.0,
        # Add distances between consecutive accepted glasses positions to estimate
        # accumulated head travel.
        "head_travel_cm": float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum() * 100),
        "head_span_cm": np.ptp(pos, axis=0) * 100,
    }


def contact_sheet(provider, vrs_path):
    """Save twelve video frames so a person can check whether the task stays in view."""
    sid = provider.get_stream_id_from_label("camera-rgb")
    if sid is None:
        return None
    first = provider.get_first_time_ns(sid, TimeDomain.DEVICE_TIME)
    last = provider.get_last_time_ns(sid, TimeDomain.DEVICE_TIME)

    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for ax, t_ns in zip(axes.flat, np.linspace(first, last, 12)):
        d, rec = provider.get_image_data_by_time_ns(
            sid, int(t_ns), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        ax.imshow(d.to_numpy_array())
        # Label each picture with seconds from the first colour frame.
        ax.set_title(f"t = {(rec.capture_timestamp_ns - first)/1e9:.1f} s", fontsize=11)
        ax.axis("off")
    fig.suptitle(Path(vrs_path).name, fontsize=13)
    plt.tight_layout()

    out = Path(vrs_path).with_suffix(".contact.png")
    # Save the contact sheet before closing its figure.
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return out


def measure(vrs_path):
    """Collect stream, hand and VIO measurements for one raw recording."""
    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    present = {provider.get_label_from_stream_id(s) for s in provider.get_all_streams()}
    n_rgb, duration, rgb_hz = rate_of(provider, "camera-rgb")

    hands = hand_report(provider)
    # Estimate the acting hand as the detected hand with the largest accumulated wrist
    # movement.
    acting = None
    if any(hands.values()):
        acting = max((l for l in hands if hands[l]),
                     key=lambda l: hands[l]["travelled_cm"])

    return {
        "path": Path(vrs_path),
        "provider": provider,
        "missing_streams": [s for s in REQUIRED if s not in present],
        "duration_s": duration,
        "rgb_hz": rgb_hz,
        "hands": hands,
        "acting": acting,
        "vio": vio_report(provider),
    }


def verdict(m):
    """Apply the recording checks and return explanations for any flagged conditions."""
    problems = []

    if m["missing_streams"]:
        problems.append(f"missing streams: {', '.join(m['missing_streams'])}")

    # Flag colour-video rates below 25 fps because these runs expect roughly 30 fps.
    if m["rgb_hz"] and m["rgb_hz"] < 25:
        problems.append(f"colour video at {m['rgb_hz']:.1f} fps, so not profile 10")

    # Check the estimated acting hand's coverage. Good tracking of the other hand alone
    # cannot supply the required wrist pose.
    a = m["acting"]
    if a is None:
        problems.append("no hand tracked at all")
    else:
        h = m["hands"][a]
        if h["worst_internal_gap"] > MAX_INTERNAL_GAP:
            problems.append(f"{a} hand has a {h['worst_internal_gap']} frame gap mid "
                            f"recording, which is {h['worst_internal_gap']/30:.1f} s")
        other = "left" if a == "right" else "right"
        if m["hands"][other] is None:
            problems.append(f"{other} hand never tracked, check it was meant to be idle")

    v = m["vio"]
    if v is None:
        problems.append("no vio stream")
    elif v["bad_after_settle"] > 0:
        # Report VIO rejections after the opening settling period for inspection.
        problems.append(f"{v['bad_after_settle']} poses rejected after the first "
                        f"{VIO_SETTLE_S:.0f} s, so tracking struggled mid recording")

    return problems


def check(paths, sheets=True):
    """Print each recording's report and return whether all files pass the checks."""
    ok_all = True
    for p in paths:
        m = measure(p)
        print("=" * 72)
        print(m["path"].name)
        print("=" * 72)

        print(f"\n  duration {m['duration_s']:.1f} s, colour video {m['rgb_hz']:.1f} fps")
        print(f"  missing streams: {m['missing_streams'] or 'none'}")

        print("\n  hands")
        for label in ("left", "right"):
            h = m["hands"][label]
            if h is None:
                print(f"    {label:5} never detected")
                continue
            role = "ACTING" if label == m["acting"] else "idle"
            print(f"    {label:5} {h['count']:>5}/{h['total']} samples "
                  f"({h['frac']*100:5.1f}%), confidence {h['conf_min']:.3f}-{h['conf_max']:.3f}")
            print(f"          seen from {h['first_s']:.1f} s to {h['last_s']:.1f} s, "
                  f"worst gap inside that {h['worst_internal_gap']} frames")
            print(f"          travelled {h['travelled_cm']:.0f} cm  ->  {role}")

        v = m["vio"]
        if v:
            print(f"\n  pose: {v['good']}/{v['total']} usable, last rejection at "
                  f"t = {v['last_bad_s']:.1f} s")
            moving = "walking" if v["head_travel_cm"] > WALKING_CM else "stationary"
            print(f"  head travelled {v['head_travel_cm']:.0f} cm  ->  {moving}")

        if sheets:
            out = contact_sheet(m["provider"], p)
            if out:
                print(f"\n  contact sheet: {out.name}")
                print("  open it. Is the task in view in every panel ? If not, record again.")

        problems = verdict(m)
        print()
        if problems:
            ok_all = False
            print("  NEEDS ATTENTION")
            for x in problems:
                print(f"    - {x}")
        else:
            print("  LOOKS GOOD")
        print()
    return ok_all


# Keep known excluded recordings in the inventory with the reason for their exclusion.
EXCLUDED = {
    "grip_03": "superseded by grip_03b. The device tracked only the idle left hand for "
               "the whole 15 s and never found the right hand holding the spoon, although "
               "the footage looks correct to the eye. A pen grip appears to defeat the "
               "on-device hand tracker, which is a finding worth keeping.",
}


def manifest(repo, dest):
    """Replace docs/recordings.md with an inventory of the local raw recordings."""
    rec_dir = repo / "recordings"
    # Inventory local raw files and skip symbolic links.
    files = sorted(f for f in rec_dir.glob("*.vrs") if not f.is_symlink())

    lines = [
        "# The recordings",
        "",
        # Link the generated inventory back to the project overview.
        "*Start with [the README](../README.md). This table is generated, so edits by "
        "hand are lost on the next run.*",
        "",
        "Generated by `tools/check_recordings.py --manifest`. Re-run it after adding "
        "recordings. Editing this file by hand will not survive the next run.",
        "",
        "The `.vrs` files themselves are far too large for git and are excluded by "
        "`.gitignore`, so this table is the record of what exists and what each one holds.",
        "",
        "Every October recording is in its task and recording folder under `outputs/` as an mp4 with its timestamps burnt in, "
        "beside the pose video made from it. Both are committed. The same set is on "
        "Drive as well: "
        "[October recordings](https://drive.google.com/drive/folders/1L0lLAV54Fm30vN5Cqwuc7e3UM32n7d_4?usp=sharing).",
        "",
    ]

    # Read fallback video links from a separate CSV. Build and align the Markdown table
    # after all rows have been collected.
    links, pose_links = {}, {}
    link_file = rec_dir.parent / "tools" / "video_links.csv"
    if link_file.exists():
        # Read separate links for the exported recording and the pose video.
        rows_in = list(csv.DictReader(link_file.open()))
        links = {r["recording"]: r["url"] for r in rows_in}
        pose_links = {r["recording"]: r.get("pose_url", "") for r in rows_in}

    table = [["Recording", "Task", "Duration", "Acting hand", "Hand tracking",
              "Pose", "Head", "Status", "Video", "Pose video"]]

    notes = []
    for f in files:
        # Remove the device-added date/time suffix to recover the recording name.
        stem = f.name.split("_2026")[0]
        if stem.endswith(".vrs"):
            stem = stem[:-4]

        try:
            m = measure(f)
        except Exception as exc:                      # noqa: BLE001
            lines.append(f"| `{f.name}` | ? | ? | ? | ? | ? | ? | could not open: {exc} |")
            continue

        # Remove a trailing take number to group names such as scoop_01 and scoop_02 under
        # scoop.
        m_task = re.match(r"^(.*?)_\d+[a-z]?$", stem)
        task = m_task.group(1) if m_task else stem
        a = m["acting"]
        h = m["hands"][a] if a else None
        v = m["vio"]

        hand_txt = (f"{h['frac']*100:.0f}%, gap {h['worst_internal_gap']}" if h
                    else "none tracked")
        pose_txt = f"{v['good']}/{v['total']}" if v else "none"
        head_txt = (f"{v['head_travel_cm']:.0f} cm "
                    f"{'walking' if v['head_travel_cm'] > WALKING_CM else 'stationary'}"
                    if v else "?")

        if stem in EXCLUDED:
            status = "**excluded**"
            notes.append((stem, EXCLUDED[stem]))
        else:
            problems = verdict(m)
            status = "usable" if not problems else "check: " + "; ".join(problems)

        # Prefer existing repository video files. Use the saved Drive links when a local
        # export is unavailable.
        folder = run_dir(stem) if stem in runs() else None
        recording_video = folder / "recording.mp4" if folder else None
        pose_video = folder / "pose.mp4" if folder else None
        url = ("../" + str(recording_video.relative_to(repo))
               if recording_video and recording_video.exists() else links.get(stem, ""))
        pose_url = ("../" + str(pose_video.relative_to(repo))
                    if pose_video and pose_video.exists() else pose_links.get(stem, ""))
        table.append([f"`{f.name}`", task, f"{m['duration_s']:.1f} s", a or "-",
                      hand_txt, pose_txt, head_txt, status,
                      f"[watch]({url})" if url else "-",
                      f"[watch]({pose_url})" if pose_url else "-"])
        print(f"  measured {f.name}")

    # Pad columns so the inventory is also easy to read as plain text.
    width = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    pad = lambda row: "| " + " | ".join(c.ljust(w) for c, w in zip(row, width)) + " |"
    lines.append(pad(table[0]))
    # Write the Markdown header separator with at least three dashes per column.
    lines.append("| " + " | ".join("-" * max(w, 3) for w in width) + " |")
    lines += [pad(r) for r in table[1:]]

    if notes:
        lines += ["", "## Excluded recordings", ""]
        for stem, why in notes:
            lines += [f"**`{stem}`** - {why}", ""]

    lines += [
        "",
        "## Reading the columns",
        "",
        "**Acting hand** is whichever hand travelled furthest, used here as a heuristic for the hand holding "
        "the object. This matters more than the overall percentage, because a recording "
        "can track the resting hand perfectly and still be useless.",
        "",
        "**Hand tracking** gives the fraction of samples where the acting hand was found, "
        "followed by the worst gap *inside* the tracked stretch. Samples missing before "
        "the hand first appears or after it last appears cost us nothing. A gap in the "
        "middle breaks the demonstration.",
        "",
        "**Pose** counts the device poses passing both quality flags. Rejections in the "
        f"first {VIO_SETTLE_S:.0f} seconds are VIO working out where it is, which the "
        "still period at the start of each recording covers.",
        "",
        "**Head** is how far the glasses themselves travelled. It separates working at a "
        "bench from walking across a room and that matters because a wrist path spanning "
        "metres is the wearer walking about. Reaching never spans that far.",
        "",
        "**Video** is the recording itself and **Pose video** is that same footage beside "
        "the predicted object point and measured wrist arrows. Both link the copies in its task and recording folder under `outputs/`, which "
        "are committed, so they are always the files that match the results in `outputs/`. "
        "`tools/export_video.py` writes the first and `tools/animate_pose.py` the second.",
        "",
    ]

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines))
    print(f"\nwrote {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="recordings to check")
    ap.add_argument("--manifest", action="store_true",
                    help="regenerate docs/recordings.md from everything in recordings/")
    ap.add_argument("--output", type=Path, help="destination for --manifest; default docs/recordings.md")
    ap.add_argument("--no-sheets", action="store_true",
                    help="skip the contact sheets, which are the slow part")
    args = ap.parse_args()

    # Locate the repository from this script's path.
    repo = Path(__file__).resolve().parent.parent

    if args.manifest:
        manifest(repo, args.output or repo / "docs" / "recordings.md")
        return 0

    if not args.files:
        ap.print_help()
        return 2

    return 0 if check(args.files, sheets=not args.no_sheets) else 1


if __name__ == "__main__":
    sys.exit(main())
