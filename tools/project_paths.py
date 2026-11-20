"""Keep each approach's results together by task, recording and tracked object.

A task is pouring, scooping, picking or gripping. The bowl is a second object in
scoop_01, so its files live inside that recording's objects/bowl folder.
"""

import csv
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"
SUMMARIES = OUTPUTS / "summaries"
DIAGNOSTICS = OUTPUTS / "diagnostics"
TASKS = {"pour": "pouring", "scoop": "scooping", "pick": "picking", "grip": "gripping"}


@lru_cache(maxsize=1)
def runs():
    """Read the recording behind each output label from the shared run table."""
    with (REPO / "tools/object_runs.csv").open() as stream:
        return {(row.get("label") or row["recording"]): row for row in csv.DictReader(stream)}


def run_dir(label, approach="original", create=False):
    """Return one recording's folder, with a child folder for an additional object."""
    if approach not in ("original", "fixed_grasp"):
        raise ValueError(f"unknown approach: {approach}")
    recording = runs().get(label, {}).get("recording", label)
    prefix = recording.split("_", 1)[0]
    if prefix not in TASKS:
        raise ValueError(f"no task folder is defined for {label}")
    folder = OUTPUTS / approach / TASKS[prefix] / recording
    if label != recording:
        suffix = label.removeprefix(recording + "_")
        if suffix == label or "/" in suffix or suffix in ("", ".", ".."):
            raise ValueError(f"invalid object label: {label}")
        folder = folder / "objects" / suffix
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def artifact(label, filename, approach="original"):
    """Use the same short filenames inside every recording's output folder."""
    return run_dir(label, approach, create=True) / filename


def saved_labels(filename="clouds.npz"):
    """List configured objects whose requested output has already been generated."""
    return sorted(label for label in runs() if (run_dir(label) / filename).is_file())


def label_for(path):
    """Recover the configured object label from a file inside its output folder."""
    folder = Path(path).parent
    for label in runs():
        if run_dir(label) == folder:
            return label
    raise ValueError(f"not a configured object output: {path}")
