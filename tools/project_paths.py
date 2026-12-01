"""Keep results together by task, recording and tracked object.

A task is pouring, scooping, picking or gripping. The bowl is a second object in
scoop_01, so its files live inside that recording's objects/bowl folder.
"""

import csv
import json
import hashlib
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"
SUMMARIES = OUTPUTS / "summaries"
DIAGNOSTICS = OUTPUTS / "diagnostics"
TASKS = {"pour": "pouring", "scoop": "scooping", "pick": "picking", "grip": "gripping"}


def file_sha256(path):
    """Fingerprint large recording inputs without loading the whole file into memory."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


@lru_cache(maxsize=1)
def runs():
    """Read the recording behind each output label from the shared run table."""
    with (REPO / "tools/object_runs.csv").open() as stream:
        return {(row.get("label") or row["recording"]): row for row in csv.DictReader(stream)}


def run_dir(label, create=False):
    """Return one recording's folder, with a child folder for an additional object."""
    recording = runs().get(label, {}).get("recording", label)
    prefix = recording.split("_", 1)[0]
    if prefix not in TASKS:
        raise ValueError(f"no task folder is defined for {label}")
    folder = OUTPUTS / TASKS[prefix] / recording
    if label != recording:
        suffix = label.removeprefix(recording + "_")
        if suffix == label or "/" in suffix or suffix in ("", ".", ".."):
            raise ValueError(f"invalid object label: {label}")
        folder = folder / "objects" / suffix
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def artifact(label, filename):
    """Use the same short filenames inside every recording's output folder."""
    return run_dir(label, create=True) / filename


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


def camera_settings(label, config):
    """Describe the camera inputs independently of the later wrist interval."""
    return dict(recording=config['recording'],label=label,start_s=float(config['start_s']),
        duration_s=float(config['duration_s']),prompt_s=float(config['prompt_s']),
        prompt=[int(config['prompt_x']),int(config['prompt_y'])])


def check_camera_source(label, config):
    """Stop if settings or a camera measurement file no longer match its source record."""
    directory=run_dir(label);source=directory/'camera_source.json'
    if not source.is_file():
        return
    info=json.loads(source.read_text())
    if any(info['inputs'].get(k)!=v for k,v in camera_settings(label,config).items()):
        raise ValueError(f'{label}: camera settings changed; regenerate the camera stage first')
    if info.get('trajectory_sha256') and hashlib.sha256((directory/'trajectory.csv').read_bytes()).hexdigest()!=info['trajectory_sha256']:
        raise ValueError(f'{label}: camera measurements changed without updated source metadata')


def mask_path(label,config):
    """Return checked SAM source masks, exporting an existing legacy cache if needed."""
    directory=run_dir(label);provenance=directory/'camera_source.json'
    settings=camera_settings(label,config)
    check_camera_source(label,config)
    if provenance.is_file():
        info=json.loads(provenance.read_text())
        name=info.get('mask_input') or info.get('mask_cache')
        if not name:raise ValueError(f'{label}: camera source has no mask input; rebuild the camera stage')
        path=REPO/name
        if not path.is_file() or file_sha256(path)!=info['mask_sha256']:
            raise ValueError(f'{label}: exported camera mask is missing or has changed')
        return path
    tag=f"{label}_{int(float(config['start_s'])*10)}_{int(float(config['duration_s'])*10)}_{int(float(config['prompt_s'])*10)}"
    paths=[REPO/'cache'/f"masks_{tag}_{config['prompt_x']}_{config['prompt_y']}.npz",REPO/'cache'/f'masks_{tag}.npz']
    source=next((p for p in paths if p.is_file()),None)
    if source is None:return None
    import shutil
    destination=directory/'masks.npz';shutil.copyfile(source,destination)
    info=dict(inputs=settings,mask_input=str(destination.relative_to(REPO)),
        mask_cache=str(source.relative_to(REPO)),mask_sha256=file_sha256(destination),
        trajectory_sha256=file_sha256(directory/'trajectory.csv'),
        processing='Retained stereo measurements and SAM masks exported as reproducible source inputs. Segmentation was not rerun during this export.')
    provenance.write_text(json.dumps(info,indent=2)+'\n')
    return destination
