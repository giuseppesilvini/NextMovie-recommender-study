# MOD
"""Shared flat checkpoint layout; no model loading or training dependencies."""
import json
import os
from pathlib import Path
from uuid import uuid4

SRC_DIR = Path(__file__).resolve().parents[1]
SAVED_DIR = SRC_DIR / "saved"


def is_snapshot(path, checkpoint=None):
    checkpoint = checkpoint or {}
    return (Path(path).name.lower().startswith("snapshot_")
            or checkpoint.get("is_snapshot") is True
            or checkpoint.get("artifact_type") in {"snapshot", "intermediate"})


def metadata_path(checkpoint_path):
    path = Path(checkpoint_path)
    return path.parent / "Json" / (path.stem + ".json")


def read_metadata(checkpoint_path):
    if is_snapshot(checkpoint_path):
        return {}
    path = metadata_path(checkpoint_path)
    # Read-only compatibility with unmigrated external checkpoints.
    if not path.exists():
        path = Path(checkpoint_path).with_suffix(".json")
    return json.loads(path.read_text()) if path.exists() else {}


def resolve_checkpoint_path(path):
    """Resolve old log paths only when the JSON explicitly records a migration."""
    path = Path(path)
    if not path.is_absolute():
        path = path.resolve() if path.exists() else SRC_DIR / path
    path = path.resolve()
    if path.exists() or is_snapshot(path):
        return path
    candidate = SAVED_DIR / path.name
    if candidate.exists() and read_metadata(candidate).get("previous_checkpoint") == str(path):
        return candidate
    # MOD: resolve renamed checkpoints only through an explicit, unique JSON alias.
    renamed = []
    for sidecar in (SAVED_DIR / "Json").glob("*.json"):
        candidate = SAVED_DIR / (sidecar.stem + ".pth")
        if candidate.is_file() and read_metadata(candidate).get("previous_checkpoint") == str(path):
            renamed.append(candidate)
    return renamed[0] if len(renamed) == 1 else path


def reserve_checkpoint_path(directory, stem):
    """Exclusively reserve the JSON name, shared by concurrent Trainer instances."""
    directory = Path(directory).resolve()
    (directory / "Json").mkdir(parents=True, exist_ok=True)
    candidate_stem = stem
    while True:
        checkpoint = directory / (candidate_stem + ".pth")
        metadata = metadata_path(checkpoint)
        if not checkpoint.exists():
            try:
                with metadata.open("x") as stream:
                    json.dump({"status": "reserved", "checkpoint": str(checkpoint)}, stream)
                    stream.write("\n")
                return checkpoint
            except FileExistsError:
                pass
        candidate_stem = stem + "__" + uuid4().hex


def write_metadata(checkpoint_path, metadata):
    """Atomically update metadata belonging to the already reserved run."""
    path = metadata_path(checkpoint_path)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    os.replace(temporary, path)
