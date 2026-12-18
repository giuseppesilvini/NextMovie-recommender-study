# MOD
"""Audit processed features; optionally verify every row against MovieLens JSONs."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "5_mmrec/data/m3l-10m"
MAPPING = ROOT / "3_process_dataset/ml10m/id_mmrec_to_grouplens.tsv"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(original_dirs=None, git_originals=False):
    original_dirs = original_dirs or {}
    mapping = pd.read_csv(MAPPING, sep="\t").sort_values("newID")
    assert np.array_equal(mapping.newID, np.arange(len(mapping))), "Non-dense newID"
    assert mapping.oldID.is_unique, "Duplicate MovieLens IDs"
    assert mapping.oldID.is_monotonic_increasing, "Unexpected MovieLens order"
    interactions = pd.read_csv(DATA / "m3l-10m.inter", sep="\t")
    assert np.array_equal(np.sort(interactions.itemID.unique()), mapping.newID)
    assert set(interactions.x_label.unique()) == {0, 1, 2}
    report = {
        "mapping": str(MAPPING), "mapping_sha256": sha256(MAPPING),
        "interaction_sha256": sha256(DATA / "m3l-10m.inter"),
        "items": len(mapping), "users": int(interactions.userID.nunique()),
        "interactions": len(interactions),
        "split_counts": {str(k): int(v) for k, v in interactions.x_label.value_counts().items()},
        "rating_counts": {str(k): int(v) for k, v in interactions.rating.value_counts().items()},
        "ordering_evidence": "Notebook gather_mm_feat sorts newID, then loads reverse_item_map[newID].",
        "features": {},
    }
    for path in sorted(DATA.glob("*/*.npy")):
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        assert array.ndim == 2 and array.shape[0] == len(mapping), path
        assert np.isfinite(array).all(), path
        name = str(path.relative_to(DATA))
        verified = False
        if name in original_dirs:
            folder = Path(original_dirs[name])
            for new_id, old_id in mapping[["newID", "oldID"]].itertuples(index=False, name=None):
                source = json.loads((folder / f"{old_id}.json").read_text())
                expected = np.asarray(source[str(old_id)])
                assert expected.shape == array[new_id].shape, (name, old_id)
                np.testing.assert_allclose(array[new_id], expected, rtol=1e-6, atol=1e-8)
            verified = True
        report["features"][name] = {
            "shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": sha256(path), "finite": True,
            "zero_rows": int(np.sum(np.linalg.norm(array, axis=1) == 0)),
            "original_rows_verified": verified,
        }
    if git_originals:
        # The sparse checkout omits these paths, but their Git blobs are local.
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        folders = {"text/mpnet.npy": "features_json_format/1_text_feat/mpnet",
                   "image/clip_image.npy": "features_json_format/2_image_feat/clip-image"}
        process = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            for name, folder in folders.items():
                array = np.load(DATA / name, mmap_mode="r", allow_pickle=False)
                for new_id, old_id in mapping[["newID", "oldID"]].itertuples(index=False, name=None):
                    process.stdin.write(f"{commit}:{folder}/{old_id}.json\n".encode())
                    process.stdin.flush()
                    header = process.stdout.readline().decode().split()
                    if len(header) != 3 or header[1] != "blob":
                        raise ValueError(f"Original Git feature unavailable: {name}, {old_id}: {header}")
                    payload = process.stdout.read(int(header[2]))
                    assert process.stdout.read(1) == b"\n"
                    expected = np.asarray(json.loads(payload)[str(old_id)])
                    assert expected.shape == array[new_id].shape, (name, old_id)
                    np.testing.assert_allclose(array[new_id], expected, rtol=1e-6, atol=1e-8)
                report["features"][name].update(original_rows_verified=True,
                                                original_git_commit=commit,
                                                original_git_folder=folder,
                                                verified_rows=len(mapping))
        finally:
            process.stdin.close()
            process.stdout.close()
            process.wait()
    return report


def require_verified_features(config, report_path):
    report = json.loads(Path(report_path).read_text())
    if report["mapping_sha256"] != sha256(MAPPING):
        raise ValueError("Feature audit mapping has changed")
    data = Path(config["data_path"]) / config["dataset"]
    if report["interaction_sha256"] != sha256(data / config["inter_file_name"]):
        raise ValueError("Feature audit interactions have changed")
    for key in ("vision_feature_file", "text_feature_file"):
        names = config[key] if isinstance(config[key], list) else [config[key]]
        for name in names:
            entry = report["features"][name]
            if not entry["original_rows_verified"] or entry["sha256"] != sha256(data / name):
                raise ValueError(f"Allineamento non verificato rispetto agli originali: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dirs", type=Path, help="JSON: feature relative path -> original JSON folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--git-originals", action="store_true", help="Verify selected image/text originals directly from local Git blobs")
    args = parser.parse_args()
    originals = json.loads(args.original_dirs.read_text()) if args.original_dirs else {}
    report = audit(originals, args.git_originals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
