# coding: utf-8

# MOD
# Custom MMRec workflow file.
# Generic runner that keeps the original MMRec training pipeline intact
# while allowing optional configuration overrides from the command line.

import argparse
import importlib
import os
import sys
from pathlib import Path


MMREC_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = MMREC_DIR / "src"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run an MMRec training experiment."
    )

    parser.add_argument(
        "--model",
        default="BPR"
    )

    parser.add_argument(
        "--dataset",
        default="m3l-10m"
    )

    parser.add_argument(
        "--gpu",
        default="1",
        choices=("0", "1"),
        help="Physical GPU index on server (0 or 1; default: 1)."
    )

    parser.add_argument(
        "--reg-weight",
        type=float,
        default=None
    )

    parser.add_argument(
        "--n-layers",
        type=int,
        default=None
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None
    )

    parser.add_argument(
        "--stopping-step",
        type=int,
        default=None
    )

    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=None
    )

    parser.add_argument("--config-file", type=Path, help="YAML overrides, resolved before chdir")
    parser.add_argument("--checkpoint-dir", type=Path, help="Compatibility option: must point to src/saved")
    parser.add_argument("--feature-audit", type=Path)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    import yaml
    overrides = yaml.safe_load(args.config_file.resolve().read_text()) if args.config_file else {}
    checkpoint_dir = SRC_DIR / "saved"
    requested_dir = args.checkpoint_dir or overrides.get("checkpoint_dir")
    if requested_dir:
        requested_dir = Path(requested_dir)
        if not requested_dir.is_absolute() and not args.checkpoint_dir:
            requested_dir = SRC_DIR / requested_dir
        if requested_dir.resolve() != checkpoint_dir.resolve():
            raise ValueError("I checkpoint devono essere salvati in src/saved; i metadati in src/saved/Json.")
    feature_audit = args.feature_audit.resolve() if args.feature_audit else None

    # MMRec expects execution from src because several paths
    # in the original YAML configuration are relative to it.
    os.chdir(SRC_DIR)

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    # Import only after the original MMRec src directory
    # has been inserted into sys.path.
    quick_start_module = importlib.import_module(
        "utils.quick_start"
    )
    quick_start = quick_start_module.quick_start

    # MMRec itself manages CUDA_VISIBLE_DEVICES inside Config.
    # Therefore the physical GPU selected by the user must be
    # passed directly as gpu_id.
    config_dict = {**overrides, "gpu_id": int(args.gpu)}
    if args.cpu:
        config_dict["use_gpu"] = False
    config_dict["checkpoint_dir"] = str(checkpoint_dir)

    # Hyperparameter overrides.
    # Lists are used for parameters included in MMRec's
    # hyperparameter search.
    if args.reg_weight is not None:
        config_dict["reg_weight"] = [
            args.reg_weight
        ]

    if args.n_layers is not None:
        layer_key = "n_ui_layers" if args.model == "MMGCF" else "n_layers"
        config_dict[layer_key] = [
            args.n_layers
        ]

    # Standard training configuration overrides.
    if args.epochs is not None:
        config_dict["epochs"] = args.epochs

    if args.stopping_step is not None:
        config_dict["stopping_step"] = (
            args.stopping_step
        )

    if args.train_batch_size is not None:
        config_dict["train_batch_size"] = (
            args.train_batch_size
        )

    print()
    print("========================================")
    print("MMREC TRAINING CONFIGURATION")
    print("========================================")
    print(f"Model:            {args.model}")
    print(f"Dataset:          {args.dataset}")
    print(f"Physical GPU:     {args.gpu}")

    print(
        "Reg weight:       "
        f"{args.reg_weight if args.reg_weight is not None else 'YAML'}"
    )

    print(
        "N layers:         "
        f"{args.n_layers if args.n_layers is not None else 'YAML'}"
    )

    print(
        "Epochs:           "
        f"{args.epochs if args.epochs is not None else 'YAML'}"
    )

    print(
        "Stopping step:    "
        f"{args.stopping_step if args.stopping_step is not None else 'YAML'}"
    )

    print(
        "Train batch size: "
        f"{args.train_batch_size if args.train_batch_size is not None else 'YAML'}"
    )

    print("========================================")
    print()

    # Multimodal long runs require an audit of the actual selected feature files.
    if args.model in {"VBPR", "MMGCF"}:
        sys.path.insert(0, str(MMREC_DIR / "workflow_tools"))
        from validate_features import require_verified_features, sha256, MAPPING
        from utils.configurator import Config
        if feature_audit is None:
            raise ValueError("Passare --feature-audit con verifica degli originali tramite validate_features.py.")
        effective = Config(args.model, args.dataset, dict(config_dict))
        require_verified_features(effective, feature_audit)
        config_dict["feature_audit"] = str(feature_audit)
        data = Path(effective["data_path"]) / effective["dataset"]
        input_paths = [data / effective["inter_file_name"], MAPPING]
        for key in ("vision_feature_file", "text_feature_file"):
            names = effective[key] if isinstance(effective[key], list) else [effective[key]]
            input_paths.extend(data / name for name in names)
        config_dict["input_sha256"] = {str(path.resolve()): sha256(path) for path in input_paths}

    quick_start(
        model=args.model,
        dataset=args.dataset,
        config_dict=config_dict,
        save_model=True
    )


if __name__ == "__main__":
    main()
