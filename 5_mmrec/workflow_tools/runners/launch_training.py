# coding: utf-8

# MOD
# Custom MMRec workflow file.
# Creates and manages the persistent tmux training session.

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path


SESSION_NAME = "mmrec-training"

RUNNERS_DIR = Path(__file__).resolve().parent
MMREC_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = MMREC_DIR / "src"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch MMRec training in tmux."
    )

    parser.add_argument(
        "--model-choice",
        required=True
    )

    parser.add_argument(
        "--dataset-choice",
        required=True
    )

    parser.add_argument(
        "--gpu-choice",
        choices=("0", "1"),
        help="Physical GPU index on server (0 or 1).",
        required=True
    )

    parser.add_argument(
        "--reg-weight-choice",
        required=True
    )

    parser.add_argument(
        "--n-layers-choice",
        required=True
    )

    parser.add_argument(
        "--epochs-choice",
        required=True
    )

    parser.add_argument(
        "--stopping-step-choice",
        required=True
    )

    parser.add_argument(
        "--train-batch-size-choice",
        required=True
    )

    parser.add_argument("--session", default=SESSION_NAME)
    parser.add_argument("--dry-run", action="store_true", help="Print command without starting tmux")
    parser.add_argument("--feature-audit", type=Path,
                        default=MMREC_DIR / "workflow_tools/reports/feature_audit.json")
    parser.add_argument("--config-file", type=Path)
    return parser.parse_args()


def resolve_choice(
    value,
    label,
    cast=str,
    allow_yaml=False
):
    normalized = value.strip()

    if (
        allow_yaml
        and normalized.upper().startswith("YAML")
    ):
        return None

    return cast(normalized)


def tmux_session_exists():
    result = subprocess.run(
        [
            "tmux",
            "has-session",
            "-t",
            SESSION_NAME
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return result.returncode == 0


def set_tmux_metadata(option, value):
    subprocess.run(
        [
            "tmux",
            "set-option",
            "-t",
            SESSION_NAME,
            option,
            str(value)
        ],
        check=True
    )


def display_value(value):
    if value is None:
        return "YAML"

    return value


def main():
    global SESSION_NAME
    args = parse_args()
    SESSION_NAME = args.session

    if not args.dry_run and tmux_session_exists():
        print()
        print(
            f"La sessione '{SESSION_NAME}' "
            "è già attiva."
        )
        print(
            "Chiudila oppure utilizza i task "
            "di monitoring esistenti."
        )
        print()

        return

    model = resolve_choice(
        args.model_choice,
        "model"
    )

    dataset = resolve_choice(
        args.dataset_choice,
        "dataset"
    )

    gpu = resolve_choice(
        args.gpu_choice,
        "GPU",
        int
    )

    reg_weight = resolve_choice(
        args.reg_weight_choice,
        "reg_weight",
        float,
        allow_yaml=True
    )

    n_layers = resolve_choice(
        args.n_layers_choice,
        "n_layers",
        int,
        allow_yaml=True
    )

    epochs = resolve_choice(
        args.epochs_choice,
        "epochs",
        int,
        allow_yaml=True
    )

    stopping_step = resolve_choice(
        args.stopping_step_choice,
        "stopping_step",
        int,
        allow_yaml=True
    )

    train_batch_size = resolve_choice(
        args.train_batch_size_choice,
        "train_batch_size",
        int,
        allow_yaml=True
    )

    command = [
        sys.executable,
        str(
            RUNNERS_DIR
            / "run_training.py"
        ),
        "--model",
        str(model),
        "--dataset",
        str(dataset),
        "--gpu",
        str(gpu)
    ]

    if model in {"VBPR", "MMGCF"}:
        command.extend(["--feature-audit", str(args.feature_audit.resolve())])
        config_file = args.config_file or MMREC_DIR / "workflow_tools/configs/m3l10m_multimodal.yaml"
        command.extend(["--config-file", str(config_file.resolve())])
    elif args.config_file:
        command.extend(["--config-file", str(args.config_file.resolve())])

    if reg_weight is not None:
        command.extend(
            [
                "--reg-weight",
                str(reg_weight)
            ]
        )

    if n_layers is not None:
        command.extend(
            [
                "--n-layers",
                str(n_layers)
            ]
        )

    if epochs is not None:
        command.extend(
            [
                "--epochs",
                str(epochs)
            ]
        )

    if stopping_step is not None:
        command.extend(
            [
                "--stopping-step",
                str(stopping_step)
            ]
        )

    if train_batch_size is not None:
        command.extend(
            [
                "--train-batch-size",
                str(train_batch_size)
            ]
        )

    training_command = shlex.join(
        command
    )

    if args.dry_run:
        print(f"Session: {SESSION_NAME}")
        print(training_command)
        return

    # Keep the tmux session alive after the training.
    # At process termination store both end time and exit code.
    # This lets the monitoring layer distinguish a successful
    # training from a crash.
    quoted_session = shlex.quote(
        SESSION_NAME
    )

    tmux_command = (
        f"{training_command}; "
        "EXIT_CODE=$?; "
        f'tmux set-option -t {quoted_session} '
        '@mmrec_end_time "$(date +%s)"; '
        f'tmux set-option -t {quoted_session} '
        '@mmrec_exit_code "$EXIT_CODE"; '
        "exec bash"
    )

    start_time = int(
        time.time()
    )

    subprocess.run(
        [
            "tmux",
            "new-session",
            "-d",
            "-s",
            SESSION_NAME,
            tmux_command
        ],
        cwd=SRC_DIR,
        check=True
    )

    # Persistent metadata used by monitoring utilities.
    set_tmux_metadata(
        "@mmrec_model",
        model
    )

    set_tmux_metadata(
        "@mmrec_dataset",
        dataset
    )

    set_tmux_metadata(
        "@mmrec_gpu",
        gpu
    )

    set_tmux_metadata(
        "@mmrec_reg_weight",
        display_value(reg_weight)
    )

    set_tmux_metadata(
        "@mmrec_n_layers",
        display_value(n_layers)
    )

    set_tmux_metadata(
        "@mmrec_epochs",
        display_value(epochs)
    )

    set_tmux_metadata(
        "@mmrec_stopping_step",
        display_value(stopping_step)
    )

    set_tmux_metadata(
        "@mmrec_train_batch_size",
        display_value(train_batch_size)
    )

    set_tmux_metadata(
        "@mmrec_start_time",
        start_time
    )

    print()
    print("========================================")
    print("MMREC TRAINING AVVIATO")
    print("========================================")
    print(f"Session:          {SESSION_NAME}")
    print(f"Model:            {model}")
    print(f"Dataset:          {dataset}")
    print(f"Physical GPU:     {gpu}")
    print(
        f"Reg weight:       "
        f"{display_value(reg_weight)}"
    )
    print(
        f"N layers:         "
        f"{display_value(n_layers)}"
    )
    print(
        f"Epochs:           "
        f"{display_value(epochs)}"
    )
    print(
        f"Stopping step:    "
        f"{display_value(stopping_step)}"
    )
    print(
        f"Train batch size: "
        f"{display_value(train_batch_size)}"
    )
    print("========================================")
    print()
    print(
        "Il training continua nella sessione tmux."
    )
    print(
        "Usa 'TMUX - Apri training' per il log "
        "originale."
    )
    print(
        "Usa 'MMRec - Dashboard live' per il "
        "monitoring compatto."
    )
    print()


if __name__ == "__main__":
    main()
