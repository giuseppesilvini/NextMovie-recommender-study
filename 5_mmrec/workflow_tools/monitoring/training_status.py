# coding: utf-8

# MOD
# Custom MMRec workflow file.
# Reads the tmux training session and renders
# a compact status dashboard.

import argparse
import re
import subprocess
import sys
import time

from datetime import datetime
from pathlib import Path


MMREC_DIR = Path(
    __file__
).resolve().parents[2]

SRC_DIR = (
    MMREC_DIR
    / "src"
)


USE_COLOR = sys.stdout.isatty()
sys.path.insert(0, str(SRC_DIR))
from utils.checkpoint_paths import metadata_path, resolve_checkpoint_path

RESET = (
    "\033[0m"
    if USE_COLOR
    else ""
)

BOLD = (
    "\033[1m"
    if USE_COLOR
    else ""
)

CYAN = (
    "\033[96m"
    if USE_COLOR
    else ""
)

GREEN = (
    "\033[92m"
    if USE_COLOR
    else ""
)

YELLOW = (
    "\033[93m"
    if USE_COLOR
    else ""
)

RED = (
    "\033[91m"
    if USE_COLOR
    else ""
)

GRAY = (
    "\033[90m"
    if USE_COLOR
    else ""
)


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Show MMRec training status."
        )
    )

    parser.add_argument(
        "--session",
        default="mmrec-training"
    )

    return parser.parse_args()


def tmux_session_exists(
    session
):

    result = subprocess.run(
        [
            "tmux",
            "has-session",
            "-t",
            session
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    return (
        result.returncode
        == 0
    )


def capture_tmux(
    session
):

    result = subprocess.run(
        [
            "tmux",
            "capture-pane",
            "-p",
            "-J",
            "-t",
            session,
            "-S",
            "-3000"
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        return ""

    return result.stdout


def get_tmux_option(
    session,
    option
):

    result = subprocess.run(
        [
            "tmux",
            "show-options",
            "-v",
            "-t",
            session,
            option
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        return None

    value = (
        result.stdout
        .strip()
    )

    if not value:
        return None

    return value


def get_pane_pid(
    session
):

    result = subprocess.run(
        [
            "tmux",
            "list-panes",
            "-t",
            session,
            "-F",
            "#{pane_pid}"
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        return None

    values = (
        result.stdout
        .strip()
        .splitlines()
    )

    if not values:
        return None

    try:
        return int(
            values[0]
        )

    except ValueError:
        return None


def get_training_process(
    session
):

    pane_pid = get_pane_pid(
        session
    )

    if pane_pid is None:
        return None

    result = subprocess.run(
        [
            "ps",
            "-eo",
            (
                "pid=,ppid=,"
                "etime=,%cpu=,"
                "%mem=,args="
            )
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        return None

    processes = {}

    for line in (
        result.stdout
        .splitlines()
    ):

        parts = (
            line.strip()
            .split(
                None,
                5
            )
        )

        if len(parts) < 6:
            continue

        try:
            pid = int(
                parts[0]
            )

            ppid = int(
                parts[1]
            )

        except ValueError:
            continue

        processes[
            pid
        ] = {
            "pid": pid,
            "ppid": ppid,
            "etime": parts[2],
            "cpu": parts[3],
            "mem": parts[4],
            "args": parts[5]
        }

    descendants = []
    queue = [
        pane_pid
    ]

    while queue:

        parent = (
            queue.pop(0)
        )

        children = [
            process
            for process
            in processes.values()
            if process["ppid"]
            == parent
        ]

        for child in children:

            descendants.append(
                child
            )

            queue.append(
                child["pid"]
            )

    for process in descendants:

        if (
            "run_training.py"
            in process["args"]
        ):
            return process

    return None


def last_match(
    pattern,
    text,
    flags=0
):

    matches = re.findall(
        pattern,
        text,
        flags
    )

    if not matches:
        return None

    return matches[-1]


def extract_metric(
    metric_line,
    metric_name
):

    if not metric_line:
        return None

    match = re.search(
        (
            rf"{re.escape(metric_name)}:"
            r"\s*([0-9.]+)"
        ),
        metric_line
    )

    if not match:
        return None

    return match.group(1)


def get_result_line(
    text,
    label
):

    matches = re.findall(
        rf"{re.escape(label)}\s*(.*)",
        text
    )

    if not matches:
        return None

    return matches[-1]


def format_elapsed(
    start_time,
    end_time=None
):

    if not start_time:
        return "-"

    try:
        start_value = int(
            float(
                start_time
            )
        )

    except ValueError:
        return "-"

    if end_time:

        try:
            end_value = int(
                float(
                    end_time
                )
            )

        except ValueError:
            end_value = int(
                time.time()
            )

    else:

        end_value = int(
            time.time()
        )

    seconds = max(
        0,
        end_value
        - start_value
    )

    hours, remainder = divmod(
        seconds,
        3600
    )

    minutes, seconds = divmod(
        remainder,
        60
    )

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


def format_start_time(
    start_time
):

    if not start_time:
        return "-"

    try:
        value = int(
            float(
                start_time
            )
        )

    except ValueError:
        return "-"

    return (
        datetime.fromtimestamp(
            value
        )
        .strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )


def detect_error(
    text
):

    patterns = [
        (
            r"torch\.OutOfMemoryError:"
            r".*"
        ),
        r"CUDA out of memory.*",
        r"RuntimeError:.*",
        r"ValueError:.*",
        r"TypeError:.*",
        r"FileNotFoundError:.*",
        r"AssertionError:.*"
    ]

    errors = []

    for pattern in patterns:

        matches = re.findall(
            pattern,
            text
        )

        errors.extend(
            matches
        )

    if not errors:
        return None

    return (
        errors[-1]
        .strip()
    )


def print_row(
    label,
    value
):

    print(
        f"  {label:<18}"
        f"{value}"
    )


def main():

    args = parse_args()

    session = (
        args.session
    )

    if not tmux_session_exists(
        session
    ):

        print()

        print(
            "Nessuna sessione tmux "
            f"'{session}' attiva."
        )

        print()

        return

    text = capture_tmux(
        session
    )

    process_info = (
        get_training_process(
            session
        )
    )

    model = get_tmux_option(
        session,
        "@mmrec_model"
    )

    dataset = get_tmux_option(
        session,
        "@mmrec_dataset"
    )

    gpu = get_tmux_option(
        session,
        "@mmrec_gpu"
    )

    reg_weight = get_tmux_option(
        session,
        "@mmrec_reg_weight"
    )

    n_layers = get_tmux_option(
        session,
        "@mmrec_n_layers"
    )

    epochs_limit = get_tmux_option(
        session,
        "@mmrec_epochs"
    )

    stopping_step = (
        get_tmux_option(
            session,
            "@mmrec_stopping_step"
        )
    )

    train_batch_size = (
        get_tmux_option(
            session,
            "@mmrec_train_batch_size"
        )
    )

    start_time = get_tmux_option(
        session,
        "@mmrec_start_time"
    )

    end_time = get_tmux_option(
        session,
        "@mmrec_end_time"
    )

    exit_code = get_tmux_option(
        session,
        "@mmrec_exit_code"
    )

    checkpoint_path = (
        last_match(
            (
                r"Best model saved to:"
                r"\s*(\S+)"
            ),
            text
        )
    )

    # -------------------------------------------------
    # Fallback metadata from checkpoint filename.
    # -------------------------------------------------

    if checkpoint_path:

        checkpoint_name = (
            Path(
                checkpoint_path
            ).name
        )

        checkpoint_info = (
            re.search(
                r"(.+?)_(.+?)_seed-",
                checkpoint_name
            )
        )

        if checkpoint_info:

            if model is None:
                model = (
                    checkpoint_info
                    .group(1)
                )

            if dataset is None:
                dataset = (
                    checkpoint_info
                    .group(2)
                )

        if reg_weight is None:

            reg_match = re.search(
                (
                    r"reg_weight-"
                    r"([+-]?"
                    r"(?:\d+(?:\.\d+)?"
                    r"|\.\d+)"
                    r"(?:[eE][+-]?\d+)?)"
                    r"(?=\.pth|_|$)"
                ),
                checkpoint_name
            )

            if reg_match:
                reg_weight = (
                    reg_match.group(1)
                )

        if n_layers is None:

            layer_match = re.search(
                r"n_layers-(\d+)",
                checkpoint_name
            )

            if layer_match:
                n_layers = (
                    layer_match
                    .group(1)
                )

    # -------------------------------------------------
    # Finished epoch information.
    # -------------------------------------------------

    train_match = last_match(
        (
            r"epoch\s+(\d+)"
            r"\s+training\s+"
            r"\[time:\s*"
            r"([0-9.]+)s,"
            r"\s*train loss:\s*"
            r"([0-9.]+)\]"
        ),
        text
    )

    eval_match = last_match(
        (
            r"epoch\s+(\d+)"
            r"\s+evaluating\s+"
            r"\[time:\s*"
            r"([0-9.]+)s,"
            r"\s*valid_score:\s*"
            r"([0-9.]+)\]"
        ),
        text
    )

    epoch = "-"
    train_time = "-"
    train_loss = "-"
    eval_time = "-"
    valid_score = "-"

    if train_match:

        epoch = (
            train_match[0]
        )

        train_time = (
            f"{train_match[1]} s"
        )

        train_loss = (
            train_match[2]
        )

    if eval_match:

        epoch = (
            eval_match[0]
        )

        eval_time = (
            f"{eval_match[1]} s"
        )

        valid_score = (
            f"{float(eval_match[2]):.6f}"
        )

    # -------------------------------------------------
    # MOD:
    # Current intra-epoch progress.
    # -------------------------------------------------

    progress_match = last_match(
        (
            r"epoch\s+(\d+)"
            r"\s+progress\s+"
            r"\[batch:\s*"
            r"(\d+)/(\d+),"
            r"\s*progress:\s*"
            r"([0-9.]+)%,"
            r"\s*elapsed:\s*"
            r"([0-9:]+),"
            r"\s*eta:\s*"
            r"([0-9:]+)\]"
        ),
        text
    )

    current_epoch = "-"
    current_batch = "-"
    epoch_progress = "-"
    epoch_elapsed = "-"
    epoch_eta = "-"

    if progress_match:

        current_epoch = (
            progress_match[0]
        )

        current_batch = (
            f"{progress_match[1]}"
            f"/{progress_match[2]}"
        )

        epoch_progress = (
            f"{progress_match[3]}%"
        )

        epoch_elapsed = (
            progress_match[4]
        )

        epoch_eta = (
            progress_match[5]
        )

    valid_line = get_result_line(
        text,
        "valid result:"
    )

    test_line = get_result_line(
        text,
        "test result:"
    )

    finished_marker = (
        "All Over" in text
        or "█████████████ BEST"
        in text
    )

    detected_error = (
        detect_error(
            text
        )
    )

    # -------------------------------------------------
    # Status detection.
    # -------------------------------------------------

    if exit_code is not None:

        if exit_code == "0":

            status = (
                f"{GREEN}"
                "TRAINING TERMINATO"
                f"{RESET}"
            )

            status_plain = (
                "finished"
            )

        else:

            status = (
                f"{RED}"
                "TRAINING FALLITO"
                f"{RESET}"
            )

            status_plain = (
                "failed"
            )

    elif finished_marker and process_info is None:

        status = (
            f"{GREEN}"
            "TRAINING TERMINATO"
            f"{RESET}"
        )

        status_plain = (
            "finished"
        )

    elif (
        detected_error
        is not None
        and process_info
        is None
    ):

        status = (
            f"{RED}"
            "TRAINING FALLITO"
            f"{RESET}"
        )

        status_plain = (
            "failed"
        )

    elif process_info is not None:

        if (
            "Trainable parameters:"
            in text
        ):

            status = (
                f"{YELLOW}"
                "TRAINING IN CORSO"
                f"{RESET}"
            )

            status_plain = (
                "running"
            )

        else:

            status = (
                f"{CYAN}"
                "INIZIALIZZAZIONE"
                f"{RESET}"
            )

            status_plain = (
                "initializing"
            )

    else:

        status = (
            f"{CYAN}"
            "SESSIONE ATTIVA"
            f"{RESET}"
        )

        status_plain = (
            "active"
        )

    # -------------------------------------------------
    # Output.
    # -------------------------------------------------

    print()

    print(
        "╔══════════════════════════════════════════════╗"
    )

    print(
        "║             MMREC TRAINING STATUS            ║"
    )

    print(
        "╚══════════════════════════════════════════════╝"
    )

    print()

    print(
        f"{BOLD}"
        "GENERAL"
        f"{RESET}"
    )

    print_row(
        "Session",
        session
    )

    print_row(
        "Status",
        status
    )

    print_row(
        "Model",
        model or "-"
    )

    print_row(
        "Dataset",
        dataset or "-"
    )

    print_row(
        "Physical GPU",
        gpu or "-"
    )

    print_row(
        "Reg weight",
        reg_weight or "-"
    )

    print_row(
        "N layers",
        n_layers or "-"
    )

    print_row(
        "Epoch limit",
        epochs_limit or "-"
    )

    print_row(
        "Stopping step",
        stopping_step or "-"
    )

    print_row(
        "Train batch size",
        train_batch_size or "-"
    )

    print_row(
        "Started (server)",
        format_start_time(
            start_time
        )
    )

    print_row(
        "Elapsed",
        format_elapsed(
            start_time,
            end_time
        )
    )

    if process_info is not None:

        print_row(
            "Process PID",
            process_info["pid"]
        )

        print_row(
            "Process CPU",
            f'{process_info["cpu"]}%'
        )

        print_row(
            "Process RAM",
            f'{process_info["mem"]}%'
        )

    if (
        status_plain
        == "failed"
        and detected_error
    ):

        print()

        print(
            f"{BOLD}"
            f"{RED}"
            "ERROR"
            f"{RESET}"
        )

        print(
            f"  {detected_error}"
        )

    print()

    print(
        f"{BOLD}"
        "CURRENT EPOCH"
        f"{RESET}"
    )

    print_row(
        "Epoch",
        current_epoch
    )

    print_row(
        "Batch",
        current_batch
    )

    print_row(
        "Progress",
        epoch_progress
    )

    print_row(
        "Epoch elapsed",
        epoch_elapsed
    )

    print_row(
        "Epoch ETA",
        epoch_eta
    )

    print()

    print(
        f"{BOLD}"
        "LATEST COMPLETED EPOCH"
        f"{RESET}"
    )

    print_row(
        "Epoch",
        epoch
    )

    print_row(
        "Train time",
        train_time
    )

    print_row(
        "Train loss",
        train_loss
    )

    print_row(
        "Eval time",
        eval_time
    )

    print_row(
        "Valid score",
        valid_score
    )

    print()

    print(
        f"{BOLD}"
        "METRICS @20"
        f"{RESET}"
    )

    print(
        "  Metric                 "
        "VALID      TEST"
    )

    print(
        "  --------------------------------------"
    )

    metrics = [
        "recall@20",
        "ndcg@20",
        "precision@20",
        "map@20"
    ]

    for metric in metrics:

        valid_value = (
            extract_metric(
                valid_line,
                metric
            )
            or "-"
        )

        test_value = (
            extract_metric(
                test_line,
                metric
            )
            or "-"
        )

        print(
            f"  {metric:<20}"
            f"{valid_value:>10}"
            f"{test_value:>10}"
        )

    print()

    print(
        f"{BOLD}"
        "CHECKPOINT"
        f"{RESET}"
    )

    if checkpoint_path:

        checkpoint = resolve_checkpoint_path(checkpoint_path)

        print_row(
            "File",
            str(checkpoint)
        )
        metadata = metadata_path(checkpoint)
        print_row("Metadati JSON", str(metadata) if metadata.exists() else "non disponibili")

        if checkpoint.exists():

            print_row(
                "Status",
                (
                    f"{GREEN}"
                    "✓ presente"
                    f"{RESET}"
                )
            )

        else:

            print_row(
                "Status",
                (
                    f"{RED}"
                    "✗ non trovato"
                    f"{RESET}"
                )
            )

    else:

        print_row(
            "Checkpoint",
            "non ancora salvato"
        )

    print()

    print(
        f"{GRAY}"
        "Snapshot soltanto: "
        "non sei collegato a tmux."
        f"{RESET}"
    )

    if status_plain == "finished":

        print(
            "Training terminato. "
            "La sessione tmux resta "
            "aperta per consultare "
            "l'output finale."
        )

    elif status_plain == "failed":

        print(
            "Il training è terminato "
            "con errore. Apri la "
            "sessione tmux per "
            "consultare il traceback "
            "completo."
        )

    elif status_plain in (
        "running",
        "initializing"
    ):

        print(
            "Il processo Python del "
            "training è attualmente "
            "in esecuzione."
        )

    else:

        print(
            "La sessione tmux è attiva, "
            "ma non è stato trovato un "
            "processo run_training.py."
        )

    print()


if __name__ == "__main__":
    main()
