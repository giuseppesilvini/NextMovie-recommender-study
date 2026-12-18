# MOD

from pathlib import Path
from datetime import datetime
import argparse
import ast
import json
import os
import re
import subprocess
import sys


# ============================================================
# PATH
# ============================================================

THIS_FILE = Path(__file__).resolve()

MMREC_DIR = THIS_FILE.parents[2]

SRC_DIR = MMREC_DIR / "src"

LOG_DIR = SRC_DIR / "log"

SAVED_DIR = SRC_DIR / "saved"
sys.path.insert(0, str(SRC_DIR))
from utils.checkpoint_paths import metadata_path, resolve_checkpoint_path


# ============================================================
# REGEX
# ============================================================

TIMESTAMP_RE = re.compile(
    r"^(?P<timestamp>"
    r"[A-Z][a-z]{2} "
    r"\d{2} "
    r"[A-Z][a-z]{2} "
    r"\d{4} "
    r"\d{2}:\d{2}:\d{2}"
    r")"
)


EPOCH_RE = re.compile(
    r"INFO epoch (?P<epoch>\d+) "
    r"(?:progress|training|evaluating)"
)


TRAINING_RE = re.compile(
    r"INFO epoch (?P<epoch>\d+) training "
    r"\[time:\s*(?P<time>[0-9.]+)s,"
    r"\s*train loss:\s*(?P<loss>[-+0-9.eE]+)"
)


EVALUATION_RE = re.compile(
    r"INFO epoch (?P<epoch>\d+) evaluating "
    r"\[time:\s*(?P<time>[0-9.]+)s,"
    r"\s*valid_score:\s*(?P<score>[-+0-9.eE]+)"
)


CHECKPOINT_RE = re.compile(
    r"Best model saved to:\s*(?P<path>.+)$"
)


REG_FROM_CHECKPOINT_RE = re.compile(
    r"reg_weight-(?P<reg>[0-9.eE+-]+)(?:__[^/]+)?\.pth"
)


LAYERS_FROM_CHECKPOINT_RE = re.compile(
    r"n_layers-(?P<layers>\d+)"
)
PARAMETERS_RE = re.compile(r"=+\d+/\d+: Parameters:(\[.*?\])=(\(.*?\))=+")


def running_log_paths():
    """Associate processes with their actual open logs, never just a model name."""
    active = set()
    complete = True
    try:
        result = subprocess.run(
            ["ps", "-u", str(os.getuid()), "-o", "pid=,comm="],
            capture_output=True, text=True, check=True,
        )
        for line in result.stdout.splitlines():
            pid, command = line.split(None, 1)
            if not command.startswith("python"):
                continue
            try:
                for fd in (Path("/proc") / pid / "fd").iterdir():
                    try:
                        target = fd.resolve(strict=True)
                        if target.parent == LOG_DIR and target.suffix == ".log":
                            info = (fd.parent.parent / "fdinfo" / fd.name).read_text()
                            flags = re.search(r"^flags:\s*([0-7]+)", info, re.MULTILINE)
                            if flags and int(flags[1], 8) & os.O_ACCMODE in (os.O_WRONLY, os.O_RDWR):
                                active.add(target)
                    except FileNotFoundError:
                        pass  # Process or descriptor closed during inspection.
            except FileNotFoundError:
                pass
            except PermissionError:
                complete = False
    except (OSError, subprocess.SubprocessError):
        complete = False
    return active, complete


def run_status(run, active=False, process_scan_complete=False):
    if run.get("failure"):
        return "INTERROTTO" if "KeyboardInterrupt" in run["failure"] else "FALLITO"
    if run.get("completed"):
        return "COMPLETATO"
    if active:
        return "IN CORSO"
    if process_scan_complete:
        return "NON COMPLETATO — causa non disponibile"
    return "NON DISPONIBILE — processo non verificabile"


# ============================================================
# TIMESTAMP
# ============================================================

def parse_timestamp(line):

    match = TIMESTAMP_RE.search(
        line
    )

    if not match:
        return None

    return datetime.strptime(
        match.group("timestamp"),
        "%a %d %b %Y %H:%M:%S"
    )


# ============================================================
# FORMAT ELAPSED
# ============================================================

def format_elapsed(start, end):

    if (
        start is None
        or
        end is None
    ):
        return "non disponibile"

    seconds = int(
        (end - start).total_seconds()
    )

    if seconds < 0:
        return "non disponibile"

    days, seconds = divmod(
        seconds,
        86400
    )

    hours, seconds = divmod(
        seconds,
        3600
    )

    minutes, seconds = divmod(
        seconds,
        60
    )

    parts = []

    if days:
        parts.append(
            f"{days}d"
        )

    if hours or days:
        parts.append(
            f"{hours}h"
        )

    parts.append(
        f"{minutes}m"
    )

    parts.append(
        f"{seconds}s"
    )

    return " ".join(
        parts
    )


# ============================================================
# PROCESSO TRAINING ATTIVO?
# ============================================================

def find_logs(model=None, dataset=None):
    logs = []
    for path in LOG_DIR.glob("*.log"):
        # Model and dataset are also checked against the parsed configuration.
        if model and not path.name.startswith(model + "-"):
            continue
        if dataset and f"-{dataset}-" not in path.name:
            continue
        logs.append(path)
    return sorted(logs, key=lambda path: (path.stat().st_mtime, path.name))


# ============================================================
# CREA STRUTTURA RUN
# ============================================================

def new_run(
    number,
    start_time=None
):

    return {

        "number":
            number,

        "start_time":
            start_time,

        "end_time":
            None,

        "current_epoch":
            None,

        "last_completed_epoch":
            None,

        "last_train_time":
            None,

        "last_train_loss":
            None,

        "last_eval_time":
            None,

        "last_valid_score":
            None,

        "best_epoch":
            None,

        "best_valid_score":
            None,

        "checkpoint":
            None,

        "reg_weight":
            None,

        "n_layers":
            None,

        "snapshot":
            None
    }


# ============================================================
# SNAPSHOT ASSOCIATO
# ============================================================

def find_snapshot(run):
    # A filename with the same regularization is not evidence of the same run.
    # Show only snapshots explicitly referenced by this log.
    snapshot = run.get("snapshot")
    return snapshot if snapshot and Path(snapshot).is_file() else None


# ============================================================
# ANALISI LOG
# ============================================================

def parse_training_log(
    log_path
):

    with open(
        log_path,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        lines = file.readlines()


    runs = []

    current_run = None

    previous_epoch = None

    last_timestamp = None
    first_timestamp = None
    base_config = {}
    has_headers = any(PARAMETERS_RE.search(line) for line in lines)

    def start_run(timestamp, parameters=None):
        run = new_run(len(runs) + 1, timestamp)
        run["config"] = {**base_config, **(parameters or {})}
        run["parameters"] = parameters or {}
        run["model"] = base_config.get("model")
        run["dataset"] = base_config.get("dataset")
        run["completed"] = False
        run["failure"] = None
        for key in ("reg_weight", "n_layers"):
            value = run["config"].get(key)
            run[key] = value[0] if isinstance(value, list) and len(value) == 1 else value
        runs.append(run)
        return run

    for line in lines:

        timestamp = parse_timestamp(
            line
        )

        if timestamp is not None:

            last_timestamp = timestamp
            if first_timestamp is None:
                first_timestamp = timestamp
            if current_run is not None:
                current_run["end_time"] = timestamp

        if current_run is None and re.match(r"^\w+=", line):
            key, value = line.strip().split("=", 1)
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
            base_config[key] = value

        header = PARAMETERS_RE.search(line)
        if header:
            parameters = dict(zip(ast.literal_eval(header[1]), ast.literal_eval(header[2])))
            current_run = start_run(timestamp, parameters)
            previous_epoch = None

        # Logs can end during dataset/model initialization, before the first epoch.
        failure = re.search(r"Traceback \(most recent call last\)|\b\w*Error:|KeyboardInterrupt|Loss is nan", line)
        if failure:
            if current_run is None:
                current_run = start_run(first_timestamp)
            current_run["failure"] = line.strip()
        if current_run is not None and "INFO best valid result:" in line:
            current_run["completed"] = True

        # ====================================================
        # EPOCH
        # ====================================================

        epoch_match = EPOCH_RE.search(
            line
        )


        if epoch_match:

            epoch = int(
                epoch_match.group(
                    "epoch"
                )
            )


            # ================================================
            # PRIMO RUN
            # ================================================

            if current_run is None:

                current_run = start_run(timestamp)


            # ================================================
            # NUOVO RUN
            # ================================================
            #
            # Esempio:
            #
            # epoch 358
            # epoch 0
            #
            # significa che il run precedente è terminato.

            elif (
                not has_headers
                and previous_epoch is not None
                and epoch < previous_epoch
            ):

                current_run[
                    "end_time"
                ] = timestamp


                current_run = start_run(timestamp)


            current_run[
                "current_epoch"
            ] = epoch


            previous_epoch = epoch


        # ====================================================
        # TRAINING COMPLETATO PER EPOCH
        # ====================================================

        training_match = (
            TRAINING_RE.search(
                line
            )
        )


        if (
            training_match
            and
            current_run is not None
        ):

            current_run[
                "last_completed_epoch"
            ] = int(
                training_match.group(
                    "epoch"
                )
            )


            current_run[
                "last_train_time"
            ] = float(
                training_match.group(
                    "time"
                )
            )


            current_run[
                "last_train_loss"
            ] = float(
                training_match.group(
                    "loss"
                )
            )


        # ====================================================
        # VALIDATION
        # ====================================================

        evaluation_match = (
            EVALUATION_RE.search(
                line
            )
        )


        if (
            evaluation_match
            and
            current_run is not None
        ):

            current_run[
                "last_eval_time"
            ] = float(
                evaluation_match.group(
                    "time"
                )
            )


            current_run[
                "last_valid_score"
            ] = float(
                evaluation_match.group(
                    "score"
                )
            )


        # ====================================================
        # BEST VALIDATION
        # ====================================================

        if (
            "Best validation results updated"
            in line
            and
            current_run is not None
        ):

            current_run[
                "best_epoch"
            ] = current_run[
                "current_epoch"
            ]


            current_run[
                "best_valid_score"
            ] = current_run[
                "last_valid_score"
            ]


        # ====================================================
        # CHECKPOINT
        # ====================================================

        checkpoint_match = (
            CHECKPOINT_RE.search(
                line
            )
        )


        if (
            checkpoint_match
            and
            current_run is not None
        ):

            checkpoint = (
                checkpoint_match
                .group(
                    "path"
                )
                .strip()
            )


            resolved = resolve_checkpoint_path(checkpoint)
            if resolved.name.lower().startswith("snapshot_"):
                current_run["snapshot"] = str(resolved)
            else:
                current_run["checkpoint"] = str(resolved)


            # ================================================
            # REG WEIGHT DAL NOME CHECKPOINT
            # ================================================

            reg_match = (
                REG_FROM_CHECKPOINT_RE.search(
                    checkpoint
                )
            )


            if reg_match:

                current_run[
                    "reg_weight"
                ] = reg_match.group(
                    "reg"
                )


            # ================================================
            # N LAYERS
            # ================================================

            layers_match = (
                LAYERS_FROM_CHECKPOINT_RE.search(
                    checkpoint
                )
            )


            if layers_match:

                current_run[
                    "n_layers"
                ] = int(
                    layers_match.group(
                        "layers"
                    )
                )


    if not runs and lines:
        current_run = start_run(first_timestamp)

    # ========================================================
    # ULTIMO RUN
    # ========================================================

    if (
        current_run is not None
        and
        current_run[
            "end_time"
        ] is None
    ):

        current_run[
            "end_time"
        ] = last_timestamp


    # ========================================================
    # SNAPSHOT
    # ========================================================

    for run in runs:

        run[
            "snapshot"
        ] = find_snapshot(
            run
        )


    for run in runs:
        run["metadata"] = None
        checkpoint = run["checkpoint"]
        if not checkpoint:
            continue
        sidecar = metadata_path(checkpoint)
        if sidecar.is_file():
            try:
                metadata = json.loads(sidecar.read_text())
                same_log = metadata.get("log_path") and Path(metadata["log_path"]).resolve() == Path(log_path).resolve()
                same_epoch = metadata.get("best_epoch") == run["best_epoch"]
                same_score = metadata.get("best_valid_score") == run["best_valid_score"]
                if not (same_log and same_epoch and same_score):
                    run["checkpoint"] = None
                    continue
                run["metadata"] = str(sidecar)
                if metadata.get("status") == "completed":
                    run["completed"] = True
                elif str(metadata.get("status", "")).startswith("failed"):
                    run["failure"] = metadata["status"]
            except (ValueError, OSError):
                pass
        if not Path(checkpoint).is_file():
            run["checkpoint"] = None

    return (
        runs,
        last_timestamp
    )


# ============================================================
# PRINT VALORE
# ============================================================

def print_value(
    label,
    value
):

    if value is None:
        value = "non disponibile"

    print(
        f"{label:<22} {value}"
    )


# ============================================================
# REPORT
# ============================================================

def print_report(
    log_path,
    runs,
    last_timestamp,
    active_logs=None,
    process_scan_complete=False,
):
    active_logs = active_logs or set()
    active_training = Path(log_path).resolve() in active_logs


    print()
    print(
        "=" * 74
    )

    print(
        "MMRec - TRAINING RUNS SUMMARY"
    )

    print(
        "=" * 74
    )

    print()


    print_value(
        "Log",
        log_path.name
    )


    print_value(
        "Percorso",
        str(log_path)
    )


    print_value(
        "Run rilevati",
        len(runs)
    )


    print()


    # ========================================================
    # SINGOLI RUN
    # ========================================================

    for index, run in enumerate(
        runs
    ):

        is_last = (
            index
            ==
            len(runs) - 1
        )


        status = run_status(run, is_last and active_training, process_scan_complete)
        run["status"] = status

        print(
            "-" * 74
        )


        print(
            f"RUN {run['number']} "
            f"— {status}"
        )


        print(
            "-" * 74
        )


        print_value("Modello", run.get("model"))
        print_value("Dataset", run.get("dataset"))
        print_value("Log", str(log_path))
        config = run.get("config", {})
        for key in ("seed", "epochs", "train_batch_size", "gpu_id", "eval_step",
                    "n_ui_layers", "embedding_size", "feat_embed_dim", "fusion_mode",
                    "weighting", "dropout", "vision_feature_file", "text_feature_file"):
            if key in config or key in ("seed", "epochs", "train_batch_size", "gpu_id"):
                print_value(key, config.get(key))
        if run.get("failure"):
            print_value("Evidenza errore", run["failure"])

        print_value(
            "Reg weight",
            run[
                "reg_weight"
            ]
        )


        print_value(
            "N layers",
            run[
                "n_layers"
            ]
        )


        if status == "IN CORSO":

            print_value(
                "Epoca corrente",
                run[
                    "current_epoch"
                ]
            )


            print_value(
                "Ultima completata",
                run[
                    "last_completed_epoch"
                ]
            )

        else:

            print_value(
                "Ultima epoca completata",
                run[
                    "last_completed_epoch"
                ]
            )


        print_value(
            "Best epoca",
            run[
                "best_epoch"
            ]
        )


        print_value(
            "Best valid score",
            (
                f"{run['best_valid_score']:.6f}"
                if
                run[
                    "best_valid_score"
                ]
                is not None
                else
                "non disponibile"
            )
        )


        print_value(
            "Ultimo valid score",
            (
                f"{run['last_valid_score']:.6f}"
                if
                run[
                    "last_valid_score"
                ]
                is not None
                else
                "non disponibile"
            )
        )


        print_value(
            "Ultimo train loss",
            (
                f"{run['last_train_loss']:.4f}"
                if
                run[
                    "last_train_loss"
                ]
                is not None
                else
                "non disponibile"
            )
        )


        print_value(
            "Ultimo train time",
            (
                f"{run['last_train_time']:.2f}s"
                if
                run[
                    "last_train_time"
                ]
                is not None
                else
                "non disponibile"
            )
        )


        print_value(
            "Ultimo eval time",
            (
                f"{run['last_eval_time']:.2f}s"
                if
                run[
                    "last_eval_time"
                ]
                is not None
                else
                "non disponibile"
            )
        )


        print_value(
            "Inizio",
            (
                run[
                    "start_time"
                ].strftime(
                    "%d/%m/%Y %H:%M:%S"
                )
                if
                run[
                    "start_time"
                ]
                else
                "non disponibile"
            )
        )


        print_value(
            "Ultimo dato nel log",
            (
                run[
                    "end_time"
                ].strftime(
                    "%d/%m/%Y %H:%M:%S"
                )
                if
                run[
                    "end_time"
                ]
                else
                "non disponibile"
            )
        )


        print_value(
            "Intervallo nel log",
            format_elapsed(
                run[
                    "start_time"
                ],
                run[
                    "end_time"
                ]
            )
        )


        print_value(
            "Checkpoint",
            run[
                "checkpoint"
            ]
        )


        print_value(
            "Snapshot",
            run[
                "snapshot"
            ]
        )

        print_value("Metadati JSON", run.get("metadata"))


        print()


    # ========================================================
    # ELAPSED TOTALE SWEEP
    # ========================================================

    if runs:

        first_start = runs[
            0
        ][
            "start_time"
        ]


        print(
            "=" * 74
        )


        print_value(
            "Intervallo log totale",
            format_elapsed(
                first_start,
                last_timestamp
            )
        )


        completed_runs = sum(run.get("status") == "COMPLETATO" for run in runs)


        print_value(
            "Run completati",
            completed_runs
        )


        if runs[-1].get("status") == "IN CORSO":

            print_value(
                "Run corrente",
                runs[-1][
                    "number"
                ]
            )


        print(
            "=" * 74
        )


    print()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Riepilogo dei singoli run "
            "contenuti nel log MMRec."
        )
    )


    parser.add_argument(
        "--model",
        default=None
    )


    parser.add_argument(
        "--dataset",
        default=None
    )


    parser.add_argument(
        "--log-file",
        default=None,
        help=(
            "Log specifico. "
            "Se omesso vengono letti "
            "tutti i log, eventualmente filtrati per modello/dataset."
        )
    )


    args = parser.parse_args()


    logs = ([Path(args.log_file).expanduser().resolve()] if args.log_file
            else find_logs(args.model, args.dataset))
    active_logs, process_scan_complete = running_log_paths()
    if not logs:
        print("Nessun log disponibile.")
        return
    print("Tutti i run tracciati nei log; date/ore come registrate nei log.")
    print("NON COMPLETATO indica assenza di fine documentata e di un processo associato;")
    print("la causa resta non disponibile senza tracce esplicite. Nessun filtro per durata o qualità.")
    for log_path in logs:
        runs, last_timestamp = parse_training_log(log_path)
        print_report(log_path, runs, last_timestamp, active_logs, process_scan_complete)


if __name__ == "__main__":
    main()
