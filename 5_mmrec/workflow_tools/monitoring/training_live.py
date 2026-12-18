# coding: utf-8

# MOD
# Custom MMRec workflow file.
# Continuously refreshes the compact training dashboard
# without attaching to the tmux training session.

import argparse
import subprocess
import sys
import time
from pathlib import Path


MONITORING_DIR = Path(__file__).resolve().parent
STATUS_SCRIPT = (
    MONITORING_DIR
    / "training_status.py"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Live MMRec training dashboard."
    )

    parser.add_argument(
        "--session",
        default="mmrec-training"
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=2.0
    )

    return parser.parse_args()


def tmux_session_exists(session):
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

    return result.returncode == 0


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

    value = result.stdout.strip()

    return value or None


def clear_terminal():
    # Clear screen, move cursor home and clear scrollback.
    print(
        "\033[2J\033[H\033[3J",
        end="",
        flush=True
    )


def render_status(session):
    subprocess.run(
        [
            sys.executable,
            str(STATUS_SCRIPT),
            "--session",
            session
        ]
    )


def print_live_footer(interval):
    print(
        "──────────────────────────────────────────────"
    )
    print(
        f"LIVE DASHBOARD · aggiornamento ogni "
        f"{interval:g}s"
    )
    print(
        "Ctrl+C → chiude solo questa dashboard."
    )
    print(
        "Il training tmux NON viene interrotto."
    )
    print(
        "──────────────────────────────────────────────"
    )


def main():
    args = parse_args()

    session = args.session
    interval = max(
        args.interval,
        0.5
    )

    try:
        while True:
            clear_terminal()

            if not tmux_session_exists(
                session
            ):
                print()
                print(
                    f"Nessuna sessione tmux "
                    f"'{session}' attiva."
                )
                print()

                return

            render_status(
                session
            )

            end_time = get_tmux_option(
                session,
                "@mmrec_end_time"
            )

            exit_code = get_tmux_option(
                session,
                "@mmrec_exit_code"
            )

            # New sessions expose an explicit end timestamp.
            if end_time is not None:
                print()

                if exit_code == "0":
                    print(
                        "Dashboard live arrestata: "
                        "training terminato."
                    )
                else:
                    print(
                        "Dashboard live arrestata: "
                        "training terminato con errore."
                    )

                print(
                    "La sessione tmux rimane disponibile "
                    "per consultare il log finale."
                )
                print()

                return

            print_live_footer(
                interval
            )

            time.sleep(
                interval
            )

    except KeyboardInterrupt:
        print()
        print()
        print(
            "Live dashboard chiusa."
        )
        print(
            "Il training continua normalmente "
            "nella sessione tmux."
        )
        print()


if __name__ == "__main__":
    main()
