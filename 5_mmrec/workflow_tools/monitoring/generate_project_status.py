# MOD
"""Generate project status and a retroactive run inventory from actual logs/checkpoints."""
import ast
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from training_runs_summary import parse_training_log

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "5_mmrec/src"
sys.path.insert(0, str(SRC))
from utils.checkpoint_paths import is_snapshot, metadata_path, resolve_checkpoint_path
REPORT = ROOT / "5_mmrec/workflow_tools/reports/run_inventory.json"
HEADER = re.compile(r"=+\d+/\d+: Parameters:(\[.*?\])=(\(.*?\))=+")


def metrics(text):
    return {key: float(value) for key, value in
            re.findall(r"([a-z]+@\d+):\s*([-+0-9.eE]+)", text)}


def inventory():
    checkpoints = {}
    for path in sorted((SRC / "saved").glob("*.pth")):
        cp = torch.load(path, map_location="cpu", weights_only=False)
        checkpoints[str(path.resolve())] = {key: value for key, value in cp.items() if key != "model_state_dict"}
    records = []
    for log in sorted((SRC / "log").glob("*.log")):
        text = log.read_text(errors="replace")
        headers = list(HEADER.finditer(text))
        parsed, _ = parse_training_log(log)
        base_config = {}
        for line in text[:headers[0].start() if headers else 0].splitlines():
            if re.match(r"^\w+=", line):
                key, value = line.split("=", 1)
                try:
                    value = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    pass
                base_config[key] = value
        for index, match in enumerate(headers):
            parameters = dict(zip(ast.literal_eval(match[1]), ast.literal_eval(match[2])))
            block = text[match.end():headers[index + 1].start() if index + 1 < len(headers) else len(text)]
            summary = re.search(r"best valid result: ([^\n]+)\n[^\n]*INFO test result: ([^\n]+)", block)
            epochs = re.findall(r"epoch (\d+) training", block)
            record = {"model": base_config.get("model"), "dataset": base_config.get("dataset"),
                      "parameters": parameters, "config": {**base_config, **parameters},
                      "log": str(log.relative_to(ROOT)), "run_number": index + 1,
                      "log_header_line": text[:match.start()].count("\n") + 1,
                      "final_epoch": int(epochs[-1]) if epochs else None,
                      "status": "completed" if summary else "incomplete_or_failed",
                      "validation": metrics(summary[1]) if summary else {},
                      "test": metrics(summary[2]) if summary else {}, "checkpoint": None}
            if index < len(parsed):
                run = parsed[index]
                record["best_epoch_from_log"] = run["best_epoch"]
                record["start_time_log"] = str(run["start_time"])
                record["end_time_log"] = str(run["end_time"])
                if run["start_time"] and run["end_time"]:
                    record["elapsed_seconds"] = (run["end_time"] - run["start_time"]).total_seconds()
            for path, cp in checkpoints.items():
                if is_snapshot(path, cp):
                    continue
                if (cp.get("model") == record["model"] and cp.get("dataset") == record["dataset"]
                        and cp.get("hyper_parameters") == parameters
                        and cp.get("best_valid_result") == record["validation"]
                        and cp.get("epoch") == record.get("best_epoch_from_log")
                        and (not cp.get("log_path") or Path(cp["log_path"]).resolve() == log.resolve())
                        and any(resolve_checkpoint_path(saved.strip()) == Path(path)
                                for saved in re.findall(r"Best model saved to:\s*([^\n]+)", block))):
                    record["checkpoint"] = str(Path(path).relative_to(ROOT))
                    record["checkpoint_epoch"] = cp["epoch"]
            records.append(record)
    return records, checkpoints


def complete_metadata(records, checkpoints):
    """Fill missing sidecars only, using checkpoint data and uniquely matched logs."""
    for filename, checkpoint in checkpoints.items():
        path = Path(filename)
        if is_snapshot(path, checkpoint):
            continue
        target = metadata_path(path)
        if target.exists():
            continue
        matches = [run for run in records if run["checkpoint"] == str(path.relative_to(ROOT))]
        run = matches[0] if len(matches) == 1 else {}
        config = checkpoint.get("config", run.get("config"))
        metadata = {
            "status": run.get("status", "unknown"),
            "model": checkpoint.get("model"), "dataset": checkpoint.get("dataset"),
            "hyper_parameters": checkpoint.get("hyper_parameters"),
            "seed": checkpoint.get("hyper_parameters", {}).get("seed"),
            "checkpoint": str(path), "best_epoch": checkpoint.get("epoch"),
            "final_epoch": run.get("final_epoch"),
            "best_valid_score": checkpoint.get("best_valid_score"),
            "best_valid_result": checkpoint.get("best_valid_result"),
            "best_test_upon_valid": checkpoint.get("best_test_upon_valid", run.get("test") or None),
            "config": config,
            "log_path": checkpoint.get("log_path", str(ROOT / run["log"]) if run else None),
            "elapsed_seconds": run.get("elapsed_seconds"),
            "provenance": {
                "checkpoint_fields": list(checkpoint),
                "log_header_line": run.get("log_header_line"),
                "log_run_number": run.get("run_number"),
                "config_source": "checkpoint" if "config" in checkpoint else "log + run parameters" if run else None,
                "elapsed_source": "difference between parsed log timestamps (second precision)" if run else None,
                "notes": "Only recorded configuration fields are included; missing fields are unavailable. Epochs are zero-based.",
            },
        }
        metadata["unavailable_fields"] = [key for key, value in metadata.items() if value is None]
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x") as stream:
            stream.write(json.dumps(metadata, indent=2, default=str) + "\n")
        print("Created", target.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete-metadata", action="store_true",
                        help="Create missing final-checkpoint JSONs from verified sources; exclude snapshots")
    args = parser.parse_args()
    records, checkpoints = inventory()
    if args.complete_metadata:
        complete_metadata(records, checkpoints)
    for filename, checkpoint in checkpoints.items():
        sidecar = metadata_path(filename)
        if not is_snapshot(filename, checkpoint) and sidecar.exists():
            checkpoint["metadata_path"] = str(sidecar.relative_to(ROOT))
    for run in records:
        if run["checkpoint"]:
            sidecar = metadata_path(ROOT / run["checkpoint"])
            run["metadata_path"] = str(sidecar.relative_to(ROOT)) if sidecar.exists() else None
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"runs": records, "checkpoints": checkpoints}, indent=2, default=str) + "\n")
    lines = ["# PROJECT_STATUS", "", "<!-- Generated by workflow_tools/monitoring/generate_project_status.py; do not edit. -->", "",
             "Aggiornato: " + datetime.now(ZoneInfo("Europe/Rome")).isoformat(timespec="seconds"), "",
             "Inventario da file reali; non sostituisce il monitoraggio dei processi. Epoche con indice da zero.", "",
             "| Modello | reg_weight | Stato storico | Ultima epoca | Best epoch | Recall@20 valid/test | Checkpoint verificato |",
             "|---|---|---|---|---|---|---|"]
    for model in ("BPR", "LightGCN"):
        for weight in (0.01, 0.001, 0.0001):
            candidates = [r for r in records if r["model"] == model and r["dataset"] == "m3l-10m"
                          and r["parameters"].get("reg_weight") == weight and r["status"] == "completed"]
            candidates.sort(key=lambda r: (SRC / "log" / Path(r["log"]).name).stat().st_mtime)
            row = candidates[-1] if candidates else {}
            cp = row.get("checkpoint")
            metric = f'{row.get("validation", {}).get("recall@20", "—")} / {row.get("test", {}).get("recall@20", "—")}'
            lines.append(f'| {model} | {weight} | {row.get("status", "non trovato")} | {row.get("final_epoch", "—")} | '
                         f'{row.get("checkpoint_epoch", row.get("best_epoch_from_log", "—"))} | {metric} | '
                         + (f'[{Path(cp).name}]({cp})' if cp else "MANCANTE") + " |")
    lines += ["", "Il checkpoint BPR 0.01 è associato al log con salvataggi del 1 ottobre; il run del 30 settembre ha le stesse metriche ma nessun salvataggio documentato.",
              "", "[Inventario completo con configurazioni, metriche, log e checkpoint](5_mmrec/workflow_tools/reports/run_inventory.json)",
              "", "## Artefatti successivi", ""]
    for name in ("VBPR", "MMGCF"):
        production = [p for p, c in checkpoints.items() if c.get("model") == name
                      and not is_snapshot(p, c)]
        lines.append(f"- {name}: {len(production)} checkpoint presenti (incluse esecuzioni brevi).")
    audit = ROOT / "5_mmrec/workflow_tools/reports/feature_audit.json"
    if audit.exists():
        features = json.loads(audit.read_text())["features"]
        lines.append(f'- Feature controllate strutturalmente: {len(features)}; verificate sugli originali: {sum(f["original_rows_verified"] for f in features.values())}.')
    (ROOT / "PROJECT_STATUS.md").write_text("\n".join(lines) + "\n")
    print("Generated", ROOT / "PROJECT_STATUS.md")


if __name__ == "__main__":
    main()
