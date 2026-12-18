# MOD
"""Consultazione locale di una fotografia JSON, senza database o servizi esterni."""
import argparse
import os
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zoneinfo import ZoneInfo


def sync_railway():
    """Export applicativo esistente, poi download privato; nessun deploy o backup DB."""
    service = os.environ.get("NEXTMOVIE_SERVICE")
    volume = os.environ.get("NEXTMOVIE_VOLUME")
    if not service or not volume:
        raise ValueError("Configurare NEXTMOVIE_SERVICE e NEXTMOVIE_VOLUME per la sincronizzazione.")
    railway = shutil.which("railway")
    if not railway:
        raise ValueError("Railway CLI non trovata nel PATH: usa il Terminale con login/link già configurati.")
    root = Path(__file__).resolve().parents[2]
    print("Contesto Railway collegato al repository:", flush=True)
    subprocess.run([railway, "status"], cwd=root, check=True, timeout=60)
    print("Creo una fotografia di tutte le partecipazioni sul servizio selezionato…", flush=True)
    result = subprocess.run(
        [railway, "ssh", "--service", service, "--",
         "/app/.venv/bin/python", "/app/5_mmrec/webapp/app.py", "--export", "--export-scope", "all"],
        cwd=root, check=True, stdout=subprocess.PIPE, text=True, timeout=300)
    match = re.search(r"Esportazione salvata: /data/runtime/exports/(participations_[A-Za-z0-9_]+\.json)(?:\s|$)",
                      result.stdout)
    if not match:
        raise ValueError("Percorso dell'export non riconosciuto: download interrotto, nessun dato precedente mostrato.")
    directory = Path.home() / ".nextmovie" / "exports"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Directory privata e univoca anche in caso di richieste ripetute.
    private = Path(tempfile.mkdtemp(prefix="fotografia-", dir=directory))
    destination = private / match[1]
    subprocess.run([railway, "volume", "files", "--volume", volume,
                    "download", "/runtime/exports/" + match[1], str(destination)],
                   cwd=root, check=True, timeout=300)
    destination.chmod(0o600)
    print(f"Fotografia privata scaricata: {destination}", flush=True)
    return destination

from flask import Flask, abort, render_template, request


def create_viewer(export_path):
    path = Path(export_path).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        exported = json.load(stream)
    if not isinstance(exported, dict) or any(
            not isinstance(exported.get(key), list) for key in ("complete", "incomplete")):
        raise ValueError("Formato export non valido: richieste liste complete/incomplete.")
    records = exported["complete"] + exported["incomplete"]
    if any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in records):
        raise ValueError("Partecipazioni non valide nell'export.")
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Identificativi di partecipazione duplicati nell'export.")
    def start_order(row):
        try:
            start = datetime.fromisoformat(row.get("started_at"))
        except (ValueError, TypeError):
            return (2, "")
        if start.tzinfo is None:
            return (1, start)
        return (0, start)

    records.sort(key=start_order)
    by_id = {row["id"]: row for row in records}
    browsers = Counter(row["browser_id"] for row in records if row.get("browser_id"))
    app = Flask(__name__)
    app.config.update(DEBUG=False, TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"])

    @app.template_filter("display_datetime")
    def display_datetime(value):
        if not value:
            return "N/D"
        try:
            date = datetime.fromisoformat(value)
            # Non attribuire un fuso arbitrario ai timestamp storici senza offset.
            if date.tzinfo is None:
                return date.strftime("%d/%m/%Y %H:%M:%S") + " (fuso non indicato)"
            return date.astimezone(ZoneInfo("Europe/Rome")).strftime("%d/%m/%Y %H:%M:%S")
        except (ValueError, TypeError):
            return "Data non valida"

    @app.before_request
    def local_only():
        if request.remote_addr not in {"127.0.0.1", "::1"}:
            abort(403)

    @app.after_request
    def private_response(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; form-action 'self'"
        return response

    @app.get("/")
    def index():
        filters = {key: request.args.get(key, "") for key in
                   ("status", "classification", "environment", "version", "repeated")}
        shown = []
        for row in records:
            classification = "test" if row.get("is_test") is True else "real" if row.get("is_test") is False else "unknown"
            if (filters["status"] and row.get("status") != filters["status"]
                    or filters["classification"] and classification != filters["classification"]
                    or filters["environment"] and row.get("environment") != filters["environment"]
                    or filters["version"] and row.get("questionnaire_version") != filters["version"]
                    or filters["repeated"] and browsers.get(row.get("browser_id"), 0) < 2):
                continue
            shown.append(row)
        return render_template("results_viewer.html", records=shown, total=len(records),
                               complete=len(exported["complete"]), incomplete=len(exported["incomplete"]),
                               browsers=browsers, filters=filters,
                               versions=sorted({str(r.get("questionnaire_version", "")) for r in records}),
                               filename=path.name, detail=None)

    @app.get("/partecipazione/<identifier>")
    def detail(identifier):
        row = by_id.get(identifier)
        if row is None:
            abort(404)
        # Il JSON integrale preserva i nomi dei campi e le versioni storiche.
        return render_template("results_viewer.html", detail=row, filename=path.name,
                               raw=json.dumps(row, ensure_ascii=False, indent=2))

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export", type=Path, help="Export JSON scaricato privatamente")
    source.add_argument("--sync-railway", action="store_true", help="Esporta tutti i dati Railway, scarica e avvia la UI locale")
    parser.add_argument("--port", type=int, default=5051)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Porta non valida.")
    try:
        export_path = sync_railway() if args.sync_railway else args.export
        viewer = create_viewer(export_path)
    except (subprocess.SubprocessError, OSError, ValueError, TypeError):
        parser.exit(1, "Operazione non riuscita: verifica CLI Railway, login/link, connessione e file JSON. Nessuna fotografia precedente aperta automaticamente.\n")
    # Non registra URL di dettaglio/filtri nei log delle richieste.
    import logging
    logging.getLogger("werkzeug").disabled = True
    print(f"Apri il visualizzatore dei risultati su http://127.0.0.1:{args.port}/", flush=True)
    viewer.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)
