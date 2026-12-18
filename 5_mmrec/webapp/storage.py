# MOD
"""Persistenza locale: una riga per partecipazione, aggiornamenti atomici."""
import json
import sqlite3
import os
import secrets
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def local_directory():
    """Una sola directory privata, condivisa da backend, poster e comandi CLI."""
    app_dir = Path(__file__).resolve().parent
    value = os.environ.get("WEBAPP_LOCAL_DIR")
    path = Path(value) if value else app_dir / ".local"
    if not path.is_absolute():
        path = app_dir.parents[1] / path
    path = path.resolve()
    if path.is_relative_to(app_dir.parents[1]) and not path.is_relative_to(app_dir / ".local"):
        raise ValueError("WEBAPP_LOCAL_DIR deve essere in webapp/.local/ o fuori dal repository.")
    return path


def export_directory():
    # Conserva la destinazione locale precedente; sul volume resta tutto nello stesso mount.
    return local_directory() / "exports" if os.environ.get("WEBAPP_LOCAL_DIR") else Path(__file__).resolve().parent / "exports"


def private_destination(destination, allow_exports=False):
    """Impedisce copie riservate nelle directory pubbliche o versionabili del progetto."""
    path = Path(destination).resolve()
    app_dir = Path(__file__).resolve().parent
    allowed = [local_directory()]
    if allow_exports:
        allowed.append(app_dir / "exports")
    if path.is_relative_to(app_dir.parents[1]) and not any(path.is_relative_to(root) for root in allowed):
        raise ValueError("Destinazione riservata richiesta: directory operativa privata o percorso esterno.")
    return path


def now():
    return datetime.now(timezone.utc).isoformat()


class Conflict(sqlite3.OperationalError):
    """La richiesta usa uno stato ormai superato."""


def backup_database(path, destination=None, label="backup"):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError("Database sorgente non presente.")
    destination = Path(destination) if destination else path.parent / "backups" / (
        "participations_" + label + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_" + secrets.token_hex(4) + ".sqlite3")
    destination = private_destination(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    deadline = time.monotonic() + 15

    def progress(status, remaining, total):
        if time.monotonic() > deadline:
            raise sqlite3.OperationalError("Tempo limite della copia SQLite superato.")

    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(destination)) as target:
                source.backup(target, pages=256, progress=progress, sleep=.1)
                if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError("Copia SQLite non integra.")
    except Exception:
        destination.unlink(missing_ok=True)  # Solo la copia incompleta appena creata.
        raise
    return str(destination)


def restore_database(source, destination):
    """Ripristina in un file nuovo: non sostituisce mai un archivio esistente."""
    return backup_database(source, destination)


def initialize(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        backup = backup_database(path, label="before_operations") if "participations" in tables and "operations" not in tables else None
        db.execute("""CREATE TABLE IF NOT EXISTS participations (
            id TEXT PRIMARY KEY, payload TEXT NOT NULL, revision INTEGER NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS operations (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, source_id TEXT,
            participation_id TEXT NOT NULL, created_at TEXT NOT NULL)""")
    return backup


def read(path, identifier):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT payload, revision FROM participations WHERE id = ?", (identifier,)).fetchone()
    if row is None:
        return None
    try:
        data = json.loads(row[0])
        if not isinstance(data, dict):
            raise ValueError("shape")
    except (ValueError, TypeError):
        raise sqlite3.DatabaseError("Record non leggibile.") from None
    data["revision"] = row[1]
    return data


def create_for_operation(path, data, operation, kind, source_id, current_id):
    """Un'operazione firmata crea al massimo un record, in una sola transazione."""
    validate_classification(data)
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute("SELECT kind, source_id, participation_id FROM operations WHERE id = ?", (operation,)).fetchone()
        if previous:
            if previous[:2] != (kind, source_id) or current_id not in {source_id, previous[2]}:
                raise Conflict("Operazione non corrispondente alla sessione.")
            return previous[2]
        if current_id != source_id:
            raise Conflict("La sessione è cambiata.")
        payload = dict(data, updated_at=now())
        db.execute("INSERT INTO participations VALUES (?, ?, 0)",
                   (payload["id"], json.dumps(payload, ensure_ascii=False)))
        db.execute("INSERT INTO operations VALUES (?, ?, ?, ?, ?)",
                   (operation, kind, source_id, payload["id"], now()))
    return payload["id"]


def save(path, data, new=False):
    payload = dict(data)
    revision = payload.pop("revision", 0)
    payload["updated_at"] = now()
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        if new:
            validate_classification(payload)
            db.execute("INSERT INTO participations VALUES (?, ?, 0)",
                       (payload["id"], json.dumps(payload, ensure_ascii=False)))
        else:
            current = db.execute("SELECT payload FROM participations WHERE id = ?", (payload["id"],)).fetchone()
            if current is None:
                raise sqlite3.OperationalError("Partecipazione non trovata.")
            try:
                original = json.loads(current[0])
            except (ValueError, TypeError):
                raise sqlite3.DatabaseError("Record non leggibile.") from None
            validate_classification(original)
            # Classificazione fissata alla creazione, indipendente dalla configurazione corrente.
            payload["is_test"] = original["is_test"]
            payload["environment"] = original["environment"]
            # Non attribuire retroattivamente un browser ai record storici.
            for field in ("browser_id", "device_type"):
                if field in original:
                    payload[field] = original[field]
                else:
                    payload.pop(field, None)
            result = db.execute("UPDATE participations SET payload = ?, revision = revision + 1 WHERE id = ? AND revision = ?",
                                (json.dumps(payload, ensure_ascii=False), payload["id"], revision))
            if result.rowcount != 1:
                raise Conflict("La partecipazione è stata aggiornata in un'altra scheda.")
    data["revision"] = 0 if new else revision + 1


def validate_classification(data):
    if type(data.get("is_test")) is not bool or data.get("environment") not in {"local", "online"}:
        raise ValueError("Classificazione non valida: is_test booleano ed environment local/online richiesti.")


def classify_existing_tests(path):
    """Classifica solo campi assenti, con backup SQLite prima di ogni migrazione effettiva."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError("Database da classificare non presente.")
    with closing(sqlite3.connect(path)) as db, db:
        # Blocca altri scrittori mentre si verifica, copia e aggiorna il database.
        db.execute("BEGIN IMMEDIATE")
        changes = []
        for identifier, text in db.execute("SELECT id, payload FROM participations"):
            data = json.loads(text)
            classified = dict(data)
            classified.setdefault("is_test", True)
            classified.setdefault("environment", "local")
            validate_classification(classified)
            if classified != data:
                changes.append((json.dumps(classified, ensure_ascii=False), identifier))
        if not changes:
            return {"updated": 0, "backup": None}
        backup = backup_database(path, label="before_classification")
        # Non aggiornare revisioni, date o altri campi storici.
        db.executemany("UPDATE participations SET payload = ? WHERE id = ?", changes)
    return {"updated": len(changes), "backup": str(backup)}


def export(path, destination, scope="all"):
    if scope not in {"all", "test", "real"}:
        raise ValueError("Filtro di esportazione non valido.")
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT payload FROM participations ORDER BY id").fetchall()
    records = [json.loads(row[0]) for row in rows]
    for record in records:
        validate_classification(record)
    if scope != "all":
        records = [record for record in records if record["is_test"] is (scope == "test")]
    result = {"complete": [p for p in records if p["status"] == "complete"],
              "incomplete": [p for p in records if p["status"] != "complete"]}
    destination = private_destination(destination, allow_exports=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
