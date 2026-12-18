# MOD
"""Prototipo locale: selezione di film e liste dal centroide."""
import hashlib
import json
import secrets
import sqlite3
import sys
import unicodedata
import re
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from itsdangerous import URLSafeTimedSerializer, BadSignature
from werkzeug.middleware.proxy_fix import ProxyFix

MMREC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MMREC_DIR / "analysis"))
from analysis_tools.comparison import find_similar_items_from_centroid
sys.path.insert(0, str(Path(__file__).resolve().parent))
import storage
import posters
from telegram_notifications import create_notifier
from questionnaire import VERSION, INITIAL, LIST_QUESTIONS, APP_QUESTIONS, FINAL_QUESTIONS, NO_FAVORITE
from questionnaire import ATTENTION_KEY, ATTENTION_TEXT, EN, LEGACY_LIST_QUESTIONS

DATA_DIR = Path(os.environ.get("WEBAPP_ARTIFACTS_DIR", MMREC_DIR / "data" / "webapp"))
if not DATA_DIR.is_absolute():
    DATA_DIR = MMREC_DIR.parent / DATA_DIR
DATA_DIR = DATA_DIR.resolve()
if DATA_DIR.is_relative_to(Path(__file__).resolve().parent / "static"):
    raise ValueError("Gli artefatti non devono essere nella directory pubblica static/.")
MODEL_NAMES = ("BPR", "LightGCN", "VBPR", "MMGCF", "MPNet", "CLIP-Image")
SELECTION_MIN = 5
SELECTION_MAX = 15
TOP_K = 5
SAMPLE_SIZE = 12
POPULARITY_PATH = storage.local_directory() / "popularity.json"


def configured_boolean(name, default):
    value = os.environ.get(name, str(default)).lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} richiede true oppure false.")
    return value == "true"


def prepare_popularity():
    """Conta una volta i rating originali, limitando la graduatoria al catalogo app."""
    catalog_path = DATA_DIR / "catalog.tsv"
    catalog = pd.read_csv(catalog_path, sep="\t")
    mapping = pd.read_csv(MMREC_DIR.parent / "3_process_dataset/ml10m/id_mmrec_to_grouplens.tsv", sep="\t")
    if not catalog[["newID", "oldID"]].equals(mapping[["newID", "oldID"]].sort_values("newID").reset_index(drop=True)):
        raise ValueError("Mapping del catalogo diverso dagli ID MovieLens originali.")
    source = MMREC_DIR.parent / "3_process_dataset/ml10m/ratings.dat"
    counts = Counter()
    digest = hashlib.sha256()
    rows = 0
    with source.open("rb") as stream:
        for line in stream:
            digest.update(line)
            fields = line.rstrip(b"\r\n").split(b"::")
            if len(fields) != 4:
                raise ValueError("Riga ratings.dat non valida: conteggio interrotto.")
            counts[int(fields[1])] += 1
            rows += 1
    identifiers = catalog["oldID"].astype(int).tolist()
    ranked = sorted(identifiers, key=lambda identifier: (-counts[identifier], identifier))[:100]
    result = {"pool": "top100_rating_count_v1", "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
              "source": {"file": source.relative_to(MMREC_DIR.parent).as_posix(), "sha256": digest.hexdigest(),
                         "ratings": rows, "catalog_ratings": sum(counts[i] for i in identifiers),
                         "definition": "number of original rating rows per MovieLens oldID; ties by oldID ascending"},
              "movies": [{"oldID": identifier, "rating_count": counts[identifier]} for identifier in ranked]}
    content = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    POPULARITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if POPULARITY_PATH.exists():
        if POPULARITY_PATH.read_text(encoding="utf-8") != content:
            raise FileExistsError("Cache di popolarità diversa: conservarla e verificarla prima di sostituirla.")
    else:
        with POPULARITY_PATH.open("x", encoding="utf-8") as stream:
            stream.write(content)
    return result


def load_popularity(path, catalog):
    try:
        content = Path(path).read_bytes()
        data = json.loads(content)
        movies = data["movies"]
        ids = [row["oldID"] for row in movies]
        if (data["pool"] != "top100_rating_count_v1" or len(ids) != 100 or len(set(ids)) != 100
                or not set(ids).issubset(set(catalog.oldID))
                or any(type(row["oldID"]) is not int or type(row["rating_count"]) is not int or row["rating_count"] < 1 for row in movies)
                or movies != sorted(movies, key=lambda row: (-row["rating_count"], row["oldID"]))
                or data["catalog_sha256"] != hashlib.sha256((DATA_DIR / "catalog.tsv").read_bytes()).hexdigest()):
            raise ValueError("Cache di popolarità non allineata al catalogo.")
        return ids, hashlib.sha256(content).hexdigest()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Popolarità non disponibile o non valida. Esegui app.py --prepare-popularity con i dati originali locali.") from error


def load_artifacts(directory):
    """Controlla una volta gli artefatti esportati, senza leggere le sorgenti."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["row_convention"] != "row index equals newID":
            raise ValueError("convenzione degli ID non riconosciuta")
        if set(manifest["representations"]) != set(MODEL_NAMES):
            raise ValueError("il manifest non contiene le sei rappresentazioni previste")

        def checked_file(entry):
            name = entry["file"]
            if Path(name).name != name:
                raise ValueError("nome di artefatto non valido")
            path = directory / name
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"hash non corrispondente: {name}")
            return path

        catalog = pd.read_csv(checked_file(manifest["catalog"]), sep="\t")
        if (list(catalog.columns) != ["newID", "oldID", "title", "genres"]
                or len(catalog) != 9031 or manifest["catalog"]["rows"] != len(catalog)
                or not catalog["newID"].equals(pd.Series(range(len(catalog)), name="newID"))
                or not catalog["oldID"].is_unique or catalog.isna().any().any()):
            raise ValueError("catalogo incompleto o ID non allineati")
        matrices = {}
        for name in MODEL_NAMES:
            entry = manifest["representations"][name]
            array = np.load(checked_file(entry), allow_pickle=False)
            if (array.ndim != 2 or array.shape[0] != len(catalog)
                    or list(array.shape) != entry["shape"] or str(array.dtype) != entry["dtype"]
                    or not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all()):
                raise ValueError(f"matrice non valida o non allineata: {name}")
            matrices[name] = torch.from_numpy(array)
        return catalog, matrices
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Impossibile caricare gli artefatti webapp: {error}") from error


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c.lower() for c in text if not unicodedata.combining(c) and c.isalnum())


def device_type(headers):
    """Categoria dichiarata dal browser alla creazione della partecipazione."""
    agent = headers.get("User-Agent", "").lower()
    if headers.get("Sec-CH-UA-Mobile") == "?1":
        return "mobile"
    if any(marker in agent for marker in ("mobile", "android", "iphone", "ipad", "tablet", "ipod")):
        return "mobile"
    if any(marker in agent for marker in ("windows nt", "macintosh", "x11", "cros")):
        return "desktop"
    return "unknown"


def create_app(config=None):
    app = Flask(__name__, root_path=str(Path(__file__).resolve().parent))
    local = storage.local_directory()
    environment = os.environ.get("WEBAPP_ENVIRONMENT", "local")
    app.config.update(DEBUG=False, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                      SESSION_COOKIE_SECURE=environment == "online",
                      SELECTION_MIN=SELECTION_MIN, SELECTION_MAX=SELECTION_MAX,
                      POPULARITY_PATH=local / "popularity.json", DATABASE=local / "participations.sqlite3",
                      PARTICIPATION_IS_TEST=configured_boolean("WEBAPP_IS_TEST", True),
                      PARTICIPATION_ENVIRONMENT=environment,
                      TRUST_PROXY=configured_boolean("WEBAPP_TRUST_PROXY", False),
                      TRUSTED_HOSTS=[host.strip() for host in os.environ.get("WEBAPP_TRUSTED_HOSTS", "").split(",") if host.strip()] or None)
    app.config.update(config or {})
    app.config["DEBUG"] = False
    app.config["SESSION_COOKIE_SECURE"] = app.config["PARTICIPATION_ENVIRONMENT"] == "online"
    storage.validate_classification({"is_test": app.config["PARTICIPATION_IS_TEST"],
                                     "environment": app.config["PARTICIPATION_ENVIRONMENT"]})
    if app.config["PARTICIPATION_ENVIRONMENT"] == "online" and not os.environ.get("WEBAPP_LOCAL_DIR"):
        raise ValueError("Online richiede WEBAPP_LOCAL_DIR esplicita sul volume persistente.")
    mount = os.environ.get("RAILWAY_VOLUME_MOUNT_PATH")
    if mount and (not Path(mount).is_dir() or not local.is_relative_to(Path(mount).resolve())):
        raise ValueError("La directory operativa deve appartenere al volume Railway montato.")
    app.config["DATABASE"] = storage.private_destination(app.config["DATABASE"])
    notify_completion = create_notifier(
        app.config["DATABASE"], os.environ.get("WEBAPP_TELEGRAM_BOT_TOKEN"),
        os.environ.get("WEBAPP_TELEGRAM_CHAT_ID"), app.logger
    ) if app.config["PARTICIPATION_ENVIRONMENT"] == "online" else None
    if app.config["TRUST_PROXY"]:
        # Solo il protocollo del singolo proxy TLS; non fidarsi di IP, Host o prefissi inoltrati.
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=0, x_proto=1, x_host=0, x_port=0, x_prefix=0)
    if not app.config.get("SECRET_KEY"):
        local.mkdir(mode=0o700, parents=True, exist_ok=True)
        key_path = local / "session.key"
        if not key_path.exists():
            database = Path(app.config["DATABASE"])
            if database.exists() and database.stat().st_size:
                raise RuntimeError("Chiave di sessione mancante per un archivio esistente: ripristinala separatamente, senza generarne una nuova.")
            try:
                with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                    stream.write(secrets.token_bytes(32))
            except FileExistsError:
                pass
        app.secret_key = key_path.read_bytes()
        if len(app.secret_key) < 32:
            raise RuntimeError("Chiave locale non valida; verifica .local/session.key.")
    storage.initialize(app.config["DATABASE"])
    catalog, matrices = load_artifacts(DATA_DIR)
    poster_urls = posters.urls(path=local / "posters.sqlite3", catalog=catalog)
    popular_ids, popularity_hash = load_popularity(app.config["POPULARITY_PATH"], catalog)
    years = pd.to_numeric(catalog.title.str.extract(r"\((\d{4})\)$", expand=False), errors="coerce")
    years = years[(years > 0) & (years <= datetime.now().year)]
    year_range = (int(years.min()), int(years.max())) if not years.empty else None
    manifest_hash = hashlib.sha256((DATA_DIR / "manifest.json").read_bytes()).hexdigest()
    titles = catalog["title"].map(normalize)
    by_id = catalog.set_index("oldID")
    signer = URLSafeTimedSerializer(app.secret_key, salt="participation-operation")
    browser_signer = URLSafeTimedSerializer(app.secret_key, salt="participation-browser")
    browser_cookie = "thesis_browser"
    browser_max_age = 180 * 24 * 60 * 60

    def page_language():
        return session.get("language", "it")

    def translate(text):
        if page_language() != "en":
            return text
        if text.startswith("Lista ") and text[6:].isdigit():
            return "List " + text[6:]
        return EN.get(text, text)

    @app.before_request
    def choose_language():
        language = request.args.get("lang")
        if request.method == "GET" and language in {"it", "en"}:
            session["language"] = language

    @app.before_request
    def identify_browser():
        # Solo all'ingresso nella partecipazione; nessun IP o fingerprint.
        if request.endpoint != "initial" and not (request.endpoint == "index" and request.method == "POST"):
            return
        try:
            identifier = browser_signer.loads(request.cookies.get(browser_cookie, ""),
                                              max_age=browser_max_age)
            if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32}", identifier):
                raise BadSignature("browser")
            g.browser_id = identifier
        except BadSignature:
            g.browser_id = secrets.token_urlsafe(24)
            g.new_browser_cookie = browser_signer.dumps(g.browser_id)

    @app.after_request
    def persist_browser_cookie(response):
        if getattr(g, "new_browser_cookie", None):
            response.set_cookie(browser_cookie, g.new_browser_cookie, max_age=browser_max_age,
                                httponly=True, secure=app.config["SESSION_COOKIE_SECURE"],
                                samesite="Lax", path="/")
        return response

    @app.context_processor
    def form_context():
        current = getattr(g, "participation", None)
        def operation(kind):
            if request.method == "POST" and request.form.get("_operation"):
                return request.form["_operation"]
            return signer.dumps({"id": secrets.token_urlsafe(24), "kind": kind,
                "source": current["id"] if current else None})
        return {"operation_token": operation, "t": translate, "page_language": page_language(),
                "selection_labels": {key: translate(key) for key in ('Aggiungi', 'Rimuovi', 'I film che scegli appariranno qui.', 'scelti', 'risultati', 'Nessun film trovato.', 'Ricerca non disponibile. Riprova.', 'Proposte non disponibili. Riprova.', 'Hai visto tutte le proposte. Puoi continuare con la ricerca.')},
                "selection_min": app.config["SELECTION_MIN"], "selection_max": app.config["SELECTION_MAX"],
                "catalog_years": year_range, "list_count": len(MODEL_NAMES),
                "form_revision": request.form.get("_revision", current.get("revision", "") if current else "")}

    def submitted_operation(kind):
        try:
            operation = signer.loads(request.form.get("_operation", ""), max_age=86400)
            if operation["kind"] != kind:
                raise BadSignature("kind")
            return operation
        except (BadSignature, KeyError, TypeError):
            abort(400, translate("Modulo non valido o scaduto. Ricarica la pagina prima di riprovare."))

    @app.errorhandler(sqlite3.Error)
    def database_error(error):
        app.logger.warning("Operazione SQLite non riuscita (%s)", type(error).__name__)
        return render_template("questionnaire.html", title="Archivio temporaneamente non disponibile",
            database_error=True, retry_fields=list(request.form.items(multi=True))), 503

    @app.after_request
    def persistence_status(response):
        if response.status_code == 200 and getattr(g, "persistence_status", None):
            response.status_code = g.persistence_status
        return response

    @app.after_request
    def questionnaire_cache_control(response):
        # Non riutilizzare moduli personalizzati dopo un cambio di stato.
        if request.endpoint in {"index", "initial", "selection", "lists", "app_review", "preference", "complete"}:
            response.cache_control.no_store = True
        return response

    @app.context_processor
    def poster_context():
        return {"poster_urls": poster_urls}

    def with_posters(movies):
        return [dict(movie, poster_url=poster_urls.get(int(movie["oldID"]))) for movie in movies]

    @app.get("/crediti")
    def credits():
        return render_template("questionnaire.html", title="Crediti", credits=True)

    def participation():
        identifier = session.get("participation_id")
        data = storage.read(app.config["DATABASE"], identifier) if identifier else None
        g.participation = data
        return data

    def fresh_participation():
        return {"id": secrets.token_urlsafe(24), "questionnaire_version": VERSION,
                "browser_id": g.browser_id, "device_type": device_type(request.headers),
                "is_test": app.config["PARTICIPATION_IS_TEST"],
                "environment": app.config["PARTICIPATION_ENVIRONMENT"],
                "manifest": {"file": "5_mmrec/data/webapp/manifest.json", "sha256": manifest_hash},
                "started_at": storage.now(), "completed_at": None, "status": "incomplete",
                "progress": "initial", "list_answers": {}, "language": page_language(),
                "list_question_order": secrets.SystemRandom().sample(list(LIST_QUESTIONS), len(LIST_QUESTIONS)),
                "attention_check_list": secrets.choice((3, 4)), "attention_check_passed": None}

    def pending_lists(data):
        return [number for number in range(1, len(data.get("lists", {})) + 1)
                if str(number) not in data["list_answers"]]

    def next_url(data):
        if not data.get("initial"):
            return url_for("initial")
        if not data.get("profile"):
            return url_for("selection")
        missing = pending_lists(data)
        if missing:
            return url_for("lists", number=missing[0])
        if not data.get("app_answers"):
            return url_for("app_review")
        return url_for("complete") if data["status"] == "complete" else url_for("preference")

    def persist(data, new=False, operation=None):
        if data["questionnaire_version"] == VERSION:
            data["language"] = page_language()
        if data["status"] == "complete":
            data["progress"] = "complete"
        elif data.get("app_answers"):
            data["progress"] = "preference"
        elif data.get("profile"):
            missing = pending_lists(data)
            data["progress"] = f"list_{missing[0]}" if missing else "app"
        else:
            data["progress"] = "selection" if data.get("initial") else "initial"
        try:
            if operation:
                identifier = storage.create_for_operation(app.config["DATABASE"], data,
                    operation["id"], operation["kind"], operation["source"], session.get("participation_id"))
                data["id"] = identifier
            else:
                if request.method == "POST" and request.endpoint != "more_movies":
                    if (request.form.get("_participation") != data["id"]
                            or request.form.get("_revision") != str(data.get("revision", ""))):
                        raise storage.Conflict("Revisione del modulo superata.")
                storage.save(app.config["DATABASE"], data, new)
            return None
        except storage.Conflict:
            g.persistence_status = 409
            return "La prova è stata aggiornata in un'altra scheda o richiesta. Le risposte più recenti non sono state sovrascritte. Ricarica la pagina per verificarle."
        except sqlite3.Error:
            g.persistence_status = 503
            app.logger.warning("Salvataggio SQLite non riuscito")
            return "Salvataggio non riuscito. Le risposte restano nel modulo: riprova, oppure ricarica se hai usato un'altra scheda."

    def likert(questions):
        values = {}
        for key in questions:
            if request.form.get(key) not in {"1", "2", "3", "4", "5"} or len(request.form.getlist(key)) != 1:
                raise ValueError("Rispondi a tutte le domande con un valore da 1 a 5.")
            values[key] = int(request.form[key])
        return values

    def render_home(*, completed=False, error=None):
        # Fixed catalogue examples, independent of the participant's profile.
        examples = (1, 260, 296, 318, 527, 593, 608, 2571, 4993)
        return render_template("index.html", completed=completed,
                               error=error, home_posters=[
            poster_urls[old_id] for old_id in examples if old_id in poster_urls
        ])

    @app.route("/", methods=["GET", "POST"])
    def index():
        participation()  # Bind the start form to the current browser session.
        if request.method == "GET":
            return render_home()
        operation = submitted_operation("home_start")
        new_data = fresh_participation()
        error = persist(new_data, new=True, operation=operation)
        if error:
            return render_home(error=error)
        session["participation_id"] = new_data["id"]
        return redirect(url_for("initial"), code=303)

    @app.route("/iniziali", methods=["GET", "POST"])
    def initial():
        data = participation()
        if data and data.get("profile"):
            return redirect(next_url(data))
        # Il reinvio del primo modulo già accettato riprende la prova corrente.
        if data and data.get("initial") and request.method == "POST" and not request.form.get("_revision"):
            return redirect(next_url(data))
        values = request.form if request.method == "POST" else (data or {}).get("initial", {})
        error = None
        if request.method == "POST":
            if any(values.get(key) not in options for key, (_, options) in INITIAL.items()):
                error = "Completa tutte le domande scegliendo una delle opzioni disponibili."
            else:
                data = data or fresh_participation()
                data["initial"] = {key: values[key] for key in INITIAL}
                error = persist(data, new="revision" not in data,
                                operation=submitted_operation("initial") if "revision" not in data else None)
                if not error:
                    session["participation_id"] = data["id"]
                    return redirect(url_for("selection"))
        return render_template("questionnaire.html", title="Prima di iniziare", initial=INITIAL,
                               values=values, error=error)

    @app.get("/selezione")
    def selection():
        data = participation()
        if not data or not data.get("initial"):
            return redirect(url_for("initial"))
        if data.get("profile"):
            return redirect(next_url(data))
        error = None
        if not data.get("selection_samples") or data["selection_samples"][-1].get("pool_sha256") != popularity_hash:
            error = add_sample(data)
        sample = data.get("selection_samples", [])
        movies = by_id.loc[sample[-1]["old_ids"]].reset_index().to_dict("records") if (
            sample and not error and sample[-1].get("pool_sha256") == popularity_hash) else []
        return render_template("selection.html",
                               sample_movies=movies, save_error=error)

    def add_sample(data):
        seen = {identifier for sample in data.get("selection_samples", []) for identifier in sample["old_ids"]}
        available = [identifier for identifier in popular_ids if identifier not in seen]
        if not available:
            return None
        ids = secrets.SystemRandom().sample(available, min(SAMPLE_SIZE, len(available)))
        data.setdefault("selection_samples", []).append({"old_ids": ids, "proposed_at": storage.now(),
            "pool": "top100_rating_count_v1", "pool_sha256": popularity_hash})
        return persist(data)

    @app.post("/campione")
    def more_movies():
        data = participation()
        if not data or not data.get("initial") or data.get("profile"):
            abort(409, translate("La selezione non è disponibile in questo passaggio."))
        previous_count = len(data.get("selection_samples", []))
        error = add_sample(data)
        if error:
            return jsonify(error=translate(error)), 503
        latest = data["selection_samples"][-1]["old_ids"] if len(data["selection_samples"]) > previous_count else []
        return jsonify(with_posters(by_id.loc[latest].reset_index().to_dict("records"))), 200, {
            "X-Participation-Revision": str(data["revision"])}

    @app.get("/ricerca")
    def search():
        query = normalize(request.args.get("q", ""))
        if not query:
            return jsonify([])
        matches = catalog[titles.str.contains(query, regex=False)].head(15)
        return jsonify(with_posters(matches[["oldID", "title", "genres"]].to_dict("records")))

    @app.post("/raccomandazioni")
    def recommend():
        data = participation()
        if not data or not data.get("initial"):
            return redirect(url_for("initial"))
        if data.get("profile"):
            return redirect(next_url(data))
        if data["manifest"]["sha256"] != manifest_hash:
            abort(409, translate("Gli artefatti sono cambiati dall'inizio della prova."))
        try:
            ids = [int(value) for value in request.form.getlist("movie_id")]
        except ValueError:
            ids = []
        if (not app.config["SELECTION_MIN"] <= len(ids) <= app.config["SELECTION_MAX"] or len(set(ids)) != len(ids)
                or not set(ids).issubset(set(by_id.index))):
            flash(translate("Seleziona da {minimum} a {maximum} film diversi presenti nel catalogo.").format(
                minimum=app.config["SELECTION_MIN"], maximum=app.config["SELECTION_MAX"]))
            return redirect(url_for("selection"))
        try:
            rankings = {name: find_similar_items_from_centroid(ids, matrices[name], catalog, TOP_K)
                        ["oldID"].astype(int).tolist() for name in MODEL_NAMES}
        except ValueError:
            app.logger.warning("Generazione delle liste non riuscita", exc_info=True)
            flash(translate("Impossibile calcolare le liste. Riprova."))
            return redirect(url_for("selection"))
        order = list(MODEL_NAMES)
        secrets.SystemRandom().shuffle(order)
        data.update(profile=ids, order=order, progress="list_1",
                    lists={str(i): {"label": f"Lista {i}", "representation": name,
                           "movies": [dict(movie, position=rank) for rank, movie in enumerate(
                               by_id.loc[rankings[name]].reset_index().to_dict("records"), 1)]}
                           for i, name in enumerate(order, 1)})
        error = persist(data)
        if error:
            # Keep the selected IDs available for a retry, without persisting a changed profile.
            return render_template("selection.html",
                                   retry_movies=by_id.loc[ids].reset_index().to_dict("records"), save_error=error), 503
        return redirect(url_for("lists", number=1))

    @app.route("/liste/<int:number>", methods=["GET", "POST"])
    def lists(number):
        data = participation()
        if data and data["status"] == "complete":
            return redirect(url_for("complete"))
        if not data or not data.get("profile"):
            return redirect(url_for("selection"))
        total = len(data["lists"])
        if not 1 <= number <= total:
            abort(404)
        missing = pending_lists(data)
        key = str(number)
        entry = data["lists"][key]
        is_current = data["questionnaire_version"] == VERSION
        questions = ({key: LIST_QUESTIONS[key] for key in data["list_question_order"]}
                     if is_current else LEGACY_LIST_QUESTIONS)
        show_check = (is_current and number == data["attention_check_list"]
                      and data["attention_check_passed"] is None)
        display_questions = dict(list(questions.items())[:4] + [(ATTENTION_KEY, ATTENTION_TEXT)]
                                 + list(questions.items())[4:]) if show_check else questions
        values = request.form if request.method == "POST" else data["list_answers"].get(key, {})
        error = None
        if request.method == "GET" and "first_viewed_at" not in entry:
            entry["first_viewed_at"] = storage.now()
            error = persist(data)
        if request.method == "POST":
            try:
                answers = likert(display_questions)
                if show_check:
                    data["attention_check_passed"] = answers.pop(ATTENTION_KEY) == 1
                data["list_answers"][key] = {**data["list_answers"].get(key, {}), **answers}
                data.setdefault("list_questionnaire_versions", {})[key] = data["questionnaire_version"]
                error = persist(data)
                if not error:
                    remaining = pending_lists(data)
                    if not remaining:
                        return redirect(url_for("app_review"))
                    following = next((i for i in remaining if i > number), remaining[0])
                    return redirect(url_for("lists", number=following))
            except ValueError as exc:
                error = str(exc)
        return render_template("lists.html", number=number, total=total, movies=entry["movies"],
                               questions=display_questions, values=values, error=error,
                               missing=missing)

    @app.route("/valutazione-app", methods=["GET", "POST"])
    def app_review():
        data = participation()
        if data and data["status"] == "complete":
            return redirect(url_for("complete"))
        if not data or not data.get("lists"):
            return redirect(next_url(data) if data else url_for("initial"))
        if pending_lists(data):
            return redirect(next_url(data))
        values = request.form if request.method == "POST" else data.get("app_answers", {})
        error = None
        if request.method == "POST":
            try:
                data["app_answers"] = likert(APP_QUESTIONS)
                data["progress"] = "preference"
                error = persist(data)
                if not error:
                    return redirect(url_for("preference"))
            except ValueError as exc:
                error = str(exc)
        return render_template("questionnaire.html", title="La tua esperienza con l’app",
                               questions=APP_QUESTIONS, values=values, error=error,
                               back_url=url_for("lists", number=len(data["lists"])))

    @app.route("/preferenza", methods=["GET", "POST"])
    def preference():
        data = participation()
        if data and data["status"] == "complete":
            return redirect(url_for("complete"))
        if not data or not data.get("app_answers") or pending_lists(data):
            return redirect(next_url(data) if data else url_for("initial"))
        choices = [entry["label"] for entry in data["lists"].values()] + [NO_FAVORITE]
        values = request.form if request.method == "POST" else {}
        error = None
        if request.method == "POST":
            if any(values.get(key) not in choices or len(values.getlist(key)) != 1 for key in FINAL_QUESTIONS):
                error = "Scegli una sola risposta per ciascuna delle cinque domande."
            else:
                data.update(final_answers={**data.get("final_answers", {}), **{key: values[key] for key in FINAL_QUESTIONS}},
                            status="complete", progress="complete", completed_at=storage.now(),
                            final_questionnaire_version=data["questionnaire_version"])
                error = persist(data)
                if not error:
                    if notify_completion and data.get("is_test") is False and data.get("environment") == "online":
                        notify_completion()
                    return redirect(url_for("complete"), code=303)
        return render_template("questionnaire.html", title="La tua preferenza finale", final=True,
                               choices=choices, final_questions=FINAL_QUESTIONS, summaries=data["lists"], values=values, error=error,
                               back_url=url_for("app_review"))

    @app.get("/completato")
    def complete():
        data = participation()
        if not data or data["status"] != "complete":
            return redirect(next_url(data) if data else url_for("initial"))
        return render_home(completed=True)

    return app


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "5050"), help="Porta locale Flask (PORT oppure 5050)")
    parser.add_argument("--prepare-popularity", action="store_true", help="Prepara una volta i 100 titoli più valutati dal ratings.dat originale")
    parser.add_argument("--export", type=Path, nargs="?", const=Path("AUTO"), help="Esporta JSON; senza nome usa un file univoco nella directory privata")
    parser.add_argument("--backup", action="store_true", help="Backup SQLite verificato in .local/backups con nome univoco")
    parser.add_argument("--restore", type=Path, help="Backup SQLite da ripristinare")
    parser.add_argument("--restore-to", type=Path, help="Nuovo file privato di destinazione, che non deve già esistere")
    parser.add_argument("--export-scope", choices=["all", "test", "real"], default="all",
                        help="Esporta tutte le partecipazioni, solo prove o solo reali")
    parser.add_argument("--classify-existing-tests", action="store_true",
                        help="Classifica campi mancanti dei record storici come test locali, dopo backup SQLite")
    parser.add_argument("--prepare-posters", action="store_true", help="Prepara un piccolo campione di associazioni TMDB")
    parser.add_argument("--poster-ids", nargs="+", type=int, default=[1, 260, 608, 2571, 4993])
    parser.add_argument("--all-posters", action="store_true", help="Recupera l'intero catalogo dopo la verifica del campione")
    parser.add_argument("--links", type=Path, help="File MovieLens links.csv opzionale, con movieId/imdbId/tmdbId")
    parser.add_argument("--poster-tsv", type=Path, help="Importa il TSV REPRO verificato nell'indice, senza API o token")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("La porta deve essere compresa tra 1 e 65535.")
    if args.poster_tsv and (not (args.prepare_posters or args.all_posters) or args.links):
        parser.error("--poster-tsv richiede --prepare-posters oppure --all-posters, senza --links.")
    if args.prepare_popularity:
        if any([args.backup, args.restore, args.export, args.classify_existing_tests, args.prepare_posters, args.all_posters]):
            parser.error("Eseguire una sola operazione alla volta.")
        result = prepare_popularity()
        print(f"Popolarità preparata: {len(result['movies'])} film; rating sorgente: {result['source']['ratings']}; rating del catalogo: {result['source']['catalog_ratings']}")
        sys.exit(0)
    if args.backup or args.restore:
        if sum(bool(value) for value in [args.backup, args.restore, args.export, args.classify_existing_tests,
                                         args.prepare_posters, args.all_posters, args.prepare_popularity]) != 1:
            parser.error("Eseguire una sola operazione alla volta.")
        try:
            if args.restore:
                if not args.restore_to:
                    parser.error("--restore richiede --restore-to con un percorso nuovo.")
                destination = storage.restore_database(args.restore, args.restore_to)
            else:
                destination = storage.backup_database(storage.local_directory() / "participations.sqlite3")
        except (OSError, sqlite3.Error, ValueError):
            sys.exit("Copia SQLite non riuscita: verificare sorgente, permessi e destinazione non esistente. Archivio operativo non sostituito.")
        print(f"Copia SQLite verificata: {destination}")
        sys.exit(0)
    if args.classify_existing_tests:
        result = storage.classify_existing_tests(storage.local_directory() / "participations.sqlite3")
        print(f"Record classificati: {result['updated']}; backup: {result['backup'] or 'non necessario'}")
        sys.exit(0)
    if args.prepare_posters or args.all_posters:
        try:
            if not args.poster_tsv:
                posters.configure()
                if not posters.token():
                    raise RuntimeError(f"Token assente: configura {posters.CONFIG}. Nessuna richiesta API eseguita.")
            catalog = pd.read_csv(DATA_DIR / "catalog.tsv", sep="\t")
            result = posters.prepare(catalog, catalog.oldID.astype(int).tolist() if args.all_posters else args.poster_ids,
                                     links=args.links, tsv=args.poster_tsv)
            if result is not None:
                print(json.dumps(result, ensure_ascii=False))
        except (RuntimeError, ValueError, OSError) as error:
            sys.exit(str(error))
        sys.exit(0)
    if args.export:
        database = storage.local_directory() / "participations.sqlite3"
        if not database.exists():
            sys.exit("Database non presente: avvia prima una prova locale.")
        destination = args.export
        if destination == Path("AUTO"):
            destination = storage.export_directory() / ("participations_" + datetime.now().strftime("%Y%m%dT%H%M%S") + "_" + secrets.token_hex(4) + ".json")
        try:
            storage.export(database, destination, scope=args.export_scope)
        except (OSError, sqlite3.Error, ValueError):
            sys.exit("Esportazione non riuscita: verificare archivio e destinazione privata non esistente.")
        print(f"Esportazione salvata: {destination}")
        sys.exit(0)
    try:
        app = create_app()
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))
    except (sqlite3.Error, OSError):
        sys.exit("Impossibile aprire o inizializzare l'archivio locale. Verificare disponibilità e permessi prima di riprovare.")
    app.logger.setLevel("INFO")
    app.run(host="127.0.0.1", port=args.port, debug=False)
