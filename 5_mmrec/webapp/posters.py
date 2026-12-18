# MOD
"""Indice locale delle locandine; nessuna chiamata API durante la navigazione."""
import csv
from contextlib import closing
import hashlib
import io
import json
import os
import re
import sqlite3
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from storage import local_directory

LOCAL = local_directory()
CONFIG = LOCAL / "tmdb.env"
INDEX = LOCAL / "posters.sqlite3"
CACHE_DAYS = 30  # Scadenza operativa, inferiore al limite generale di sei mesi.
IMAGE_BASE = "https://image.tmdb.org/t/p/w185"
REQUEST_INTERVAL = .2
REPRO_TSV = LOCAL / "REPRO_poster_links.tsv"
REPRO_COMMIT = "413380be183ca169a9306ee7e280a053da8e3cb5"
REPRO_URL = f"https://raw.githubusercontent.com/giuspillo/M3L_10M_20M/{REPRO_COMMIT}/1_download_raw/download_posters/REPRO_poster_links.tsv"
REPRO_SHA256 = "d947eede7dd21f85cf87e5ec0e6012088856f5682751c0880375f494d5d5640a"


class TemporaryError(RuntimeError):
    """Errore tecnico recuperabile, distinto da un film senza locandina."""


def configure():
    LOCAL.mkdir(parents=True, exist_ok=True)
    try:
        with os.fdopen(os.open(CONFIG, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            stream.write("# Configurazione locale riservata, esclusa da Git.\nTMDB_READ_ACCESS_TOKEN=\n")
    except FileExistsError:
        pass


def token():
    value = os.environ.get("TMDB_READ_ACCESS_TOKEN", "").strip()
    if value:
        return value
    if CONFIG.exists():
        for line in CONFIG.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "TMDB_READ_ACCESS_TOKEN":
                return value.strip().strip("\"'")
    return ""


def initialize(path=INDEX):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS posters (
            old_id INTEGER PRIMARY KEY, tmdb_id INTEGER, poster_path TEXT,
            fetched_at TEXT NOT NULL, method TEXT NOT NULL, status TEXT NOT NULL)""")
        # Purge fisico dei metadati scaduti, senza conservare copie storiche.
        db.execute("PRAGMA secure_delete=ON")
        cutoff = (datetime.now(timezone.utc) - timedelta(days=CACHE_DAYS)).isoformat()
        db.execute("DELETE FROM posters WHERE fetched_at < ?", (cutoff,))


def image_url(poster_path):
    if isinstance(poster_path, str) and re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:jpg|png|webp)", poster_path):
        return IMAGE_BASE + poster_path
    return None


def urls(path=INDEX, catalog=None):
    """Sorgente attiva: solo TSV verificato, mai fallback all'indice API storico."""
    if not Path(path).exists():
        return {}
    try:
        allowed = set(catalog.oldID.astype(int)) if catalog is not None else None
        with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT old_id, poster_path FROM poster_links WHERE status = 'resolved' AND source_sha256 = ?",
                              (REPRO_SHA256,)).fetchall()
        return {old_id: image_url(poster) for old_id, poster in rows
                if (allowed is None or old_id in allowed) and image_url(poster)}
    except (sqlite3.Error, OSError):
        return {}  # Un problema alle locandine non blocca l'esperimento.


def import_links(catalog, ids, source, path=INDEX):
    """Importazione locale ripetibile del TSV fissato; nessuna richiesta di rete."""
    content = Path(source).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != REPRO_SHA256:
        raise ValueError("TSV diverso dalla sorgente verificata: importazione interrotta.")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")), delimiter="\t")
    if reader.fieldnames != ["movie_id", "poster_link"]:
        raise ValueError("Colonne del TSV non riconosciute.")
    references = {}
    occurrences = {}
    owners = {}
    for row in reader:
        identifier = int(row["movie_id"])
        if identifier <= 0 or not isinstance(row["poster_link"], str) or None in row:
            raise ValueError("Riga del TSV non valida.")
        link = row["poster_link"].strip()
        references.setdefault(identifier, set()).add(link)
        occurrences[identifier] = occurrences.get(identifier, 0) + 1
        if link:
            owners.setdefault(link, set()).add(identifier)
    allowed = set(catalog.oldID.astype(int))
    if not catalog.oldID.is_unique or len(set(ids)) != len(ids) or not set(ids).issubset(allowed):
        raise ValueError("ID da importare non univoci o assenti dal catalogo.")
    records = []
    counts = {"total": len(ids), "resolved": 0, "missing": 0, "ambiguous": 0, "invalid": 0,
              "duplicate_ids_in_source": sum(value > 1 for value in occurrences.values())}
    imported_at = datetime.now(timezone.utc).isoformat()
    for identifier in ids:
        choices = references.get(identifier, set())
        poster = None
        if not choices or choices == {""}:
            status = "missing"
        elif len(choices) != 1 or len(owners.get(next(iter(choices)), set())) > 1:
            status = "ambiguous"
        else:
            match = re.fullmatch(r"https://image\.tmdb\.org/t/p/original(/[A-Za-z0-9_-]+\.(?:jpg|png|webp))", next(iter(choices)))
            poster = match[1] if match else None
            status = "resolved" if poster else "invalid"
        counts[status] += 1
        records.append((identifier, poster, status, digest, imported_at))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        # Tabella separata nello stesso indice: i dati ottenuti dall'API restano intatti.
        db.execute("""CREATE TABLE IF NOT EXISTS poster_links (
            old_id INTEGER PRIMARY KEY, poster_path TEXT, status TEXT NOT NULL,
            source_sha256 TEXT NOT NULL, imported_at TEXT NOT NULL)""")
        db.executemany("""INSERT INTO poster_links VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(old_id) DO UPDATE SET poster_path=excluded.poster_path,
            status=excluded.status, source_sha256=excluded.source_sha256, imported_at=excluded.imported_at
            WHERE poster_links.poster_path IS NOT excluded.poster_path
               OR poster_links.status != excluded.status OR poster_links.source_sha256 != excluded.source_sha256""", records)
    return counts


class Client:
    def __init__(self, access_token):
        self.access_token = access_token
        self.last_request = 0

    def get(self, endpoint, **params):
        for attempt in range(3):
            time.sleep(max(0, REQUEST_INTERVAL - (time.monotonic() - self.last_request)))
            req = Request("https://api.themoviedb.org/3/" + endpoint + "?" + urlencode(params),
                          headers={"Authorization": "Bearer " + self.access_token, "Accept": "application/json"})
            self.last_request = time.monotonic()
            try:
                with urlopen(req, timeout=10) as response:
                    return json.load(response)
            except HTTPError as error:
                if error.code == 404:
                    return {}
                if error.code == 429 and attempt < 2:
                    wait = error.headers.get("Retry-After", "2")
                    if wait.isdigit() and int(wait) <= 60:
                        time.sleep(max(1, int(wait)))
                        continue
                if error.code in {408, 500, 502, 503, 504}:
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                        continue
                    raise TemporaryError(f"TMDB: errore tecnico HTTP {error.code} dopo tre tentativi.") from None
                raise RuntimeError(f"TMDB: errore HTTP {error.code}; operazione interrotta, riprendibile.") from None
            except (URLError, TimeoutError, OSError, ValueError):
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                raise TemporaryError("TMDB non raggiungibile o risposta non valida dopo tre tentativi.") from None


def normalized(text):
    return "".join(c.lower() for c in unicodedata.normalize("NFKD", text) if c.isalnum())


def resolve(client, title, external=None):
    external = external or {}
    if external.get("tmdbId"):
        result = client.get("movie/" + str(int(external["tmdbId"])))
        return result or None, "tmdb_id", "resolved" if result else "missing"
    if external.get("imdbId"):
        imdb = "tt" + str(int(str(external["imdbId"]).removeprefix("tt"))).zfill(7)
        results = client.get("find/" + imdb, external_source="imdb_id").get("movie_results", [])
        return (results[0] if len(results) == 1 else None), "imdb_id", "resolved" if len(results) == 1 else "ambiguous" if results else "missing"
    match = re.fullmatch(r"(.+) \((\d{4})\)", title)
    if not match:
        return None, "title_year", "unresolved"
    name, year = match.groups()
    article = re.fullmatch(r"(.+), (The|A|An)", name)
    if article:
        name = article[2] + " " + article[1]
    response = client.get("search/movie", query=name, primary_release_year=year, include_adult="false")
    results = [movie for movie in response.get("results", [])
               if movie.get("release_date", "")[:4] == year and normalized(name) in
               {normalized(movie.get("title", "")), normalized(movie.get("original_title", ""))}]
    # Non scegliere mai il primo di più risultati; niente fuzzy matching.
    if response.get("total_pages", 1) > 1:
        return None, "title_year", "ambiguous"
    return (results[0] if len(results) == 1 else None), "title_year", "resolved" if len(results) == 1 else "ambiguous" if results else "missing"


def prepare(catalog, ids, links=None, path=INDEX, tsv=None):
    if tsv is not None:
        return import_links(catalog, ids, tsv, path)
    access_token = token()
    if not access_token:
        raise RuntimeError(f"Token assente: inserisci TMDB_READ_ACCESS_TOKEN nel file {CONFIG}. Nessuna richiesta API eseguita.")
    external = {}
    if links:
        with Path(links).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                identifier = int(row["movieId"])
                if identifier in external:
                    raise ValueError("ID duplicato nel file links: associazione non affidabile.")
                external[identifier] = row
    initialize(path)
    client = Client(access_token)
    by_id = catalog.set_index("oldID")
    if not set(ids).issubset(set(by_id.index)):
        raise ValueError("Il campione contiene ID assenti dal catalogo.")
    for identifier in ids:
        with closing(sqlite3.connect(path)) as db, db:
            cached = db.execute("SELECT status FROM posters WHERE old_id = ?", (identifier,)).fetchone()
        if cached and cached[0] != "error":
            print(f"{identifier}: indice riutilizzato ({cached[0]})")
            continue
        title = by_id.loc[identifier, "title"]
        try:
            movie, method, status = resolve(client, title, external.get(identifier))
        except TemporaryError:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("INSERT OR REPLACE INTO posters VALUES (?, NULL, NULL, ?, 'technical', 'error')",
                           (identifier, datetime.now(timezone.utc).isoformat()))
            print(f"{identifier}: errore tecnico recuperabile; riprovare con lo stesso comando")
            continue
        if movie and (type(movie.get("id")) is not int or movie["id"] <= 0):
            raise RuntimeError("TMDB: identificativo inatteso; nessuna associazione salvata.")
        poster = movie.get("poster_path") if movie else None
        if poster and not image_url(poster):
            raise RuntimeError("TMDB: percorso locandina inatteso; nessuna associazione salvata.")
        if movie and not poster:
            status = "no_poster"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("INSERT OR REPLACE INTO posters VALUES (?, ?, ?, ?, ?, ?)",
                       (identifier, movie.get("id") if movie else None, poster,
                        datetime.now(timezone.utc).isoformat(), method, status))
        reference = f" → {movie.get('id')} / {movie.get('title')} / {movie.get('release_date')}" if movie else ""
        print(f"{identifier}: {title} — {status} ({method}){reference}")
