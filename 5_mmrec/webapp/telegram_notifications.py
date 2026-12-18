# MOD
"""Notifica operativa facoltativa: invia solo il totale, mai le risposte."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import re
import sqlite3
from pathlib import Path
from urllib.request import Request, urlopen


def create_notifier(database, token, chat_id, logger):
    if not token or not chat_id:
        return None
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token) or not re.fullmatch(r"[1-9][0-9]*", chat_id):
        logger.warning("Configurazione Telegram non valida: notifiche disattivate")
        return None

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tesi-telegram")
    uri = Path(database).resolve().as_uri() + "?mode=ro"

    def send():
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=3)) as db:
                total, = db.execute("""
                    SELECT COUNT(*) FROM participations
                    WHERE json_extract(payload, '$.status') = 'complete'
                      AND json_extract(payload, '$.environment') = 'online'
                      AND json_type(payload, '$.is_test') = 'false'
                      AND COALESCE(json_extract(payload, '$.synthetic'), 0) = 0
                """).fetchone()
            body = json.dumps({"chat_id": chat_id,
                               "text": f"🎬 Nuova compilazione completata · Totale: {total}"}).encode("utf-8")
            req = Request(f"https://api.telegram.org/bot{token}/sendMessage", data=body,
                          headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=5) as response:
                if json.load(response).get("ok") is not True:
                    logger.warning("Notifica Telegram non accettata")
        except (OSError, ValueError, sqlite3.Error):
            # Non includere URL, credenziali o payload nei log.
            logger.warning("Invio notifica Telegram non riuscito")

    def enqueue():
        try:
            executor.submit(send)
        except (RuntimeError, OSError):
            logger.warning("Notifica Telegram non accodata")

    return enqueue
