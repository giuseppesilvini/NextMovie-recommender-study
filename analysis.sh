#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  --help|-h) echo "Uso: ./analysis.sh [export.json]  (apre JupyterLab senza eseguire celle)"; exit 0 ;;
esac
[[ $# -le 1 ]] || exit 2
if [[ $# == 1 ]]; then
  [[ -f "$1" && -r "$1" ]] || { echo "Export non leggibile."; exit 1; }
  case "$1" in /*) export WEBAPP_ANALYSIS_EXPORT="$1" ;; *) export WEBAPP_ANALYSIS_EXPORT="$PWD/$1" ;; esac
fi
cd "$(dirname "$0")"
py=${NEXTMOVIE_PYTHON:-.venv/bin/python}
if [[ ! -x "$py" ]] || ! "$py" -c 'import jupyterlab' 2>/dev/null; then
  echo "Esegui ./setup.sh --analysis o indica NEXTMOVIE_PYTHON con JupyterLab installato."
  exit 1
fi
exec "$py" -m jupyterlab --ip=127.0.0.1 --ServerApp.root_dir="$PWD" --ServerApp.default_url=/lab/tree/5_mmrec/analysis
