#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  --help|-h) echo "Uso: ./setup.sh [--analysis]  (ambiente separato .venv, Python 3.12)"; exit 0 ;;
  ""|--analysis) ;;
  *) exit 2 ;;
esac
py=.venv/bin/python
if [[ ! -x "$py" ]]; then
  [[ ! -e .venv ]] || { echo "Verifica la cartella .venv esistente."; exit 1; }
  if command -v python3.12 >/dev/null; then python3.12 -m venv .venv
  elif command -v uv >/dev/null; then uv venv --python 3.12 .venv
  else echo "Installa Python 3.12 oppure uv."; exit 1; fi
fi
"$py" -c 'import sys; assert sys.version_info[:2] == (3,12), "Serve Python 3.12"'
deps=(-r 5_mmrec/webapp/requirements.txt)
if [[ ${1:-} == --analysis ]]; then
  deps+=(scipy PyYAML torchvision==0.24.1 Pillow lmdb ipykernel ipywidgets matplotlib jupyterlab)
fi
if command -v uv >/dev/null; then
  uv pip install --python "$py" "${deps[@]}"
  uv pip check --python "$py"
else
  "$py" -m pip install "${deps[@]}"
  "$py" -m pip check
fi
echo "Ambiente pronto. Demo: ./start.sh  |  Analisi: ./analysis.sh (richiede --analysis)"
