#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo "Uso: ./start.sh [--synthetic | --real | file.zip | --pack nuovo.zip]"
}
mode=synthetic
bundle=
case "${1:-}" in
  --help|-h) usage; exit 0 ;;
  ""|--synthetic) ;;
  --real) mode=real ;;
  --pack) [[ $# == 2 && "$2" == *.zip ]] || { usage >&2; exit 2; }
          mode=pack; bundle="$2" ;;
  -*) usage >&2; exit 2 ;;
  *) mode=external; bundle="$1" ;;
esac
[[ "$mode" == pack || $# -le 1 ]] || { usage >&2; exit 2; }
if [[ -n "$bundle" && "$bundle" != /* ]]; then bundle="$PWD/$bundle"; fi
cd "$(dirname "$0")"
if [[ "$mode" == real ]]; then
  bundle="$PWD/demo/NextMovie-demo.zip"
  [[ -f "$bundle" ]] || { echo "Manca demo/NextMovie-demo.zip. Vedi README oppure usa --synthetic." >&2; exit 1; }
fi
py=${NEXTMOVIE_PYTHON:-.venv/bin/python}
[[ -x "$py" ]] || { echo "Esegui ./setup.sh oppure indica NEXTMOVIE_PYTHON."; exit 1; }
export WEBAPP_ENVIRONMENT=local WEBAPP_IS_TEST=true
unset RAILWAY_VOLUME_MOUNT_PATH WEBAPP_TRUSTED_HOSTS WEBAPP_TRUST_PROXY
exec "$py" - "$bundle" "$mode" <<'PY'
import os, sys, json, hashlib, zipfile, tempfile
from pathlib import Path
import numpy as np

def synthetic(root):
    rng = np.random.default_rng(42)
    n = 9031
    genres = ['Drama','Comedy','Adventure','Action','Thriller','Sci-Fi']
    catalog = root / 'catalog.tsv'
    with catalog.open('w', encoding='utf8') as out:
        print('newID','oldID','title','genres',sep='\t',file=out)
        for i in range(n):
            print(i,i+1,f'DEMO {i+1:04} ({1980+i%30})',genres[i%6],sep='\t',file=out)
    def entry(p):
        return dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    meta = dict(row_convention='row index equals newID', catalog=dict(entry(catalog),rows=n), representations={})
    base = np.eye(6)[np.arange(n)%6]
    for name in ('BPR','LightGCN','VBPR','MMGCF','MPNet','CLIP-Image'):
        arr = (base + rng.normal(0,.15,base.shape)).astype('float32')
        p = root / (name.lower()+'.npy')
        np.save(p,arr)
        meta['representations'][name] = dict(entry(p),shape=arr.shape,dtype=str(arr.dtype))
    (root/'manifest.json').write_text(json.dumps(meta))
    (root/'popularity.json').write_text(json.dumps(dict(pool='top100_rating_count_v1',
        catalog_sha256=meta['catalog']['sha256'],movies=[dict(oldID=i+1,rating_count=100-i) for i in range(100)])))

def unpack(bundle, root):
    files = {'manifest.json','catalog.tsv','popularity.json','bpr.npy','lightgcn.npy',
             'vbpr.npy','mmgcf.npy','mpnet.npy','clip-image.npy'}
    with zipfile.ZipFile(bundle) as z:
        if set(z.namelist()) != files or len(z.infolist()) != len(files) or sum(x.file_size for x in z.infolist()) > 128*1024**2:
            raise SystemExit('Pacchetto non valido. Consulta il README.')
        for name in files:
            (root/name).write_bytes(z.read(name))

def pack(target):
    # Build only from exported artifacts, never from a participation database.
    import io
    src = Path('5_mmrec/data/webapp')
    local = Path('5_mmrec/webapp/.local')
    if target.exists():
        raise SystemExit('Lo ZIP esiste già. Scegli un altro nome.')
    def subset(entry, *fields):
        return {key: entry[key] for key in fields}
    meta = json.loads((src/'manifest.json').read_text())
    pop = json.loads((local/'popularity.json').read_text())
    public = subset(meta, 'dataset', 'row_convention')
    public['catalog'] = subset(meta['catalog'], 'file', 'rows', 'sha256')
    public['representations'] = {
        key: subset(entry, 'file', 'shape', 'dtype', 'sha256')
        for key, entry in meta['representations'].items()
    }
    cache = subset(pop, 'pool', 'catalog_sha256')
    cache['movies'] = [subset(row, 'oldID', 'rating_count') for row in pop['movies']]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr('manifest.json', json.dumps(public))
        z.writestr('popularity.json', json.dumps(cache))
        for name in ('catalog.tsv','bpr.npy','lightgcn.npy','mpnet.npy','clip-image.npy','mmgcf.npy','vbpr.npy'):
            z.write(src/name, name)
    buf.seek(0)
    return buf

mode = sys.argv[2]
with tempfile.TemporaryDirectory(prefix='nextmovie-') as tmp:
    root = Path(tmp)
    if sys.argv[1]:
        try:
            bundle = Path(sys.argv[1])
            if mode == 'real':
                digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
                if digest != '695091c94994410f1004f3c94009b9514dd2de5c4fc1fa839c90fbeb77e65f48':
                    raise SystemExit('ZIP della tesi modificato o incompleto. Ripristina la copia del repository.')
            source = pack(bundle) if mode == 'pack' else bundle
            unpack(source, root)
        except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
            raise SystemExit(f'Errore nel pacchetto: {exc}')
        label = 'Demo locale · dati del pacchetto · risposte temporanee'
    else:
        synthetic(root)
        label = 'Demo con dati sintetici · i risultati non rappresentano i modelli reali'
    os.environ.update(WEBAPP_LOCAL_DIR=tmp, WEBAPP_ARTIFACTS_DIR=tmp)
    sys.path.insert(0,'5_mmrec/webapp')
    from app import create_app
    try:
        app = create_app()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f'Demo non disponibile: {exc}')
    if mode == 'pack':
        try:
            with bundle.open('xb') as out:
                out.write(source.getbuffer())
        except OSError as exc:
            raise SystemExit(f'Impossibile creare lo ZIP: {exc}')
        print(f'Pacchetto verificato: {bundle}')
        sys.exit(0)
    @app.after_request
    def demo_banner(response):
        if response.mimetype == 'text/html' and response.status_code == 200:
            html = response.get_data(as_text=True)
            pos = html.find('>',html.find('<body'))
            if '<body' in html and pos >= 0:
                response.set_data(html[:pos+1]+'<aside role="note">'+label+'</aside>'+html[pos+1:])
        return response
    print(label,flush=True)
    app.run(host='127.0.0.1',port=int(os.getenv('PORT','5050')),debug=False,use_reloader=False)
PY
