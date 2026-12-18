# Guida agli esperimenti e a NextMovie

Eseguire i comandi dalla radice del clone in Bash o Zsh. Per consultare i [grafici aggregati](../analysis/output_analysis/) non serve installare dipendenze.

## 1. Ambiente locale

Configurazione di riferimento per macOS Apple Silicon con Python 3.12. Il file web contiene le dipendenze dell’app. La seconda installazione aggiunge le librerie per le analisi. Per Linux con GPU scegliere PyTorch e torchvision compatibili con il proprio ambiente CUDA.

```bash
python3.12 -m venv 5_mmrec/_env
source 5_mmrec/_env/bin/activate
python -m pip install -r 5_mmrec/webapp/requirements.txt
python -m pip install scipy PyYAML torchvision==0.24.1 Pillow lmdb ipykernel ipywidgets matplotlib jupyterlab
python -m pip check
```

Per le sessioni persistenti sul server serve anche tmux. Il file requirements.txt alla radice è destinato alla build Railpack, che colloca requirements-linux.txt nella directory di build.

## 2. File richiesti

Scaricare [M³L in formato MMRec](https://zenodo.org/records/18499145) e [MovieLens 10M](https://grouplens.org/datasets/movielens/10m/) nel rispetto delle condizioni delle fonti.

| Directory | Contenuto |
| --- | --- |
| `3_process_dataset/ml10m/` | movies.dat, ratings.dat e id_mmrec_to_grouplens.tsv |
| `5_mmrec/data/m3l-10m/` | m3l-10m.inter, image/clip_image.npy e text/mpnet.npy |
| `5_mmrec/src/saved/` | Checkpoint .pth dei quattro modelli e metadati corrispondenti in Json/ |

Il mapping deve rispettare l’ordine delle 9.031 righe delle matrici. Se si ricostruisce il mapping dal [notebook di preparazione](../../3_process_dataset/ml10m/process_ml10m.ipynb), usare gli stessi input multimodali della release. Dopo la definizione di reverse_item_map, nella directory del notebook, salvare la corrispondenza con:

```python
pd.DataFrame(sorted(reverse_item_map.items()), columns=["newID", "oldID"]).to_csv(
    "id_mmrec_to_grouplens.tsv", sep="\t", index=False
)
```

## 3. Addestramento

Esempio per BPR su CPU. Per LightGCN sostituire BPR con LightGCN e impostare tre livelli di propagazione con `--n-layers 3`.

```bash
python 5_mmrec/workflow_tools/runners/run_training.py --model BPR --dataset m3l-10m --cpu
```

Per VBPR e MMGCF occorre verificare le feature rispetto ai JSON originali per film. Le sole matrici non bastano per questo controllo. Creare fuori dal repository un file JSON con chiavi `image/clip_image.npy` e `text/mpnet.npy` e valori pari ai percorsi delle rispettive directory di JSON originali, denominati con l’ID MovieLens. Adattare il percorso di esempio e scegliere la GPU disponibile.

```bash
python 5_mmrec/workflow_tools/validate_features.py --original-dirs /percorso/originali.json --output 5_mmrec/workflow_tools/reports/feature_audit.json
python 5_mmrec/workflow_tools/runners/run_training.py --model VBPR --dataset m3l-10m --gpu 0 --config-file 5_mmrec/workflow_tools/configs/m3l10m_multimodal.yaml --feature-audit 5_mmrec/workflow_tools/reports/feature_audit.json
```

Ripetere per MMGCF. La selezione usa il Recall@20 di validazione. Controllare nomi e percorsi dei checkpoint nel [notebook di confronto](../analysis/item_embedding_comparison.ipynb) prima dell’esportazione. Usare solo checkpoint di provenienza affidabile. Per seguire le esecuzioni consultare la [guida al monitoraggio](monitoring/README.md).

## 4. Avvio della web app

Se si dispone già di catalog.tsv, manifest.json e delle sei matrici verificate in `5_mmrec/data/webapp/`, saltare il primo comando. Altrimenti l’esportazione richiede i dati e i checkpoint descritti sopra.

```bash
PYTHONPATH=5_mmrec/analysis python -c 'from analysis_tools.embeddings import prepare_webapp_artifacts; prepare_webapp_artifacts()'
python 5_mmrec/webapp/app.py --prepare-popularity
```

Per le locandine procurarsi il [file REPRO](https://raw.githubusercontent.com/giuspillo/M3L_10M_20M/413380be183ca169a9306ee7e280a053da8e3cb5/1_download_raw/download_posters/REPRO_poster_links.tsv) e salvarlo in `5_mmrec/webapp/.local/REPRO_poster_links.tsv`.

```bash
python 5_mmrec/webapp/app.py --all-posters --poster-tsv 5_mmrec/webapp/.local/REPRO_poster_links.tsv
python 5_mmrec/webapp/app.py --port 5050
```

Aprire http://127.0.0.1:5050/ in modalità locale di prova. Tenere privati la directory .local, gli export e le chiavi. Le notifiche Telegram non servono in locale.

## 5. Analisi dei risultati

Avviare JupyterLab con `python -m jupyterlab` e selezionare il kernel dell’ambiente. Nel [notebook V2](../analysis/experiment_results/webapp_export_analysis_V2.ipynb) indicare il percorso dell’export autorizzato tramite EXPORT oppure impostare WEBAPP_ANALYSIS_EXPORT prima di avviare Jupyter. Il confronto per genere richiede anche il catalogo locale. Le prove esplorative sono indipendenti dall’analisi finale.

## Portabilità

Se i metadati dei checkpoint contengono percorsi assoluti di un altro computer, impostare `MMREC_ORIGINAL_ROOT` sulla radice originale del progetto prima di aprire il notebook o esportare le matrici.

Il visualizzatore locale accetta un file con `python 5_mmrec/webapp/results_viewer.py --export /percorso/export.json`. La sincronizzazione opzionale con Railway richiede la CLI autenticata, un progetto collegato, le variabili `NEXTMOVIE_SERVICE` e `NEXTMOVIE_VOLUME` e il volume montato in /data. I download restano in `~/.nextmovie/exports/` fuori dal repository.

[Significato del marcatore `MOD`](../../README.md#come-leggere-i-commenti-mod)
