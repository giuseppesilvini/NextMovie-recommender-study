# NextMovie-recommender-study
Progetto di tesi sulla raccomandazione di film. NextMovie permette di confrontare sei approcci che utilizzano interazioni degli utenti, caratteristiche multimodali o una combinazione delle due fonti, e di raccogliere le valutazioni dei partecipanti sulle liste suggerite.

## Avvio rapido

Le tre scorciatoie sono facoltative. Il codice di NextMovie, i notebook e i runner funzionano anche senza questi file. Per configurare manualmente l’ambiente, scegliere i dati e lanciare direttamente i programmi, seguire la [guida tecnica](5_mmrec/workflow_tools/README.md).

### 1. Scegliere la demo

| Comando | Dati utilizzati | Scopo |
| --- | --- | --- |
| `./start.sh` oppure `./start.sh --synthetic` | Titoli e vettori simulati | Provare interfaccia e questionario |
| `./start.sh --real` | Catalogo e sei matrici della tesi | Generare suggerimenti sui 9.031 film dello studio |
| `./start.sh "/percorso/pacchetto.zip"` | Un proprio pacchetto compatibile | Provare altri export della pipeline |

Da Bash su macOS o Linux, con Git e Python 3.12 oppure uv:

```bash
git clone https://github.com/giuseppesilvini/NextMovie-recommender-study.git
cd NextMovie-recommender-study
./setup.sh
./start.sh --real
```

Aprire [NextMovie in locale](http://127.0.0.1:5050/), selezionare da 5 a 15 titoli e valutare le liste. Per esempio, cercare “Toy Story” con i dati reali oppure “DEMO” con i titoli simulati. Per uscire premere **Ctrl+C**. Se la porta è occupata usare `PORT=5051 ./start.sh --real`.

La demo sintetica è la modalità predefinita. I risultati simulati non misurano le prestazioni dei modelli. Il comando `--real` controlla l’integrità dello [ZIP della tesi](demo/NextMovie-demo.zip) e si ferma se manca o è stato modificato. Non richiede GPU, addestramento o estrazione manuale.

### 2. Gestire il pacchetto facoltativo

Un clone completo include lo ZIP (circa 52 MiB). **Per evitare anche il download** usare invece questi comandi con una versione recente di Git:

```bash
git clone --filter=blob:none --sparse https://github.com/giuseppesilvini/NextMovie-recommender-study.git
cd NextMovie-recommender-study
git sparse-checkout set 3_process_dataset 5_mmrec .vscode
./setup.sh
./start.sh
```

Per recuperare il pacchetto in seguito eseguire `git sparse-checkout add demo`, poi `./start.sh --real`.

**Creazione facoltativa di un archivio personale.** Dopo la [procedura di esportazione](5_mmrec/workflow_tools/README.md) e la preparazione della popolarità, eseguire `./start.sh --pack "$HOME/NextMovie-personale.zip"`. Il comando legge gli artefatti da `5_mmrec/data/webapp/` e la popolarità da `5_mmrec/webapp/.local/popularity.json`. Verifica il pacchetto senza avviare il server e senza sovrascrivere file esistenti. Per usarlo eseguire `./start.sh "$HOME/NextMovie-personale.zip"`.

Il formato prevede nove file alla radice dello ZIP, al massimo 128 MiB decompressi. Occorrono `manifest.json`, `catalog.tsv`, `popularity.json` e sei matrici NumPy (`bpr.npy`, `lightgcn.npy`, `vbpr.npy`, `mmgcf.npy`, `mpnet.npy`, `clip-image.npy`). Usare solo archivi di provenienza fidata.

In tutte le modalità di avvio la demo usa un archivio temporaneo separato, senza locandine, notifiche o accesso a Railway. **Le risposte vengono eliminate alla chiusura regolare.** Per conservare le compilazioni avviare direttamente app.py come descritto nella guida tecnica. Le compilazioni di prova sono escluse dall’analisi V2.

### 3. Aprire i notebook

```bash
./setup.sh --analysis
./analysis.sh
```

Il primo comando installa anche le dipendenze di analisi. Il secondo apre JupyterLab sui [notebook](5_mmrec/analysis/README.md) e lascia all’utente la scelta delle celle da eseguire. Per indicare al notebook V2 un export autorizzato usare `./analysis.sh /percorso/export.json`. Tenere gli export fuori dal repository. Il confronto dei generi richiede anche il catalogo e quello degli embedding richiede i checkpoint e i relativi metadati. Lo ZIP della demo da solo non copre queste analisi. I [grafici aggregati](5_mmrec/analysis/output_analysis/) sono consultabili senza dati privati.

### Addestramento manuale

Nessuna scorciatoia avvia training, scarica dataset o cambia gli YAML. Scegliere modello, dispositivo, iperparametri e feature nella [guida agli esperimenti](5_mmrec/workflow_tools/README.md). Con l’ambiente di analisi attivo si possono consultare le opzioni prima di decidere:

```bash
source .venv/bin/activate
python 5_mmrec/workflow_tools/runners/run_training.py --help
```

Il setup usa `.venv` nella radice, separato da `5_mmrec/_env` dei task VS Code. Per usare un interprete esistente senza setup, impostare `NEXTMOVIE_PYTHON` sul percorso assoluto dell’eseguibile Python prima di avviare start.sh o analysis.sh. Per un ambiente GPU scegliere manualmente le versioni di PyTorch e CUDA prima del training.

## Come orientarsi

A partire da una selezione di 5–15 film, NextMovie costruisce un profilo per ciascuna rappresentazione e propone sei liste di cinque titoli. Il confronto riguarda tre famiglie di modelli.

| Informazioni utilizzate | Modelli |
| --- | --- |
| Interazioni utente–film | BPR, LightGCN |
| Trame e locandine, considerate separatamente | MPNet, CLIP-Image |
| Interazioni e contenuti | VBPR, MMGCF |

La valutazione offline confronta i quattro modelli addestrati sulle interazioni. Lo studio con 45 partecipanti confronta tutte e sei le rappresentazioni. LightGCN ha ottenuto il Recall@20 più alto sul test (0,3187). BPR ha ricevuto il punteggio medio più alto nelle valutazioni delle singole liste (4,03 su 5). MPNet è stato il più scelto per la scoperta di film interessanti (15 su 45).

## Percorsi di lettura

- [Grafici aggregati dello studio](5_mmrec/analysis/output_analysis/) consultabili senza installazione.
- [Notebook finali e prove esplorative](5_mmrec/analysis/README.md) per il confronto delle rappresentazioni e l’analisi delle risposte.
- [Applicazione e questionario](5_mmrec/webapp/) per la raccolta delle valutazioni.
- [Preparazione dei dati](3_process_dataset/ml10m/process_ml10m.ipynb) e [modelli MMRec](5_mmrec/src/models/).
- [Installazione, addestramento e avvio locale](5_mmrec/workflow_tools/README.md).
- [Strumenti facoltativi di monitoraggio](5_mmrec/workflow_tools/monitoring/README.md).

## Dati e riproducibilità

Il pacchetto della demo contiene il catalogo, dati aggregati di popolarità e le sei rappresentazioni dei film. Per addestrare i modelli servono i dataset esterni. Il repository esclude checkpoint, credenziali e risposte individuali. I risultati aggregati sono consultabili direttamente. Per ripetere l’analisi del questionario occorre un export autorizzato.

## Come leggere i commenti MOD

Il marcatore `MOD` identifica le aggiunte e gli adattamenti realizzati per la tesi rispetto ai progetti citati nei [crediti](#crediti-e-licenze). A inizio file può riferirsi all’intero componente. All’interno di una funzione o di una cella di notebook indica il blocco interessato. Nei file di configurazione segnala le impostazioni introdotte o adattate per gli esperimenti.

## Crediti e licenze

Progetto di tesi di Giuseppe Silvini. Il lavoro adatta [M³L-10M e M³L-20M di Spillo et al.](https://github.com/giuspillo/M3L_10M_20M) e [MMRec](https://github.com/enoche/MMRec). Le modifiche comprendono il confronto delle rappresentazioni, gli strumenti per gli esperimenti, NextMovie e l’analisi dello studio.

Il codice derivato da M³L è distribuito secondo la licenza [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Consultare le [condizioni del progetto originale](https://github.com/giuspillo/M3L_10M_20M/blob/main/LICENSE.md) e le condizioni delle singole fonti per dati e componenti di terzi.

### Dati della demo

Il catalogo e i conteggi derivano da MovieLens 10M di GroupLens Research, University of Minnesota. I dati sono destinati alla ricerca. Si applicano le [condizioni di MovieLens 10M](https://files.grouplens.org/datasets/movielens/ml-10m-README.html) e le [condizioni di M³L](https://github.com/giuspillo/M3L_10M_20M/blob/main/LICENSE.md). La licenza del codice non estende i diritti sui dati. Per ridistribuirli serve un permesso separato di GroupLens. L’uso commerciale richiede autorizzazione preventiva. Il progetto non implica l’approvazione di GroupLens o dell’università.

Per pubblicazioni basate sui dati citare F. Maxwell Harper e Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), ACM Transactions on Interactive Intelligent Systems, 5(4), articolo 19.
