# NextMovie-recommender-study
Progetto di tesi sulla raccomandazione di film. NextMovie permette di confrontare sei approcci che utilizzano interazioni degli utenti, caratteristiche multimodali o una combinazione delle due fonti, e di raccogliere le valutazioni dei partecipanti sulle liste suggerite.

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

Il codice richiede dati esterni. Il repository non distribuisce i dataset, i checkpoint, le matrici esportate, le credenziali o le risposte individuali. I risultati aggregati sono consultabili direttamente. Per ripetere l’analisi del questionario occorre un export autorizzato.

## Come leggere i commenti MOD

Il marcatore `MOD` identifica le aggiunte e gli adattamenti realizzati per la tesi rispetto ai progetti citati nei [crediti](#crediti-e-licenze). A inizio file può riferirsi all’intero componente. All’interno di una funzione o di una cella di notebook indica il blocco interessato. Nei file di configurazione segnala le impostazioni introdotte o adattate per gli esperimenti.

## Crediti e licenze

Progetto di tesi di Giuseppe Silvini. Il lavoro adatta [M³L-10M e M³L-20M di Spillo et al.](https://github.com/giuspillo/M3L_10M_20M) e [MMRec](https://github.com/enoche/MMRec). Le modifiche comprendono il confronto delle rappresentazioni, gli strumenti per gli esperimenti, NextMovie e l’analisi dello studio.

Il materiale derivato da M³L è distribuito secondo la licenza [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Consultare le [condizioni del progetto originale](https://github.com/giuspillo/M3L_10M_20M/blob/main/LICENSE.md) e le condizioni delle singole fonti per dati e componenti di terzi.
