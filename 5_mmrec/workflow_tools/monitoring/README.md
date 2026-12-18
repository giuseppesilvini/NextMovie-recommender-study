# Strumenti facoltativi per gli esperimenti MMRec

Questi strumenti aiutano chi segue gli addestramenti, ricostruisce le esecuzioni o verifica il notebook interattivo. **Puoi usare NextMovie, generare raccomandazioni e addestrare i modelli senza eseguire questi script.** La dashboard legge lo stato di un training avviato separatamente.

## Preparazione

Apri un terminale nella radice del repository, dove si trova la cartella `5_mmrec`. Gli esempi usano Bash o Zsh e l’ambiente Python del progetto. Esegui queste due righe in ogni nuovo terminale.

```bash
PY=5_mmrec/_env/bin/python
MON=5_mmrec/workflow_tools/monitoring
"$PY" --version
```

Se il percorso manca, assegna a `PY` il percorso del tuo interprete MMRec. Per la configurazione consulta la [guida operativa](../README.md). I task di VS Code usano direttamente `5_mmrec/_env/bin/python`.

## Seguire un training sul server

Usa lo stesso server e lo stesso utente che hanno avviato il training con [launch_training.py](../runners/launch_training.py). Il launcher registra in tmux i parametri e lo stato della sessione. Una sessione creata a mano potrebbe non avere questi dati.

```bash
tmux ls
"$PY" "$MON/training_status.py" --session mmrec-training
"$PY" "$MON/training_live.py" --session mmrec-training --interval 30
```

Il primo script mostra lo stato una volta. Il secondo richiama il primo ogni 30 secondi. Per uscire premi **Ctrl+C nel terminale della dashboard**. Il training prosegue nella sessione tmux.

Se il nome è diverso, usa quello mostrato da `tmux ls` prima dei due punti. Se manca il comando, verifica la disponibilità di tmux sul server. Se manca la sessione, controlla host e utente, poi consulta i log. Una sessione può restare aperta anche dopo la fine del training.

## Consultare le esecuzioni precedenti

È sufficiente avere i log in `5_mmrec/src/log/`. Per associare checkpoint e metadati conserva anche `5_mmrec/src/saved/` e la sottocartella `Json/`. Su una copia locale puoi consultare lo storico, ma i processi attivi del server sono visibili solo sul server.

```bash
"$PY" "$MON/training_runs_summary.py"
"$PY" "$MON/training_runs_summary.py" --model BPR --dataset m3l-10m
```

In VS Code apri la radice del progetto e scegli **Terminale → Esegui attività**. Per il monitoraggio remoto apri il progetto sul server tramite Remote SSH.

| Attività | Funzione |
|---|---|
| TMUX - Controlla training | Stato della sessione mmrec-training |
| MMRec - Dashboard live | Aggiornamento ogni 30 secondi |
| MMRec - Riepilogo training runs | Storico delle esecuzioni |

## Rigenerare i report solo quando necessario

Richiede PyTorch e i checkpoint originali di provenienza affidabile. Il comando **sovrascrive i due report** usando i file disponibili sulla macchina corrente. Se mancano log o checkpoint, il risultato può essere incompleto.

```bash
"$PY" "$MON/generate_project_status.py"
```

- `PROJECT_STATUS.md` contiene il riepilogo nella radice del repository.
- `5_mmrec/workflow_tools/reports/run_inventory.json` contiene l’inventario locale delle esecuzioni e dei checkpoint. Git lo ignora. Il comando lo ricrea anche in un nuovo clone.

L’opzione facoltativa `--complete-metadata` scrive anche i JSON mancanti per i checkpoint finali verificabili, esclusi gli snapshot. Omettila se ti servono solo i report.

## Verificare il notebook interattivo

Questo test è indipendente da tmux. Usa un kernel Jupyter locale per verificare i widget, la selezione dei film e l’annullamento nel notebook `5_mmrec/analysis/item_embedding_comparison.ipynb`. Servono le dipendenze del notebook, inclusi jupyter_client, ipykernel e ipywidgets, e i dati indicati nella guida operativa.

```bash
"$PY" 5_mmrec/analysis/tests/check_interactive_notebook.py
```

Il messaggio finale atteso è `ALL CHECKS PASSED`. Se il kernel segnala file mancanti, controlla gli input del notebook e l’interprete selezionato.

[Significato del marcatore `MOD`](../../../README.md#come-leggere-i-commenti-mod)
