# Analisi della tesi

## Notebook finali

Per riprodurre le analisi della tesi puoi partire direttamente dal notebook relativo alla domanda che ti interessa. Non occorre eseguire prima le prove esplorative.

| Obiettivo | Notebook |
| --- | --- |
| Confrontare i film suggeriti dalle sei rappresentazioni a partire da un film o da una selezione di titoli | [Confronto interattivo degli embedding](item_embedding_comparison.ipynb) |
| Analizzare le liste e le risposte dei partecipanti allo studio online | [Analisi definitiva degli export di NextMovie](experiment_results/webapp_export_analysis_V2.ipynb) |

Per i dati necessari e la configurazione del kernel consulta la [guida operativa](../workflow_tools/README.md).

## Prove esplorative

Questi notebook documentano i passaggi che hanno portato al confronto finale. Lavorano su modelli già addestrati e servono a familiarizzare con gli embedding e a provare diverse modalità di confronto.

1. [Analisi di BPR](bpr_embedding_analysis.ipynb) — esplorazione degli embedding dei film prodotti da un singolo modello.
2. [BPR e LightGCN](bpr_vs_lightgcn.ipynb) — confronto tra le due rappresentazioni collaborative.
3. [Confronto con input interattivo](bpr_vs_lightgcn_parametric_input_ui.ipynb) — prova dell’interfaccia per variare i film di partenza e osservare come cambiano i suggerimenti.

## Codice di supporto

- [analysis_tools](analysis_tools/) contiene funzioni condivise dai notebook e da NextMovie.
- [tests](tests/) contiene il controllo del notebook interattivo. Le [istruzioni di verifica](../workflow_tools/monitoring/README.md) spiegano come eseguirlo.

[Significato del marcatore `MOD`](../../README.md#come-leggere-i-commenti-mod)
