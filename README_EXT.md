# Quiescenza ed estensione delle minacce (`ext=`)

Opzione del client: `ext=SPEC` (spenta di default). Con `ext` assente o `off` la ricerca e' IDENTICA a prima (stessi nodi del motore storico: 8 890 389 = 8 890 389 in `SearchEquivalenceCheck`).
Esempi: `... negamax.jar black 60 localhost pesi.nnue prune=all ext=qs`. Specifica: `off | all | qs | ext | qs.evade | ext.white | qs.depth=N | ext.max=N | ext.mindepth=N` (virgole).

* **Quiescenza (`qs`)**: a profondita' 0 si continua con le sole mosse tattiche (catture e vittorie immediate, `FastState.tacticalValue`), con la valutazione statica come stand-pat; al piu' `qs.depth` (predef. 4) semi-mosse; niente TT. Un punteggio di vittoria da quiescenza e' sempre vero (nasce da una mossa che vince).
* **Estensione delle minacce (`ext`)**: se il lato al tratto e' minacciato di perdere alla mossa dopo (Nero con il Re che ha una via libera al bordo; con `ext.white` anche Bianco con una pedina nera adiacente al Re) si cerca un ply in piu', al massimo `ext.max` (predef. 2) volte per percorso.
* `qs.evade`: il lato minacciato non puo' fermarsi in quiescenza (tutte le mosse), limitato alle prime 2 semi-mosse di quiescenza.

## Risultati (arena a coppie `training.ExtArena`, stessa rete `trained_v64`, 100 ms reali/mossa, 1 thread per lato, apertura casuale di 6 semi-mosse, 40 coppie = 80 partite per riga; base = `prune=all`)
| variante | punteggio della variante contro la base | verdetto |
|---|---|---|
| `qs` (seme 7) | 66,9% [59,6-74,2] | migliore |
| `qs` (seme 13, altre aperture) | 58,7% [51,2-66,3] | migliore |
| `qs,qs.depth=2` | 58,7% [53,1-64,4] | migliore |
| `qs,qs.depth=8` | 63,1% [56,3-69,9] | migliore |
| `qs,qs.evade` | 50,6% [43,9-57,3] | nessuna differenza |
| `ext` da sola | 36,3% [28,6-43,9] | PEGGIORE |
| `qs,ext,ext.max=1,ext.mindepth=2` | 54,4% [48,9-59,9] | non dimostrato |
| `qs,ext` (predefiniti) | 51,9% [45,2-58,5] | non dimostrato |

Conclusione: **attivare solo `ext=qs`**. L'estensione delle minacce non aiuta: sulle posizioni di partite vere a profondita' 5 moltiplica i nodi per ~13 (897 k contro 67 k per posizione) e annulla il guadagno della quiescenza. La quiescenza costa ~+23% di nodi (82 k contro 67 k).
Le differenze fra `qs.depth` 2, 4 e 8 rientrano nel rumore (match tutti contro la base, non fra loro): tenere 4.

## Limiti
Rete v64 (la v7 dei log non e' nel progetto), 100 ms per mossa (non 60 s), solo auto-gioco contro la stessa rete, 40 coppie per riga. Prima di adottarla conviene ripetere `ExtArena a=prune=all b="prune=all|qs"` con la rete e il tempo di gara:
`java -cp "bin:lib/*" it.unibo.ai.didattica.competition.tablut.training.ExtArena net=PESI.nnue ms=1000 pairs=40 a=all b="all|qs"`.

## Verifiche
Regressione di ricerca esistente (SearchEquivalence, PVS, MateSoundness, HistoryExactness, RepetitionAndStalemate, ExactKeyStack, TwoSlotTT, LazySmp, NoAllocation, OrderingExt, SearchOptimizations, NnueSearch, CachingEvaluator, PruningCheck) e test NNUE/client: verdi.
`aiplayer.ExtensionCheck` (189 verifiche): oracolo minimax puro indipendente (coincide con Negamax a TT e PVS spente), forchette in 3 semi-mosse viste solo con le estensioni, sessione NNUE incrementale == valutazione completa con TT + PVS + `prune=all`, Lazy SMP, stack molto piu' profondi di `maxDepth`, rispetto del tempo.
Misure di costo: `experiments.ExtSpeed PESI DATASET 24 5 "all;all|qs;all|ext"`.
