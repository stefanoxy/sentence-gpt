# SentenceGPT — grammatica sintetica con dipendenze controllate

Un Transformer decoder-only in stile GPT-2, addestrato su frasi italiane generate da una grammatica chiusa:
`[PREFISSO] SOGGETTO [AVVERBIO...] VERBO COMPLEMENTO`.
La domanda: **quando l'attenzione è davvero necessaria?**
La risposta, sui modelli addestrati: quando il token da predire dipende da un token che non è quello subito precedente.
Basta un avverbio fra soggetto e verbo perché l'accordo, senza attenzione, scenda al livello del caso.

## Installazione

Su Windows, da un prompt dei comandi aperto nella cartella del progetto:

```bat
1_create_venv.bat
2_activate_venv.bat
pip install -r requirements.txt
```

Dipendenze: `torch`, `matplotlib`, `openpyxl`, con le versioni in `requirements.txt`.

## Come si esegue

Gli script sono in `src/`. Solo i file `run_*.py` sono eseguibili.

```bash
cd src
python run_1_grid_search.py        # fase 1: prima di tutto
python run_2_golden_evaluation.py  # fase 2: in qualsiasi ordine
python run_2_head_analysis.py
python run_2_inference.py
```

| script | cosa fa | risultato in `checkpoints/` |
|---|---|---|
| `run_1_grid_search.py` | addestra o ricarica la griglia di modelli e sceglie il più piccolo per livello | `grid/*.pt`, `grid/*_loss.png`, `grid_COMPOSITIONAL.xlsx`, `grid_RANDOM.xlsx` |
| `run_2_golden_evaluation.py` | verifica finale sul golden set della configurazione scelta | `golden_evaluation_COMPOSITIONAL.xlsx` |
| `run_2_head_analysis.py` | ablazione totale (tabella e grafico) e per head, peso dell'attenzione per ruolo e per posizione | `head_analysis_COMPOSITIONAL.xlsx`, `head_analysis_COMPOSITIONAL_comparison.png` |
| `run_2_inference.py` | completa alcuni prompt e dice se le frasi sono valide | solo a schermo |

Dopo `run_1` la configurazione scelta per ogni livello (foglio `selected` di `grid_COMPOSITIONAL.xlsx`) va copiata a mano in `CHOSEN_CONFIGS`.
La fase 2 richiede i checkpoint della fase 1: `run_2_golden_evaluation` e `run_2_head_analysis` per tutti i seed di `GRID_SEEDS`,
`run_2_inference` solo per il primo.

## Configurazione

Nessuno script legge argomenti da riga di comando: si modificano le costanti nei file.

| cosa | dove |
|---|---|
| iperparametri di default (`TrainConfig`) | `config.py` |
| seed (`GRID_SEEDS`) | `config.py` |
| configurazione scelta per livello, usata dalla fase 2 (`CHOSEN_CONFIGS`) | `config.py` |
| valori della griglia (`GRID_*`) | `run_1_grid_search.py` |
| solo tabelle, senza training (`SUMMARY_ONLY = True`): richiede tutti i checkpoint della griglia | `run_1_grid_search.py` |
| livello per la generazione (`INFERENCE_LEVEL`) | `run_2_inference.py` |

Se si aggiungono seed o valori della griglia, va rilanciato prima `run_1` con `SUMMARY_ONLY = False`.

## Checkpoint: attenzione

- `run_1` si può rilanciare: ricarica i checkpoint validi e addestra solo quelli mancanti o non più validi.
- Un checkpoint non è più valido se cambiano la configurazione, la grammatica, le chiavi golden o lo split.
  In quel caso `run_1` lo riaddestra e **sovrascrive** il file, perché il nome non contiene tutti gli iperparametri.
- Anche i file `.xlsx` e il grafico `head_analysis_COMPOSITIONAL_comparison.png` vengono riscritti a ogni esecuzione.

## Licenza

Copyright (C) 2026 Stefano Aquino

SentenceGPT è software libero: puoi ridistribuirlo e modificarlo secondo i termini della GNU General Public License
pubblicata dalla Free Software Foundation, versione 3 o (a tua scelta) una versione successiva.

È distribuito nella speranza che sia utile, ma SENZA ALCUNA GARANZIA, neanche la garanzia implicita
di commerciabilità o di idoneità a uno scopo particolare. Il testo completo della licenza è in [LICENSE](LICENSE).


src/model.py deriva in parte da ng-video-lecture e nanoGPT di Andrej Karpathy, distribuiti con licenza MIT. Il testo è in THIRD_PARTY_LICENSES.txt.
