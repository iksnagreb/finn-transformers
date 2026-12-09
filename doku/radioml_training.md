  ## Radioml Training
  
Ziel: Modell & Bitbreiten so klein wie möglich machen, aber trotzdem über 78% Accuracy erhalten.
Diese Accuracy wurde in folgenden Experimenten bereits erreicht:  
cc51d48dd1ec7c29031de69addb54ff3a8383c7b, ci-167013-653291 (Radioml Config 3, FP32 und FP16)
0b1c90a79ffa2f47b1388e653491a2a3df85690b, ci-165479-648415 (Radioml Config 2, INT8)
8088573656d753a6b18d98afee9de1135893f07f, ci-165440-648255 (Radioml Config 2, FP32 und FP16)

schau dir die parameter der commits an (radioml/params.yaml).  
Was schägst du als ersten parameter sweep vor, um die Modelle zu verkleinern? (Ich würde erst mal bei 8 bit bleiben und nur die parameter verändern - noch nicht die Struktur des modells ändern. Vor allem layer, emb dimension, attention heads) 


- shared weights & individual layers
- 4bit variante (und 2,3,5,6,7), kleine modelle -> 0.78 accuracy
- conformer, andere blocks & convolutions, mlps
- Qonnx exportieren, testen mit jetson
- emb & cls mehr bits, dazwischen weniger

## Sweep 1: Modell verkleinern bei 8 bit

Script: `radioml/scripts/sweep_small.sh` (tag `sweep1`, 60 Epochen, alle Bitbreiten 8 bit, `expansion_dim = 4 * emb_dim`).
Variiert: `num_layers` (1, 2), `emb_dim` (32, 48, 64, 96), `num_heads` (1, 2, 4).

Auswertung:
```
cd radioml
dvc exp show --only-changed --drop '.*' \
  --keep 'Experiment|radioml/params.yaml:model\.(num_layers|emb_dim|num_heads)|outputs/radioml/accuracy.yaml:top-.' \
  --sort-by outputs/radioml/accuracy.yaml:top-1 --sort-order desc
```

Ergebnisse (sortiert nach Top-1):

| Experiment | `num_layers` | `emb_dim` | `num_heads` | Top-1 | Top-5 |
|---|---:|---:|---:|---:|---:|
| `sweep1-L2-E96-H4` | 2 | 96 | 4 | **78.87%** | 94.36% |
| `sweep1-L2-E96-H2` | 2 | 96 | 2 | **78.21%** | 94.22% |
| `sweep1-L2-E64-H4` | 2 | 64 | 4 | 77.84% | 94.15% |
| `sweep1-L2-E64-H2` | 2 | 64 | 2 | 77.31% | 94.20% |
| `sweep1-L2-E96-H1` | 2 | 96 | 1 | 76.90% | 94.12% |
| `sweep1-L1-E96-H4` | 1 | 96 | 4 | 75.75% | 93.80% |
| `sweep1-L2-E64-H1` | 2 | 64 | 1 | 75.73% | 94.09% |
| `sweep1-L1-E64-H4` | 1 | 64 | 4 | 74.69% | 93.84% |
| `sweep1-L1-E96-H2` | 1 | 96 | 2 | 74.52% | 93.59% |
| `sweep1-L2-E48-H2` | 2 | 48 | 2 | 73.87% | 93.73% |
| `sweep1-L2-E48-H4` | 2 | 48 | 4 | 73.73% | 93.81% |
| `sweep1-L1-E96-H1` | 1 | 96 | 1 | 73.64% | 93.48% |
| `sweep1-L2-E48-H1` | 2 | 48 | 1 | 73.46% | 93.51% |
| `sweep1-L1-E64-H1` | 1 | 64 | 1 | 72.47% | 93.34% |
| `sweep1-L1-E64-H2` | 1 | 64 | 2 | 72.40% | 93.50% |
| `sweep1-L1-E48-H4` | 1 | 48 | 4 | 71.88% | 93.11% |
| `sweep1-L2-E32-H2` | 2 | 32 | 2 | 71.74% | 93.32% |
| `sweep1-L1-E48-H2` | 1 | 48 | 2 | 71.46% | 93.01% |
| `sweep1-L1-E48-H1` | 1 | 48 | 1 | 70.96% | 93.14% |
| `sweep1-L2-E32-H4` | 2 | 32 | 4 | 69.84% | 93.31% |
| `sweep1-L2-E32-H1` | 2 | 32 | 1 | 69.23% | 93.30% |
| `sweep1-L1-E32-H4` | 1 | 32 | 4 | 69.14% | 92.72% |
| `sweep1-L1-E32-H1` | 1 | 32 | 1 | 67.36% | 92.58% |
| `sweep1-L1-E32-H2` | 1 | 32 | 2 | 66.79% | 92.61% |

Fazit:
- Nur `sweep1-L2-E96-H4` und `sweep1-L2-E96-H2` erreichen > 78% Top-1.
- `sweep1-L2-E64-H4` liegt knapp darunter (77.84%), evtl. mit mehr Epochen (`sweep_epochs.sh`).
- 1 Layer reicht nicht (max. 75.75%). Mehr Heads helfen meist, aber weniger als Layer / `emb_dim`.

Nächster Schritt: `sweep1-L2-E96-H4` und `sweep1-L2-E96-H2` auf dem Jetson messen.
