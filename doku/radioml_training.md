
  ## Radioml Training
  
Ziel: Modell & Bitbreiten so klein wie möglich machen, aber trotzdem über 78% Accuracy erhalten.
Diese Accuracy wurde in folgenden Experimenten bereits erreicht:  
cc51d48dd1ec7c29031de69addb54ff3a8383c7b, ci-167013-653291 (Radioml Config 3, FP32 und FP16)
0b1c90a79ffa2f47b1388e653491a2a3df85690b, ci-165479-648415 (Radioml Config 2, INT8)
8088573656d753a6b18d98afee9de1135893f07f, ci-165440-648255 (Radioml Config 2, FP32 und FP16)

schau dir die parameter der commits an (radioml/params.yaml).  
Was schägst du als ersten parameter sweep vor, um die Modelle zu verkleinern? (Ich würde erst mal bei 8 bit bleiben und nur die parameter verändern - noch nicht die Struktur des modells ändern. Vor allem layer, emb dimension, attention heads) 


- shared weights & individual layers -> for the 'L2-E96-H2' model, the accuracy was better with weight sharing 
- 4bit variante (und 2,3,5,6,7), kleine modelle -> 0.78 accuracy
  - lets do this. how do I train the L2-E96-H2' model with lower bit width? and can I try using more bits for the emb and cls?  
 Prepare some experiments, that I can run as a sweep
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

| Experiment | `num_layers` | `emb_dim` | `num_heads` | Top-1 | Top-5 | Experiment (30 Watt mode)
|---|---:|---:|---:|---:|---:|---:|
| `sweep1-L2-E96-H4` | 2 | 96 | 4 | **78.87%** | 94.36% |
| `sweep1-L2-E96-H2` | 2 | 96 | 2 | **78.21%** | 94.22% | ci-168575-659291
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

## Sweep 3: Bitbreiten reduzieren (L2-E96-H2)

Script: `radioml/scripts/sweep_bits.sh` (tag `sweep3`, 60 Epochen, shared weights, eigene Norms).
Referenz: `sweep1-L2-E96-H2` (alles 8 bit).

| Group | Experiment | emb | pos | mid | cls | Top-1 | Top-5 | Δ Top-1 vs. ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ref | `sweep1-L2-E96-H2` | 8 | 8 | 8 | 8 | **78.21%** | 94.22% | — |
| mix | `e8p8m7c8` | 8 | 8 | 7 | 8 | 77.91% | 94.20% | −0.30 |
| mix | `e8p8m6c8` | 8 | 8 | 6 | 8 | 77.39% | 94.24% | −0.82 |
| mix | `e8p8m5c8` | 8 | 8 | 5 | 8 | 76.32% | 94.09% | −1.89 |
| mix | `e8p8m4c8` | 8 | 8 | 4 | 8 | 74.64% | 93.81% | −3.57 |
| mix | `e8p8m3c8` | 8 | 8 | 3 | 8 | 70.44% | 93.29% | −7.77 |
| mix | `e8p8m2c8` | 8 | 8 | 2 | 8 | 40.61% | 81.03% | −37.60 |
| uni | `e7p7m7c7` | 7 | 7 | 7 | 7 | 76.58% | 94.01% | −1.63 |
| uni | `e6p6m6c6` | 6 | 6 | 6 | 6 | 76.87% | 94.26% | −1.34 |
| uni | `e5p5m5c5` | 5 | 5 | 5 | 5 | 75.27% | 94.05% | −2.94 |
| uni | `e4p4m4c4` | 4 | 4 | 4 | 4 | 70.52% | 94.28% | −7.69 |
| uni | `e3p3m3c3` | 3 | 3 | 3 | 3 | 60.68% | 93.07% | −17.53 |
| uni | `e2p2m2c2` | 2 | 2 | 2 | 2 | 4.13% | 20.76% | −74.08 (collapsed) |
| abl | `e8p8m4c4` | 8 | 8 | 4 | 4 | 72.84% | 93.71% | −5.37 |
| abl | `e4p4m4c8` | 4 | 4 | 4 | 8 | 70.20% | 94.39% | −8.01 |

## Sweep 4: Architektur-Varianten (L2-E96-H2, e8p8m6c8)

Script: `radioml/scripts/sweep_arch.sh` (tag `sweep4`, 60 Epochen, shared weights, eigene Norms, emb/pos/cls = 8 bit, mid = 6 bit).
Ziel: `e8p8m6c8` (77.39%) wieder über 78% Top-1 bringen, ohne mehr Bits.
Baseline (wenn nicht anders angegeben): `original` (attention, mlp), batch-norm, pre-norm, relu, dropout 0.1, seed 12.

Auswertung:
```
cd radioml
dvc exp show --no-pager --md --drop '.*' \
  --keep 'Experiment|outputs/radioml/accuracy.yaml:top-[15]|radioml/params.yaml:(seed|model\.(configuration|norm|norm_placement|activation|dropout))$' \
  --sort-by outputs/radioml/accuracy.yaml:top-1 --sort-order desc | grep -E "Experiment|---|sweep4"
```

Ergebnisse (sortiert nach Top-1, Δ gegenüber `sweep3-L2-E96-H2-e8p8m6c8`):

| Group | Experiment | Änderung | Top-1 | Top-5 | Δ Top-1 vs. m6 | Δ Top-1 vs. 8 bit |
|---|---|---|---:|---:|---:|---:|
| ref | `sweep1-L2-E96-H2` | alles 8 bit | 78.21% | 94.22% | +0.82 | — |
| ref | `sweep3-L2-E96-H2-e8p8m6c8` | Baseline (seed 12) | 77.39% | 94.24% | — | −0.82 |
| blk | `att-conv15-mlp` | `[attention, conv (k=15), mlp]` | **81.16%** | 94.90% | +3.77 | +2.95 |
| blk | `conv-att-mlp` | `[conv, attention, mlp]` | **81.01%** | 94.93% | +3.62 | +2.80 |
| blk | `att-conv-mlp` | `[attention, conv, mlp]` | **80.91%** | 94.86% | +3.52 | +2.70 |
| blk | `conformer` | `conformer` (mlp, attention, conv, mlp) | **79.24%** | 94.57% | +1.85 | +1.03 |
| act | `gelu` | `activation=gelu` | 77.56% | 94.24% | +0.17 | −0.65 |
| norm | `layernorm` | `norm=layer-norm` | 77.10% | 94.18% | −0.29 | −1.11 |
| seed | `seed14` | `seed=14` | 76.88% | 94.17% | −0.51 | −1.33 |
| seed | `seed13` | `seed=13` | 76.73% | 94.10% | −0.66 | −1.48 |
| reg | `dropout0` | `dropout=0.0` | 76.29% | 94.07% | −1.10 | −1.92 |
| norm | `postnorm` | `norm_placement=post-norm` | 73.19% | 94.28% | −4.20 | −5.02 |

Experimentnamen ohne Präfix `sweep4-L2-E96-H2-e8p8m6c8-`.

Beobachtungen:
- Seed-Rauschen: Baseline über Seeds 12/13/14 = 77.39 / 76.73 / 76.88% (Spanne ~0.7 Prozentpunkte). Unterschiede unter ~0.7 Punkten (gelu, layernorm) sind daher nicht aussagekräftig.
- Ein zusätzlicher Conv-Block bringt den klaren Gewinn: alle drei Varianten (attention + conv + mlp) liegen bei ~81% und damit deutlich über der 8-bit-Referenz (78.21%). Kernel 15 vs. 7 und die Position der Conv (vor/nach der Attention) machen nur ~0.25 Punkte Unterschied.
- Der volle Conformer (~2x Parameter) ist schlechter als die einfachen Conv-Varianten (79.24%).
- Post-Norm schadet deutlich (−4.2), kein Dropout leicht (−1.1).

## Ergebnisse der letzten Experimente

Bitbreiten `e/p/m/c` = Embedding / Position / Mid / Classifier. Alle Läufe verwenden laut DVC `num_layers=2`, `emb_dim=96`, `num_heads=2`, `expansion_dim=384`, `share_weights=true`, `share_norm=false`, `norm=batch-norm`, `norm_placement=pre-norm`, `activation=relu`, `dropout=0.1`, Seed 12 und 60 Epochen.

| Run-ID | Experiment | Block-Konfiguration (DVC) | Bits (e/p/m/c) | Top-1 | Top-5 |
|---|---|---|---:|---:|---:|
| `dfdd414` | `sweep5-L2-E96-H2-e8p8m5c8-att-conv15-mlp` | attention, conv (k=15), mlp | 8/8/5/8 | 78.56% | 94.41% |
| `994d6a2` | `sweep5-L2-E96-H2-e8p8m4c8-att-conv15-mlp` | attention, conv (k=15), mlp | 8/8/4/8 | 76.84% | 94.29% |
| `9cbb117` | `sweep5-L2-E96-H2-e8p8m3c8-att-conv15-mlp` | attention, conv (k=15), mlp | 8/8/3/8 | 72.25% | 93.75% |
| `fe6a4ad` | `sweep5-L2-E96-H2-e6p6m6c6-att-conv15-mlp` | attention, conv (k=15), mlp | 6/6/6/6 | 80.82% | 94.82% |
| `ebb3945` | `sweep5-L2-E96-H2-e5p5m5c5-att-conv15-mlp` | attention, conv (k=15), mlp | 5/5/5/5 | **80.07%** | 94.91% |
| `5ec5d46` | `sweep5-L2-E96-H2-e4p4m4c4-att-conv15-mlp` | attention, conv (k=15), mlp | 4/4/4/4 | 76.87% | 94.61% |
| `de28001` | `sweep5-L2-E96-H2-e8p8m4c4-att-conv15-mlp` | attention, conv (k=15), mlp | 8/8/4/4 | 76.60% | 94.01% |
| `f344dac` | `sweep5-L2-E96-H2-e4p4m4c8-att-conv15-mlp` | attention, conv (k=15), mlp | 4/4/4/8 | 76.53% | 94.64% |
| `4800f6d` | `sweep4-L2-E96-H2-e8p8m6c8-conv15-att-conv15-mlp` | conv (k=15), attention, conv (k=15), mlp | 8/8/6/8 | 81.71% | 95.01% |
| `af55022` | `sweep4-L2-E96-H2-e8p8m6c8-att-conv15-conv15-mlp` | attention, conv (k=15), conv (k=15), mlp | 8/8/6/8 | **82.14%** | **95.33%** |
| `6577648` | `sweep4-L2-E96-H2-e8p8m6c8-att-conv15-mlp-conv15` | attention, conv (k=15), mlp, conv (k=15) | 8/8/6/8 | 81.58% | 95.05% |


Todo:

auf jetson laufen lassen: was ist der Zeitliche unterschied zwischen (Quantisierung und Model bei allen sonst gleich)
- no convolution model (e8p8m6c8)
- one convolution (att-conv15-mlp) -> running (ac446ec9286c920ca63c9eb793a12a36caa72fb5) didnt work
- two convolution (sweep4-L2-E96-H2-e8p8m6c8-att-conv15-conv15-mlp)


Dann tabelle mit accuracy & experiment name column erstellen

-> new try: on every layer 8 bits

- no convolution model sweep1-L2-E96-H2, exp name: ci-168575-659291
- one convolution model: training in 8888 bit version is running -> not working as well
- one convolution model: try smaller convolution (k=7, similar accuracy)




