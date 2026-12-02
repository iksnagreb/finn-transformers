Powermodus ändern:
    1: 15 Watt
    2: 30 Watt
    3: 50 Watt
    0: no constraints (kann zu überhitzung kommen)


Change power mode:
```
sudo nvpmodel -q    # check power mode
sudo nvpmodel -m 2   # set mode (e.g., 15W)
sudo jetson_clocks

```

# Experimente anschauen:
1. Alle experimente pullen (geht genauso langsam wie wenn ich nur eins pulle):
```
dvc exp pull origin -A -r upload
```
2. Experiment apply
```
dvc exp apply ci-131471-529090
```
3. Plots sind in 
```
dvclive/report.md
```
4. Jsons sind dort wo sie erstellt wurden, eg.
```
outputs/radioml/plot/INT8/energy_consumption.json
```

# Language Configs

## Modellübersicht

| Konfiguration | `num_layers` | `num_heads` | `emb_dim` |
|---|---:|---:|---:|
| Config 1 | 3 | 12 | 768 |
| Config 2 | 6 | 3 | 768 |
| Config 3 | 6 | 12 | 768 |

## Config 1

### FP16 (trained on Cluster)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-157955-621307` |
| 30 W | `ci-157847-620922` |
| 50 W | `ci-157834-620886` |

### FP32 (trained on Cluster)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-157945-621283` |
| 30 W | `ci-157856-620950` |
| 50 W | `ci-157934-621235` |

### INT8 (trained on Cluster)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-161017-631177` |
| 30 W | `ci-161060-631350` |
| 50 W | `ci-159385-626322` |

## Config 2

### FP16 (trained on CEG-420)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-159132-625618` |
| 30 W | `ci-159323-626162` |
| 50 W | `ci-159358-626249` |

### FP32 (trained on CEG-420)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-159132-625618` |
| 30 W | `ci-159320-626153` |
| 50 W | `ci-159363-626259` |

### INT8 (training on CEG 420, ready on 12.11. 15:00)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-162190-635715` |
| 30 W | `ci-162011-634859` |
| 50 W | `ci-162712-638378` |

## Config 3

### FP16 (trained on cluster)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-162886-639515` |
| 30 W | `ci-163015-639902` |
| 50 W | `ci-162854-639381` |

### FP32 (training on cluster)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-162879-639495` |
| 30 W | `ci-163023-639937` |
| 50 W | `ci-162858-639386` |

### INT8 (training on cluster)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-164960-646729` |
| 30 W | `ci-164911-646442` |
| 50 W | `ci-164944-646619` |


Nächste Woche:
- Language Experimente fertig machen
- Language plots fertig machen -> fertig außer ein experiment
- number_batches korrigieren (in summary_plots) -> fertig
- Radioml: daten für evaluation speichern (nachdem 15w fertig ist)

/home/hanna/git/radioml-transformer/data/GOLD_XYZ_OSC.0001_1024_eval.npz. Sie enthält 10.000 Samples aus dem Eval-Split
kopieren nach jetson: /home/hanna/git/radioml-transformer/data/GOLD_XYZ_OSC.0001_1024.npz
/home/hanna/git/radioml-transformer/data/GOLD_XYZ_OSC.0001_1024_eval.hdf5
kopieren nach jetson: /home/hanna/git/radioml-transformer/data/GOLD_XYZ_OSC.0001_1024.hdf5

- Radioml: Configs trainieren 
- Radioml: erste Experimente starten
- radioml quantisiert, qonnx teilen (exp name)

Quantisierte Radioml Modelle:
config 3 int8 (6 layers): e84ea4c8cc3001f239cffa334e4bcbd355df6188, ci-166845-652617
config 2 int8 (3 layers): fb5ed3aead4f08e6839a28132976e07d69e9f6eb, ci-166324-650885
