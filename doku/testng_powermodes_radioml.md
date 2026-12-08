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
dvc exp apply TODO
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
| Config 1 (~base/4) | 1 | 3 | 96 |
| Config 2 (base/2)| 3 | 3 | 192 |
| Config 3 (base)| 6 | 6 | 384 |


## Config 1

### FP16

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-167184-653876` |
| 30 W | `ci-167342-654690` |
| 50 W | `ci-167617-655633` |

### FP32

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-167207-653944` |
| 30 W | `ci-167367-654772` |
| 50 W | `ci-167615-655629` |

### INT8

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-168407-658804` |
| 30 W | `TODO` |
| 50 W | `ci-167746-656233` |

## Config 2 

### FP16  (trained CEG)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-165241-647646` |
| 30 W | `ci-165437-648251` |
| 50 W | `ci-165312-647888` |

### FP32  (trained CEG)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-165273-647759` |
| 30 W | `ci-165440-648255` |
| 50 W | `ci-165308-647881` |

### INT8  (trained CEG)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-166324-650885` |
| 30 W | `ci-165455-648308` |
| 50 W | `ci-165479-648415` |

## Config 3

### FP16 (trained)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-167056-653468` |
| 30 W | `ci-166984-653129` |
| 50 W | `ci-167013-653291` |

### FP32 (trained)

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-167036-653377` |
| 30 W | `ci-166945-652963` |
| 50 W | `ci-167015-653294` |

### INT8 

| Power Mode | Experiment-ID |
|---|---|
| 15 W | `ci-166769-652327 ` |
| 30 W | `ci-166845-652617` |
| 50 W | `ci-166783-652365` |



- shared weights & individual layers
- 4bit variante (und 2,3,5,6,7), kleine modelle -> 0.78 accuracy
- conformer, andere blocks & convolutions, mlps
- Qonnx exportieren, testen mit jetson
- emb & cls mehr bits, dazwischen weniger