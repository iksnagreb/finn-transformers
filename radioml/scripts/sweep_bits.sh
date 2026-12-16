#!/usr/bin/env bash
# Sweep 3: Bitbreiten reduzieren für L2-E96-H2 (shared weights, eigene Norms)
# Ziel: möglichst wenige Bits, aber weiterhin > 78% top-1 Accuracy
# Referenz (8 bit überall, 60 Epochen): sweep1-L2-E96-H2 = 78.21%
#
# Bitbreiten-Parameter (alle steuern Gewichte UND Aktivierungen):
#   model.embedding.bits   Patch-Embedding (inkl. Quantisierung des Eingangssignals)
#   model.positional.bits  Positional Encoding (Ausgang = Eingang des ersten Blocks)
#   model.bits             alle Encoder-Blöcke (Attention inkl. Softmax, MLP, Norms)
#   model.cls_bits         Klassifikations-Layer (nur aktiv, wenn model.bits gesetzt)
#
# Gruppen:
#   uni  - alles gleich:                  emb = pos = mid = cls = B
#   mix  - Ränder 8 bit, Mitte B:         emb = pos = cls = 8, mid = B
#   abl  - Ablation bei mid=4: welcher Rand braucht die 8 bit? (emb vs. cls)
#
# Starten aus dem radioml Ordner:
#   cd radioml
#   bash scripts/sweep_bits.sh                     # alle Gruppen nur einreihen
#   SETS="mix" bash scripts/sweep_bits.sh        # nur eine Gruppe
#   BITS="4 3" bash scripts/sweep_bits.sh          # nur bestimmte Bitbreiten
#   RUN=1 JOBS=2 bash scripts/sweep_bits.sh        # einreihen und direkt starten
#
# TensorBoard (in zweitem Terminal, aus dem Repo-Root):
#   tensorboard --logdir outputs/radioml/tensorboard
set -euo pipefail

# Absoluter Pfad zum Repo-Root, damit TensorBoard-Logs aus den temporären
# DVC-Queue-Workspaces (.dvc/tmp/exps/...) nicht verloren gehen
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export TB_LOGDIR="${TB_LOGDIR:-$REPO_ROOT/outputs/radioml/tensorboard}"
mkdir -p "$TB_LOGDIR"

# Datensatz (per Env-Var überschreibbar, z.B. auf dem Cluster)
export RADIOML_PATH="${RADIOML_PATH:-/home/hanna/git/radioml-transformer/data/GOLD_XYZ_OSC.0001_1024.hdf5}"
export RADIOML_PATH_NPZ="${RADIOML_PATH_NPZ:-/home/hanna/git/radioml-transformer/data/GOLD_XYZ_OSC.0001_1024.npz}"

export LC_ALL="en_US.UTF-8"
export LANG="en_US.UTF-8"

TAG="${TAG:-sweep3}"
# 60 Epochen = vergleichbar mit der 8-bit Referenz aus Sweep 1
EPOCHS="${EPOCHS:-60}"
# Modell: L2-E96-H2, shared weights (war besser als individuelle Layer)
NL="${NL:-2}"
EMB="${EMB:-96}"
NH="${NH:-2}"
SHARE_WEIGHTS="${SHARE_WEIGHTS:-true}"
SHARE_NORM="${SHARE_NORM:-false}"
EXPDIM=$((4 * EMB))

# Bitbreiten für den Mittelteil (8 = Referenz aus Sweep 1, daher nicht dabei)
read -r -a bits_list <<< "${BITS:-7 6 5 4 3 2}"
read -r -a groups <<< "${SETS:-uni mix abl}"

# Ein Experiment einreihen: queue <emb_bits> <pos_bits> <mid_bits> <cls_bits>
queue() {
  local e=$1 p=$2 m=$3 c=$4
  local name="${TAG}-L${NL}-E${EMB}-H${NH}-e${e}p${p}m${m}c${c}"
  echo "  ${name}"
  # Ziel-Stage eval: trainiert + evaluiert (Accuracy), kein Export
  dvc exp run --queue eval \
    -n "${name}" \
    --set-param tag="${TAG}" \
    --set-param model.num_layers="${NL}" \
    --set-param model.emb_dim="${EMB}" \
    --set-param model.expansion_dim="${EXPDIM}" \
    --set-param model.num_heads="${NH}" \
    --set-param model.share_weights="${SHARE_WEIGHTS}" \
    --set-param model.share_norm="${SHARE_NORM}" \
    --set-param model.embedding.bits="${e}" \
    --set-param model.positional.bits="${p}" \
    --set-param model.bits="${m}" \
    --set-param model.cls_bits="${c}" \
    --set-param train.epochs="${EPOCHS}" \
    > /dev/null
}

echo "Queueing experiments (TensorBoard: $TB_LOGDIR) ..."
for group in "${groups[@]}"; do
  echo "[${group}]"
  case "${group}" in
    uni)
      for b in "${bits_list[@]}"; do queue "$b" "$b" "$b" "$b"; done ;;
    mix)
      for b in "${bits_list[@]}"; do queue 8 8 "$b" 8; done ;;
    abl)
      # Nur emb (+pos) hoch bzw. nur cls hoch, Mitte 4 bit
      queue 8 8 4 4
      queue 4 4 4 8 ;;
    *)
      echo "Unknown group '${group}' (expected: uni mix abl)" >&2; exit 1 ;;
  esac
done

dvc queue status

if [[ "${RUN:-0}" == "1" ]]; then
  # Mit RUN_VIA_SLURM=1 laufen die Jobs per srun, dann z.B. JOBS=4
  dvc queue start -j "${JOBS:-1}"
  echo "Läuft im Hintergrund. Fortschritt: dvc queue status / dvc queue logs <name>"
fi

# Auswertung danach:
#   dvc exp show --no-pager --md --drop '.*' \
#     --keep 'Experiment|outputs/radioml/accuracy.yaml:top-[15]|radioml/params.yaml:model\.(bits|cls_bits|embedding\.bits|positional\.bits)$' \
#     --sort-by outputs/radioml/accuracy.yaml:top-1 --sort-order desc | grep -E "Experiment|---|sweep3"
