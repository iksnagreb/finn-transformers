#!/usr/bin/env bash
# Sweep 5: Bitbreiten weiter reduzieren für L2-E96-H2 mit Conv-Block (att-conv15-mlp)
# Ziel: möglichst wenige Bits, aber weiterhin > 78% top-1 Accuracy
# Referenzen (60 Epochen, shared weights, eigene Norms):
#   sweep1-L2-E96-H2                              (alles 8 bit, original)    = 78.21%
#   sweep3-L2-E96-H2-e8p8m6c8                     (mid 6 bit, original)      = 77.39%
#   sweep4-L2-E96-H2-e8p8m6c8-att-conv15-mlp      (mid 6 bit, Conv k=15)     = 81.16%
#
# Architektur fest wie sweep4 att-conv15-mlp:
#   configuration = [attention, conv (kernel [1,15], padding [0,7]), mlp]
#   batch-norm, pre-norm, relu, dropout 0.1, seed 12
#
# Bitbreiten-Parameter (alle steuern Gewichte UND Aktivierungen):
#   model.embedding.bits   Patch-Embedding (inkl. Quantisierung des Eingangssignals)
#   model.positional.bits  Positional Encoding (Ausgang = Eingang des ersten Blocks)
#   model.bits             alle Encoder-Blöcke (Attention, Conv, MLP, Norms)
#   model.cls_bits         Klassifikations-Layer (nur aktiv, wenn model.bits gesetzt)
#
# Gruppen:
#   mix  - Ränder 8 bit, Mitte B:         emb = pos = cls = 8, mid = B  (B aus MIX_BITS)
#   uni  - alles gleich:                  emb = pos = mid = cls = B     (B aus UNI_BITS)
#   abl  - Ablation bei mid=4: welcher Rand braucht die 8 bit? (emb vs. cls)
# (e8p8m6c8 fehlt absichtlich: das ist sweep4 att-conv15-mlp)
#
# Starten aus dem radioml Ordner:
#   cd radioml
#   bash scripts/sweep_conv_bits.sh                  # alle Gruppen nur einreihen
#   SETS="mix" bash scripts/sweep_conv_bits.sh       # nur eine Gruppe
#   MIX_BITS="4 3" bash scripts/sweep_conv_bits.sh   # nur bestimmte Bitbreiten
#   RUN=1 JOBS=2 bash scripts/sweep_conv_bits.sh     # einreihen und direkt starten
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

TAG="${TAG:-sweep5}"
EPOCHS="${EPOCHS:-60}"
NL="${NL:-2}"
EMB="${EMB:-96}"
NH="${NH:-2}"
EXPDIM=$((4 * EMB))
VARIANT="att-conv15-mlp"
CONFIGURATION="[attention,{conv:{kernel_size:[1,15],padding:[0,7]}},mlp]"

read -r -a mix_bits <<< "${MIX_BITS:-5 4 3}"
read -r -a uni_bits <<< "${UNI_BITS:-6 5 4}"
read -r -a groups <<< "${SETS:-mix uni abl}"

# Ein Experiment einreihen: queue <emb_bits> <pos_bits> <mid_bits> <cls_bits>
# Alle Parameter explizit gesetzt, damit das Ergebnis nicht vom aktuellen
# Stand der params.yaml abhängt
queue() {
  local e=$1 p=$2 m=$3 c=$4
  local name="${TAG}-L${NL}-E${EMB}-H${NH}-e${e}p${p}m${m}c${c}-${VARIANT}"
  echo "  ${name}"
  # Ziel-Stage eval: trainiert + evaluiert (Accuracy), kein Export
  dvc exp run --queue eval \
    -n "${name}" \
    --set-param tag="${TAG}" \
    --set-param seed=12 \
    --set-param model.num_layers="${NL}" \
    --set-param model.emb_dim="${EMB}" \
    --set-param model.expansion_dim="${EXPDIM}" \
    --set-param model.num_heads="${NH}" \
    --set-param model.share_weights=true \
    --set-param model.share_norm=false \
    --set-param "model.configuration=${CONFIGURATION}" \
    --set-param model.norm=batch-norm \
    --set-param model.norm_placement=pre-norm \
    --set-param model.activation=relu \
    --set-param model.dropout=0.1 \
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
    mix)
      for b in "${mix_bits[@]}"; do queue 8 8 "$b" 8; done ;;
    uni)
      for b in "${uni_bits[@]}"; do queue "$b" "$b" "$b" "$b"; done ;;
    abl)
      # Bei mid=4: reicht 4 bit für cls oder für emb/pos?
      queue 8 8 4 4
      queue 4 4 4 8 ;;
    *)
      echo "Unknown group '${group}' (expected: mix uni abl)" >&2; exit 1 ;;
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
#     --keep 'Experiment|outputs/radioml/accuracy.yaml:top-[15]|radioml/params.yaml:model\.(embedding\.bits|positional\.bits|bits|cls_bits)$' \
#     --sort-by outputs/radioml/accuracy.yaml:top-1 --sort-order desc | grep -E "Experiment|---|sweep5|att-conv15-mlp"
