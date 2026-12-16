#!/usr/bin/env bash
# Sweep 4: Architektur-Varianten für L2-E96-H2 bei e8p8m6c8
# Ziel: e8p8m6c8 (77.39%) wieder über 78% top-1 bringen, ohne mehr Bits
# Referenzen (60 Epochen, shared weights, eigene Norms):
#   sweep1-L2-E96-H2                  (alles 8 bit) = 78.21%
#   sweep3-L2-E96-H2-e8p8m6c8         (mid 6 bit)   = 77.39%
#
# Alle Varianten: emb = pos = cls = 8 bit, mid = 6 bit (per Env-Var änderbar).
# Varianten werden nur über params.yaml gesteuert (kein Code-Change nötig):
#   model.configuration   Block-Folge pro Layer: original = (attention, mlp),
#                         conformer = (mlp, attention, conv, mlp) oder Liste
#   model.norm            batch-norm | layer-norm
#   model.norm_placement  pre-norm | post-norm
#   model.activation      relu | gelu | silu
#   model.dropout
#
# Gruppen:
#   seed - Baseline e8p8m6c8 mit anderen Seeds (wie groß ist das Rauschen?)
#   blk  - Conv-Block (Gulati et al. 2020) einfügen / Conformer
#   blk2 - zwei Conv-Blöcke (k=15) pro Layer, nicht in den Default-Gruppen:
#          SETS="blk2" bash scripts/sweep_arch.sh
#   norm - Layer-Norm statt Batch-Norm, Post-Norm statt Pre-Norm
#   act  - GELU statt ReLU
#   reg  - kein Dropout (Quantisierung regularisiert schon)
#
# Starten aus dem radioml Ordner:
#   cd radioml
#   bash scripts/sweep_arch.sh                     # alle Gruppen nur einreihen
#   SETS="blk seed" bash scripts/sweep_arch.sh     # nur bestimmte Gruppen
#   RUN=1 JOBS=2 bash scripts/sweep_arch.sh        # einreihen und direkt starten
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

TAG="${TAG:-sweep4}"
EPOCHS="${EPOCHS:-60}"
NL="${NL:-2}"
EMB="${EMB:-96}"
NH="${NH:-2}"
EXPDIM=$((4 * EMB))
# Bitbreiten (Default: e8p8m6c8)
E_BITS="${E_BITS:-8}"
P_BITS="${P_BITS:-8}"
M_BITS="${M_BITS:-6}"
C_BITS="${C_BITS:-8}"
BITS_NAME="e${E_BITS}p${P_BITS}m${M_BITS}c${C_BITS}"

read -r -a groups <<< "${SETS:-seed blk norm act reg}"

# Ein Experiment einreihen: queue <variant-name> [extra --set-param args...]
# Alle nicht genannten Parameter entsprechen der Baseline (original, batch-norm,
# pre-norm, relu, dropout 0.1, seed 12)
queue() {
  local variant=$1; shift
  local name="${TAG}-L${NL}-E${EMB}-H${NH}-${BITS_NAME}-${variant}"
  local extra=()
  for p in "$@"; do extra+=(--set-param "$p"); done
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
    --set-param model.configuration=original \
    --set-param model.norm=batch-norm \
    --set-param model.norm_placement=pre-norm \
    --set-param model.activation=relu \
    --set-param model.dropout=0.1 \
    --set-param model.embedding.bits="${E_BITS}" \
    --set-param model.positional.bits="${P_BITS}" \
    --set-param model.bits="${M_BITS}" \
    --set-param model.cls_bits="${C_BITS}" \
    --set-param train.epochs="${EPOCHS}" \
    "${extra[@]}" \
    > /dev/null
}

echo "Queueing experiments (TensorBoard: $TB_LOGDIR) ..."
for group in "${groups[@]}"; do
  echo "[${group}]"
  case "${group}" in
    seed)
      # Seed 12 = sweep3-...-e8p8m6c8 (77.39%), nicht nochmal
      queue seed13 seed=13
      queue seed14 seed=14 ;;
    blk)
      # Conv-Block nach der Attention: lokaler zeitlicher Kontext (k=7 bzw. 15
      # über die 64 Patches), ergänzt die globale Attention
      queue att-conv-mlp "model.configuration=[attention,conv,mlp]"
      queue att-conv15-mlp "model.configuration=[attention,{conv:{kernel_size:[1,15],padding:[0,7]}},mlp]"
      queue conv-att-mlp "model.configuration=[conv,attention,mlp]"
      # Voller Conformer (mlp, attention, conv, mlp): ~2x Parameter
      queue conformer model.configuration=conformer ;;
    blk2)
      # Zwei Conv-Blöcke (k=15) mit eigenen Gewichten. Bei 2 Layern mit
      # shared weights laufen damit 4 Conv-Schritte über die 64 Patches.
      # Referenz: att-conv15-mlp = 81.16%, conv-att-mlp = 81.01%
      c15="{conv:{kernel_size:[1,15],padding:[0,7]}}"
      # Conv vor UND nach der Attention (beide Einzelvarianten waren gut)
      queue conv15-att-conv15-mlp "model.configuration=[${c15},attention,${c15},mlp]"
      # Zwei Conv direkt hintereinander nach der Attention
      queue att-conv15-conv15-mlp "model.configuration=[attention,${c15},${c15},mlp]"
      # Conv nach Attention und nach MLP
      queue att-conv15-mlp-conv15 "model.configuration=[attention,${c15},mlp,${c15}]" ;;
    norm)
      queue layernorm model.norm=layer-norm
      queue postnorm model.norm_placement=post-norm ;;
    act)
      queue gelu model.activation=gelu ;;
    reg)
      queue dropout0 model.dropout=0.0 ;;
    *)
      echo "Unknown group '${group}' (expected: seed blk blk2 norm act reg)" >&2; exit 1 ;;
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
#     --keep 'Experiment|outputs/radioml/accuracy.yaml:top-[15]|radioml/params.yaml:(seed|model\.(configuration|norm|norm_placement|activation|dropout))$' \
#     --sort-by outputs/radioml/accuracy.yaml:top-1 --sort-order desc | grep -E "Experiment|---|sweep4"
