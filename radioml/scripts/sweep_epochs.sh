#!/usr/bin/env bash
# Sweep 2: vielversprechende Konfigurationen aus Sweep 1 mit mehr Epochen
# (in Sweep 1 sank der Validation-Loss nach 60 Epochen noch deutlich und die
# LR wurde höchstens einmal reduziert)
# Ziel: kleinstes Modell mit > 78% top-1 Accuracy
#
# Starten aus dem radioml Ordner:
#   cd radioml
#   bash scripts/sweep_epochs.sh            # nur einreihen
#   RUN=1 bash scripts/sweep_epochs.sh      # einreihen und direkt starten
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

TAG="sweep2"
EPOCHS="${EPOCHS:-150}"
# Konfigurationen "num_layers emb_dim num_heads", Top-1 aus Sweep 1 (60 Epochen)
# in Klammern. Bereits > 78%: L2-E96-H4 (78.9%), L2-E96-H2 (78.2%) -> hier nicht
# nochmal, nur die Kandidaten knapp darunter bzw. kleinere Modelle.
configs=(
  "2 64 4"   # 77.8%
  "2 64 2"   # 77.3%
  "2 96 1"   # 76.9%
  "1 96 4"   # 75.8%
  "2 64 1"   # 75.7%
  "1 64 4"   # 74.7%
  "2 48 2"   # 73.9%
  "2 48 4"   # 73.7%
)

echo "Queueing ${#configs[@]} experiments with ${EPOCHS} epochs (TensorBoard: $TB_LOGDIR) ..."
for cfg in "${configs[@]}"; do
  read -r nl emb nh <<< "$cfg"
  expdim=$((4 * emb))
  # Ziel-Stage eval: trainiert + evaluiert (Accuracy), kein Export
  dvc exp run --queue eval \
    -n "${TAG}-L${nl}-E${emb}-H${nh}-ep${EPOCHS}" \
    --set-param tag="${TAG}" \
    --set-param model.num_layers="${nl}" \
    --set-param model.emb_dim="${emb}" \
    --set-param model.expansion_dim="${expdim}" \
    --set-param model.num_heads="${nh}" \
    --set-param model.bits=8 \
    --set-param model.cls_bits=8 \
    --set-param model.embedding.bits=8 \
    --set-param model.positional.bits=8 \
    --set-param train.epochs="${EPOCHS}"
done

dvc queue status

if [[ "${RUN:-0}" == "1" ]]; then
  # Mit RUN_VIA_SLURM=1 laufen die Jobs per srun, dann z.B. JOBS=4
  dvc queue start -j "${JOBS:-1}"
  echo "Läuft im Hintergrund. Fortschritt: dvc queue status / dvc queue logs <name>"
fi

# Auswertung danach:
#   dvc exp show --no-pager --md --drop '.*' \
#     --keep 'Experiment|outputs/radioml/accuracy.yaml:top-[15]|radioml/params.yaml:(model\.(num_layers|emb_dim|num_heads)|train\.epochs)$' \
#     --sort-by outputs/radioml/accuracy.yaml:top-1 --sort-order desc | grep -E "Experiment|---|sweep"
