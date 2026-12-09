#!/usr/bin/env bash
# Sweep 1: Modell verkleinern bei 8 bit (num_layers, emb_dim, num_heads)
# Ziel: kleinstes Modell mit > 78% top-1 Accuracy
#
# Starten aus dem radioml Ordner:
#   cd radioml
#   bash scripts/sweep_small.sh            # nur einreihen
#   RUN=1 bash scripts/sweep_small.sh      # einreihen und direkt starten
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

TAG="sweep1"
EPOCHS=60
nls=(1 2)
embs=(32 48 64 96)
nhs=(1 2 4)

echo "Queueing experiments (TensorBoard: $TB_LOGDIR) ..."
for nl in "${nls[@]}"; do
  for emb in "${embs[@]}"; do
    expdim=$((4 * emb))
    for nh in "${nhs[@]}"; do
      if (( emb % nh != 0 )); then
        echo "Skipping emb=${emb} nh=${nh} (not divisible)"
        continue
      fi
      # Ziel-Stage eval: trainiert + evaluiert (Accuracy), kein Export
      dvc exp run --queue eval \
        -n "${TAG}-L${nl}-E${emb}-H${nh}" \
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
  done
done

dvc queue status

if [[ "${RUN:-0}" == "1" ]]; then
  # Mit RUN_VIA_SLURM=1 laufen die Jobs per srun, dann z.B. JOBS=4
  dvc queue start -j "${JOBS:-1}"
  echo "Läuft im Hintergrund. Fortschritt: dvc queue status / dvc queue logs <name>"
fi

# Auswertung danach:
#   dvc exp show --only-changed --sort-by outputs/radioml/accuracy.yaml:top-1 --sort-order desc
#   dvc exp show --only-changed --csv > sweep1.csv
