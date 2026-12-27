#!/bin/bash
# Prépare CAMUS, entraîne les 15 réseaux, évalue, archive. Un réseau déjà entraîné n'est pas refait.
cd "$(dirname "$0")"; set -o pipefail
nvidia-smi -L || { echo "pas de carte graphique"; exit 1; }
git rev-parse HEAD; date +%H:%M
pip install -q segmentation-models-pytorch nibabel huggingface_hub
for i in 1 2 3; do
  [ -f donnees/index.json ] && break
  HF_HUB_DISABLE_PROGRESS_BARS=1 python src/preparer.py --brut brut --sortie donnees 2>&1 | tail -3 || sleep 60
done
[ -f donnees/index.json ] || { echo "préparation impossible"; exit 1; }
python src/entrainer.py --donnees donnees --sortie predictions || { echo "entraînement interrompu"; exit 1; }
[ "$(ls predictions/g?_p?.npz | wc -l)" = 15 ] || { echo "incomplet"; exit 1; }
python src/evaluer.py --sortie results_colab | head -48
tar czf /content/echo.tgz predictions results_colab && ls -l /content/echo.tgz && sha256sum /content/echo.tgz
date +%H:%M
