#!/usr/bin/env bash
# Score every surviving rooftop checkpoint on the reviewed hand-label sets. Run inside run_docker.sh (GPU appears as cuda:0).
set -e
python -c "import torch; print('Device cuda available:', torch.cuda.is_available())"
M=data/hand_r12b2/review_v2/models_v2.csv
O=diagnostics/hand_labels/review_v2
for s in best all; do
  python scripts/score_models_hand.py --index data/hand_r12b2/review_v2/index_v2_$s.csv --models $M --out $O/models_v2_$s.json --gpu 0
done
python scripts/score_models_hand.py --index data/hand_r12b2/index.csv --models $M --out $O/models_old152.json --gpu 0
