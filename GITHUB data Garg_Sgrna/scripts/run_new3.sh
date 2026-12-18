#!/bin/bash
# Confirmation on three datasets never used during development: xCas, SniperCas, HypaCas9.
# Their test guides were already removed from the WT pretraining set (all 16 non-WT test sets are excluded),
# so the existing checkpoints are reused. Run ONCE; whatever comes out goes into the paper.
# Run from CrisprDA-master:   bash run_new3.sh 2>&1 | tee runs/new3_log.txt
N3="xCas SniperCas HypaCas9"
mkdir -p runs
# 1) CrisprDA plain / auto (authors' weights)
for d in $N3; do
  for kind in plain auto; do
    if [ "$kind" = "plain" ]; then W="CrisprDA/initial/$d.h5"; else W="CrisprDA/automix+cnlc/$d.h5"; fi
    OUT="runs/crisprda_$kind/$d/test_pred.npy"
    if [ -f "$OUT" ]; then echo "skip $kind $d (done)"; continue; fi
    echo "=== CrisprDA $kind $d ==="
    python3 crisprda_predict.py "$W" "$OUT" "$d" 2>&1 | grep -E "BEST|saved|not|Could|did not|Error"
  done
done
# 2) our network from scratch (fixed-feature baseline), 10 seeds
python3 run_all_v3.py --only $N3 --out runs/new3_scratch
# 3) our network after WT pretraining (existing checkpoints), three pretraining seeds x 10 fine-tune seeds
for s in 0 1 2; do
  python3 run_all_v3.py --only $N3 --pretrain WT --hamming 3 --pre_seed $s --out runs/new3_pre$s
done
python3 make_avg_run.py runs/new3_pre3avg runs/new3_pre0 runs/new3_pre1 runs/new3_pre2
echo "=== pretrained 3-seed average vs CrisprDA auto ==="
python3 compare_runs_v2.py runs/new3_pre3avg runs/crisprda_auto
echo "=== pretrained 3-seed average vs scratch ==="
python3 compare_runs_v2.py runs/new3_pre3avg runs/new3_scratch
echo "=== scratch vs CrisprDA auto ==="
python3 compare_runs_v2.py runs/new3_scratch runs/crisprda_auto
echo "finished"
