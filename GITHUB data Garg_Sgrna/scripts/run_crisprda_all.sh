#!/bin/bash
# Run the authors' saved CrisprDA weights on the authors' test split of 10 datasets and save predictions in the
# same layout as our runs, so compare_runs_v2.py can compare them:
#   runs/crisprda_plain/<ds>/test_pred.npy   (CrisprDA/initial/<ds>.h5)
#   runs/crisprda_auto/<ds>/test_pred.npy    (CrisprDA/automix+cnlc/<ds>.h5)
# Run from CrisprDA-master:   bash run_crisprda_all.sh 2>&1 | tee runs/crisprda_all_log.txt
DS="chari2015Train293T xu2015TrainHl60 doench2016_hg19 doench2016plx_hg19 hart2016-HelaLib2Avg hart2016-Rpe1Avg hart2016-Hct1162lib1Avg hart2016-HelaLib1Avg CRISPRON HT_Cas9"
for d in $DS; do
  for kind in plain auto; do
    if [ "$kind" = "plain" ]; then W="CrisprDA/initial/$d.h5"; else W="CrisprDA/automix+cnlc/$d.h5"; fi
    OUT="runs/crisprda_$kind/$d/test_pred.npy"
    if [ -f "$OUT" ]; then echo "skip $kind $d (done)"; continue; fi
    echo "=== $kind $d ==="
    python3 crisprda_predict.py "$W" "$OUT" "$d" 2>&1 | grep -E "BEST|saved|not|Could|did not|Error"
  done
done
echo "finished"
