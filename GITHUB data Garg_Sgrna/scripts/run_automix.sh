#!/bin/bash
# CrisprDA Automix ensemble (3 models A/B/C) on CRISPRON and HT_Cas9: predictions of each model, then their
# average (z-scored) in runs/crisprda_automix/<ds>/test_pred.npy.   Run from CrisprDA-master:
#   bash run_automix.sh 2>&1 | tee runs/automix_log.txt
E=new_test/CrisprDA/AutoMix_ensemble
for X in A B C; do
  python3 crisprda_predict.py "$E/CRISPRon/CRISPRON$X.h5" "runs/automix_$X/CRISPRON/test_pred.npy" CRISPRON 2>&1 | grep -E "BEST|saved|not|Could|did not|Error"
  python3 crisprda_predict.py "$E/HT_Cas9/HT_Cas9$X.h5" "runs/automix_$X/HT_Cas9/test_pred.npy" HT_Cas9 2>&1 | grep -E "BEST|saved|not|Could|did not|Error"
done
python3 make_avg_run.py runs/crisprda_automix runs/automix_A runs/automix_B runs/automix_C
echo "check: A column below must be our run; B column (crisprda_automix) should be about 0.7903 (CRISPRON) and 0.7443 (HT_Cas9)"
python3 compare_runs_v2.py runs/small_pre3avg runs/crisprda_automix
