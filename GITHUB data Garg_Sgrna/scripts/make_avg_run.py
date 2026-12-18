"""
Average the ensemble predictions of several run folders (e.g. different pretraining seeds) into a new run folder
that compare_runs_v2.py can read. Predictions are z-scored per dataset before averaging.

  python3 make_avg_run.py runs/small_pre3avg runs/small_pretrain_h3 runs/small_pretrain_h3_s1 runs/small_pretrain_h3_s2
  python3 compare_runs_v2.py runs/small_pre3avg runs/small_base
"""
import os, sys
import numpy as np
from scipy.stats import zscore

out, runs = sys.argv[1], sys.argv[2:]
assert len(runs) >= 2, "give an output folder and at least two run folders"
names = sorted(d for d in os.listdir(runs[0]) if all(os.path.exists(f"{r}/{d}/test_pred.npy") for r in runs))
for d in names:
    P = [np.load(f"{r}/{d}/test_pred.npy").ravel() for r in runs]
    assert len({len(p) for p in P}) == 1, d
    os.makedirs(f"{out}/{d}", exist_ok=True)
    np.save(f"{out}/{d}/test_pred.npy", np.mean([zscore(p) for p in P], 0))
print(f"wrote {len(names)} datasets to {out} (average of {len(runs)} runs)")
