"""
Variability caused by the pretraining seed. Give 2+ run folders that differ only in --pre_seed:
  python3 pre_seed_summary.py runs/small_pretrain_h3 runs/small_pretrain_h3_s1 runs/small_pretrain_h3_s2
Prints, per dataset, the ensemble SRCC of every run, mean, SD across pretraining seeds, and the SRCC of the
average of all runs' ensemble predictions (z-scored), i.e. an ensemble over pretraining seeds too.
"""
import os, sys
import numpy as np
from scipy.stats import spearmanr, zscore

runs = sys.argv[1:]
assert len(runs) >= 2, "give at least two run folders"
names = sorted(d for d in os.listdir(runs[0]) if all(os.path.exists(f"{r}/{d}/test_pred.npy") for r in runs))
print(f"{'dataset':26s}" + "".join(f"{os.path.basename(r)[-12:]:>13s}" for r in runs) + f"{'mean':>8s}{'SD':>8s}{'avg-pred':>10s}")
M, SD, AV = [], [], []
for d in names:
    y = np.load(f"data/{d}_test_y.npy", allow_pickle=True).astype(np.float32).ravel()
    P = [np.load(f"{r}/{d}/test_pred.npy").ravel() for r in runs]
    sc = [spearmanr(p, y)[0] for p in P]
    av = spearmanr(np.mean([zscore(p) for p in P], 0), y)[0]
    M.append(np.mean(sc)); SD.append(np.std(sc, ddof=1)); AV.append(av)
    print(f"{d:26s}" + "".join(f"{v:13.4f}" for v in sc) + f"{M[-1]:8.4f}{SD[-1]:8.4f}{av:10.4f}")
print(f"\nmean over {len(names)} datasets: mean-of-runs {np.mean(M):.4f} | avg SD across pretraining seeds {np.mean(SD):.4f} | avg-pred {np.mean(AV):.4f}")
