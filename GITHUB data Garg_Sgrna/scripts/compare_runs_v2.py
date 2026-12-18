"""
Compare two run folders (e.g. pretrain+finetune vs baseline) on every dataset they share,
with a paired bootstrap on the authors' test labels.

  python3 compare_runs.py runs/small_pretrain2 runs/small_base
"""
import os, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon

A, B = sys.argv[1], sys.argv[2]
data_dir = sys.argv[3] if len(sys.argv) > 3 else "data"
rng = np.random.RandomState(0)
names = sorted(d for d in os.listdir(A)
               if os.path.exists(f"{A}/{d}/test_pred.npy") and os.path.exists(f"{B}/{d}/test_pred.npy"))
print(f"A = {A}\nB = {B}\n")
print(f"{'dataset':26s}{'n':>6s}{'A':>8s}{'B':>8s}{'A-B':>8s}   95% CI of A-B        sig?")
diffs, boots = [], []
for d in names:
    a, b = np.load(f"{A}/{d}/test_pred.npy").ravel(), np.load(f"{B}/{d}/test_pred.npy").ravel()
    y = np.load(f"{data_dir}/{d}_test_y.npy", allow_pickle=True).astype(np.float32).ravel()
    assert len(a) == len(b) == len(y), (d, len(a), len(b), len(y))
    ra, rb = spearmanr(a, y)[0], spearmanr(b, y)[0]
    idx = rng.randint(0, len(y), (2000, len(y)))
    bd = np.array([spearmanr(a[i], y[i])[0] - spearmanr(b[i], y[i])[0] for i in idx])
    lo, hi = np.percentile(bd, [2.5, 97.5])
    sig = "YES (A better)" if lo > 0 else "YES (B better)" if hi < 0 else "no"
    diffs.append(ra - rb); boots.append(bd)
    print(f"{d:26s}{len(y):6d}{ra:8.4f}{rb:8.4f}{ra - rb:+8.4f}   [{lo:+.4f}, {hi:+.4f}]   {sig}")
diffs = np.array(diffs)
mb = np.mean(boots, axis=0)  # datasets resampled independently -> bootstrap of the mean difference
lo, hi = np.percentile(mb, [2.5, 97.5])
print(f"\nmean A-B 95% CI (test-sample bootstrap, datasets fixed): [{lo:+.4f}, {hi:+.4f}]")
print(f"mean A-B over {len(diffs)} datasets = {diffs.mean():+.4f} | A better on {(diffs > 0).sum()}/{len(diffs)}")
if len(diffs) >= 5 and (diffs != 0).any():
    print(f"Wilcoxon signed-rank p = {wilcoxon(diffs)[1]:.4f} (datasets are not all independent)")
print("Note: scores here are the 10-seed ENSEMBLE predictions of each run (test_pred.npy).")
