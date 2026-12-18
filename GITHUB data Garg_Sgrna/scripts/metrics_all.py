"""
Pearson, Spearman, RMSE, MAE and R^2 for saved predictions (runs/<run>/<dataset>/test_pred.npy).
Our networks predict z-scored labels (training mean/std), so RMSE/MAE/R^2 are computed after mapping predictions
back to each dataset's own label scale (pred*sd + mu from the TRAINING labels). This is only valid for
predictions that are saved directly by a run; it is NOT valid for z-score averages ("both", stacking).
Also prints RMSE in z-units (comparable across datasets).

  python3 metrics_all.py runs/small_pretrain2 runs/small_base runs/small_multi
"""
import csv, os, sys
import numpy as np
from scipy.stats import pearsonr, spearmanr

data_dir = "data"
rows = []
for run in sys.argv[1:]:
    for ds in sorted(os.listdir(run)):
        pf = f"{run}/{ds}/test_pred.npy"
        if not os.path.exists(pf): continue
        ld = lambda sp: np.load(f"{data_dir}/{ds}_{sp}_y.npy", allow_pickle=True).astype(np.float64).ravel()
        ytr, yte, p = ld("train"), ld("test"), np.load(pf).astype(np.float64).ravel()
        if len(p) != len(yte): continue
        mu, sd = ytr.mean(), ytr.std()
        yh = p * sd + mu
        sse = ((yte - yh) ** 2).sum(); sst = ((yte - yte.mean()) ** 2).sum()
        rows.append(dict(run=os.path.basename(run), dataset=ds, spearman=spearmanr(p, yte)[0],
                         pearson=pearsonr(p, yte)[0], rmse=np.sqrt(sse / len(yte)), mae=np.abs(yte - yh).mean(),
                         r2=1 - sse / sst, rmse_z=np.sqrt((((yte - mu) / sd - p) ** 2).mean())))
out = "runs/metrics_all.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'run':18s}{'dataset':26s}{'SRCC':>7s}{'PCC':>7s}{'RMSE':>9s}{'MAE':>9s}{'R2':>8s}{'RMSEz':>7s}")
for r in rows:
    print(f"{r['run']:18s}{r['dataset']:26s}{r['spearman']:7.3f}{r['pearson']:7.3f}{r['rmse']:9.3f}"
          f"{r['mae']:9.3f}{r['r2']:8.3f}{r['rmse_z']:7.3f}")
print("saved", out)
