"""
Classical baselines on the authors' fixed splits: Random Forest, gradient boosting (scikit-learn
HistGradientBoosting; XGBoost is not required) and SVR, on the same features as our network
(one-hot + hand-crafted + dinucleotide, 454 values). Hyper-parameters are fixed (RF, GB) or chosen by 3-fold
CV on the TRAINING part only (SVR). The test part is used once. Predictions are saved for bootstrap tests.

  python3 classical_baselines.py                      # 8 small datasets + CRISPRON + HT_Cas9
  python3 classical_baselines.py --datasets xu2015TrainHl60 --seeds 0 1 2
"""
import argparse, csv, os, time
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

DEFAULT = ["chari2015Train293T", "xu2015TrainHl60", "doench2016_hg19", "doench2016plx_hg19",
           "hart2016-HelaLib2Avg", "hart2016-Rpe1Avg", "hart2016-Hct1162lib1Avg", "hart2016-HelaLib1Avg",
           "CRISPRON", "HT_Cas9"]
NT = {"A": 0, "C": 1, "G": 2, "T": 3}


def features(seqs):
    n, L = len(seqs), len(seqs[0])
    idx = np.zeros((n, L), dtype=np.int64)
    for i, s in enumerate(seqs):
        idx[i] = [NT.get(c, 0) for c in s.upper().replace("U", "T")]
    onehot = np.eye(4, dtype=np.float32)[idx].reshape(n, -1)
    g = [s[:20].upper() for s in seqs]
    hand = []
    for q in g:
        gc = sum(c in "GC" for c in q)
        hand.append([gc / 20, (4 * gc + 2 * (20 - gc)) / 100, sum(c in "GC" for c in q[-10:]) / 10]
                    + [q.count(c) / 20 for c in "ACGT"] + [float("TTTT" in q), float("GGGG" in q), float(q[-1] == "G")])
    pair = idx[:, :-1] * 4 + idx[:, 1:]
    dn = np.zeros((n, L - 1, 16), dtype=np.float32)
    np.put_along_axis(dn, pair[:, :, None], 1.0, axis=2)
    return np.hstack([onehot, np.array(hand, dtype=np.float32), dn.reshape(n, -1)])


ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data")
ap.add_argument("--out", default="runs/classical")
ap.add_argument("--datasets", nargs="*", default=DEFAULT)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rows = []
for ds in args.datasets:
    ld = lambda sp, k: np.load(f"{args.data_dir}/{ds}_{sp}_{k}.npy", allow_pickle=True)
    Xtr, Xte = features([str(t) for t in ld("train", "X")]), features([str(t) for t in ld("test", "X")])
    ytr, yte = ld("train", "y").astype(np.float32).ravel(), ld("test", "y").astype(np.float32).ravel()
    os.makedirs(f"{args.out}/{ds}", exist_ok=True)
    sc = StandardScaler().fit(Xtr)
    sd = sc.scale_.copy(); sd[sd < 1e-3] = 1.0
    Ztr, Zte = np.clip((Xtr - sc.mean_) / sd, -10, 10), np.clip((Xte - sc.mean_) / sd, -10, 10)
    print(f"\n=== {ds}: n_train={len(ytr)} n_test={len(yte)} features={Xtr.shape[1]} ===", flush=True)
    runs = {
        "RF": lambda s: RandomForestRegressor(n_estimators=300, max_features=0.33, n_jobs=-1, random_state=s).fit(Xtr, ytr).predict(Xte),
        "GB": lambda s: HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, early_stopping=True,
                                                      validation_fraction=0.1, n_iter_no_change=20,
                                                      random_state=s).fit(Xtr, ytr).predict(Xte),
    }
    for name, fn in runs.items():
        t0 = time.time(); P = [fn(s) for s in args.seeds]
        sp = [spearmanr(p, yte)[0] for p in P]
        np.save(f"{args.out}/{ds}/{name}_test_pred.npy", np.mean(P, 0))
        rows.append(dict(dataset=ds, model=name, spearman_mean=np.mean(sp), spearman_sd=np.std(sp),
                         pearson=pearsonr(np.mean(P, 0), yte)[0], n_seeds=len(sp)))
        print(f"{name}: SRCC {np.mean(sp):.4f} +/- {np.std(sp):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    t0 = time.time()
    gs = GridSearchCV(SVR(kernel="rbf", gamma="scale"), {"C": [0.3, 1, 3, 10]}, cv=3, n_jobs=-1).fit(Ztr, ytr)
    p = gs.predict(Zte); np.save(f"{args.out}/{ds}/SVR_test_pred.npy", p)
    rows.append(dict(dataset=ds, model="SVR", spearman_mean=spearmanr(p, yte)[0], spearman_sd=0.0,
                     pearson=pearsonr(p, yte)[0], n_seeds=1))
    print(f"SVR (C={gs.best_params_['C']}, chosen by 3-fold CV on train): SRCC {rows[-1]['spearman_mean']:.4f} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

path = f"{args.out}/results.csv"
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("\nsaved", path)
for m in ["RF", "GB", "SVR"]:
    v = [r["spearman_mean"] for r in rows if r["model"] == m]
    print(f"{m}: mean SRCC over {len(v)} datasets = {np.mean(v):.4f}")
