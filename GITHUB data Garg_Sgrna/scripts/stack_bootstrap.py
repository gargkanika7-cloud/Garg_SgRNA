"""
Fixed 50/50 stacking of our model with CrisprDA + paired bootstrap significance.
No tuning on the test set: weights are fixed at 0.5/0.5 on z-scored predictions.

  python3 stack_bootstrap.py A_pred.npy B_pred.npy [path/to/<dataset>_test_y.npy]
(third argument defaults to the CRISPRon test labels; "A - B" below is arg1 minus arg2)
"""
import sys
import numpy as np
from scipy.stats import spearmanr

ours = np.load(sys.argv[1]).ravel()
theirs = np.load(sys.argv[2]).ravel()
ypath = sys.argv[3] if len(sys.argv) > 3 else "data/CRISPRON_test_y.npy"
y = np.load(ypath, allow_pickle=True).astype(np.float32).ravel()
assert len(ours) == len(theirs) == len(y), (len(ours), len(theirs), len(y))

z = lambda a: (a - a.mean()) / a.std()
stack = 0.5 * z(ours) + 0.5 * z(theirs)
for name, p in [("A (arg1)", ours), ("B (arg2)", theirs), ("stack 50/50", stack)]:
    print(f"{name:26s} Spearman = {spearmanr(p, y)[0]:.4f}")

rng = np.random.RandomState(0)
B = 5000
idx = rng.randint(0, len(y), (B, len(y)))
def boot(a, b):
    d = np.array([spearmanr(a[i], y[i])[0] - spearmanr(b[i], y[i])[0] for i in idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return d.mean(), lo, hi, (d <= 0).mean()
for name, a, b in [("A - B", ours, theirs), ("stack - B", stack, theirs), ("stack - A", stack, ours)]:
    m, lo, hi, p = boot(a, b)
    print(f"{name:18s} diff={m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(diff<=0)={p:.3f}")
print("CI that excludes 0 = difference is unlikely to be test-set noise.")
