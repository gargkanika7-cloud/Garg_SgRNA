"""
Is the TSK (neuro-fuzzy) part interpretable AND useful on its own?  (stand-alone analysis, small & fast, CPU)

A TSK model that sees ONLY four human-readable inputs of the guide
    guideGC, seedGC (PAM-proximal 10 nt), distalGC (first 10 nt), G at the PAM-proximal position (nt 20)
is trained on the authors' training split and tested once on the authors' test split.
It is compared with a linear model and gradient boosting on the same four inputs, so we can see whether the
fuzzy rules lose anything against a black box that sees the same information.
Then the learned rules are printed in words, with partial-dependence curves, so they can be checked against
known biology. Nothing here is claimed in advance: the output decides what the paper may say.

  python3 fuzzy_interpret.py                       # CRISPRON
  python3 fuzzy_interpret.py --ds HT_Cas9 --rules 4 8 16 --seeds 0 1 2 3 4
"""
import argparse, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data")
ap.add_argument("--ds", default="CRISPRON")
ap.add_argument("--rules", type=int, nargs="+", default=[4, 8, 16])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--lr", type=float, default=0.02)
args = ap.parse_args()
NAMES = ["guideGC", "seedGC", "distalGC", "G@nt20"]


def load(sp):
    X = [str(s).upper().replace("U", "T") for s in np.load(f"{args.data_dir}/{args.ds}_{sp}_X.npy", allow_pickle=True)]
    y = np.load(f"{args.data_dir}/{args.ds}_{sp}_y.npy", allow_pickle=True).astype(np.float32).ravel()
    assert len(X[0]) == 23, f"expected 23-mers, got {len(X[0])}"
    gc = lambda q: sum(c in "GC" for c in q) / len(q)
    Z = np.array([[gc(s[:20]), gc(s[10:20]), gc(s[:10]), float(s[19] == "G")] for s in X], dtype=np.float32)
    return Z, y


Ztr, ytr = load("train"); Zte, yte = load("test")
mu, sd = ytr.mean(), ytr.std()
ztr = (ytr - mu) / sd
print(f"{args.ds}: n_train={len(ytr)} n_test={len(yte)} | inputs: {NAMES}")
print("single-input Spearman with efficiency on TEST (descriptive only): " +
      ", ".join(f"{n} {spearmanr(Zte[:, i], yte)[0]:+.3f}" for i, n in enumerate(NAMES)))


class TSK(nn.Module):
    def __init__(self, rules, n_in=4):
        super().__init__()
        self.R, self.n_in = rules, n_in
        self.centers = nn.Parameter(torch.tensor([0.2, 0.5, 0.8]).repeat(n_in, 1))
        self.log_sigma = nn.Parameter(torch.full((n_in, 3), math.log(0.15)))
        self.rule_logits = nn.Parameter(torch.randn(rules, n_in, 3) * 0.5)
        self.cons = nn.Linear(n_in, rules)

    def firing(self, z):
        mu_ = torch.exp(-0.5 * ((z[:, :, None] - self.centers) / self.log_sigma.exp()) ** 2)
        m = torch.einsum("bik,rik->bri", mu_, F.softmax(self.rule_logits, -1))
        return F.softmax(torch.log(m + 1e-6).sum(-1), 1)

    def forward(self, z):
        return (self.firing(z) * self.cons(z)).sum(1)


def fit_tsk(rules, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    idx = np.random.RandomState(seed).permutation(len(ztr)); nv = len(idx) // 10
    va, tr = idx[:nv], idx[nv:]
    X, Y = torch.tensor(Ztr), torch.tensor(ztr)
    m = TSK(rules); opt = torch.optim.Adam(m.parameters(), lr=args.lr)
    best, best_state, bad = -9, None, 0
    for ep in range(args.epochs):
        m.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 256):
            b = torch.tensor(tr)[perm[i:i + 256]]
            opt.zero_grad(); F.mse_loss(m(X[b]), Y[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = spearmanr(m(X[va]).numpy(), ztr[va])[0]
        if v > best: best, bad, best_state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 30: break
    m.load_state_dict(best_state); m.eval()
    return m, best


def rules_text(m, Z, top=6):
    with torch.no_grad():
        wn = m.firing(torch.tensor(Z)).mean(0).numpy()
        sel = F.softmax(m.rule_logits, -1).argmax(-1).numpy()
        c = m.centers.detach().numpy(); rank = c.argsort(-1).argsort(-1)
        W, b = m.cons.weight.detach().numpy(), m.cons.bias.detach().numpy()
    lv = ["low", "mid", "high"]; out = []
    for r in np.argsort(-wn)[:top]:
        cond = " AND ".join(f"{NAMES[i]} {lv[rank[i, sel[r, i]]]}({c[i, sel[r, i]]:.2f})" for i in range(4))
        eff = " ".join(f"{W[r, i]:+.2f}*{NAMES[i]}" for i in range(4))
        out.append(f"  rule {r:2d} (avg firing {wn[r]:.2f}): IF {cond}\n           THEN z-score = {b[r]:+.2f} {eff}")
    return "\n".join(out)


def pdp(predict, i, grid):
    base = Ztr.mean(0, keepdims=True).repeat(len(grid), 0)
    base[:, i] = grid
    return predict(base)


# ---------------- reference models on the same 4 inputs ----------------
lin = Ridge(alpha=1.0).fit(Ztr, ztr); p_lin = lin.predict(Zte)
gb = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=0).fit(Ztr, ztr); p_gb = gb.predict(Zte)
print(f"\nSame 4 inputs, TEST Spearman:  linear {spearmanr(p_lin, yte)[0]:.4f} | gradient boosting {spearmanr(p_gb, yte)[0]:.4f}")

# ---------------- TSK with several rule counts ----------------
summary, best_rules = [], None
for R in args.rules:
    sc, vs, ms = [], [], []
    for s in args.seeds:
        m, v = fit_tsk(R, s)
        with torch.no_grad(): p = m(torch.tensor(Zte)).numpy()
        sc.append(spearmanr(p, yte)[0]); vs.append(v); ms.append(m)
    summary.append((R, np.mean(vs), np.mean(sc), np.std(sc), ms[int(np.argmax(vs))]))
    print(f"TSK rules={R:2d}: val {np.mean(vs):.4f} | TEST Spearman {np.mean(sc):.4f} +/- {np.std(sc):.4f} ({len(sc)} seeds)")
Rb, _, tm, ts, mb = max(summary, key=lambda t: t[1])   # choose rule count by VALIDATION only
print(f"\nrule count chosen on validation: {Rb} (TEST {tm:.4f} +/- {ts:.4f})")
print("Reminder: the full CNN-Transformer reaches about 0.78-0.80 on CRISPRON; these four inputs cannot reach that, "
      "so the TSK here is an explanation of a simple summary, not a replacement.")

print("\nLearned rules (best-validation seed), strongest by average firing:")
print(rules_text(mb, Zte))

print("\nPartial dependence (predicted z-score, other inputs at their training mean):")
for i, n in enumerate(NAMES):
    grid = np.linspace(0, 1, 6) if i < 3 else np.array([0.0, 1.0])
    with torch.no_grad(): pt = pdp(lambda B: mb(torch.tensor(B)).numpy(), i, grid)
    pg = pdp(gb.predict, i, grid)
    print(f"  {n:9s} x = " + " ".join(f"{g:.1f}" for g in grid))
    print(f"            TSK  : " + " ".join(f"{v:+.2f}" for v in pt))
    print(f"            GBoost: " + " ".join(f"{v:+.2f}" for v in pg))
print("\nRead the curves against known biology only after looking at them (e.g. whether activity peaks at moderate GC "
      "and whether a G next to the PAM changes it). If TSK and GBoost curves disagree, the rules are not a faithful summary.")
