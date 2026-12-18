"""
TSK-GRNA: multi-scale CNN + Transformer + handcrafted features + optional neuro-fuzzy (TSK) layer
(--fuzzy), MSE/pairwise-rank loss, holdout / 5-fold CV, seed ensembling.
Without --fuzzy this is exactly the baseline model used before.

Step 1 (CRISPRon, 23,902 guides, npy files):
  python grna_model.py --x_npy X_crispron.npy --y_npy y_crispron.npy --out runs/crispron

Step 2 (zero-shot / fine-tune on another dataset with the saved fold models):
  python grna_model.py --mode transfer --data crispron.csv --test_csv deephf.csv \
      --seq_col seq --y_col eff --out runs/crispron

Input CSV: one column with the 30-mer context (4 nt up + 20 nt guide + 3 PAM + 3 nt down),
one column with efficiency. Edit column names with --seq_col / --y_col.
"""
import argparse, copy, math, os, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

NT = {"A": 0, "C": 1, "G": 2, "T": 3}
if torch.cuda.is_available():
    dev = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    dev = torch.device("mps")
else:
    dev = torch.device("cpu")


# ---------------- data ----------------
def onehot(seqs, L):
    X = np.zeros((len(seqs), L, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s.upper().replace("U", "T")[:L]):
            if c in NT:
                X[i, j, NT[c]] = 1
    return X


def hand_feats(seqs, g0=4, g1=24):
    """Guide = positions g0:g1 of the 30-mer. Simple biophysical-style features."""
    out = []
    for s in seqs:
        s = s.upper().replace("U", "T")
        g = s[g0:g1]
        gc = sum(c in "GC" for c in g)
        seed = g[-10:]
        f = [gc / len(g), (4 * gc + 2 * (len(g) - gc)) / 100,
             sum(c in "GC" for c in seed) / 10]
        f += [g.count(n) / len(g) for n in "ACGT"]
        f += [float("TTTT" in g), float("GGGG" in g), float(g[-1] == "G")]
        out.append(f)
    return np.array(out, dtype=np.float32)


def rnafold_feat(seqs, g0=4, g1=24):
    """Optional: guide MFE with ViennaRNA (pip install ViennaRNA). Returns None if missing."""
    try:
        import RNA
    except ImportError:
        return None
    return np.array([[RNA.fold(s[g0:g1].upper().replace("T", "U"))[1] / 10] for s in seqs],
                    dtype=np.float32)


class DS(torch.utils.data.Dataset):
    def __init__(s, X, H, y, d):
        s.X, s.H, s.y, s.d = map(torch.tensor, (X, H, y, d))

    def __len__(s): return len(s.y)
    def __getitem__(s, i): return s.X[i], s.H[i], s.y[i], s.d[i]


# ---------------- model ----------------
class FuzzyTSK(nn.Module):
    """Neuro-fuzzy (Takagi-Sugeno-Kang) layer on 4 interpretable sequence inputs in [0,1]:
    guide GC, seed GC (PAM-proximal 10 nt), distal GC (first 10 nt), G at the PAM-proximal position.
    Each input has 3 learnable Gaussian membership functions (low/mid/high). Each of R rules softly
    picks one membership function per input; firing = product t-norm, normalised over rules.
    Consequents are first-order TSK (linear in the 4 inputs). Output = [normalised firings, TSK output]."""
    NAMES = ["guideGC", "seedGC", "distalGC", "G@PAM-proximal"]

    def __init__(self, g0, g1, gc_ch, rules=16):
        super().__init__()
        self.g0, self.g1, self.gc_ch, self.R, self.n_in = g0, g1, tuple(gc_ch), rules, 4
        self.centers = nn.Parameter(torch.tensor([0.2, 0.5, 0.8]).repeat(self.n_in, 1))
        self.log_sigma = nn.Parameter(torch.full((self.n_in, 3), math.log(0.15)))
        self.rule_logits = nn.Parameter(torch.randn(rules, self.n_in, 3) * 0.5)
        self.cons = nn.Linear(self.n_in, rules)

    def inputs(self, x):
        g = x[:, self.g0:self.g1, :]
        gc = g[:, :, list(self.gc_ch)].sum(-1)
        return torch.stack([gc.mean(1), gc[:, -10:].mean(1), gc[:, :10].mean(1),
                            x[:, self.g1 - 1, 2]], 1)  # channel 2 = G in both encodings

    def firing(self, x):
        z = self.inputs(x)
        mu = torch.exp(-0.5 * ((z[:, :, None] - self.centers) / self.log_sigma.exp()) ** 2)  # (B,4,3)
        sel = F.softmax(self.rule_logits, -1)                                                  # (R,4,3)
        m = torch.einsum("bik,rik->bri", mu, sel)                                              # (B,R,4)
        return z, F.softmax(torch.log(m + 1e-6).sum(-1), 1)                                    # (B,R)

    def forward(self, x):
        z, wn = self.firing(x)
        y = (wn * self.cons(z)).sum(1, keepdim=True)
        return torch.cat([wn, y], 1)

    @torch.no_grad()
    def rules_report(self, x, top=8):
        z, wn = self.firing(x)
        mean_w = wn.mean(0).cpu().numpy()
        sel = F.softmax(self.rule_logits, -1).argmax(-1).cpu().numpy()          # (R,4)
        c = self.centers.detach().cpu().numpy()
        rank = c.argsort(-1).argsort(-1)
        lv = ["low", "mid", "high"]
        W, b = self.cons.weight.detach().cpu().numpy(), self.cons.bias.detach().cpu().numpy()
        lines = []
        for r in np.argsort(-mean_w)[:top]:
            cond = " AND ".join(f"{self.NAMES[i]} is {lv[rank[i, sel[r, i]]]}(c={c[i, sel[r, i]]:.2f})"
                                for i in range(self.n_in))
            lines.append(f"rule {r:2d} (avg firing {mean_w[r]:.3f}): IF {cond} "
                         f"THEN score = {b[r]:+.2f} + " + " + ".join(f"{W[r, i]:+.2f}*{self.NAMES[i]}"
                                                                      for i in range(self.n_in)))
        return "\n".join(lines)


class FuzzyHead(nn.Module):
    """TSK (ANFIS-style) head on the learned 128-d embedding: project to n_in latent inputs in [0,1],
    3 Gaussian membership functions per input, R rules (soft MF choice per input), product t-norm,
    first-order linear consequents. Used as a residual addition to the linear output head."""

    def __init__(self, d_in=128, n_in=6, rules=16):
        super().__init__()
        self.proj = nn.Linear(d_in, n_in)
        self.centers = nn.Parameter(torch.tensor([0.2, 0.5, 0.8]).repeat(n_in, 1))
        self.log_sigma = nn.Parameter(torch.full((n_in, 3), math.log(0.2)))
        self.rule_logits = nn.Parameter(torch.randn(rules, n_in, 3) * 0.5)
        self.cons = nn.Linear(n_in, rules)

    def forward(self, h):
        z = torch.sigmoid(self.proj(h))
        mu = torch.exp(-0.5 * ((z[:, :, None] - self.centers) / self.log_sigma.exp()) ** 2)
        m = torch.einsum("bik,rik->bri", mu, F.softmax(self.rule_logits, -1))
        wn = F.softmax(torch.log(m + 1e-6).sum(-1), 1)
        return (wn * self.cons(z)).sum(1)


class GRNANet(nn.Module):
    def __init__(self, L=30, n_feat=10, n_data=1, d=128, heads=4, layers=2, drop=0.2,
                 fuzzy=False, rules=16, g0=4, g1=24, gc_ch=(2, 3), fuzzy_mode="fusion"):  # d divisible by 4 and heads
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(4, d // 4, k, padding=k // 2) for k in (1, 3, 5, 7)])
        self.bn = nn.BatchNorm1d(d)
        self.pos = nn.Parameter(torch.randn(1, L, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.feat = nn.Sequential(nn.Linear(n_feat, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 32), nn.ReLU())
        self.data_emb = nn.Embedding(n_data, 16)
        fusion = fuzzy and fuzzy_mode == "fusion"
        self.fuzzy = FuzzyTSK(g0, g1, gc_ch, rules) if fusion else None
        self.trunk = nn.Sequential(nn.Linear(2 * d + 32 + 16 + (rules + 1 if fusion else 0), 128),
                                   nn.ReLU(), nn.Dropout(drop))
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(n_data)])  # per-dataset head
        self.fz_heads = (nn.ModuleList([FuzzyHead(128, 6, rules) for _ in range(n_data)])
                         if fuzzy and fuzzy_mode == "head" else None)

    def forward(self, x, h, d):
        z = x.transpose(1, 2)
        z = torch.cat([c(z) for c in self.convs], 1)
        z = F.gelu(self.bn(z)).transpose(1, 2) + self.pos
        z = self.tf(z)
        parts = [z.mean(1), z.max(1).values, self.feat(h), self.data_emb(d)]
        if self.fuzzy is not None: parts.append(self.fuzzy(x))
        z = torch.cat(parts, 1)
        z = self.trunk(z)
        outs = [hd(z).squeeze(-1) for hd in self.heads]
        if self.fz_heads is not None:  # residual fuzzy (TSK) head
            outs = [o + fh(z) for o, fh in zip(outs, self.fz_heads)]
        out = torch.stack(outs, 1)
        return out.gather(1, d[:, None]).squeeze(1)


def safe_std(H):
    """Std with a floor: a feature that never varies in the reference data (e.g. a dinucleotide absent
    from WT) must not be divided by ~0, otherwise a new dataset where it varies explodes to 1e6."""
    s = H.std(0)
    return np.where(s < 1e-3, 1.0, s).astype(np.float32)


def build_model(args, n_feat):
    return GRNANet(args.L, n_feat, 1, args.d, 4, args.layers, args.drop, fuzzy=args.fuzzy,
                   rules=args.rules, g0=args.g0, g1=args.g1, gc_ch=args.gc_ch,
                   fuzzy_mode=args.fuzzy_mode).to(dev)


def rank_loss(p, y):
    """Pairwise logistic ranking loss inside the batch (differentiable Spearman surrogate)."""
    dp, dy = p[:, None] - p[None, :], y[:, None] - y[None, :]
    m = dy.abs() > 0.05
    if m.sum() == 0: return p.sum() * 0
    return F.softplus(-torch.sign(dy[m]) * dp[m]).mean()


# ---------------- train / eval ----------------
def predict(model, loader):
    model.eval(); P = []
    with torch.no_grad():
        for x, h, y, d in loader:
            P.append(model(x.to(dev), h.to(dev), d.to(dev)).cpu().numpy())
    return np.concatenate(P)


def train_one(tr, va, args, n_feat, seed, init=None, lr=None):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = build_model(args, n_feat)
    if init is not None: model.load_state_dict(init)  # fine-tuning from pretrained weights
    lr = lr or args.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = args.epochs * len(tr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    best, best_state, bad = -1, None, 0
    for ep in range(args.epochs):
        model.train()
        for x, h, y, d in tr:
            x, h, y, d = x.to(dev), h.to(dev), y.to(dev), d.to(dev)
            p = model(x, h, d)
            loss = F.mse_loss(p, y) + args.rank_w * rank_loss(p, y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        r = spearmanr(predict(model, va), va.dataset.y.numpy())[0]
        if r > best:
            best, bad = r, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience: break
    model.load_state_dict(best_state)
    return model, best


def dinuc(idx):
    """One-hot of every adjacent nucleotide pair: (N, 29*16). Captures position-specific 2-mers."""
    pair = idx[:, :-1] * 4 + idx[:, 1:]
    out = np.zeros((len(idx), idx.shape[1] - 1, 16), dtype=np.float32)
    np.put_along_axis(out, pair[:, :, None], 1.0, axis=2)
    return out.reshape(len(idx), -1)


def idx_feats(idx, g0=4, g1=24):
    """Features from nucleotide-channel indices (N, 30). Works without knowing A/C/G/T channel order."""
    g = idx[:, g0:g1]
    f = [np.stack([(g == c).mean(1) for c in range(4)], 1),            # channel freq in guide
         np.stack([(idx[:, g1 - 10:g1] == c).mean(1) for c in range(4)], 1)]  # channel freq in seed
    runs = np.zeros((len(g), 4), dtype=np.float32)                     # longest homopolymer per channel
    for c in range(4):
        cur = np.zeros(len(g)); best = np.zeros(len(g))
        for j in range(g.shape[1]):
            cur = np.where(g[:, j] == c, cur + 1, 0); best = np.maximum(best, cur)
        runs[:, c] = best / 5
    f.append(runs)
    return np.hstack(f).astype(np.float32)


_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def _enc20(seqs):
    """20-nt protospacers -> uint64 with 2 bits per nucleotide."""
    lut = {"A": 0, "C": 1, "G": 2, "T": 3}
    a = np.zeros(len(seqs), dtype=np.uint64)
    for j in range(20):
        a |= np.array([lut.get(q[j], 0) for q in seqs], dtype=np.uint64) << np.uint64(2 * j)
    return a


def near_dup_mask(train20, test20, d):
    """True for every train guide within Hamming distance <= d of ANY test guide (20-nt protospacers)."""
    a, tests = _enc20(train20), _enc20(sorted(set(test20)))
    hit = np.zeros(len(a), dtype=bool)
    m55, m16 = np.uint64(0x5555555555), np.uint64(0xFFFF)
    for t in tests:
        x = a ^ t
        y = (x | (x >> np.uint64(1))) & m55  # one bit per mismatching nucleotide
        n = _POP16[y & m16] + _POP16[(y >> np.uint64(16)) & m16] + _POP16[(y >> np.uint64(32)) & m16]
        hit |= n <= d
    return hit


def load_strings(xp, yp, args):
    """Sequence-string npy pair -> (seqs, X one-hot A,C,G,T, H features, y)."""
    seqs = [str(t).upper().replace("U", "T") for t in np.load(xp, allow_pickle=True)]
    y = np.load(yp, allow_pickle=True).astype(np.float32).ravel()
    args.L = len(seqs[0])
    args.g0, args.g1 = (0, 20) if args.L == 23 else (4, 24)
    args.gc_ch = (1, 2)
    X = onehot(seqs, args.L)
    H = hand_feats(seqs, args.g0, args.g1)
    if args.dinuc: H = np.hstack([H, dinuc(X.argmax(2))])
    return seqs, X, H, y


def load(path, args, which="train"):
    """Returns keys (for grouping), X one-hot (N,L,4), H features, y."""
    if args.x_npy:  # pre-encoded: 120 one-hot values (30x4) + extra scalar feature(s)
        xp, yp = (args.x_npy, args.y_npy) if which == "train" else (args.test_x, args.test_y)
        A = np.load(xp, allow_pickle=True)
        y = np.load(yp, allow_pickle=True).astype(np.float32).ravel()
        if A.dtype.kind in "US":  # nucleotide strings, e.g. 23-mer = 20 guide + 3 PAM (or 30-mer)
            seqs = [str(t).upper().replace("U", "T") for t in A]
            args.L = len(seqs[0])
            args.g0, args.g1 = (0, 20) if args.L == 23 else (4, 24)
            args.gc_ch = (1, 2)  # A,C,G,T order -> C,G
            X = onehot(seqs, args.L)  # channel order A,C,G,T
            H = hand_feats(seqs, args.g0, args.g1)
            if args.dinuc: H = np.hstack([H, dinuc(X.argmax(2))])
            return seqs, X, H, y
        args.gc_ch = (2, 3)  # npy one-hot: channel 2 = G, 3 = C
        A = A.astype(np.float32)
        X = A[:, :args.L * 4].reshape(-1, args.L, 4)
        H = np.hstack([idx_feats(X.argmax(2)), A[:, args.L * 4:]] + ([dinuc(X.argmax(2))] if args.dinuc else []))
        keys = ["".join(map(str, r)) for r in X.argmax(2)]
        return keys, X, H, y
    df = pd.read_csv(path).dropna(subset=[args.seq_col, args.y_col])
    df = df.groupby(args.seq_col, as_index=False)[args.y_col].mean()  # dedupe guides
    seqs = df[args.seq_col].tolist()
    X = onehot(seqs, args.L)
    H = hand_feats(seqs)
    R = rnafold_feat(seqs)
    if R is not None: H = np.hstack([H, R])
    return seqs, X, H, df[args.y_col].values.astype(np.float32)


def make_loader(X, H, y, shuffle, bs):
    return torch.utils.data.DataLoader(DS(X, H, y, np.zeros(len(y), dtype=np.int64)),
                                       batch_size=bs, shuffle=shuffle, drop_last=shuffle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--x_npy", default=None, help="npy: N x (30*4 + extra)")
    ap.add_argument("--y_npy", default=None)
    ap.add_argument("--test_x", default=None)
    ap.add_argument("--test_y", default=None)
    ap.add_argument("--test_csv", default=None)
    ap.add_argument("--mode", default="cv", choices=["cv", "transfer", "holdout", "pretrain"])
    ap.add_argument("--seq_col", default="seq")
    ap.add_argument("--y_col", default="eff")
    ap.add_argument("--L", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank_w", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/out")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--dinuc", action="store_true", help="add dinucleotide features")
    ap.add_argument("--fuzzy", action="store_true", help="add neuro-fuzzy TSK layer")
    ap.add_argument("--rules", type=int, default=16, help="number of fuzzy rules")
    ap.add_argument("--pre_seed", type=int, default=0, help="pretrain: random seed (validation split + initialisation); 0 = as before")
    ap.add_argument("--pretrain_ckpt", default=None, help="holdout: fine-tune from this checkpoint; pretrain mode: where to save it")
    ap.add_argument("--exclude_tests", nargs="*", default=[], help="pretrain: *_test_X.npy files whose guides are removed from pretraining")
    ap.add_argument("--pre_x", nargs="*", default=None, help="pretrain: several *_train_X.npy (multi-source)")
    ap.add_argument("--pre_y", nargs="*", default=None, help="pretrain: matching *_train_y.npy files")
    ap.add_argument("--exclude_hamming", type=int, default=0,
                    help="pretrain: also remove guides within this Hamming distance of any excluded test guide")
    ap.add_argument("--pre_epochs", type=int, default=30)
    ap.add_argument("--pre_bs", type=int, default=128)
    ap.add_argument("--finetune_lr", type=float, default=1e-4)
    ap.add_argument("--fuzzy_mode", default="fusion", choices=["fusion", "head"],
                    help="fusion: TSK on GC/PAM inputs fused into trunk; head: TSK head on learned embedding")
    ap.add_argument("--only_fold", type=int, default=-1, help="run a single fold for fast tuning")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.g0, args.g1, args.gc_ch = 4, 24, (2, 3)  # overwritten by load() for string input

    seqs, X, H, y = load(args.data, args, "train")
    mu, sd = y.mean(), y.std()
    yz = (y - mu) / sd
    hm, hs = H.mean(0), safe_std(H)
    Hn = (H - hm) / hs
    n_feat = H.shape[1]
    print(f"{len(y)} unique guides | device={dev} | features={n_feat}")

    if args.mode == "cv":
        gkf = GroupKFold(args.folds)
        folds = list(gkf.split(X, yz, groups=seqs))
        oof = np.zeros((len(args.seeds), len(y)))
        for f, (trv, te) in enumerate(folds):
            if args.only_fold >= 0 and f != args.only_fold:
                continue
            va = folds[(f + 1) % args.folds][1]
            tr = np.setdiff1d(trv, va)
            for si, seed in enumerate(args.seeds):
                m, vr = train_one(make_loader(X[tr], Hn[tr], yz[tr], True, args.bs),
                                  make_loader(X[va], Hn[va], yz[va], False, 512), args, n_feat, seed)
                oof[si, te] = predict(m, make_loader(X[te], Hn[te], yz[te], False, 512))
                torch.save(m.state_dict(), f"{args.out}/fold{f}_seed{seed}.pt")
                print(f"fold {f} seed {seed}: val={vr:.4f} "
                      f"test={spearmanr(oof[si, te], yz[te])[0]:.4f}")
            print(f"== fold {f} seed-ensemble test Spearman: "
                  f"{spearmanr(oof[:, te].mean(0), yz[te])[0]:.4f}")
        if args.only_fold >= 0:
            return
        per_seed = [spearmanr(o, yz)[0] for o in oof]
        print(f"\nOOF Spearman per seed: {np.round(per_seed, 4)} mean={np.mean(per_seed):.4f}")
        print(f"OOF Spearman seed-ensemble: {spearmanr(oof.mean(0), yz)[0]:.4f}")
        np.save(f"{args.out}/oof.npy", oof)
        np.savez(f"{args.out}/norm.npz", hm=hm, hs=hs)

    elif args.mode == "pretrain":
        # Train once on one or several big datasets. Every guide (20-nt protospacer) that appears in any
        # --exclude_tests file is removed first, so no target test guide is ever seen. Each dataset's labels
        # are z-scored separately; a guide present in several datasets gets the mean z-score.
        ex = set()
        for f in args.exclude_tests:
            ex |= {str(t).upper()[:20] for t in np.load(f, allow_pickle=True)}
        pairs = list(zip(args.pre_x, args.pre_y)) if args.pre_x else [(args.x_npy, args.y_npy)]
        S, XX, HH, ZZ = [], [], [], []
        for xp, yp in pairs:
            sq, Xd, Hd, yd = load_strings(xp, yp, args)
            keep = np.array([k[:20] not in ex for k in sq])
            n_exact = int((~keep).sum())
            if args.exclude_hamming > 0:
                keep &= ~near_dup_mask([k[:20] for k in sq], list(ex), args.exclude_hamming)
            print(f"  {os.path.basename(xp)}: {len(sq)} guides, removed {n_exact} exact + "
                  f"{int((~keep).sum()) - n_exact} near-duplicates (Hamming <= {args.exclude_hamming}) overlapping excluded tests")
            S += [k for k, kp in zip(sq, keep) if kp]
            XX.append(Xd[keep]); HH.append(Hd[keep]); yd = yd[keep]; ZZ.append((yd - yd.mean()) / yd.std())
        Xp, Hp, zp = np.concatenate(XX), np.concatenate(HH), np.concatenate(ZZ)
        df = pd.DataFrame({"s": S, "z": zp})
        first = df.groupby("s").head(1).index.values
        zp = df.groupby("s")["z"].transform("mean").values[first]
        Xp, Hp = Xp[first], Hp[first]
        print(f"pretrain: {len(S)} guides -> {len(first)} unique guides after merging duplicates")
        hm, hs = Hp.mean(0), safe_std(Hp)
        Hp = (Hp - hm) / hs
        order = np.random.RandomState(args.pre_seed).permutation(len(zp)); nv = len(zp) // 10
        va, tr = order[:nv], order[nv:]
        pa = copy.copy(args); pa.epochs, pa.bs, pa.patience = args.pre_epochs, args.pre_bs, 8
        m, vr = train_one(make_loader(Xp[tr], Hp[tr], zp[tr].astype(np.float32), True, pa.bs),
                          make_loader(Xp[va], Hp[va], zp[va].astype(np.float32), False, 512), pa, n_feat, args.pre_seed)
        print(f"pretrained model: val Spearman {vr:.4f}")
        torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()},
                    "hm": torch.tensor(hm), "hs": torch.tensor(hs)}, args.pretrain_ckpt)
        print("saved", args.pretrain_ckpt)

    elif args.mode == "holdout":
        # Authors' fixed test set (--test_x/--test_y). Validation = random 10% of train (per seed).
        # Test is used once per seed; nothing is tuned on it.
        tx = np.load(args.test_x, allow_pickle=True)
        if tx.dtype.kind in "US":  # sequence strings: same A,C,G,T encoding as train
            keys2, X2, H2, y2 = load(None, args, "test")
        else:  # numeric one-hot: align test channel order to train's
            import itertools
            A2 = tx.astype(np.float32)
            y2 = np.load(args.test_y, allow_pickle=True).astype(np.float32).ravel()
            idx2 = A2[:, :args.L * 4].reshape(-1, args.L, 4).argmax(2)
            key = lambda M: ["".join(map(str, r)) for r in M]
            train_keys = set(seqs)
            best, best_score = (0, 1, 2, 3), None
            for perm in itertools.permutations(range(4)):
                p = np.array(perm)[idx2]
                pam_g = float(((p[:, 25] == 2) & (p[:, 26] == 2)).mean())
                ov = sum(k in train_keys for k in key(p))
                gc = np.isin(p, (2, 3)).mean(1)
                gcd = -float(np.abs(gc - A2[:, args.L * 4]).mean()) if A2.shape[1] > args.L * 4 else 0.0
                sc = (pam_g, ov, gcd)
                if best_score is None or sc > best_score: best, best_score = perm, sc
            print(f"channel perm {best} | PAM-GG match {best_score[0]:.3f} | overlap {best_score[1]}")
            if best_score[1] == 0:
                print("WARNING: no shared guides -> A vs T channel order is not verified.")
            idx2 = np.array(best)[idx2]
            X2 = np.eye(4, dtype=np.float32)[idx2]
            H2 = np.hstack([idx_feats(idx2), A2[:, args.L * 4:]] + ([dinuc(idx2)] if args.dinuc else []))
            keys2 = key(idx2)
        assert H2.shape[1] == n_feat, f"test features {H2.shape[1]} != train {n_feat}"
        test_keys = set(keys2)
        keep = np.array([k not in test_keys for k in seqs])
        print(f"removed {int((~keep).sum())} train guides that also appear in test; "
              f"train={int(keep.sum())} test={len(y2)}")
        Xtr, Htr, ytr = X[keep], H[keep], y[keep]
        init = None
        if args.pretrain_ckpt:  # fine-tune: use the pretraining feature statistics
            ck = torch.load(args.pretrain_ckpt, map_location="cpu")
            init, hm, hs = ck["state"], ck["hm"].numpy(), ck["hs"].numpy()
            hs = np.where(hs < 1e-3, 1.0, hs).astype(np.float32)  # repairs older checkpoints (std+1e-6 ~ 0)
            assert len(hm) == n_feat, "pretrain/target feature size mismatch (same --dinuc?)"
        else:
            hm, hs = Htr.mean(0), safe_std(Htr)
        mu, sd = ytr.mean(), ytr.std()
        Htr, H2 = np.clip((Htr - hm) / hs, -10, 10), np.clip((H2 - hm) / hs, -10, 10)
        te = make_loader(X2, H2, y2, False, 512)
        if init is not None:
            m0 = build_model(args, n_feat); m0.load_state_dict(init)
            print(f"pretrained model, zero-shot TEST Spearman (before fine-tuning): {spearmanr(predict(m0, te), y2)[0]:.4f}")
        P, sc_list, val_list = [], [], []
        for seed in args.seeds:
            order = np.random.RandomState(seed).permutation(len(ytr))
            nv = len(ytr) // 10
            va, tr = order[:nv], order[nv:]
            m, vr = train_one(make_loader(Xtr[tr], Htr[tr], (ytr[tr] - mu) / sd, True, args.bs),
                              make_loader(Xtr[va], Htr[va], (ytr[va] - mu) / sd, False, 512),
                              args, n_feat, seed, init=init, lr=(args.finetune_lr if init is not None else None))
            p = predict(m, te); P.append(p)
            if getattr(m, "fuzzy", None) is not None and seed == args.seeds[0]:
                m.eval(); print("\nLearned fuzzy rules (seed %d):\n%s\n" % (seed, m.fuzzy.rules_report(torch.tensor(X2).to(dev))))
            sc_list.append(spearmanr(p, y2)[0]); val_list.append(vr)
            print(f"seed {seed}: val={vr:.4f} TEST={sc_list[-1]:.4f}")
        print(f"\nVAL mean={np.mean(val_list):.4f} (use this, not TEST, to choose settings)")
        print(f"TEST Spearman mean={np.mean(sc_list):.4f} +/- {np.std(sc_list):.4f} "
              f"| seed-ensemble={spearmanr(np.mean(P, 0), y2)[0]:.4f}")
        np.save(f"{args.out}/test_pred.npy", np.mean(P, 0))

    else:  # transfer: apply saved fold models to another dataset
        norm = np.load(f"{args.out}/norm.npz")
        s2, X2, H2, y2 = load(args.test_csv, args, "test")
        H2 = (H2 - norm["hm"]) / norm["hs"]
        P = []
        for fn in sorted(os.listdir(args.out)):
            if fn.endswith(".pt"):
                m = build_model(args, n_feat)
                m.load_state_dict(torch.load(f"{args.out}/{fn}", map_location=dev))
                P.append(predict(m, make_loader(X2, H2, y2, False, 512)))
        print(f"{args.test_csv or args.test_x}: zero-shot Spearman (ensemble of {len(P)} models) = "
              f"{spearmanr(np.mean(P, 0), y2)[0]:.4f}")
        overlap = len(set(seqs) & set(s2))
        print(f"WARNING: {overlap} guides overlap with training data - remove them for a fair test.")


if __name__ == "__main__":
    main()
