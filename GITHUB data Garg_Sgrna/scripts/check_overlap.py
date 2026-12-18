"""
Do the new datasets (xCas, SniperCas, HypaCas9) share guides with the WT pretraining set?
Re-creates the pretraining set exactly as used so far (WT train, minus exact + Hamming<=3 matches to the test guides of the
ten target datasets) and counts how many of its guides are exact / within Hamming 3 of each NEW test set.
If both counts are 0 for all three, the existing pretraining checkpoints can be reused unchanged.

  python3 check_overlap.py                 # run inside the CrisprDA folder (needs data/)
"""
import glob, os, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "data"
SOURCES = {"wt", "esp", "hf1", "spcas9"}
NEW = ["xCas", "SniperCas", "HypaCas9"]

def load(path):
    X = [str(s).upper().replace("U", "T")[:20] for s in np.load(path, allow_pickle=True)]
    m = {"A": 0, "C": 1, "G": 2, "T": 3}
    return np.array([[m.get(c, 4) for c in s] for s in X], dtype=np.int8)

names = sorted(os.path.basename(p)[:-len("_test_X.npy")] for p in glob.glob(f"{D}/*_test_X.npy"))
new = [n for n in names if n in NEW]
targets = [n for n in names if n.lower() not in SOURCES and n not in NEW]
print("new datasets :", new)
print("old targets  :", targets)

wt = load(f"{D}/WT_train_X.npy")
print("WT train guides:", len(wt))

def min_dist(A, B):
    """for each row of A, minimum Hamming distance to any row of B"""
    out = np.empty(len(A), dtype=np.int16)
    for i in range(len(A)):
        out[i] = (B != A[i]).sum(1).min()
    return out

# pretraining set as used so far: remove guides within Hamming 3 of any old-target test guide
tt = np.concatenate([load(f"{D}/{n}_test_X.npy") for n in targets])
d_wt = min_dist(wt, tt)
keep = d_wt > 3
print(f"removed vs old targets: exact {int((d_wt == 0).sum())}, within 3 (incl. exact) {int((d_wt <= 3).sum())}, kept {int(keep.sum())}")
pre = wt[keep]

# Re-creation of the REAL run: run_all_v2.py excludes the test guides of EVERY dataset except WT (all 16 in REF)
allx = [n for n in names if n != "WT"]
ta = np.concatenate([load(f"{D}/{n}_test_X.npy") for n in allx])
d_all = min_dist(wt, ta)
ex_n, near_n = int((d_all == 0).sum()), int(((d_all <= 3) & (d_all > 0)).sum())
print(f"\nAll {len(allx)} non-WT test sets excluded: exact {ex_n}, extra near-duplicates {near_n}, kept {int((d_all > 3).sum())}")
print("  (the real run logged: exact 13028, near 434, kept 33800 -> if these match, xCas/SniperCas/HypaCas9 test guides were already removed from pretraining)")

for n in new:
    te = load(f"{D}/{n}_test_X.npy")
    d = min_dist(pre, te)
    print(f"{n:10s} test={len(te):5d} | pretraining guides exact: {int((d == 0).sum())}  within Hamming<=3: {int((d <= 3).sum())}")
print("\nThe per-dataset counts above are for the 10-target set only. Send Claude the whole output.")
