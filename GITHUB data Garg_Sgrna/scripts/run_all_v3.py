"""
Run the holdout protocol (authors' fixed test split, 10 seeds) for many datasets with tsk_grna.py
and collect one results table (CSV) next to the CrisprDA numbers reproduced from the authors' saved weights.

  python3 run_all.py --datasets hart2016-Rpe1Avg xu2015TrainHl60          # a few datasets
  python3 run_all.py --max_train 12000                                     # all datasets up to 12k train guides
  python3 run_all.py                                                       # everything (slow for the big ones)

Settings are fixed a priori by dataset size (NOT tuned on any test set):
  n_train < 5000 : --bs 32 --epochs 60 --patience 15      else: --bs 128 --epochs 40 --patience 10
  always        : --dinuc --drop 0.3 --lr 5e-4
Finished datasets are skipped (delete runs/all/<dataset> or use --redo to rerun).
"""
import argparse, csv, glob, hashlib, json, os, re, subprocess, sys, time
import numpy as np

# (plain CrisprDA, CrisprDA_auto, Automix-ensemble or None): authors' saved weights on authors' test splits,
# as reproduced in your progress report (hart HelaLib1 auto = 0.3309 there, paper says 0.415).
REF = {
    "WT": (0.8656, 0.8659, 0.8697), "eSp": (0.8528, 0.8540, 0.8576), "HF1": (0.8492, 0.8533, 0.8558),
    "xCas": (0.8718, 0.8732, 0.8735), "SniperCas": (0.9439, 0.9436, 0.9442),
    "HypaCas9": (0.8951, 0.8956, 0.8919), "SpCas9": (0.8540, 0.8551, 0.8575),
    "CRISPRON": (0.7785, 0.7880, 0.7903), "HT_Cas9": (0.7489, 0.7465, 0.7443),
    "chari2015Train293T": (0.3277, 0.5000, None), "doench2016_hg19": (0.4244, 0.4353, None),
    "doench2016plx_hg19": (0.3745, 0.3672, None), "hart2016-Hct1162lib1Avg": (0.4413, 0.4432, None),
    "hart2016-HelaLib1Avg": (0.3922, 0.3309, None), "hart2016-HelaLib2Avg": (0.4524, 0.4629, None),
    "hart2016-Rpe1Avg": (0.2838, 0.3374, None), "xu2015TrainHl60": (0.5599, 0.5888, None),
}

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data")
ap.add_argument("--script", default="tsk_grna_v2.py")
ap.add_argument("--out", default="runs/all")
ap.add_argument("--datasets", nargs="*", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
ap.add_argument("--max_train", type=int, default=None, help="skip datasets with more train guides")
ap.add_argument("--extra", default="", help="extra args for tsk_grna.py, e.g. '--fuzzy --fuzzy_mode head'")
ap.add_argument("--redo", action="store_true")
ap.add_argument("--pretrain", nargs="+", default=None, help="dataset(s) to pretrain on first, e.g. WT or WT eSp HF1 SpCas9")
ap.add_argument("--pre_epochs", type=int, default=None, help="default 30 (one source) / 12 (several)")
ap.add_argument("--finetune_lr", type=float, default=1e-4)
ap.add_argument("--hamming", type=int, default=0, help="pretraining: also remove guides within this Hamming distance of target test guides")
ap.add_argument("--pre_seed", type=int, default=0, help="pretraining seed; 0 reuses the old checkpoints")
ap.add_argument("--only", nargs="*", default=None, help="run only these datasets, but keep the pretraining filter (targets) of the full list so existing checkpoints are reused")
ap.add_argument("--no_dinuc", action="store_true", help="ablation: drop dinucleotide features (use with scratch runs)")
args = ap.parse_args()

names = args.datasets or sorted(REF, key=lambda n: np.load(f"{args.data_dir}/{n}_train_X.npy", allow_pickle=True).shape[0])
os.makedirs(args.out, exist_ok=True)
extra = args.extra.split()
if args.pretrain:
    targets = [n for n in names if n not in args.pretrain]
    names = targets
    tag = hashlib.md5(",".join(sorted(targets)).encode()).hexdigest()[:6] + (f"_h{args.hamming}" if args.hamming else "") + ("_nd" if args.no_dinuc else "") + (f"_s{args.pre_seed}" if args.pre_seed else "")
    pname = "+".join(args.pretrain)
    ckpt = f"runs/pretrain_{pname}_{tag}.pt"  # tag = which target tests were excluded
    pe = args.pre_epochs or (30 if len(args.pretrain) == 1 else 12)
    if not os.path.exists(ckpt) and args.only:
        sys.exit(f"checkpoint {ckpt} not found - refusing to retrain pretraining. Check --pretrain/--hamming/--pre_seed match the earlier run.")
    if not os.path.exists(ckpt):
        os.makedirs("runs", exist_ok=True)
        tests = [f"{args.data_dir}/{n}_test_X.npy" for n in targets]
        print(f"\n=== pretraining on {pname} (guides in the {len(tests)} target test sets are removed) ===", flush=True)
        px = [f"{args.data_dir}/{n}_train_X.npy" for n in args.pretrain]
        py = [f"{args.data_dir}/{n}_train_y.npy" for n in args.pretrain]
        cmd = [sys.executable, args.script, "--mode", "pretrain", "--x_npy", px[0], "--y_npy", py[0],
               "--pre_x"] + px + ["--pre_y"] + py + \
              ["--out", f"runs/pretrain_{pname}_{tag}"] + ([] if args.no_dinuc else ["--dinuc"]) + ["--exclude_hamming", str(args.hamming), "--drop", "0.3", "--lr", "5e-4",
               "--pre_epochs", str(pe), "--pre_seed", str(args.pre_seed), "--pretrain_ckpt", ckpt, "--exclude_tests"] + tests + extra
        if subprocess.run(cmd).returncode != 0:
            sys.exit("pretraining failed")
    extra += ["--pretrain_ckpt", ckpt, "--finetune_lr", str(args.finetune_lr)]
rows = []
for ds in names:
    if args.only and ds not in args.only: continue
    xtr = f"{args.data_dir}/{ds}_train_X.npy"
    n_tr = np.load(xtr, allow_pickle=True).shape[0]
    n_te = np.load(f"{args.data_dir}/{ds}_test_X.npy", allow_pickle=True).shape[0]
    if args.max_train and n_tr > args.max_train:
        print(f"skip {ds} (n_train={n_tr} > {args.max_train})"); continue
    out = f"{args.out}/{ds}"; res_file = f"{out}/result.json"
    if os.path.exists(res_file) and not args.redo:
        res = json.load(open(res_file)); print(f"[cached] {ds}")
    else:
        os.makedirs(out, exist_ok=True)
        size = ["--bs", "32", "--epochs", "60", "--patience", "15"] if n_tr < 5000 else \
               ["--bs", "128", "--epochs", "40", "--patience", "10"]
        cmd = [sys.executable, args.script, "--mode", "holdout",
               "--x_npy", xtr, "--y_npy", f"{args.data_dir}/{ds}_train_y.npy",
               "--test_x", f"{args.data_dir}/{ds}_test_X.npy", "--test_y", f"{args.data_dir}/{ds}_test_y.npy",
               "--out", out] + ([] if args.no_dinuc else ["--dinuc"]) + ["--drop", "0.3", "--lr", "5e-4", "--seeds"] + \
              [str(s) for s in args.seeds] + size + extra
        print(f"\n=== {ds}: n_train={n_tr} n_test={n_te} ===", flush=True); t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        open(f"{out}/log.txt", "w").write(p.stdout + "\n" + p.stderr)
        m = re.search(r"TEST Spearman mean=([\-\d.]+) \+/- ([\d.]+) \| seed-ensemble=([\-\d.]+)", p.stdout)
        v = re.search(r"VAL mean=([\-\d.]+)", p.stdout)
        if not m:
            print("FAILED, see", f"{out}/log.txt"); print(p.stderr[-600:]); continue
        res = dict(mean=float(m[1]), std=float(m[2]), ens=float(m[3]), val=float(v[1]) if v else None,
                   minutes=round((time.time() - t0) / 60, 1))
        json.dump(res, open(res_file, "w"))
    plain, auto, ens = REF.get(ds, (None, None, None))
    rows.append(dict(dataset=ds, n_train=n_tr, n_test=n_te, our_mean=res["mean"], our_std=res["std"],
                     our_ensemble=res["ens"], val_mean=res["val"], crisprda_plain=plain,
                     crisprda_auto=auto, automix_ensemble=ens))
    print(f"{ds}: ours mean {res['mean']:.4f} +/- {res['std']:.4f}, ensemble {res['ens']:.4f} | "
          f"CrisprDA plain {plain} auto {auto} automix-ens {ens}", flush=True)

if rows:
    path = f"{args.out}/results.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nsaved", path)
    print(f"{'dataset':26s}{'n_test':>7s}{'ours':>9s}{'ens':>8s}{'plain':>8s}{'auto':>8s}{'a-ens':>8s}")
    for r in rows:
        f = lambda x: "  -   " if x is None else f"{x:.4f}"
        print(f"{r['dataset']:26s}{r['n_test']:7d}{r['our_mean']:9.4f}{r['our_ensemble']:8.4f}"
              f"{f(r['crisprda_plain']):>8s}{f(r['crisprda_auto']):>8s}{f(r['automix_ensemble']):>8s}")
