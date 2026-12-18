# A Compact CNN–Transformer with Leakage-Controlled Evaluation for sgRNA On-Target Efficiency Prediction



The paper asks how much of the reported gain in sgRNA on-target efficiency prediction survives a protocol that
(i) removes pretraining guides that also occur in any target test set (exact match or Hamming distance ≤ 3),
(ii) compares against baselines with the same number of models, and (iii) uses paired bootstrap intervals over test guides.
All variants that were run are reported in the paper, including those that gave no gain (neuro-fuzzy layer, ranking loss).

## Contents

| Folder / file | What it is |
|---|---|
| `scripts/tsk_grna_v2.py` | The network (multi-scale CNN + 2-layer Transformer + hand-crafted/dinucleotide features), training, pretraining, fine-tuning, seed ensembling. The neuro-fuzzy (TSK) layer is optional (`--fuzzy`) |
| `scripts/run_all_v3.py` | Runs the fixed-split protocol (10 seeds) over many datasets and collects a results table |
| `scripts/check_overlap.py` | Leakage filter check: exact and Hamming ≤ 3 overlap between the WT pretraining set and test sets |
| `scripts/crisprda_predict.py` | Re-builds the CrisprDA network and runs the authors' released weights on the authors' test files |
| `scripts/run_crisprda_all.sh`, `scripts/run_automix.sh` | CrisprDA plain / auto and the 3-model Automix ensemble (baselines) |
| `scripts/run_new3.sh` | One-time confirmation on xCas, SniperCas, HypaCas9 (not used in development) |
| `scripts/classical_baselines.py` | Random forest, gradient boosting, SVR on the same features |
| `scripts/metrics_all.py` | Pearson, Spearman, RMSE, MAE, R² for saved predictions |
| `scripts/compare_runs_v2.py` | Paired bootstrap comparison of two run folders (Tables IV, V, X) |
| `scripts/pre_seed_summary.py`, `scripts/make_avg_run.py` | Variability across pretraining seeds and the 3-seed average (Table VI) |
| `scripts/stack_bootstrap.py` | Fixed 50/50 stacking with CrisprDA and bootstrap |
| `scripts/fuzzy_interpret.py` | Stand-alone 4-input TSK model versus linear and gradient boosting |
| `results/` | Tables I–X of the paper as CSV files (see `results/README.md`) |
| `figures/` | Figures 1–4 of the paper (PNG) |

## Data and CrisprDA code

The datasets and fixed 15 % test splits are those released with CrisprDA (Chen and Jiang, IEEE TCBB 2025); they are used unchanged and
are **not** redistributed here. Download the CrisprDA repository and its data from the authors, and obtain the trained weights
(`CrisprDA/initial/*.h5`, `CrisprDA/automix+cnlc/*.h5`) from the same source. Please check the original licences before redistributing anything.

## How to run

The scripts use relative paths and are meant to be run from the root of the CrisprDA repository (the folder that contains `data/` and the weights):

```bash
cp scripts/* /path/to/CrisprDA-master/
cd /path/to/CrisprDA-master
pip install -r requirements.txt

bash run_crisprda_all.sh 2>&1 | tee runs/crisprda_all_log.txt     # CrisprDA baselines on the ten development datasets
bash run_automix.sh      2>&1 | tee runs/automix_log.txt           # 3-model Automix ensemble
python3 run_all_v3.py                                              # our network, scratch, 10 seeds (see --help)
python3 check_overlap.py                                           # leakage check
python3 compare_runs_v2.py runs/<pretrained_run> runs/<baseline_run>
python3 pre_seed_summary.py runs/<seed0> runs/<seed1> runs/<seed2>
bash run_new3.sh         2>&1 | tee runs/new3_log.txt             # xCas, SniperCas, HypaCas9 (run once)
```

Each script has a usage note at the top of the file. Settings are fixed by dataset size before the final runs
(≥ 5,000 training guides: batch 128, 40 epochs, patience 10; otherwise batch 32, 60 epochs, patience 15) and are not tuned on test sets.

## Reproducibility notes

- Training was done on an Apple MPS GPU, which is not bit-reproducible: the same seed gave CRISPRon single-model means of 0.7803 and 0.7784 in two runs.
- Bootstrap intervals resample test guides only; they do not include variation between pretraining runs (SD about 0.014 Spearman).
- The CrisprDA numbers come from the authors' released weights evaluated by us on the authors' test files.

## License

Code: MIT (see `LICENSE`). The datasets and the CrisprDA code and weights keep their original licences.

## Citation

The paper is under preparation; a `CITATION.cff` will be added when it is accepted.
