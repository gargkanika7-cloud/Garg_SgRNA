# Results tables from the manuscript

These CSV files are the tables of the paper (copied from the manuscript text). Raw per-seed predictions (`runs/`) are not included; the scripts in `scripts/` regenerate them.

- `table_I.csv`: Table I. Position of this work (information taken from the cited papers).
- `table_II.csv`: Table II. Datasets (training / test guides).
- `table_III.csv`: Table III. Spearman correlation on the authors' test splits. Single = mean ± s.d. over 10 fine-tuning seeds; ensemble = average of the seeds. CrisprDA = authors' released weights evaluated by us.
- `table_IV.csv`: Table IV. Spearman correlation of ensemble predictions (ours: 10-seed ensembles; "3-seed avg" = mean of three pretraining-seed ensembles). "Selected scratch" chooses with or without dinucleotide features per dataset by validation SRCC.
- `table_V.csv`: Table V. Paired bootstrap on test guides, mean difference in Spearman correlation between ensembles (A − B), 95% CI.
- `table_VI.csv`: Table VI. Spearman correlation of the 10-seed ensemble for each pretraining seed, and the standard deviation across pretraining seeds.
- `table_VII.csv`: Table VII. Ablations (ten-seed ensembles; "8 small" = mean over the eight small datasets).
- `table_VIII.csv`: Table VIII. Spearman correlation of models that see only the four readable inputs (TSK: mean ± s.d. over five seeds).
- `table_IX.csv`: Table IX. Spearman correlation of ensemble predictions on three datasets not used in development (ours: 10-seed ensembles; pretrained = WT checkpoints, each seed's 10-seed ensemble and the z-scored average of the three (30 models); CrisprDA = the authors' single models).
- `table_X.csv`: Table X. Paired bootstrap differences in Spearman correlation (A − B) with 95% intervals over test guides (2000 resamples; datasets held fixed in the mean).
