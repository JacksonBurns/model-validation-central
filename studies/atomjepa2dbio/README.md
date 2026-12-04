# atomjepa2dbio

**Chemprop-JEPA-BIO (the Bio stage-2 Atom-JEPA 2D encoder) on the
model-validation-central protocol.** This is the second encoder arm of the
Atom-JEPA-2D family. The encoder is chemprop 2.3.1's `BondMessagePassing` in
the Atom-JEPA paper shape (RIGR atom/bond features d_v=52/d_e=2, hidden
d_h=2048, depth 6, bias=False), pre-trained jointly (Uni-Mol 18.9M corpus,
684k steps) and then put through a **stage-2 on PCBA-bio2d** (1,337,298
molecules x 1,089 PCBA assay labels, 10 epochs = 52,238 steps, JEPA + 10x
UW-focal supervised objective, seed 42):
`encoder_step52238.pt`, sha256
`2bc1819b03f1aed9f9c4b3cfd6816b4d634006bb09191d31c6d62bcef41daf61`.

The question this study asks: **does bio-assay stage-2 pre-training transfer
to ADME endpoints on the published 5x5 cluster-CV protocol**, measured
against the *same* encoder family without stage-2 (the joint Atom-JEPA-2D
arms, imported zero-compute from `studies/atomjepa2d`) and the full reference
panel (lgbm, chemprop_st, chemprop, chemeleon, monroe).

## Arms

| arm | model per fold | fits | source |
| --- | --- | --- | --- |
| `bio2d_st` | one endpoint, single-task (n_tasks=1) | 15 endpoints x 25 = 375 | fitted here |
| `bio2d_mt` | one assay family, masked multitask + Kendall UW | 6 families x 25 = 150 | fitted here |
| `atomjepa2d_st` / `atomjepa2d_mt` | joint encoder (no stage-2), same recipe | 375 + 150 | imported from studies/atomjepa2d (this repo, zero compute) |
| `lgbm`, `chemprop_st`, `chemprop`, `chemeleon`, `monroe` | reference arms | 525 + 350 | imported from studies/expansion-ml-comparison (copied parquet/CSVs, zero compute) |

Fine-tune recipe is the FROZEN paper H.1.4 regression family, byte-identical
to studies/atomjepa2d (`config.RECIPE`): AdamW encoder lr 5e-5, head x10,
cosine + 10-epoch warmup, encoder frozen 10 epochs, Huber delta 1, EMA 0.99,
50-epoch cap, early stop patience 10, batch 64. The ONLY change vs the ego
arms is the encoder checkpoint.

Protocol is unchanged: 30% cluster-pure holdout, 5 repeats x 5-fold
GroupKFold over BitBIRCH-Lean clusters, `fold_seed(r,f) = 0xF00D + 100r + f`.
`data/*/master.csv` and `folds/*/fold_assignments.csv` are md5-identical to
studies/atomjepa2d (verified at study creation, 2026-12-04).

## Fitting

The driver is `mvc_finetune.py` on branch `dev/atomjepa2d-bio` of
`~/model-development/chemeleon` (models/atomjepa_2d/scripts/). Launch per
endpoint/family on the study dir; resumable (skips existing prediction CSVs);
writes the 8-column tidy interface atomically (temp + rename):

    predictions/<ds>/<method>/<unit>_r{repeat}_f{fold}.csv
    columns: method, endpoint, repeat, fold, Name, SMILES, y_true, y_pred

Every fold-fit appends a ledger row (section="mvc") to the chemeleon repo's
result_ledger (runs.jsonl), with the ckpt sha256 in the source field.

## Etiquette

Published result files of other studies are never touched. This study's
fitted-arm prediction CSVs are tracked (like studies/atomjepa2d's); the
imported arms' CSVs and everything under data/, folds/, diagnostics/, logs/,
scratch/ are regenerated and stay ignored.

## Score chain

    conda run -n mvc python 05_collect_metrics.py     # ADME_DATASET=expansion|biogen
    conda run -n mvc python 06_report.py
    conda run -n mvc python 07_summary.py

-> results/<ds>/{fold_metrics.csv, tables/{summary.md,summary.csv,head_to_head.csv}}.
