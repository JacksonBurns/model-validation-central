# atomjepa2d

**Atom-JEPA-2D on the model-validation-central protocol.** This is a **2D**
model: chemprop 2.3.1's `BondMessagePassing` in the Atom-JEPA paper shape
(RIGR atom/bond features d_v=52/d_e=2, hidden d_h=2048, depth 6, bias=False)
— the `JEPAMP` encoder — pretrained by intra-molecular latent prediction
(joint atom + subgraph targets, 684,000 steps) and fine-tuned per fold.
It is **not** a re-run of `studies/atom-jepa` (khelverskovp's 3D
EquiformerV3, published arm `atomjepa_ft`); the name says 2D. In this repo's
frame it belongs next to `chemeleon`: a D-MPNN initialised from a
self-supervised encoder and fine-tuned with a frozen recipe.

Two arms are fitted here, and the study keeps the repo's convention of
pricing the single-task/multitask distinction (`chemprop` vs `chemprop_st`):

| arm | model per fold | fits | files/data set |
| --- | --- | --- | --- |
| `atomjepa2d_st` | one endpoint (single-task, n_tasks=1) | 15 endpoints x 25 = 375 | 225 (exp) + 150 (bio), per endpoint |
| `atomjepa2d_mt` | one assay family, masked multitask | 6 families x 25 = 150 | 75 (exp) + 75 (bio), per family |

The imported reference arms (`lgbm`, `chemprop_st`, `chemprop`, `chemeleon`,
`monroe`) are copied from `studies/expansion-ml-comparison`'s tracked
predictions, not refit — the repo's rule ("two runs differ by their seeds
even when nothing else does"). The published 3D Atom-JEPA arm
(`atomjepa_ft`) enters the analysis at the fold-metrics level from
`studies/atom-jepa/results/`; its per-fold predictions ship only for
ExpansionRx, so it is not in this study's Tukey panel.

## Evaluation protocol

Unchanged from the source study. The `ds` column fixes a train/test split
(30% cluster-pure test, BitBIRCH-Lean clusters shipped in the CSV). Inside
`ds == 'train'`: 5 repeats x 5-fold `GroupKFold` grouped by `cluster` -> 25
replicates. Four fifths train, the held-out fifth picks the best epoch
(early stopping), and every model is scored on the identical untouched test
set. Seeds: `fold_seed(r, f) = 0xF00D + 100r + f`, one model per
(unit, repeat, fold). Metrics: R^2, Spearman rho, MAE per
(endpoint, method, repeat, fold); Tukey HSD (alpha = 0.05) against the best
method at report, fold-paired t-tests for head-to-head.

A molecule enters an endpoint's loss only where it has a value (masked
multitask), and test predictions are written only for test molecules with a
label for that endpoint, so `n` per fold is identical across arms and
`assert_balanced` holds. MAE is on log10(x+1)-scaled units (README of the
source study: an MAE of 0.175 is not a clean 1.5-fold error).

## Model and recipe (frozen)

Encoder: `JEPAMP(d_v=52, d_e=2, d_h=2048, depth=6, bias=False)`,
strict-load (`load_state_dict(..., strict=True)`) of
`~/chemeleon-working/models/atomjepa_2d/output/pretrain_joint/encoder_step684000.pt`
(sha256 `f0eff53b527530c893123f8e63ea9ce0adc32cab199dfe349c5901c5a0042ad7`;
state dict = the pure `BondMessagePassing` W_i/W_h/W_o keys, zero adapter
shim). Aggregation: `MeanAggregation`. Head: 1-layer `RegressionFFN`,
hidden 256, ReLU, dropout 0.1.

Recipe = the **frozen** H.1.4 regression family of
`~/chemeleon-working/models/atomjepa_2d/atomjepa2d_sweep_config.yaml`
(arXiv 2610.08400 Table 30), not selected per endpoint:

    AdamW, encoder lr 5e-5, head lr x10, weight decay 0
    cosine decay + 10-epoch linear warmup (init lr 0.1x, floor 1e-7)
    encoder frozen (zeroed grads) for the first 10 epochs
    dropout 0.1 (encoder + head), grad-clip 10 (norm)
    Huber loss, delta 1.0, on per-target labels standardized on TRAIN rows of
      the fold only (mean/sd over that column's finite train entries);
      the head's UnscaleTransform returns predictions in label units
    weight EMA 0.99 (shadow weights used for validation/prediction;
      ModelCheckpoint saves the best-epoch EMA weights)
    50-epoch cap, early stopping on val_loss, patience 10, min_delta 0

`mt` swaps the criterion for `scripts/mvc_masked_loss.MaskedHuberKendallLoss`:
per-task masked Huber (a molecule enters an endpoint's loss only where it
has a value) + Kendall uncertainty weighting (learned log sigma_t^2 per
task, MONROE recipe ported from `atomjepa2d/supervised2d.py`). Everything
else is identical, including the seed.

## How it was run

```
~/src/model-validation-central $ git checkout atomjepa2d
studies/expansion-ml-comparison $ ADME_DATASET=<ds> python 01_make_folds.py   # deterministic
studies/atomjepa2d $ ADME_DATASET=<ds> python 00_import_baselines.py          # 5 arms copied
studies/atomjepa2d $ ADME_DATASET=<ds> python 05_collect_metrics.py --no-parquet  # parity gate:
#   rebuilt baselines == published to < 1e-9 on both data sets (measured 5e-16 / 2e-16)
~/chemeleon-working/models/atomjepa_2d/scripts/run_mvc_st_sweep.sh   # 375 fits, sequential
~/chemeleon-working/models/atomjepa_2d/scripts/mvc_finetune.py --mode mt ... # 150 fits
studies/atomjepa2d $ ADME_DATASET=<ds> python 05_collect_metrics.py && python 06_report.py
```

Environment: `chemeleon` conda env — Python 3.12.12, chemprop 2.3.1,
torch 2.14.0+cu130, lightning 2.6.6, rdkit 2026.03.6, scikit-learn 1.9.1,
numpy 2.5.3, pandas 3.0.5. Analysis (`05/06/07`) runs in the `mvc` env —
Python 3.12.16, pandas 3.0.5, numpy 2.5.2, scipy 1.17.1, scikit-learn 1.9.0,
statsmodels 0.14.6, pingouin 0.6.1 (the repo's pinned versions).

Machine: Quadro RTX 6000 (24 GB), one process at a time (the source README's
two-GPU-jobs starvation note), peak ~1.4 GB. Host and GPU are recorded in
every diagnostics file.

RDKit caveat: both data sets ship their `cluster` and `ds` columns; master.csv
SMILES are 100% parseable under both 2026.03.5 (repo) and 2026.03.6 (our
env) — checked — so no molecule enters or leaves the comparison through the
parseability filter, and the 2D pipeline has no conformer-generation surface
(the 3D arm's ETKDG sensitivity does not apply here).

Provenance of every fit: one `section="mvc"` row per fold-fit in
`~/chemeleon-working/models/atomjepa_2d/output/ledger/runs.jsonl` (recipe
params + seed + wall_s + best_epoch + sizes), and
`diagnostics/<ds>/atomjepa2d_{st,mt}_<unit>_r<r>_f<f>.json` per cell.

## Results

See `results/<ds>/tables/summary.md` (mean +/- sd per endpoint x arm x
metric, Tukey-tagged) and `~/src/mvc-exploration/results_atomjepa2d{,_mt}/`
(head-to-head, ranks, win/tie/loss). Cross-protocol summary:
`~/chemeleon-working/models/atomjepa_2d/MVC_RESULTS.md`.

One regime note, measured not tuned: on the smallest Biogen endpoints
(LOG_RPPB, LOG_HPPB: ~90 train molecules per fold, ~2 optimizer
steps/epoch) the frozen 50-epoch recipe underfits — best_epoch pins to
the cap (91-95% of folds), the EMA-0.99 horizon spans the whole run, and
20 of the 50 epochs are freeze + warmup. The single-task arm is the
driver's native shape at the recipe's operating point; the multitask arm
is the protocol's own lever on exactly this (10-20x more training rows
per family fit), which is why the repo prices ``chemprop`` vs
``chemprop_st`` as separate arms and why we ship both.

## Attribution

Data sets: ExpansionRx — Expansion Therapeutics + OpenADMET, CC BY 4.0
(doi:10.57967/hf/9687). Biogen ADME — Biogen / molecularinformatics
Computational-ADME, Fang et al. Protocol, baselines and statistics:
`model-validation-central` (Pat Walters, MIT). Atom-JEPA pretraining method:
Petersen et al., arXiv 2610.08400 (2D adaptation and its pretraining run by
us, Jackson Burns, MIT-licensed code in `~/chemeleon-working`).
