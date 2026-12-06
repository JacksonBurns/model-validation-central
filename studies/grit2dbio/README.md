# grit2dbio

**GRIT-JEPA-2D (joint + Bio stage-2) on the model-validation-central protocol.**
Four arms fitted here, one study, one shared reference panel:

| arm | encoder | model per fold | fits | source |
| --- | --- | --- | --- | --- |
| `grit2d_st` | GRIT stage-1 joint, `encoder_step684000.pt` (Uni-Mol 18.9M, 684k steps) | single-task endpoint | 15 x 25 = 375 | fitted (local box -> Estes) |
| `grit2d_mt` | same | assay family, masked Huber + Kendall UW | 6 x 25 = 150 | fitted |
| `grit2dbio_st` | GRIT-BIO stage-2, `pretrain_bio_grit_full/encoder_step52238.pt` | single-task | 375 | fitted (Estes GPU1) |
| `grit2dbio_mt` | same | multitask family | 150 | fitted |

Imported zero-compute: `lgbm`, `chemprop_st`, `chemprop`, `chemeleon`,
`monroe` (studies/expansion-ml-comparison), `atomjepa2d_st/mt`
(studies/atomjepa2d), `bio2d_st/mt` (studies/atomjepa2dbio — the D-MPNN
Bio ladder, completed 2026-12-05). GraphTM baseline skipped per protocol.

Fine-tune recipe: FROZEN paper H.1.4 regression family, verbatim
(`gritjepa2d_sweep_config.yaml` __default__, asserted equal to
`atomjepa2d_sweep_config.yaml` in tests). The ONLY changes vs the D-MPNN
arms are the encoder architecture (GRIT transformer d_h 720 / depth 10 /
10 heads, RIGR d_v 52 / d_e 2, strict-load identity gate) and the
checkpoint. Driver: `models/grit_jepa_2d/scripts/mvc_finetune_g.py`
(dev/gritjepa2d-bio).

Protocol unchanged: 30% cluster-pure test split, 5 repeats x 5-fold
GroupKFold over BitBIRCH-Lean clusters, `fold_seed(r,f) = 0xF00D + 100r + f`.
`data/*/master.csv` and `folds/*/fold_assignments.csv` are md5-identical
to studies/atomjepa2d (verified at scaffold, 2026-12-05).

## Fitting

    # Estes, GPU1:
    CKPT=<encoder> SHA=<sha12> METHOD_ST=grit2d_st METHOD_MT=grit2d_mt \
      MVC_G_STUDY=~/src/model-validation-central/studies/grit2dbio \
      screen -dmS mvc_g bash scripts/run_mvc_g_watchdog.sh

Ledger: one row per fold-fit, section="mvc", source `mvc_g_st:<sha>` /
`mvc_g_mt:<sha>`, extra.arch="grit".
