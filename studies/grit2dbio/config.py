"""Shared configuration for the Atom-JEPA-2D comparison.

Atom-JEPA-2D (this study's arms) is a **2D** model: chemprop 2.3.1's
BondMessagePassing in the Atom-JEPA paper shape (RIGR atom/bond features
d_v=52/d_e=2, d_h=2048, depth=6, bias=False) -- the JEPAMP encoder --
pretrained by intra-molecular latent prediction (joint atom/subgraph
targets, 684k steps) and fine-tuned with the paper's frozen H.1.4
regression recipe (AdamW, encoder lr 5e-5, head lr x10, cosine decay with
10-epoch linear warmup, encoder frozen for the first 10 epochs, dropout
0.1, grad-clip 10, Huber loss on per-target train-fold-standardized labels,
weight EMA 0.99, 50-epoch cap, early stopping on validation loss with
patience 10). No 3D, no conformers, no fingerprints beyond the graph.

This study is NOT a re-run of ``studies/atom-jepa`` (khelverskovp's 3D
EquiformerV3, arm ``atomjepa_ft``). The name says 2D; the model is a
D-MPNN and belongs next to ``chemeleon`` in this repo's frame.

Two arms, fitted here:

  atomjepa2d_st   single-task: one model per (endpoint, repeat, fold),
                  15 endpoints x 25 folds = 375 fits. The fine-tune driver
                  is n_tasks=1 by construction, so this is its native arm,
                  directly comparable to ``chemprop_st`` and ``lgbm``.
  atomjepa2d_mt   multitask per assay family: one model per
                  (family, repeat, fold) trained on all endpoints of the
                  family with a masked Huber loss + Kendall uncertainty
                  weighting (a molecule enters an endpoint's loss only
                  where it has a value), 6 families x 25 folds = 150 fits.
                  The multitask arm is the fair comparator for
                  ``chemeleon`` / ``chemprop``; the repo prices that
                  distinction with the ``chemprop`` vs ``chemprop_st``
                  pair, and we keep both arms so the comparison is honest.

Evaluation protocol
-------------------
Unchanged from the source study. The ``ds`` column fixes a train/test split
(30% cluster-pure test). Inside ``ds == 'train'``: 5 repeats x 5-fold
GroupKFold grouped by ``cluster`` -> 25 replicates. Four fifths train, the
held-out fifth picks the best epoch (early stopping), and every model is
scored on the identical untouched test set. Seeds: ``fold_seed(r, f) =
0xF00D + 100*r + f``. Metrics R^2, Spearman rho and MAE per
(endpoint, method, repeat, fold); MAE is on log10(x+1)-scaled units.

Baselines are imported from ``studies/expansion-ml-comparison`` (the five
reference arms, copied from the tracked predictions parquet -- zero compute).
The published 3D Atom-JEPA arm (``atomjepa_ft``) is compared at the
fold_metrics level in the analysis: its per-fold predictions are not fully
shipped for Biogen, so it is not in the Tukey panel.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# --- data sets -----------------------------------------------------------


@dataclass(frozen=True)
class DataSet:
    """One collection of molecules and endpoints, and how to group them."""

    name: str
    label: str
    targets: list[str]
    groups: dict[str, list[str]]

    @property
    def group_of(self) -> dict[str, str]:
        return {t: g for g, ts in self.groups.items() for t in ts}


DATASETS = {
    "expansion": DataSet(
        name="expansion",
        label="ExpansionRx",
        targets=[
            "LogD",
            "LogS",
            "LOG_HLM",
            "LOG_MLM",
            "LOG_Caco_AB",
            "LOG_Caco_Efflux",
            "LOG_MPPB",
            "LOG_MBPB",
            "LOG_MGMB",
        ],
        groups={
            "physchem_binding": ["LogD", "LogS", "LOG_MPPB", "LOG_MBPB", "LOG_MGMB"],
            "metabolism": ["LOG_HLM", "LOG_MLM"],
            "permeability": ["LOG_Caco_AB", "LOG_Caco_Efflux"],
        },
    ),
    "biogen": DataSet(
        name="biogen",
        label="Biogen ADME",
        targets=[
            "LOG_SOL",
            "LOG_HLM",
            "LOG_RLM",
            "LOG_MDR1_ER",
            "LOG_HPPB",
            "LOG_RPPB",
        ],
        groups={
            "physchem_binding": ["LOG_SOL", "LOG_HPPB", "LOG_RPPB"],
            "metabolism": ["LOG_HLM", "LOG_RLM"],
            "permeability": ["LOG_MDR1_ER"],
        },
    ),
}

DATASET = os.environ.get("ADME_DATASET", "expansion")
if DATASET not in DATASETS:
    raise SystemExit(
        f"unknown ADME_DATASET {DATASET!r} -- choose from {', '.join(DATASETS)}"
    )
ACTIVE = DATASETS[DATASET]

# --- paths ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_REPO = Path(
    os.environ.get("ADME_SOURCE_REPO", PROJECT_DIR.parent / "expansion-ml-comparison")
).expanduser()

DATA_DIR = PROJECT_DIR / "data" / DATASET
FOLD_DIR = PROJECT_DIR / "folds" / DATASET
PRED_DIR = PROJECT_DIR / "predictions" / DATASET
DIAG_DIR = PROJECT_DIR / "diagnostics" / DATASET
RESULTS_DIR = PROJECT_DIR / "results" / DATASET
LOG_DIR = PROJECT_DIR / "logs" / DATASET
SCRATCH_DIR = PROJECT_DIR / "scratch" / DATASET

FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

MASTER_CSV = DATA_DIR / "master.csv"
FOLD_CSV = FOLD_DIR / "fold_assignments.csv"

PREDICTIONS_PARQUET = RESULTS_DIR / "predictions_all.parquet"
FOLD_METRICS_CSV = RESULTS_DIR / "fold_metrics.csv"
DIAGNOSTICS_CSV = RESULTS_DIR / "diagnostics.csv"
TIMING_CSV = RESULTS_DIR / "timing.csv"


@dataclass(frozen=True)
class Paths:
    """Where one data set's outputs live, for the summary and the page builder."""

    dataset: DataSet
    results: Path

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def tables(self) -> Path:
        return self.results / "tables"

    @property
    def fold_metrics(self) -> Path:
        return self.results / "fold_metrics.csv"

    @property
    def diagnostics(self) -> Path:
        return self.results / "diagnostics.csv"

    @property
    def timing(self) -> Path:
        return self.results / "timing.csv"


def paths(name: str) -> Paths:
    if name not in DATASETS:
        raise SystemExit(f"unknown data set {name!r} -- choose from {', '.join(DATASETS)}")
    return Paths(DATASETS[name], PROJECT_DIR / "results" / name)


# --- data columns --------------------------------------------------------
SMILES_COL = "SMILES"
ID_COL = "Name"
SET_COL = "ds"
CLUSTER_COL = "cluster"

TARGET_COLS = list(ACTIVE.targets)
TARGET_GROUPS = {group: list(targets) for group, targets in ACTIVE.groups.items()}
GROUPS = list(TARGET_GROUPS)
GROUP_OF = dict(ACTIVE.group_of)

assert sorted(GROUP_OF) == sorted(TARGET_COLS), "TARGET_GROUPS must cover TARGET_COLS exactly"

# --- methods -------------------------------------------------------------
LGBM_METHOD = "lgbm"
CHEMPROP_ST_METHOD = "chemprop_st"
CHEMPROP_MT_METHOD = "chemprop"
CHEMELEON_METHOD = "chemeleon"
MONROE_METHOD = "monroe"
ST_METHOD = "bio2d_st"
MT_METHOD = "bio2d_mt"
MTC_METHOD = "bio2d_mtc"  # reserved; no sweeps write it (inert gate below)
FT3D_METHOD = "atomjepa_ft"  # published 3D Atom-JEPA (EquiformerV3), predictions imported zero-compute
EGO_ST_METHOD = "atomjepa2d_st"  # joint-pretrain arm of studies/atomjepa2d, imported zero-compute
EGO_MT_METHOD = "atomjepa2d_mt"
# --- GRIT arms (fitted here) -------------------------------------------
GRIT_ST_METHOD = "grit2d_st"        # GRIT-JEPA-2D joint 684k, single-task
GRIT_MT_METHOD = "grit2d_mt"        # GRIT-JEPA-2D joint 684k, multitask
GRITB_ST_METHOD = "grit2dbio_st"    # GRIT-BIO stage-2 encoder, single-task
GRITB_MT_METHOD = "grit2dbio_mt"

# The arms imported from the source comparison, and whether each writes one
# prediction file per endpoint (single-task) or one per assay family.
BASELINE_IS_SINGLE_TASK = {
    LGBM_METHOD: True,
    CHEMPROP_ST_METHOD: True,
    CHEMPROP_MT_METHOD: False,
    CHEMELEON_METHOD: False,
    MONROE_METHOD: True,
    FT3D_METHOD: True,
    EGO_ST_METHOD: True,
    EGO_MT_METHOD: False,
    ST_METHOD: True,     # bio2d_st imported zero-compute from atomjepa2dbio
    MT_METHOD: False,    # bio2d_mt likewise
}
BASELINE_METHODS = list(BASELINE_IS_SINGLE_TASK)

METHOD_LABELS = {
    LGBM_METHOD: "LightGBM + Morgan",
    CHEMPROP_ST_METHOD: "ChemProp single-task",
    CHEMPROP_MT_METHOD: "ChemProp multi-task",
    CHEMELEON_METHOD: "ChemProp + CheMeleon",
    MONROE_METHOD: "Monroe + TabPFN 3",
    FT3D_METHOD: "Atom-JEPA 3D (published)",
    EGO_ST_METHOD: "Atom-JEPA-2D single-task (joint)",
    EGO_MT_METHOD: "Atom-JEPA-2D multi-task (joint)",
    ST_METHOD: "Chemprop-JEPA-BIO single-task",
    MT_METHOD: "Chemprop-JEPA-BIO multi-task",
    MTC_METHOD: "Chemprop-JEPA-BIO MT Custom",
    GRIT_ST_METHOD: "GRIT-JEPA-2D single-task",
    GRIT_MT_METHOD: "GRIT-JEPA-2D multi-task",
    GRITB_ST_METHOD: "GRIT-BIO single-task",
    GRITB_MT_METHOD: "GRIT-BIO multi-task",
}

ALL_METHODS = list(METHOD_LABELS)

# What the report compares. The BIO arms join once their sweeps land; while
# they run the study is staged and the panel is the imported reference arms.
METHODS = [LGBM_METHOD, CHEMPROP_ST_METHOD, CHEMPROP_MT_METHOD,
           CHEMELEON_METHOD, MONROE_METHOD, EGO_ST_METHOD, EGO_MT_METHOD]
if (PRED_DIR / ST_METHOD).exists() and any((PRED_DIR / ST_METHOD).glob("*.csv")):
    METHODS.append(ST_METHOD)
if (PRED_DIR / MT_METHOD).exists() and any((PRED_DIR / MT_METHOD).glob("*.csv")):
    METHODS.append(MT_METHOD)
if (PRED_DIR / MTC_METHOD).exists() and any((PRED_DIR / MTC_METHOD).glob("*.csv")):
    METHODS.append(MTC_METHOD)
if (PRED_DIR / FT3D_METHOD).exists() and any((PRED_DIR / FT3D_METHOD).glob("*.csv")):
    METHODS.append(FT3D_METHOD)
for _m in (GRIT_ST_METHOD, GRIT_MT_METHOD, GRITB_ST_METHOD, GRITB_MT_METHOD):
    if (PRED_DIR / _m).exists() and any((PRED_DIR / _m).glob("*.csv")):
        METHODS.append(_m)

# FT_METHOD is the arm whose per-fold diagnostics 05_collect_metrics.py gathers.
FT_METHOD = GRIT_ST_METHOD

# --- fine-tune recipe (FROZEN; provenance atomjepa2d_sweep_config.yaml) ---
# Consumed by models/atomjepa_2d/scripts/mvc_finetune.py on the
# dev/atomjepa2d-bio branch of ~/model-development/chemeleon. Same H.1.4
# regression family as studies/atomjepa2d; ONLY the encoder checkpoint
# changes: the Bio stage-2 encoder (PCBA-bio2d 10-epoch stage-2 on top of
# the joint encoder_step684000.pt), 52,238 steps.
RECIPE = {
    # FROZEN; provenance gritjepa2d_sweep_config.yaml (H.1.4 verbatim).
    # Consumed by models/grit_jepa_2d/scripts/mvc_finetune_g.py on
    # dev/gritjepa2d-bio. joint arms: encoder_step684000.pt (sha recorded
    # at P3 completion); bio arms: pretrain_bio_grit_full/encoder_step52238.pt.
    "ckpt": "~/chemeleon-working/models/grit_jepa_2d/output/"
            "pretrain_grit_joint/encoder_step684000.pt",
    "ckpt_sha256": "pending684k",
    "encoder_lr": 5.0e-5,
    "head_lr_mult": 10.0,
    "weight_decay": 0.0,
    "warmup_epochs": 10,
    "frozen_encoder_epochs": 10,
    "max_epochs": 50,
    "patience": 10,
    "min_delta": 0.0,
    "grad_clip": 10.0,
    "dropout": 0.1,
    "ema_decay": 0.99,
    "hidden_dim": 256,
    "n_layers": 1,
    "batch_size": 64,
    "huber_delta": 1.0,
    "kendall_init_logvar": -0.5,
}
RECIPE_BIO = dict(RECIPE)
RECIPE_BIO["ckpt"] = ("~/model-development/ckpts_grit/bio_g_full/"
                      "encoder_step52238.pt")
RECIPE_BIO["ckpt_sha256"] = "pending_bio_g_full"

# --- cross validation ----------------------------------------------------
N_REPEATS = 5
N_SPLITS = 5
RANDOM_SEED = 0xF00D

REPEATS = list(range(N_REPEATS))
FOLDS = list(range(N_SPLITS))


def fold_seed(repeat: int, fold: int) -> int:
    """A distinct, reproducible seed for each of the 25 fold models."""
    return RANDOM_SEED + 100 * repeat + fold


# --- tidy prediction schema ---------------------------------------------
PRED_COLUMNS = [
    "method",
    "endpoint",
    "repeat",
    "fold",
    ID_COL,
    SMILES_COL,
    "y_true",
    "y_pred",
]

METRICS = ["r2", "spearman", "mae"]
METRIC_HIGHER_IS_BETTER = {"r2": True, "spearman": True, "mae": False}
METRIC_LABELS = {"r2": "$R^2$", "spearman": "Spearman $\\rho$", "mae": "MAE"}


def pred_csv(method: str, name: str, repeat: int, fold: int) -> Path:
    """Tidy predictions for one method and fold -- also the resume point."""
    return PRED_DIR / method / f"{name}_r{repeat}_f{fold}.csv"


def ensure_dirs() -> None:
    for path in (DATA_DIR, FOLD_DIR, PRED_DIR, DIAG_DIR, RESULTS_DIR, LOG_DIR,
                 SCRATCH_DIR, FIGURE_DIR, TABLE_DIR):
        path.mkdir(parents=True, exist_ok=True)
