#!/usr/bin/env python
"""Step 7: Atom-JEPA-2D against every arm, both data sets, and what decides it.

Run after 05_collect_metrics.py and 06_report.py for both data sets. Writes,
under results/:

  calls.csv     for each pair and endpoint x metric, the paired difference over
                the 25 shared folds, signed so positive is the challenger
                better, called a win, a loss or no call at p < 0.05. Per-pair
                tests, uncorrected; the Tukey tables are the corrected reading.
                The pairs are atomjepa2d_st (the single-task arm, this study's
                focus) against each comparator, atomjepa2d_mt against st (the
                multitask-vs-single-task lever the repo prices with the
                chemprop/chemprop_st pair), and mt against chemeleon.
  levers.csv    per endpoint, the steps from ChemProp single-task to
                Atom-JEPA-2D single-task (representation + pre-training under
                the same fitting), and from st to mt (fitting the families
                jointly), signed so positive is better.
  size.csv      per endpoint, how many molecules a fold trains on, beside the
                st arm's margin over monroe, and the rank correlation.
  cost.csv      wall-clock per fitted fold, by data set and machine.

    python 07_summary.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel

import config as cfg

ST, MT = cfg.ST_METHOD, cfg.MT_METHOD
MTC = cfg.MTC_METHOD
PAIRS = [(ST, cfg.MONROE_METHOD), (ST, cfg.CHEMELEON_METHOD),
         (ST, cfg.CHEMPROP_MT_METHOD), (ST, cfg.CHEMPROP_ST_METHOD),
         (ST, cfg.LGBM_METHOD), (MT, ST), (MT, cfg.CHEMELEON_METHOD),
         (ST, cfg.EGO_ST_METHOD), (MT, cfg.EGO_MT_METHOD),
         (MTC, MT), (MTC, cfg.CHEMELEON_METHOD), (MTC, cfg.MONROE_METHOD)]
OUT = cfg.PROJECT_DIR / "results"


def load_metrics() -> pd.DataFrame:
    frames = [pd.read_csv(cfg.paths(n).fold_metrics).assign(dataset=cfg.DATASETS[n].label)
              for n in cfg.DATASETS]
    return pd.concat(frames, ignore_index=True)


def calls(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, endpoint), sub in metrics.groupby(["dataset", "endpoint"], sort=False):
        for metric in cfg.METRICS:
            wide = sub.pivot_table(index=["repeat", "fold"], columns="method", values=metric)
            sign = 1 if cfg.METRIC_HIGHER_IS_BETTER[metric] else -1
            for focus, other in PAIRS:
                if focus not in wide.columns or other not in wide.columns:
                    continue
                pair = wide[[focus, other]].dropna()
                if len(pair) != cfg.N_REPEATS * cfg.N_SPLITS:
                    raise SystemExit(f"{ds} {endpoint} {focus}/{other}: {len(pair)} folds, not 25")
                gain = sign * (pair[focus] - pair[other])
                p = ttest_rel(pair[focus], pair[other]).pvalue
                call = "win" if p < 0.05 and gain.mean() > 0 else ("loss" if p < 0.05 else "no call")
                rows.append({"dataset": ds, "endpoint": endpoint, "metric": metric,
                             "focus": focus, "other": other,
                             "focus_mean": pair[focus].mean(), "other_mean": pair[other].mean(),
                             "gain": gain.mean(), "folds_won": int((gain > 0).sum()),
                             "p": p, "call": call})
    return pd.DataFrame(rows)


def levers(metrics: pd.DataFrame) -> pd.DataFrame:
    """chemprop_st -> atomjepa2d_st -> atomjepa2d_mt, on R2 and MAE.

    The first step swaps the architecture for the pre-trained one under the
    same single-task fitting; the second fits the assay family jointly
    instead of one endpoint at a time. Signed so positive is better.
    """
    means = metrics.groupby(["dataset", "endpoint", "method"])[["r2", "mae"]].mean()
    rows = []
    for (ds, endpoint), g in means.groupby(level=[0, 1], sort=False):
        g = g.droplevel([0, 1])
        def d(m, a, b, col, flip=False):
            if m not in g.index:
                return np.nan
            # panel has no MTC (custom-loss multitask) arm; guard baseline lookups
            if a not in g.index:
                return np.nan
            if b is not None and b not in g.index:
                return np.nan
            v = g.loc[m, col] - g.loc[a, col] if b is None else g.loc[m, col] - g.loc[b, col]
            return -v if flip else v
        rows.append({
            "dataset": ds, "endpoint": endpoint,
            "pretrain_r2": d(ST, cfg.CHEMPROP_ST_METHOD, None, "r2"),
            "multitask_r2": d(MT, ST, None, "r2"),
            "custom_r2": d(MTC, MT, None, "r2"),
            "net_r2": d(ST, cfg.LGBM_METHOD, None, "r2"),
            "pretrain_mae": d(cfg.CHEMPROP_ST_METHOD, ST, None, "mae"),
            "multitask_mae": d(ST, MT, None, "mae"),
            "custom_mae": d(MT, MTC, None, "mae"),
            "net_mae": d(cfg.LGBM_METHOD, ST, None, "mae"),
        })
    return pd.DataFrame(rows)


def size(lv: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Molecules per training fold against the st arm's margin over Monroe."""
    rows = []
    for name, ds in cfg.DATASETS.items():
        master = pd.read_csv(cfg.PROJECT_DIR / "data" / name / "master.csv")
        folds = pd.read_csv(cfg.PROJECT_DIR / "folds" / name / "fold_assignments.csv")
        train = master[master[cfg.SET_COL] == "train"]
        for endpoint in ds.targets:
            labelled = set(train.loc[train[endpoint].notna(), cfg.ID_COL])
            per_fold = [len(labelled - set(g.loc[g["fold"] == f, cfg.ID_COL]))
                        for _, g in folds.groupby("repeat") for f in cfg.FOLDS]
            rows.append({"dataset": ds.label, "endpoint": endpoint,
                         "n_train": int(np.median(per_fold)),
                         "n_test": int((master[cfg.SET_COL].eq("test")
                                        & master[endpoint].notna()).sum())})
    t = pd.DataFrame(rows).merge(lv[["dataset", "endpoint", "net_r2", "net_mae"]],
                                 on=["dataset", "endpoint"])
    stats = {f"rho_{m}": spearmanr(t["n_train"], t[f"net_{m}"]).statistic for m in ("r2", "mae")}
    stats.update({f"p_{m}": spearmanr(t["n_train"], t[f"net_{m}"]).pvalue for m in ("r2", "mae")})
    return t.sort_values("n_train"), stats


def cost() -> pd.DataFrame:
    frames = []
    for name, ds in cfg.DATASETS.items():
        diag = pd.read_csv(cfg.paths(name).diagnostics).assign(dataset=ds.label)
        frames.append(diag)
    d = pd.concat(frames, ignore_index=True)
    return (d.groupby(["dataset", "host", "gpu", "mode"])
            .agg(folds=("seconds", "size"), median_min=("seconds", lambda s: s.median() / 60),
                 total_h=("seconds", lambda s: s.sum() / 3600),
                 median_best_epoch=("best_epoch", "median"),
                 peak_mem_gb=("peak_mem_gb", "max"))
            .reset_index())


def main() -> None:
    pd.set_option("display.width", 200)
    metrics = load_metrics()

    table = calls(metrics)
    table.to_csv(OUT / "calls.csv", index=False)
    print("endpoint x metric calls per pair, paired t over 25 folds")
    print(pd.crosstab([table["focus"], table["other"]], [table["dataset"], table["call"]])
          .to_string(), "\n")

    lv = levers(metrics)
    lv.to_csv(OUT / "levers.csv", index=False)
    print(lv.round(3).to_string(index=False))
    for d, g in lv.groupby("dataset"):
        print(f"  {d} median R2: pre-training {g.pretrain_r2.median():+.3f}, "
              f"multitask {g.multitask_r2.median():+.3f}, "
              f"mtc over mt {g['custom_r2'].median():+.3f}, "
              f"net over lgbm {g.net_r2.median():+.3f}")
    print()

    sz, stats = size(lv)
    sz.to_csv(OUT / "size.csv", index=False)
    print(sz.round(3).to_string(index=False))
    print(f"  Spearman n_train vs net R2 {stats['rho_r2']:+.2f} (p {stats['p_r2']:.2f}), "
          f"vs net MAE {stats['rho_mae']:+.2f} (p {stats['p_mae']:.2f})\n")

    c = cost()
    c.to_csv(OUT / "cost.csv", index=False)
    print(c.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
