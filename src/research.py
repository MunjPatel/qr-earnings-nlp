"""Event-study evaluation: tone → abnormal returns, IS vs OOS."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import OOS_START


def _rank_ic(x: pd.Series, y: pd.Series) -> float:
    a = x.rank()
    b = y.rank()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    c = float(a.corr(b))
    return c if np.isfinite(c) else float("nan")


def decile_ls(df: pd.DataFrame, score_col: str, ret_col: str = "car", q: int = 5) -> dict:
    """Long top score quintile / short bottom; equal-weight mean return."""
    d = df.dropna(subset=[score_col, ret_col]).copy()
    if len(d) < q * 4:
        return {"ls_mean": float("nan"), "hit_rate": float("nan"), "n": len(d)}
    try:
        d["bucket"] = pd.qcut(d[score_col], q=q, labels=False, duplicates="drop")
    except ValueError:
        return {"ls_mean": float("nan"), "hit_rate": float("nan"), "n": len(d)}
    lo = int(d["bucket"].min())
    hi = int(d["bucket"].max())
    long = d.loc[d["bucket"] == hi, ret_col]
    short = d.loc[d["bucket"] == lo, ret_col]
    ls = float(long.mean() - short.mean())
    # Directional hit: positive score → positive CAR
    hit = float(((d[score_col] > 0) == (d[ret_col] > 0)).mean())
    return {"ls_mean": ls, "hit_rate": hit, "n": len(d), "n_long": len(long), "n_short": len(short)}


def evaluate_split(df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for score, name in (("lm_score", "lm_dictionary"), ("sup_score", "supervised_tfidf")):
        for ret in ("ar0", "car"):
            sub = df.dropna(subset=[score, ret])
            ic = _rank_ic(sub[score], sub[ret])
            # Spearman with p-value
            if len(sub) >= 20:
                sp = stats.spearmanr(sub[score], sub[ret])
                rho, pval = float(sp.correlation), float(sp.pvalue)
            else:
                rho, pval = float("nan"), float("nan")
            ls = decile_ls(sub, score, ret)
            rows.append(
                {
                    "split": label,
                    "model": name,
                    "ret": ret,
                    "n": len(sub),
                    "rank_ic": ic,
                    "spearman": rho,
                    "pvalue": pval,
                    "ls_mean": ls["ls_mean"],
                    "hit_rate": ls["hit_rate"],
                }
            )
    return pd.DataFrame(rows)


def run_event_study(panel: pd.DataFrame) -> dict:
    """
    panel columns: scores + ar0 + car + filed.
    In-sample = filed < OOS_START; OOS = filed >= OOS_START.
    """
    panel = panel.copy()
    panel["filed"] = pd.to_datetime(panel["filed"])
    is_mask = panel["filed"] < OOS_START
    oos_mask = panel["filed"] >= OOS_START

    summary = pd.concat(
        [
            evaluate_split(panel.loc[is_mask], "in_sample"),
            evaluate_split(panel.loc[oos_mask], "oos"),
            evaluate_split(panel, "full"),
        ],
        ignore_index=True,
    )

    # Ablation: does supervised beat LM on OOS CAR IC?
    oos = summary.loc[(summary["split"] == "oos") & (summary["ret"] == "car")]
    lm_ic = float(oos.loc[oos["model"] == "lm_dictionary", "rank_ic"].iloc[0]) if len(oos) else float("nan")
    sup_ic = float(oos.loc[oos["model"] == "supervised_tfidf", "rank_ic"].iloc[0]) if len(oos) else float("nan")

    # Pre-event placebo: scores should NOT predict car_pre
    placebo_rows = []
    oos_df = panel.loc[oos_mask]
    for score, name in (("lm_score", "lm_dictionary"), ("sup_score", "supervised_tfidf")):
        placebo_rows.append(
            {
                "model": name,
                "rank_ic_pre": _rank_ic(oos_df[score], oos_df["car_pre"]),
                "rank_ic_car": _rank_ic(oos_df[score], oos_df["car"]),
            }
        )
    placebo = pd.DataFrame(placebo_rows)

    # Rolling / yearly IC for supervised on CAR
    yearly = []
    for year, g in panel.groupby(panel["filed"].dt.year):
        yearly.append(
            {
                "year": int(year),
                "n": len(g),
                "ic_lm_car": _rank_ic(g["lm_score"], g["car"]),
                "ic_sup_car": _rank_ic(g["sup_score"], g["car"]),
                "ic_lm_ar0": _rank_ic(g["lm_score"], g["ar0"]),
                "ic_sup_ar0": _rank_ic(g["sup_score"], g["ar0"]),
            }
        )

    return {
        "summary": summary,
        "placebo": placebo,
        "yearly_ic": pd.DataFrame(yearly),
        "meta_stats": {
            "oos_lm_car_ic": lm_ic,
            "oos_sup_car_ic": sup_ic,
            "oos_sup_minus_lm_ic": sup_ic - lm_ic if np.isfinite(sup_ic) and np.isfinite(lm_ic) else float("nan"),
            "n_is": int(is_mask.sum()),
            "n_oos": int(oos_mask.sum()),
            "n_total": len(panel),
        },
    }
