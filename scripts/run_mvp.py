"""EDGAR 8-K tone → Databento event-window abnormal returns."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import CAR_END, CAR_START, OOS_START, OUTPUTS  # noqa: E402
from edgar import build_earnings_events  # noqa: E402
from nlp import score_events  # noqa: E402
from prices import event_windows, load_price_panel  # noqa: E402
from research import run_event_study  # noqa: E402


def main() -> None:
    out = OUTPUTS
    out.mkdir(parents=True, exist_ok=True)

    print("Fetching SEC EDGAR 8-K Item 2.02 filings...")
    events = build_earnings_events(force=False)
    print(f"Events with text: {len(events)} across {events['ticker'].nunique()} tickers")

    print("Scoring tone (LM dictionary + supervised TF-IDF)...")
    scored = score_events(events)

    print("Loading Databento prices / building event windows...")
    prices = load_price_panel(force=False)
    windows = event_windows(prices, scored)
    panel = scored.merge(windows, on=["ticker", "accession"], how="inner", suffixes=("", "_w"))
    if "filed_w" in panel.columns:
        panel = panel.drop(columns=["filed_w"])
    # Prefer event_windows filed if merge duplicated
    if "filed_x" in panel.columns:
        panel["filed"] = panel["filed_x"]
        panel = panel.drop(columns=[c for c in panel.columns if c.endswith("_x") or c.endswith("_y")])

    panel_path = out / "event_panel.parquet"
    # Drop bulky text from parquet optional slim copy for dashboard
    slim_cols = [
        c
        for c in panel.columns
        if c != "text"
    ]
    panel[slim_cols].to_parquet(panel_path, index=False)
    panel.to_parquet(out / "event_panel_full.parquet", index=False)
    print(f"Event panel: {len(panel)} rows with returns")

    print("Evaluating IS / OOS...")
    res = run_event_study(panel)
    res["summary"].to_csv(out / "model_summary.csv", index=False)
    res["placebo"].to_csv(out / "placebo_pre_event.csv", index=False)
    res["yearly_ic"].to_csv(out / "yearly_ic.csv", index=False)

    meta = {
        "n_events": int(len(panel)),
        "n_tickers": int(panel["ticker"].nunique()),
        "oos_start": OOS_START,
        "car_window": [CAR_START, CAR_END],
        "filed_min": str(pd.to_datetime(panel["filed"]).min().date()),
        "filed_max": str(pd.to_datetime(panel["filed"]).max().date()),
        **res["meta_stats"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.Series(meta).to_csv(out / "summary.csv")

    oos = res["summary"].loc[(res["summary"]["split"] == "oos") & (res["summary"]["ret"] == "car")]
    memo = f"""# Research Memo — Earnings 8-K NLP Event Study

## Hypothesis
Tone / uncertainty in earnings-related 8-K text predicts near-term **market-adjusted** returns beyond a tone-agnostic null.
Supervised financial tone (PhraseBank TF-IDF) should beat a static Loughran–McDonald dictionary out of sample.

## Data
- **Text:** SEC EDGAR 8-K filings with Item **2.02** (results of operations / earnings releases) via free `data.sec.gov` API
- **Prices:** Databento `EQUS.MINI` daily OHLCV; abnormal return = stock − equal-weight universe
- **Universe:** {meta['n_tickers']} liquid US large-caps with fixed CIK map
- **Sample:** {meta['filed_min']} → {meta['filed_max']} ({meta['n_events']} events)
- **OOS cut:** filings on/after {OOS_START} (IS: {meta['n_is']}, OOS: {meta['n_oos']})

## Method
- **LM dictionary:** curated Loughran–McDonald pos/neg word counts → polarity score
- **Supervised:** TF-IDF + balanced logistic regression trained on Financial PhraseBank (AllAgree / fallback)
- **Targets:** announcement-day AR[0]; CAR[{CAR_START},{CAR_END}]
- **Placebo:** scores should not predict pre-event CAR[-5,-2]
- **No look-ahead:** text is the filed 8-K; returns use Databento sessions on/after filing date

## Results — OOS CAR[{CAR_START},{CAR_END}]
| Model | N | Rank IC | Spearman p | L/S (top−bottom quintile) | Hit rate |
|-------|---|--------|------------|---------------------------|----------|
"""
    for _, r in oos.iterrows():
        memo += (
            f"| {r['model']} | {int(r['n'])} | {r['rank_ic']:.4f} | {r['pvalue']:.3f} | "
            f"{r['ls_mean']:.4f} | {r['hit_rate']:.3f} |\n"
        )

    memo += f"""
## Interpretation
- OOS supervised − LM CAR IC: **{meta['oos_sup_minus_lm_ic']:.4f}**
- Placebo (OOS pre-event IC) is in `placebo_pre_event.csv` — if pre-event IC ≈ event IC, specification is suspect.

This is an **event study**, not a always-on L/S book. Interview claim = reproducible public NLP alpha test with an honest OOS cut.

## Limitations
- Item 2.02 primary document ≠ always the full Exhibit 99.1 press release
- No IBES EPS surprise control (surprise baseline is the research extension)
- PhraseBank domain ≠ 8-K legalese; transfer gap is real
- Equal-weight mega-cap “market” ≠ CAPM; short event window ignores overnight vs next-open microstructure
- Multiple testing across models × windows — treat p-values cautiously (HLZ)

## Sources
- Loughran & McDonald (2011) — When Is a Liability Not a Liability?
- Malo et al. — Financial PhraseBank
- SEC EDGAR public APIs / archives
- Databento EQUS.MINI
"""
    (out / "RESEARCH_MEMO.md").write_text(memo, encoding="utf-8")
    print("QR2 earnings NLP complete →", out)
    print(res["summary"].to_string(index=False))
    print("\nPlacebo:")
    print(res["placebo"].to_string(index=False))


if __name__ == "__main__":
    main()
