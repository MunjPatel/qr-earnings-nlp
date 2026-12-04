from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prices import event_windows  # noqa: E402


def test_event_window_alignment():
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    rows = []
    rng = np.random.default_rng(0)
    for sym in ("AAA", "BBB"):
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=len(dates))))
        for d, p in zip(dates, px):
            rows.append({"date": d, "symbol": sym, "close": p, "ret": np.nan, "mkt_ret": 0.0, "ar": 0.01})
    prices = pd.DataFrame(rows)
    prices["ret"] = prices.groupby("symbol")["close"].pct_change()
    prices["ar"] = prices["ret"] - prices.groupby("date")["ret"].transform("mean")

    events = pd.DataFrame(
        [
            {"ticker": "AAA", "filed": dates[10], "accession": "0001"},
            {"ticker": "BBB", "filed": dates[12], "accession": "0002"},
        ]
    )
    out = event_windows(prices, events)
    assert len(out) == 2
    assert out["car"].notna().all()
