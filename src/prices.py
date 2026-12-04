"""Databento daily prices for event-window abnormal returns."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from config import (
    CAR_END,
    CAR_START,
    DATA_CACHE,
    DATASET,
    PRICE_END,
    PRICE_START,
    ROOT,
    SCHEMA,
    TICKER_CIK,
)

load_dotenv(ROOT / ".env")


def _api_key() -> str:
    key = os.environ.get("DATABENTO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DATABENTO_API_KEY missing in .env")
    return key


def load_price_panel(force: bool = False) -> pd.DataFrame:
    """Long panel: date, symbol, close, ret, mkt_ret (equal-weight universe)."""
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache = DATA_CACHE / "prices_panel.parquet"
    if cache.exists() and not force:
        print(f"Loading cached prices: {cache}")
        df = pd.read_parquet(cache)
        df["date"] = pd.to_datetime(df["date"])
        return df

    # Prefer reuse of QR1 cache if present
    qr1 = (
        ROOT.parents[0]
        / "11_qr_cross_section_gbdt"
        / "data"
        / "cache"
        / f"equs_mini_ohlcv_{PRICE_START}_{PRICE_END}.parquet"
    )
    if qr1.exists():
        print(f"Reusing QR1 Databento cache: {qr1}")
        raw = pd.read_parquet(qr1)
    else:
        import databento as db

        client = db.Historical(_api_key())
        symbols = list(TICKER_CIK.keys())
        frames = []
        for i in range(0, len(symbols), 20):
            chunk = symbols[i : i + 20]
            print(f"Databento prices {chunk[0]}…{chunk[-1]}")
            data = client.timeseries.get_range(
                dataset=DATASET,
                symbols=chunk,
                schema=SCHEMA,
                start=PRICE_START,
                end=PRICE_END,
            )
            sym = data.request_symbology(client)
            data.insert_symbology_json(sym)
            part = data.to_df().reset_index()
            date_col = "ts_event" if "ts_event" in part.columns else part.columns[0]
            frames.append(
                pd.DataFrame(
                    {
                        "date": pd.to_datetime(part[date_col]).dt.tz_localize(None).dt.normalize(),
                        "symbol": part["symbol"].astype(str),
                        "close": part["close"].astype(float),
                    }
                )
            )
            time.sleep(0.2)
        raw = pd.concat(frames, ignore_index=True)

    raw = raw.loc[raw["symbol"].isin(TICKER_CIK.keys()), ["date", "symbol", "close"]].copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None).dt.normalize()
    raw = raw.drop_duplicates(["date", "symbol"]).sort_values(["symbol", "date"])
    raw["ret"] = raw.groupby("symbol")["close"].pct_change()
    # Equal-weight market from available names each day
    mkt = raw.groupby("date")["ret"].mean().rename("mkt_ret")
    raw = raw.merge(mkt, on="date", how="left")
    raw["ar"] = raw["ret"] - raw["mkt_ret"]
    raw.to_parquet(cache, index=False)
    print(f"Cached price panel {len(raw):,} rows → {cache}")
    return raw


def event_windows(prices: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """
    Map each filing date to nearest trading day and compute AR[0], CAR[CAR_START, CAR_END].
    Filing after close → economic event day is next session when filed on non-trading day.
    """
    calendar = np.array(sorted(prices["date"].unique()))
    by_sym = {s: g.set_index("date").sort_index() for s, g in prices.groupby("symbol")}

    rows = []
    for _, e in events.iterrows():
        sym = e["ticker"]
        if sym not in by_sym:
            continue
        g = by_sym[sym]
        filed = pd.Timestamp(e["filed"]).normalize()
        # First trading day on/after filing date
        idx = calendar.searchsorted(np.datetime64(filed), side="left")
        if idx >= len(calendar):
            continue
        event_day = pd.Timestamp(calendar[idx])
        if event_day not in g.index:
            continue

        # Loc positions in this symbol's index
        sym_dates = g.index.to_numpy()
        pos = int(np.searchsorted(sym_dates, np.datetime64(event_day)))
        if pos >= len(sym_dates) or pd.Timestamp(sym_dates[pos]) != event_day:
            continue

        def _sum_ar(start_off: int, end_off: int) -> float:
            lo = pos + start_off
            hi = pos + end_off
            if lo < 0 or hi >= len(sym_dates):
                return float("nan")
            window = g.iloc[lo : hi + 1]["ar"]
            if window.isna().any():
                return float("nan")
            return float(window.sum())

        ar0 = float(g.iloc[pos]["ar"]) if pd.notna(g.iloc[pos]["ar"]) else float("nan")
        car = _sum_ar(CAR_START, CAR_END)
        # Pre-event control: CAR over [-5, -2] (should be ~0 if well specified)
        pre = _sum_ar(-5, -2)
        rows.append(
            {
                "ticker": sym,
                "filed": filed,
                "event_day": event_day,
                "accession": e["accession"],
                "ar0": ar0,
                "car": car,
                "car_pre": pre,
                "ret0": float(g.iloc[pos]["ret"]) if pd.notna(g.iloc[pos]["ret"]) else float("nan"),
            }
        )

    return pd.DataFrame(rows)
