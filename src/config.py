"""Universe, event windows, and research hyperparameters."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = ROOT / "data" / "cache"
OUTPUTS = ROOT / "outputs"

DATASET = "EQUS.MINI"
SCHEMA = "ohlcv-1d"
PRICE_START = "2023-04-03"
PRICE_END = "2026-11-28"

# Event study windows (trading days relative to filing date)
AR_DAY = 0  # announcement-day abnormal return
CAR_START = -1
CAR_END = 1

# Holdout: train NLP / calibrate on filings before this date; OOS after
OOS_START = "2025-01-01"

# Liquid names with well-known SEC CIKs (10-digit). Fixed list — no look-ahead.
TICKER_CIK: dict[str, str] = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "AMZN": "0001018724",
    "GOOGL": "0001652044",
    "META": "0001326801",
    "NVDA": "0001045810",
    "TSLA": "0001318605",
    "JPM": "0000019617",
    "JNJ": "0000200406",
    "XOM": "0000034088",
    "UNH": "0000731766",
    "V": "0001403161",
    "MA": "0001141391",
    "PG": "0000080424",
    "HD": "0000354950",
    "CVX": "0000093410",
    "MRK": "0000310158",
    "ABBV": "0001551152",
    "PEP": "0000077476",
    "KO": "0000021344",
    "AVGO": "0001730168",
    "COST": "0000909832",
    "WMT": "0000104169",
    "BAC": "0000070858",
    "CRM": "0001108524",
    "AMD": "0000002488",
    "NFLX": "0001065280",
    "DIS": "0001744489",
    "CSCO": "0000858877",
    "INTC": "0000050863",
    "ORCL": "0001341439",
    "IBM": "0000051143",
    "GS": "0000886982",
    "CAT": "0000018230",
    "BA": "0000012927",
    "GE": "0000040545",
    "NKE": "0000320187",
    "TXN": "0000097476",
    "QCOM": "0000804328",
    "AMGN": "0000318154",
}

# Minimal Loughran–McDonald positive / negative finance lexicon (subset for MVP;
# full master dict is public — we ship a curated high-precision subset).
LM_POSITIVE = {
    "achieve", "affordable", "alliances", "improve", "improvement", "improvements",
    "innovate", "innovation", "innovative", "opportunity", "opportunities", "positive",
    "profit", "profitable", "profitability", "progress", "strengthen", "strong",
    "stronger", "strongest", "success", "successful", "successfully", "gain", "gains",
    "grew", "growth", "higher", "exceed", "exceeded", "beat", "record", "robust",
    "momentum", "outperform", "outperformed", "resilient", "solid", "favorable",
}
LM_NEGATIVE = {
    "abnormal", "adverse", "adversely", "bankruptcy", "breach", "breakdown",
    "challenge", "challenging", "collapse", "contracted", "contraction", "decline",
    "declined", "decreased", "deficit", "delay", "delayed", "disappoint",
    "disappointed", "disappointing", "downturn", "erosion", "fail", "failed",
    "failure", "impair", "impairment", "lawsuit", "litigation", "loss", "losses",
    "lower", "miss", "missed", "negative", "penalty", "recession", "restate",
    "restatement", "restructuring", "risk", "risks", "shortage", "slowdown",
    "sluggish", "uncertainty", "unfavorable", "weak", "weaker", "weakness",
    "writeoff", "write-off", "default", "fraud", "investigation",
}
