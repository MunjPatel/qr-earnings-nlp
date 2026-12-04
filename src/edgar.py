"""SEC EDGAR 8-K Item 2.02 (earnings) fetch — free public API."""

from __future__ import annotations

import json
import os
import re
import time
from html import unescape
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from config import DATA_CACHE, ROOT, TICKER_CIK

load_dotenv(ROOT / ".env")

UA = os.environ.get(
    "SEC_USER_AGENT",
    "Munj Patel NYU Research munj.patel@nyu.edu",
)
HEADERS = {
    "User-Agent": UA,
    "Accept-Encoding": "gzip, deflate",
    "Host": "data.sec.gov",
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
    return s


def _strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|head).*?>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|h\d|li|table)>", "\n", raw)
    text = re.sub(r"<[^>]+>", " ", raw)
    text = unescape(text.replace("\xa0", " "))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def fetch_submissions(cik: str, session: requests.Session | None = None) -> dict:
    session = session or _session()
    cik10 = cik.zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
    r = session.get(url, timeout=60)
    r.raise_for_status()
    time.sleep(0.12)  # fair-access throttle
    return r.json()


def list_earnings_8k(cik: str, start: str = "2023-04-01", end: str = "2026-11-28") -> pd.DataFrame:
    """Return 8-K filings that include Item 2.02 (results of operations)."""
    data = fetch_submissions(cik)
    recent = data.get("filings", {}).get("recent", {})
    if not recent:
        return pd.DataFrame()
    n = len(recent.get("accessionNumber", []))
    rows = []
    for i in range(n):
        form = recent["form"][i]
        items = recent.get("items", [""] * n)[i] or ""
        if form not in ("8-K", "8-K/A"):
            continue
        if "2.02" not in items:
            continue
        filed = recent["filingDate"][i]
        if filed < start or filed > end:
            continue
        rows.append(
            {
                "cik": cik.zfill(10),
                "accession": recent["accessionNumber"][i],
                "filed": filed,
                "primary_doc": recent["primaryDocument"][i],
                "items": items,
            }
        )
    return pd.DataFrame(rows)


def download_filing_text(
    cik: str,
    accession: str,
    primary_doc: str,
    session: requests.Session | None = None,
    max_chars: int = 12000,
) -> str:
    """Download primary filing document and return cleaned text excerpt."""
    session = session or _session()
    cik_int = str(int(cik))  # no leading zeros in archive path
    acc_nodash = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{primary_doc}"
    r = session.get(url, timeout=90)
    r.raise_for_status()
    time.sleep(0.15)
    text = _strip_html(r.text)
    # Prefer the region around "Item 2.02" if present
    m = re.search(r"Item\s*2\.02.{0,8000}", text, flags=re.I | re.S)
    if m:
        text = m.group(0)
    return text[:max_chars]


def build_earnings_events(force: bool = False) -> pd.DataFrame:
    """
    For each ticker in TICKER_CIK, collect Item 2.02 8-Ks and text excerpts.
    Cached to data/cache/earnings_events.parquet
    """
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache = DATA_CACHE / "earnings_events.parquet"
    text_dir = DATA_CACHE / "filings"
    text_dir.mkdir(parents=True, exist_ok=True)

    if cache.exists() and not force:
        print(f"Loading cached earnings events: {cache}")
        return pd.read_parquet(cache)

    session = _session()
    rows = []
    for ticker, cik in TICKER_CIK.items():
        print(f"EDGAR 8-K 2.02: {ticker} ({cik})")
        try:
            filings = list_earnings_8k(cik)
        except Exception as exc:  # noqa: BLE001
            print(f"  submissions failed: {exc}")
            continue
        for _, f in filings.iterrows():
            key = f"{ticker}_{f['accession'].replace('-', '')}"
            text_path = text_dir / f"{key}.txt"
            try:
                if text_path.exists():
                    text = text_path.read_text(encoding="utf-8", errors="ignore")
                else:
                    text = download_filing_text(cik, f["accession"], f["primary_doc"], session)
                    text_path.write_text(text, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                print(f"  skip {f['accession']}: {exc}")
                continue
            if len(text.split()) < 40:
                continue
            rows.append(
                {
                    "ticker": ticker,
                    "cik": cik.zfill(10),
                    "accession": f["accession"],
                    "filed": f["filed"],
                    "n_words": len(text.split()),
                    "text": text,
                }
            )

    if not rows:
        raise RuntimeError("No earnings 8-K texts downloaded from EDGAR")

    df = pd.DataFrame(rows)
    df["filed"] = pd.to_datetime(df["filed"])
    df.to_parquet(cache, index=False)
    meta = {
        "n_events": len(df),
        "n_tickers": int(df["ticker"].nunique()),
        "filed_min": str(df["filed"].min().date()),
        "filed_max": str(df["filed"].max().date()),
    }
    (DATA_CACHE / "SOURCE.txt").write_text(
        "source=SEC EDGAR data.sec.gov submissions + Archives\n"
        "form=8-K Item 2.02\n" + json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    print(f"Cached {len(df)} earnings events → {cache}")
    return df
