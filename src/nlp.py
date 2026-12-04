"""Loughran–McDonald lexicon + supervised TF-IDF tone classifier."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import DATA_CACHE, LM_NEGATIVE, LM_POSITIVE

_TOKEN = re.compile(r"[a-z][a-z\-']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def lm_score(text: str) -> dict:
    """
    Simple LM polarity: (pos - neg) / (pos + neg + eps), plus counts.
    Positive score ⇒ more optimistic tone.
    """
    toks = tokenize(text)
    if not toks:
        return {"lm_score": 0.0, "lm_pos": 0, "lm_neg": 0, "n_tokens": 0}
    pos = sum(1 for t in toks if t in LM_POSITIVE)
    neg = sum(1 for t in toks if t in LM_NEGATIVE)
    score = (pos - neg) / (pos + neg + 1e-6)
    return {"lm_score": float(score), "lm_pos": pos, "lm_neg": neg, "n_tokens": len(toks)}


# Compact fallback training sentences if remote PhraseBank is unavailable.
_FALLBACK_PHRASEBANK = [
    ("Revenue grew strongly and margins expanded year over year.", "positive"),
    ("The company reported record quarterly earnings and raised guidance.", "positive"),
    ("Demand remained robust across all major segments.", "positive"),
    ("We achieved higher profitability and improved cash flow.", "positive"),
    ("Operating income beat expectations with solid momentum.", "positive"),
    ("Outlook is favorable and the pipeline of opportunities is strong.", "positive"),
    ("Successful product launch drove incremental growth.", "positive"),
    ("Costs declined and efficiency gains were realized.", "positive"),
    ("The firm outperformed peers on both growth and returns.", "positive"),
    ("Management expressed confidence in continued expansion.", "positive"),
    ("Results were in line with prior expectations.", "neutral"),
    ("The company reiterated its previously issued outlook.", "neutral"),
    ("Quarterly revenue was approximately flat versus last year.", "neutral"),
    ("No material changes to the capital allocation framework.", "neutral"),
    ("Operations continued in the ordinary course of business.", "neutral"),
    ("The board declared the regular quarterly dividend.", "neutral"),
    ("Segment mix was broadly unchanged from the prior period.", "neutral"),
    ("Guidance was maintained within the existing range.", "neutral"),
    ("Headcount was stable quarter over quarter.", "neutral"),
    ("The filing contains standard forward-looking statements.", "neutral"),
    ("Revenue declined sharply amid weaker demand.", "negative"),
    ("The company missed earnings estimates and cut guidance.", "negative"),
    ("Margins compressed due to higher costs and pricing pressure.", "negative"),
    ("Management cited elevated uncertainty and adverse conditions.", "negative"),
    ("Impairment charges and restructuring costs weighed on results.", "negative"),
    ("Litigation and regulatory investigations remain ongoing risks.", "negative"),
    ("Cash flow turned negative and liquidity deteriorated.", "negative"),
    ("Demand softeness led to a broad-based slowdown.", "negative"),
    ("The outlook is unfavorable with further downside risk.", "negative"),
    ("Losses widened and the firm delayed key investments.", "negative"),
]


def _parse_phrasebank_lines(text: str) -> list[tuple[str, str]]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or "@" not in line:
            continue
        sent, lab = line.rsplit("@", 1)
        lab = lab.strip().lower()
        if lab not in {"positive", "negative", "neutral"}:
            continue
        rows.append((sent.strip(), lab))
    return rows


def load_phrasebank() -> pd.DataFrame:
    """Financial PhraseBank (AllAgree) if downloadable; else curated fallback."""
    import io
    import zipfile

    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache = DATA_CACHE / "phrasebank.csv"
    if cache.exists():
        return pd.read_csv(cache)

    rows: list[tuple[str, str]] = []
    zip_url = (
        "https://huggingface.co/datasets/takala/financial_phrasebank/"
        "resolve/main/data/FinancialPhraseBank-v1.0.zip"
    )
    try:
        r = requests.get(zip_url, timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            # Prefer AllAgree (highest annotator agreement)
            names = [n for n in zf.namelist() if n.endswith("Sentences_AllAgree.txt")]
            if not names:
                names = [n for n in zf.namelist() if n.endswith(".txt") and "Sentences" in n]
            if names:
                text = zf.read(names[0]).decode("utf-8", errors="ignore")
                # File uses ISO-ish encoding sometimes with 'positive' labels after @
                rows = _parse_phrasebank_lines(text)
                print(f"Loaded PhraseBank ({len(rows)} sents) from {names[0]}")
    except Exception as exc:  # noqa: BLE001
        print(f"PhraseBank zip download failed: {exc}")

    if len(rows) < 50:
        print("Using curated PhraseBank fallback (remote unavailable)")
        rows = list(_FALLBACK_PHRASEBANK)
        extra = []
        for s, lab in _FALLBACK_PHRASEBANK:
            extra.append((s.replace("company", "firm"), lab))
            extra.append((s.replace("quarterly", "Q2"), lab))
        rows.extend(extra)

    df = pd.DataFrame(rows, columns=["sentence", "label"])
    df.to_csv(cache, index=False)
    return df


def train_tone_model(phrasebank: pd.DataFrame | None = None) -> Pipeline:
    pb = phrasebank if phrasebank is not None else load_phrasebank()
    y = pb["label"].map({"negative": 0, "neutral": 1, "positive": 2}).values
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=8000,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=0,
                ),
            ),
        ]
    )
    pipe.fit(pb["sentence"].tolist(), y)
    return pipe


def supervised_tone(pipe: Pipeline, text: str) -> dict:
    """
    Map 3-class probabilities to a continuous tone in [-1, 1]:
    E[score] = P(pos) - P(neg).
    """
    # Truncate very long 8-K excerpts for TF-IDF stability
    excerpt = text[:8000]
    proba = pipe.predict_proba([excerpt])[0]
    classes = list(pipe.named_steps["clf"].classes_)
    p = {int(c): float(proba[i]) for i, c in enumerate(classes)}
    p_neg, p_neu, p_pos = p.get(0, 0.0), p.get(1, 0.0), p.get(2, 0.0)
    return {
        "sup_score": p_pos - p_neg,
        "p_neg": p_neg,
        "p_neu": p_neu,
        "p_pos": p_pos,
    }


def score_events(events: pd.DataFrame) -> pd.DataFrame:
    """Attach LM + supervised tone scores to each earnings event."""
    pipe = train_tone_model()
    rows = []
    for _, e in events.iterrows():
        lm = lm_score(e["text"])
        sup = supervised_tone(pipe, e["text"])
        rows.append({**e.to_dict(), **lm, **sup})
    return pd.DataFrame(rows)
