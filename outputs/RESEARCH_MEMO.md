# Research Memo — Earnings 8-K NLP Event Study

## Hypothesis
Tone / uncertainty in earnings-related 8-K text predicts near-term **market-adjusted** returns beyond a tone-agnostic null.
Supervised financial tone (PhraseBank TF-IDF) should beat a static Loughran–McDonald dictionary out of sample.

## Data
- **Text:** SEC EDGAR 8-K filings with Item **2.02** (results of operations / earnings releases) via free `data.sec.gov` API
- **Prices:** Databento `EQUS.MINI` daily OHLCV; abnormal return = stock − equal-weight universe
- **Universe:** 40 liquid US large-caps with fixed CIK map
- **Sample:** 2023-04-03 → 2026-11-19 (589 events)
- **OOS cut:** filings on/after 2025-01-01 (IS: 268, OOS: 321)

## Method
- **LM dictionary:** curated Loughran–McDonald pos/neg word counts → polarity score
- **Supervised:** TF-IDF + balanced logistic regression trained on Financial PhraseBank (AllAgree / fallback)
- **Targets:** announcement-day AR[0]; CAR[-1,1]
- **Placebo:** scores should not predict pre-event CAR[-5,-2]
- **No look-ahead:** text is the filed 8-K; returns use Databento sessions on/after filing date

## Results — OOS CAR[-1,1]
| Model | N | Rank IC | Spearman p | L/S (top−bottom quintile) | Hit rate |
|-------|---|--------|------------|---------------------------|----------|
| lm_dictionary | 321 | 0.0181 | 0.747 | 0.0139 | 0.583 |
| supervised_tfidf | 321 | -0.0778 | 0.164 | -0.0139 | 0.424 |

## Interpretation
- OOS supervised − LM CAR IC: **-0.0959**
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
