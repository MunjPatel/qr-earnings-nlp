# Earnings 8-K NLP Event Study

**Role:** Quantitative Researcher  
**Sources:** Loughran–McDonald (2011); Malo et al. Financial PhraseBank; SEC EDGAR; Databento EQUS.MINI

Public, reproducible NLP event study: SEC 8-K Item 2.02 tone → market-adjusted announcement returns. Dictionary vs supervised TF-IDF, with an explicit OOS year cut and pre-event placebo.

## Setup

```bash
cd portfolio/projects
.venv\Scripts\activate
pip install -r quantitative-researcher/12_qr_earnings_nlp/requirements.txt
copy quantitative-researcher\12_qr_earnings_nlp\.env.example quantitative-researcher\12_qr_earnings_nlp\.env
# set DATABENTO_API_KEY (and optional SEC_USER_AGENT)
```

## Reproduce

```bash
python quantitative-researcher/12_qr_earnings_nlp/scripts/run_mvp.py
streamlit run quantitative-researcher/12_qr_earnings_nlp/app/dashboard.py
pytest quantitative-researcher/12_qr_earnings_nlp/tests -q
```

Read `outputs/RESEARCH_MEMO.md` first. Never commit `.env` or `data/cache/`.

## Design snapshot

| Piece | Choice |
|-------|--------|
| Text | EDGAR 8-K Item 2.02 |
| Prices | Databento daily; AR = stock − EW universe |
| Models | LM dictionary vs PhraseBank TF-IDF |
| Validation | OOS filings ≥ 2025-01-01; pre-event placebo |
| Targets | AR[0], CAR[-1,+1] |


## GitHub / Streamlit

Repo: `https://github.com/MunjPatel/qr-earnings-nlp`

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Streamlit Cloud: main file `app/dashboard.py`. Dashboard reads `outputs/` artifacts
(committed for demo). Re-run MVP locally to refresh; never commit `.env`.
