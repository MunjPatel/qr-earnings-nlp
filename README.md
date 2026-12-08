# Earnings 8-K NLP Event Study

Tone / uncertainty in SEC 8-K Item 2.02 text vs market-adjusted announcement returns: Loughran–McDonald dictionary vs supervised TF-IDF, with a strict out-of-sample cut and pre-event placebo.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env   # optional DATABENTO_API_KEY for prices
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

## Live demo

[https://qr-earnings-nlp.streamlit.app/](https://qr-earnings-nlp.streamlit.app/)
Read `outputs/RESEARCH_MEMO.md` for OOS rank IC and the kill decision.

## Sources

- Loughran & McDonald (2011)
- Malo et al. — Financial PhraseBank
- SEC EDGAR; Databento EQUS.MINI
