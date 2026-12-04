# Interview talking points — Earnings 8-K NLP

## 30-second pitch
I ran a public earnings NLP event study: pull SEC 8-K Item 2.02 filings, score tone with a Loughran–McDonald dictionary and a PhraseBank-trained TF-IDF classifier, then measure Databento market-adjusted AR/CAR with a 2025 OOS cut and a pre-event placebo.

## Why this design
- Matches HF “NLP → next-day abnormal return” CV anatomy without proprietary PGIM text.
- Dictionary vs supervised is the honest ablation.
- Placebo on CAR[-5,-2] catches spurious correlation / look-ahead in event dating.

## Expected questions
1. **Why not FinBERT?** Torch install was heavy for the MVP path; architecture supports swapping in FinBERT scores as a third column. PhraseBank + TF-IDF is the transparent baseline.
2. **Surprise control?** No IBES here — next step is residualize CAR on EPS surprise so tone is incremental.
3. **Filing time?** We map to the first session on/after `filingDate`; overnight vs next-open is a known limitation called out in the memo.

## What I would do next
- Exhibit 99.1 press-release extraction (not just primary 8-K doc)
- FinBERT / modern encoder as third model
- IBES surprise horse race
- International / mid-cap extension
