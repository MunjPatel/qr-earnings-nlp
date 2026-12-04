from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlp import lm_score, train_tone_model, supervised_tone  # noqa: E402


def test_lm_positive_text():
    s = lm_score("Strong growth and successful profitable expansion with robust gains.")
    assert s["lm_score"] > 0
    assert s["lm_pos"] > 0


def test_lm_negative_text():
    s = lm_score("Severe losses, decline, impairment, and adverse restructuring risks.")
    assert s["lm_score"] < 0
    assert s["lm_neg"] > 0


def test_supervised_ranks_positive_above_negative():
    pipe = train_tone_model()
    pos = supervised_tone(pipe, "Record quarterly earnings with strong growth and higher profits.")
    neg = supervised_tone(pipe, "Revenue declined sharply with losses and weak demand.")
    assert pos["sup_score"] > neg["sup_score"]
