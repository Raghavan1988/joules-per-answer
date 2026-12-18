"""
harness/grading.py — PURPOSE
============================
Deterministic, auto-gradable correctness for GSM8K answers.

The metric is "joules per CORRECT answer", so the grader is part of the measurement. It must be:
  * deterministic (no LLM-as-judge, no randomness),
  * identical for baseline and every candidate,
  * simple enough to review in one sitting.

Rule: take the LAST number that appears in the model's answer, strip thousands separators, and compare it
numerically with the gold answer (the number after '####' in the GSM8K solution).

The judge (judge/judge.py) keeps its OWN frozen copy of this logic so that editing this file can never change
a verdict. tests/test_grading.py checks that the two copies agree on a set of tricky cases.
"""
from __future__ import annotations

import re
from typing import Optional

# A number: optional minus sign, then EITHER digits with optional thousands commas and decimals, OR a bare decimal.
#   matches: "42", "-3", "1,234", "1,234.50", ".5" (-> 0.5), "-.25" (-> -0.25)
# Grading policy decision (review note): a bare leading-decimal number is read as written (".5" = 0.5), not as "5".
_NUMBER_RE = re.compile(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")


def parse_gold(solution: str) -> str:
    """GSM8K solutions end with '#### <answer>'. Return the answer text, commas removed."""
    if "####" not in solution:
        raise ValueError("GSM8K solution has no '####' marker")
    return solution.split("####")[-1].strip().replace(",", "")


def extract_last_number(text: str) -> Optional[str]:
    """Return the last number in `text` (commas stripped, trailing '.' stripped), or None if there is none."""
    if not text:
        return None
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].replace(",", "").rstrip(".")


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def is_correct(answer_text: Optional[str], gold: str) -> bool:
    """
    True iff the last number in `answer_text` equals `gold` numerically.
    Numeric compare means '18', '18.0' and '18.00' are all equal to gold '18'.
    A missing answer (request error, empty output) is simply incorrect.
    """
    pred = extract_last_number(answer_text or "")
    pred_value, gold_value = _to_float(pred), _to_float(gold)
    if pred_value is None or gold_value is None:
        return False
    return abs(pred_value - gold_value) < 1e-6
