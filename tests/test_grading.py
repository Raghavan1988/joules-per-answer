"""
tests/test_grading.py — PURPOSE
===============================
Checks the GSM8K grader on tricky answer formats, AND checks that the judge's frozen private copy of the grader
(judge.judge.judge_is_correct) gives the same verdict as harness/grading.is_correct on every case.
If these two ever disagree, the harness's convenience accuracy and the judge's accuracy would silently diverge.
"""
import pytest

from harness.grading import extract_last_number, is_correct, parse_gold
from judge.judge import judge_is_correct

CASES = [
    # (model answer text, gold, expected correct?)
    ("Step 1: 3+4=7. Answer: 7", "7", True),
    ("Answer: 1,234", "1234", True),               # thousands separator
    ("The total is $18.00.", "18", True),          # decimals + trailing period
    ("Answer: 18.", "18", True),
    ("She had 5 apples, then 12. Answer: 17", "17", True),   # last number wins
    ("Answer: 17\nCheck: 5 + 12 = 17", "17", True),
    ("Answer: 17\nNote: 3 people", "17", False),   # last number is 3 -> wrong (rule is strict and deterministic)
    ("Answer: -5", "-5", True),
    ("Answer: 5", "-5", False),
    ("I don't know", "4", False),                  # no number
    ("", "4", False),                              # empty output
    (None, "4", False),                            # errored request
    ("Answer: 0.5", "0.5", True),
    ("Answer: 2", "2.0", True),                    # numeric, not string, compare
    ("Answer: .5", "0.5", True),                   # policy: a bare leading decimal is read as written
    ("Answer: .5", "5", False),
    ("Answer: -.25", "-0.25", True),
]


@pytest.mark.parametrize("text,gold,want", CASES)
def test_harness_grader(text, gold, want):
    assert is_correct(text, gold) is want


@pytest.mark.parametrize("text,gold,want", CASES)
def test_judge_grader_agrees(text, gold, want):
    assert judge_is_correct(text, gold) is is_correct(text, gold)


def test_parse_gold():
    assert parse_gold("blah blah\n#### 1,080") == "1080"
    with pytest.raises(ValueError):
        parse_gold("no marker")


def test_extract_last_number():
    assert extract_last_number("a 1 b 22 c 333") == "333"
    assert extract_last_number("none") is None
