import pytest

from grpo.rewards import gsm8k_reward, is_correct, last_boxed, parse_gold, to_number


def test_parse_gold():
    assert parse_gold("Natalia sold 48/2 = 24 clips in May.\n#### 72") == "72"
    assert parse_gold("... #### 1,234") == "1234"


@pytest.mark.parametrize("text,expected", [
    ("so \\boxed{72}", "72"),
    ("first \\boxed{1} then \\boxed{2}", "2"),
    ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("no answer here", None),
    ("truncated \\boxed{7", None),
])
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


@pytest.mark.parametrize("pred,gold", [
    ("72", "72"), ("72.00", "72"), ("1,234", "1234"), ("\\$18", "18"), ("$18", "18"),
    ("\\text{18 dollars}", "18"), ("18 dollars", "18"), ("0.5", "\\frac{1}{2}"),
    ("\\dfrac{3}{4}", "0.75"), ("-5", "-5"), ("25\\%", "25"), ("18.", "18"),
])
def test_numeric_equivalence(pred, gold):
    assert to_number(pred) == to_number(gold)


def test_strict_by_default():
    assert not is_correct("The answer is 72", "72")              # no \boxed -> no credit
    assert is_correct("The answer is 72", "72", fallback_last_number=True)
    assert is_correct("work... \\boxed{72}", "72")
    assert not is_correct("\\boxed{71}", "72")
    assert not is_correct("\\boxed{3 or 4}", "3")                # ambiguous answers get nothing


def test_batch_reward_and_format_bonus():
    texts = ["\\boxed{5}", "\\boxed{6}", "5"]
    assert gsm8k_reward(texts, ["5", "5", "5"]) == [1.0, 0.0, 0.0]
    assert gsm8k_reward(texts, ["5", "5", "5"], format_bonus=0.1) == [1.1, 0.1, 0.0]
