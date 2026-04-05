"""Verifiable reward function for math problems."""

import re


def extract_model_answer(text: str) -> str:
    """Extract the final numeric answer from model output.

    Looks for patterns like:
      #### 42
      The answer is 42
      = 42
    """
    # Try #### pattern first (trained format)
    match = re.search(r"####\s*(.+?)(?:\n|$)", text)
    if match:
        return _normalize_number(match.group(1).strip())

    # Try "the answer is X" pattern
    match = re.search(r"the answer is\s*[:\s]*([−\-]?\d[\d,]*\.?\d*)", text, re.IGNORECASE)
    if match:
        return _normalize_number(match.group(1).strip())

    # Try last number in the text as fallback
    numbers = re.findall(r"[−\-]?\d[\d,]*\.?\d*", text)
    if numbers:
        return _normalize_number(numbers[-1])

    return ""


def _normalize_number(s: str) -> str:
    """Normalize number string: remove commas, handle negatives."""
    s = s.replace(",", "").replace("−", "-").strip()
    try:
        # Convert to float then back to remove trailing zeros
        val = float(s)
        if val == int(val):
            return str(int(val))
        return str(val)
    except ValueError:
        return s


def compute_reward(model_output: str, gold_answer: str) -> float:
    """Return 1.0 if model answer matches gold, 0.0 otherwise."""
    predicted = extract_model_answer(model_output)
    gold = _normalize_number(gold_answer)
    return 1.0 if predicted == gold else 0.0
