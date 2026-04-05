"""Dataset loading and prompt formatting for GSM8K and MATH benchmarks."""

import re
import random
from datasets import load_dataset


PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Show your work, then give the final answer after ####.\n\n"
    "Question: {question}\n\n"
    "Solution:"
)


def extract_gold_answer(answer_text: str) -> str:
    """Extract the final numeric answer from GSM8K answer string.

    GSM8K answers end with '#### <number>'.
    """
    match = re.search(r"####\s*(.+)", answer_text)
    if match:
        return match.group(1).strip().replace(",", "")
    return ""


def extract_math_answer(solution: str) -> str:
    """Extract the answer from MATH dataset solutions.

    MATH answers are wrapped in \\boxed{answer}.
    """
    match = re.search(r"\\boxed\{([^}]+)\}", solution)
    if match:
        return match.group(1).strip()
    return ""


def load_gsm8k(split: str = "train"):
    """Load GSM8K dataset and format as list of dicts."""
    dataset = load_dataset("openai/gsm8k", "main", split=split)

    examples = []
    for item in dataset:
        prompt = PROMPT_TEMPLATE.format(question=item["question"])
        gold = extract_gold_answer(item["answer"])
        examples.append({"prompt": prompt, "gold_answer": gold, "question": item["question"]})

    return examples


def load_gsm8k_with_val(val_size: int = 500, seed: int = 42):
    """Load GSM8K train split and carve out a validation set.

    Returns:
        train_data: Training examples (7473 - val_size)
        val_data:   Validation examples (val_size)
    """
    all_train = load_gsm8k("train")
    random.seed(seed)
    random.shuffle(all_train)
    val_data = all_train[:val_size]
    train_data = all_train[val_size:]
    return train_data, val_data


def load_math(split: str = "test", num_samples: int = 200):
    """Load MATH dataset as out-of-distribution evaluation.

    MATH is harder than GSM8K — competition-level problems.
    If GRPO-trained model improves here too, reasoning generalized.
    """
    dataset = load_dataset("hendrycks/competition_math", split=split)

    examples = []
    for item in dataset:
        prompt = PROMPT_TEMPLATE.format(question=item["problem"])
        gold = extract_math_answer(item["solution"])
        examples.append({
            "prompt": prompt,
            "gold_answer": gold,
            "question": item["problem"],
            "level": item.get("level", ""),
            "type": item.get("type", ""),
        })

    if num_samples and num_samples < len(examples):
        random.seed(42)
        examples = random.sample(examples, num_samples)

    return examples


def collate_prompts(examples: list[dict], batch_size: int):
    """Yield batches of prompt dicts."""
    for i in range(0, len(examples), batch_size):
        yield examples[i : i + batch_size]
