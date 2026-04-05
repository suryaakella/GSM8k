"""Evaluate a GRPO-trained model on GSM8K test + MATH (out-of-distribution).

Usage:
    python evaluate.py                                        # Evaluate base model
    python evaluate.py --checkpoint ./checkpoints/final       # Evaluate trained model
    python evaluate.py --checkpoint ./checkpoints/final --full # Full eval on both benchmarks
"""

import argparse
import torch
from tqdm import tqdm

from config import GRPOConfig
from data import load_gsm8k, load_math
from model import load_model_and_tokenizer
from reward import compute_reward, extract_model_answer


def evaluate(model, tokenizer, test_data: list[dict], max_new_tokens: int = 512, desc: str = "Evaluating"):
    """Run greedy evaluation on a dataset."""
    model.eval()
    correct = 0
    total = 0
    examples = []

    for item in tqdm(test_data, desc=desc):
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                do_sample=False,  # Greedy decoding for eval
                pad_token_id=tokenizer.pad_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

        reward = compute_reward(generated, item["gold_answer"])
        correct += int(reward)
        total += 1

        if total <= 5 or (reward == 0 and total <= 20):
            predicted = extract_model_answer(generated)
            examples.append({
                "question": item["question"],
                "gold": item["gold_answer"],
                "predicted": predicted,
                "correct": bool(reward),
                "output": generated[:200],
            })

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, total, examples


def print_results(name: str, accuracy: float, correct: int, total: int, examples: list[dict]):
    """Pretty-print evaluation results."""
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"  {correct}/{total} correct ({accuracy:.1%})")
    print(f"{'='*50}")

    if examples:
        print("\n  Sample predictions:")
        for ex in examples[:3]:
            status = "CORRECT" if ex["correct"] else "WRONG"
            print(f"\n  [{status}] Q: {ex['question'][:80]}...")
            print(f"    Gold: {ex['gold']} | Predicted: {ex['predicted']}")
            print(f"    Output: {ex['output'][:100]}...")


def main():
    parser = argparse.ArgumentParser(description="Evaluate GRPO model")
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to trained checkpoint (default: evaluate base model)"
    )
    parser.add_argument(
        "--num_samples", type=int, default=None,
        help="Number of test samples per benchmark (default: use config.eval_samples)"
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Run full evaluation on both GSM8K and MATH"
    )
    args = parser.parse_args()

    config = GRPOConfig()
    model_name = args.checkpoint or config.model_name
    num_samples = args.num_samples or config.eval_samples

    print(f"=== Evaluation Suite ===")
    print(f"Model: {model_name}")
    print(f"Samples per benchmark: {num_samples}")
    print()

    model, tokenizer = load_model_and_tokenizer(model_name)

    # --- Benchmark 1: GSM8K Test (in-distribution) ---
    print("Loading GSM8K test...")
    gsm8k_test = load_gsm8k("test")[:num_samples]
    gsm8k_acc, gsm8k_correct, gsm8k_total, gsm8k_examples = evaluate(
        model, tokenizer, gsm8k_test, config.max_new_tokens, desc="GSM8K test"
    )
    print_results("GSM8K Test (in-distribution)", gsm8k_acc, gsm8k_correct, gsm8k_total, gsm8k_examples)

    # --- Benchmark 2: MATH (out-of-distribution) ---
    if args.full:
        print("\nLoading MATH dataset (out-of-distribution)...")
        math_test = load_math(split="test", num_samples=num_samples)
        math_acc, math_correct, math_total, math_examples = evaluate(
            model, tokenizer, math_test, config.max_new_tokens, desc="MATH test"
        )
        print_results("MATH (out-of-distribution)", math_acc, math_correct, math_total, math_examples)

        # --- Summary ---
        print(f"\n{'='*50}")
        print(f"  SUMMARY")
        print(f"  GSM8K (in-dist):    {gsm8k_acc:.1%}")
        print(f"  MATH  (out-of-dist): {math_acc:.1%}")
        print(f"{'='*50}")

        if gsm8k_acc > 0 and math_acc > 0:
            print(f"\n  Generalization ratio: {math_acc/gsm8k_acc:.2f}")
            print(f"  (1.0 = perfect generalization, <0.5 = likely overfitting to GSM8K)")
    else:
        print("\n  Tip: Run with --full to also evaluate on MATH (out-of-distribution)")


if __name__ == "__main__":
    main()
