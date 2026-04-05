"""GRPO training entry point.

Usage:
    python train.py
"""

import os
import random
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import GRPOConfig
from data import load_gsm8k_with_val, collate_prompts
from model import load_model_and_tokenizer, create_reference_model, generate_completions
from reward import compute_reward
from grpo import compute_group_advantages, compute_log_probs, grpo_loss
from evaluate import evaluate


def train():
    config = GRPOConfig()
    print(f"=== GRPO Training ===")
    print(f"Model: {config.model_name}")
    print(f"Group size: {config.group_size}")
    print(f"Batch size: {config.batch_size}")
    print(f"KL coeff (β): {config.kl_coeff}")
    print(f"Clip ε: {config.clip_epsilon}")
    print()

    # 1. Load model and create frozen reference copy
    print("Loading model...")
    policy_model, tokenizer = load_model_and_tokenizer(config.model_name)
    ref_model = create_reference_model(policy_model)
    print(f"Model loaded on {policy_model.device}")

    # 2. Load dataset with validation split
    print("Loading GSM8K (with validation split)...")
    train_data, val_data = load_gsm8k_with_val(val_size=500)
    print(f"Training examples: {len(train_data)}")
    print(f"Validation examples: {len(val_data)}")

    # Baseline validation accuracy before any training
    print("\n--- Baseline validation accuracy ---")
    val_acc, val_correct, val_total, _ = evaluate(
        policy_model, tokenizer, val_data[:100], config.max_new_tokens, desc="Baseline val"
    )
    print(f"Baseline val accuracy: {val_correct}/{val_total} ({val_acc:.1%})")
    best_val_acc = val_acc
    print()

    # 3. Setup optimizer
    optimizer = AdamW(policy_model.parameters(), lr=config.learning_rate)
    total_steps = (len(train_data) // config.batch_size) * config.num_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    # 4. Training loop
    os.makedirs(config.output_dir, exist_ok=True)
    global_step = 0
    running_reward = 0.0
    running_kl = 0.0

    for epoch in range(config.num_epochs):
        random.shuffle(train_data)
        policy_model.train()

        for batch in collate_prompts(train_data, config.batch_size):
            prompts = [ex["prompt"] for ex in batch]
            gold_answers = [ex["gold_answer"] for ex in batch]

            # --- Step 1: Sample G completions per prompt ---
            completions, all_input_ids, all_prompt_lengths = generate_completions(
                policy_model,
                tokenizer,
                prompts,
                num_samples=config.group_size,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
            )

            # --- Step 2: Score completions with reward function ---
            batch_loss = torch.tensor(0.0, device=policy_model.device)
            batch_reward = 0.0
            batch_kl = 0.0

            for i, (prompt_completions, input_ids, prompt_len, gold) in enumerate(
                zip(completions, all_input_ids, all_prompt_lengths, gold_answers)
            ):
                rewards = [compute_reward(c, gold) for c in prompt_completions]
                batch_reward += sum(rewards) / len(rewards)

                # --- Step 3: Compute group-relative advantages ---
                advantages = compute_group_advantages(rewards)

                # Skip if no learning signal (all same reward)
                if advantages.abs().sum() < 1e-8:
                    continue

                # --- Step 4: Compute old log probs (from sampling policy) ---
                with torch.no_grad():
                    old_log_probs = compute_log_probs(policy_model, input_ids, prompt_len)

                # --- Step 5: Compute GRPO loss ---
                loss, metrics = grpo_loss(
                    policy_model=policy_model,
                    ref_model=ref_model,
                    input_ids=input_ids,
                    prompt_length=prompt_len,
                    old_log_probs=old_log_probs,
                    advantages=advantages,
                    clip_epsilon=config.clip_epsilon,
                    kl_coeff=config.kl_coeff,
                )

                batch_loss = batch_loss + loss / len(batch)
                batch_kl += metrics["kl_divergence"]

            # --- Step 6: Backprop and update ---
            if batch_loss.requires_grad:
                batch_loss = batch_loss / config.gradient_accumulation_steps
                batch_loss.backward()

                if (global_step + 1) % config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        policy_model.parameters(), config.max_grad_norm
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            # --- Logging ---
            avg_reward = batch_reward / len(batch)
            avg_kl = batch_kl / len(batch)
            running_reward = 0.95 * running_reward + 0.05 * avg_reward
            running_kl = 0.95 * running_kl + 0.05 * avg_kl

            global_step += 1

            if global_step % config.log_every == 0:
                print(
                    f"[Epoch {epoch+1}/{config.num_epochs}] "
                    f"Step {global_step} | "
                    f"Reward: {running_reward:.3f} | "
                    f"KL: {running_kl:.4f} | "
                    f"Loss: {batch_loss.item():.4f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e}"
                )

            if global_step % config.save_every == 0:
                ckpt_path = os.path.join(config.output_dir, f"step_{global_step}")
                policy_model.save_pretrained(ckpt_path)
                tokenizer.save_pretrained(ckpt_path)
                print(f"  Saved checkpoint to {ckpt_path}")

                # --- Periodic validation eval (every save_every steps) ---
                print(f"  Running validation eval...")
                val_acc, val_correct, val_total, _ = evaluate(
                    policy_model, tokenizer, val_data[:100],
                    config.max_new_tokens, desc=f"Val (step {global_step})"
                )
                print(f"  Val accuracy: {val_correct}/{val_total} ({val_acc:.1%})")

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_path = os.path.join(config.output_dir, "best")
                    policy_model.save_pretrained(best_path)
                    tokenizer.save_pretrained(best_path)
                    print(f"  New best! Saved to {best_path}")
                elif val_acc < best_val_acc - 0.05:
                    print(f"  WARNING: Val accuracy dropped by >5% from best ({best_val_acc:.1%})")
                    print(f"  This may indicate overfitting. Consider stopping training.")

                # Check KL health
                if running_kl > 10.0:
                    print(f"  WARNING: KL divergence is high ({running_kl:.2f})")
                    print(f"  Model is drifting far from reference. Risk of reward hacking.")

                policy_model.train()  # Back to training mode

    # Save final model
    final_path = os.path.join(config.output_dir, "final")
    policy_model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\nTraining complete!")
    print(f"  Final model:  {final_path}")
    print(f"  Best model:   {os.path.join(config.output_dir, 'best')}")
    print(f"  Best val acc: {best_val_acc:.1%}")
    print(f"\nNext steps:")
    print(f"  python evaluate.py --checkpoint {os.path.join(config.output_dir, 'best')}")
    print(f"  python evaluate.py --checkpoint {os.path.join(config.output_dir, 'best')} --full")


if __name__ == "__main__":
    train()
