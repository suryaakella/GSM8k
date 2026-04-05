"""GRPO training configuration."""

from dataclasses import dataclass


@dataclass
class GRPOConfig:
    # Model
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # GRPO hyperparameters
    group_size: int = 8          # Number of completions per prompt
    clip_epsilon: float = 0.2    # PPO-style clipping range
    kl_coeff: float = 0.04       # KL penalty coefficient (β)

    # Generation
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95

    # Training
    learning_rate: float = 1e-6
    num_epochs: int = 2
    batch_size: int = 4          # Prompts per batch (total samples = batch_size * group_size)
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05

    # Logging and saving
    log_every: int = 10
    save_every: int = 100
    output_dir: str = "./checkpoints"

    # Evaluation
    eval_samples: int = 200
    val_size: int = 500          # Validation set carved from train
