"""Core GRPO (Group Relative Policy Optimization) algorithm.

Reference: DeepSeek-R1 (https://arxiv.org/abs/2401.02954)

The key idea: instead of training a value/critic network (PPO),
compute advantages by comparing completions *within each group*.
"""

import torch
import torch.nn.functional as F


def compute_group_advantages(rewards: list[float]) -> torch.Tensor:
    """Compute group-relative advantages.

    For each completion i in the group:
        A_i = (r_i - mean(r)) / (std(r) + eps)

    This is the core GRPO insight: no critic needed, just relative comparison.
    """
    r = torch.tensor(rewards, dtype=torch.float32)
    mean_r = r.mean()
    std_r = r.std()
    if std_r < 1e-8:
        # All rewards are the same — no learning signal
        return torch.zeros_like(r)
    return (r - mean_r) / (std_r + 1e-8)


def compute_log_probs(model, input_ids: torch.Tensor, prompt_length: int) -> torch.Tensor:
    """Compute per-token log probabilities for the generated (non-prompt) tokens.

    Args:
        model: Language model
        input_ids: Full sequence (prompt + completion) [num_samples, seq_len]
        prompt_length: Number of tokens in the prompt

    Returns:
        log_probs: Sum of log probs over generated tokens [num_samples]
    """
    with torch.no_grad() if not model.training else torch.enable_grad():
        outputs = model(input_ids=input_ids)
        logits = outputs.logits  # [num_samples, seq_len, vocab_size]

    # Shift: predict token t+1 from position t
    # Only care about generated tokens (after prompt)
    gen_logits = logits[:, prompt_length - 1 : -1, :]  # [num_samples, gen_len, vocab]
    gen_targets = input_ids[:, prompt_length:]           # [num_samples, gen_len]

    log_probs = F.log_softmax(gen_logits, dim=-1)
    # Gather log prob of actual tokens
    token_log_probs = log_probs.gather(2, gen_targets.unsqueeze(-1)).squeeze(-1)

    # Create mask for non-padding tokens
    mask = gen_targets != model.config.eos_token_id
    # Include the first EOS token but not subsequent padding
    # Simple approach: mask after first 0-length (or just sum all)
    masked_log_probs = (token_log_probs * mask.float()).sum(dim=1)

    return masked_log_probs


def compute_kl_divergence(
    policy_model,
    ref_model,
    input_ids: torch.Tensor,
    prompt_length: int,
) -> torch.Tensor:
    """Compute KL(π || π_ref) for generated tokens.

    This regularizes the policy to stay close to the reference model,
    preventing reward hacking and mode collapse.
    """
    with torch.no_grad():
        ref_outputs = ref_model(input_ids=input_ids)
        ref_logits = ref_outputs.logits[:, prompt_length - 1 : -1, :]

    policy_outputs = policy_model(input_ids=input_ids)
    policy_logits = policy_outputs.logits[:, prompt_length - 1 : -1, :]

    # KL divergence per token
    policy_log_probs = F.log_softmax(policy_logits, dim=-1)
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)

    # KL(π || π_ref) = Σ π(x) * (log π(x) - log π_ref(x))
    kl = (policy_log_probs.exp() * (policy_log_probs - ref_log_probs)).sum(dim=-1)

    gen_targets = input_ids[:, prompt_length:]
    mask = gen_targets != policy_model.config.eos_token_id
    kl = (kl * mask.float()).mean(dim=1)

    return kl  # [num_samples]


def grpo_loss(
    policy_model,
    ref_model,
    input_ids: torch.Tensor,
    prompt_length: int,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    kl_coeff: float = 0.04,
) -> tuple[torch.Tensor, dict]:
    """Compute the GRPO loss for one group of completions.

    L = -E[ min(ratio * A, clip(ratio, 1-ε, 1+ε) * A) ] + β * KL(π || π_ref)

    Args:
        policy_model: Current policy π
        ref_model: Reference policy π_ref (frozen)
        input_ids: Token IDs [num_samples, seq_len]
        prompt_length: Prompt length in tokens
        old_log_probs: Log probs from the sampling policy [num_samples]
        advantages: Group-relative advantages [num_samples]
        clip_epsilon: Clipping range
        kl_coeff: KL penalty coefficient (β)

    Returns:
        loss: Scalar loss to backprop
        metrics: Dict with logging info
    """
    # Current policy log probs
    new_log_probs = compute_log_probs(policy_model, input_ids, prompt_length)

    # Importance sampling ratio
    ratio = torch.exp(new_log_probs - old_log_probs.detach())

    # Clipped surrogate objective
    advantages = advantages.to(ratio.device)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # KL penalty
    kl = compute_kl_divergence(policy_model, ref_model, input_ids, prompt_length)
    kl_loss = kl_coeff * kl.mean()

    total_loss = policy_loss + kl_loss

    metrics = {
        "policy_loss": policy_loss.item(),
        "kl_divergence": kl.mean().item(),
        "kl_loss": kl_loss.item(),
        "total_loss": total_loss.item(),
        "mean_ratio": ratio.mean().item(),
        "mean_advantage": advantages.mean().item(),
    }

    return total_loss, metrics
