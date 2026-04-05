# GRPO Post-Training for Mathematical Reasoning

**Group Relative Policy Optimization on GSM8K with Qwen2.5-0.5B-Instruct**

---

## Abstract

We implement Group Relative Policy Optimization (GRPO) — the reinforcement learning algorithm behind DeepSeek-R1 — and apply it to fine-tune Qwen2.5-0.5B-Instruct on the GSM8K grade-school math benchmark. GRPO eliminates the critic network required by PPO, instead computing advantages by comparing multiple completions within each prompt group. Our experiment completed ~7% of planned training steps (240/3,486) due to compute constraints on Google Colab. Results: baseline accuracy of 13.0% improved to 14.0% (+1%), which falls within statistical noise. We analyze five compounding factors that explain the minimal improvement and provide concrete recommendations for future runs.

## 1. Introduction

### The RL Post-Training Landscape

Large language models acquire broad capabilities during pretraining, but reinforcement learning from human feedback (RLHF) and its variants have proven essential for aligning model behavior and improving reasoning. The standard RLHF pipeline uses Proximal Policy Optimization (PPO), which requires training a separate reward model and value/critic network — doubling memory requirements and introducing training instability.

### GRPO: A Simpler Alternative

DeepSeek introduced GRPO as an alternative that eliminates the critic network entirely. The key insight: instead of learning a value function to estimate advantages, generate multiple completions for each prompt and compute advantages by comparing rewards *within the group*. This is particularly well-suited for tasks with verifiable rewards (math, code) where correctness can be checked automatically.

### This Project

We implement GRPO from scratch in ~500 lines of PyTorch, train on GSM8K (grade-school math), and evaluate both in-distribution (GSM8K test) and out-of-distribution (MATH). This repository serves as a clean, readable reference implementation for researchers exploring RL post-training.

## 2. GRPO Algorithm

### Core Formulation

For each prompt *q*, GRPO samples a group of *G* completions {*o*₁, ..., *o*_G} from the current policy *π*_θ. Each completion receives a reward *r*_i from a verifiable reward function. The group-relative advantage for completion *i* is:

```
A_i = (r_i - mean(r₁..r_G)) / (std(r₁..r_G) + ε)
```

The policy is then updated via a clipped surrogate objective (as in PPO) with a KL divergence penalty to prevent the policy from drifting too far from the reference model:

```
L = -E[min(ρ·A, clip(ρ, 1-ε, 1+ε)·A)] + β·KL(π_θ || π_ref)
```

where *ρ* = *π*_θ(*o*|*q*) / *π*_old(*o*|*q*) is the importance sampling ratio.

### Why No Critic?

PPO estimates advantages using a learned value function *V(s)*, which requires a separate neural network (often the same size as the policy). GRPO replaces this with a simple statistical computation over the group — the mean and standard deviation of rewards provide a natural baseline. This halves the memory footprint and removes a major source of training instability.

### Regularization Stack

Our implementation uses three layers of regularization:

| Layer | Mechanism | Purpose |
|-------|-----------|---------|
| **Clipping** | ρ clamped to [1-ε, 1+ε] | Prevents large policy updates |
| **KL penalty** | β · KL(π_θ \|\| π_ref) | Keeps policy near reference |
| **Gradient clipping** | max_grad_norm = 1.0 | Stabilizes training |

## 3. Experimental Setup

### Model

| Parameter | Value |
|-----------|-------|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Parameters | 494M |
| Precision | bfloat16 |
| Reference model | Frozen deep copy of base |

### Dataset

| Split | Size | Usage |
|-------|------|-------|
| GSM8K train | 6,973 | GRPO training prompts |
| GSM8K val | 500 | Periodic validation (carved from train) |
| GSM8K test | 1,319 | Final evaluation |
| MATH test | 5,000 | Out-of-distribution evaluation |

### Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Group size (G) | 8 | Completions per prompt |
| Batch size | 4 | Prompts per step |
| Effective batch | 32 | 4 prompts × 8 completions |
| Learning rate | 1e-6 | Conservative (see Analysis) |
| KL coefficient (β) | 0.04 | |
| Clip epsilon (ε) | 0.2 | Standard PPO value |
| Max new tokens | 512 | |
| Temperature | 0.7 | For generation during training |
| Gradient accumulation | 4 steps | |
| Max gradient norm | 1.0 | |
| Warmup ratio | 0.05 | |
| LR schedule | Cosine annealing | |
| Planned epochs | 2 | |
| Planned total steps | 3,486 | |

### Reward Function

Binary verifiable reward: extract the final numeric answer from model output (via regex matching on `#### N`, "the answer is N", or last number) and compare against the gold answer. Reward = 1.0 for exact match, 0.0 otherwise.

### Infrastructure

- GPU: NVIDIA H100 (Google Colab Pro)
- Training time: ~2 hours (interrupted at 240 steps)
- Steps completed: 240 / 3,486 (6.9%)

## 4. Results

### Accuracy

| Benchmark | Baseline | GRPO-Trained | Delta |
|-----------|----------|--------------|-------|
| GSM8K (n=200 baseline, n=500 trained) | 13.0% (26/200) | 14.0% (70/500) | +1.0% |

### Training Dynamics

| Metric | Observation |
|--------|-------------|
| Reward curve | Rose from 0.0 → ~0.17, then plateaued |
| KL divergence | Near-zero throughout (~0.0037) |
| Loss | Noisy, tiny values (0.0001–0.0003), no clear trend |

![Training Curves](results/training_curves.png)

### Example Outputs

**Baseline model (correct):**
> Q: Janet's ducks lay 16 eggs per day. She eats 3 and bakes 4 into muffins. She sells the rest at $2 each...
> Predicted: 18 | Gold: 18 ✓

**Trained model (same question, regressed):**
> Predicted: "." | Gold: 18 ✗

The trained model produced correct reasoning chains but sometimes failed to format the final answer, suggesting the limited training introduced noise without establishing robust new patterns.

## 5. Analysis: Why Minimal Improvement

Five compounding factors explain the +1% result:

### 5.1 Insufficient Training (Primary)

Only 6.9% of planned training was completed (240/3,486 steps). At a learning rate of 1e-6, the model needs hundreds of meaningful gradient updates to shift behavior. The reward curve was still in its initial plateau phase when training stopped.

### 5.2 Overly Conservative Learning Rate

The near-zero KL divergence (~0.0037) is the clearest diagnostic signal. The policy barely moved from the reference model. Combined with the three-layer regularization stack (clipping + KL penalty + gradient clipping), the effective learning signal was extremely dampened. A learning rate of 1e-6 is appropriate for supervised fine-tuning, but GRPO's noisy RL gradients require higher rates (5e-6 to 1e-5) to overcome the regularization.

### 5.3 Small Model Capacity

At 494M parameters, Qwen2.5-0.5B-Instruct has limited capacity for mathematical reasoning. The base model achieves only 13% on GSM8K — it doesn't reliably produce correct step-by-step solutions. GRPO amplifies existing correct behaviors through the group comparison mechanism, but if the model rarely produces correct completions (reward ≈ 0 for most groups), the advantages are zero and no learning occurs.

### 5.4 Sparse Binary Reward

Our reward function returns only 0 or 1 — no partial credit for partially correct reasoning. With a base accuracy of ~13%, most groups of 8 completions receive all-zero rewards, producing zero advantages and no gradient signal. The effective training signal density was very low.

### 5.5 Exploration Challenge

The group-relative advantage mechanism requires *variance* within each group — some completions must succeed while others fail. At 13% base accuracy with G=8, the probability that a group has at least one correct answer is ~1 - 0.87⁸ ≈ 66%. But the probability of having useful variance (a mix of correct and incorrect) is lower, and the advantage magnitudes are small when only 1 out of 8 is correct.

## 6. Recommendations for Future Runs

| Parameter | Current | Recommended | Rationale |
|-----------|---------|-------------|-----------|
| Learning rate | 1e-6 | 5e-6 to 1e-5 | KL ≈ 0 proves headroom exists |
| Base model | 0.5B | 1.5B–7B | Higher base accuracy → more reward signal |
| Reward function | Binary | Shaped (partial credit) | Reward intermediate steps, not just final answer |
| Training budget | 240 steps | 1,000+ steps | Complete at least one full epoch |
| Group size | 8 | 16 | More samples → higher chance of variance |
| Evaluation | 200/500 | Consistent 500 | Use same n for comparable statistics |

### Promising Directions

1. **Process reward models**: Score each reasoning step, not just the final answer
2. **Curriculum learning**: Start with easier problems where the model can succeed
3. **Larger models**: Qwen2.5-7B-Instruct achieves ~75% on GSM8K baseline, providing rich reward signal for GRPO
4. **Multi-turn GRPO**: Allow the model to self-correct within a group

## 7. Repository Structure

```
├── config.py              # Training hyperparameters (dataclass)
├── data.py                # GSM8K/MATH dataset loading and prompt formatting
├── reward.py              # Binary verifiable reward function
├── model.py               # Model loading, reference model creation, generation
├── grpo.py                # Core GRPO: advantages, log probs, KL divergence, loss
├── train.py               # Training loop entry point
├── evaluate.py            # Evaluation on GSM8K test and MATH benchmarks
├── serve.py               # Local model inference server
├── serve_web.py           # Gradio web UI for interactive testing
├── grpo_training_colab.ipynb  # Google Colab notebook (self-contained)
├── requirements.txt       # Python dependencies
└── results/
    ├── analysis.md        # Detailed training analysis
    ├── baseline_results.json   # Base model evaluation (13%)
    ├── eval_results.json       # Trained model evaluation (14%)
    └── training_curves.png     # Reward, KL, and loss over training
```

### Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Evaluate base model
python evaluate.py

# Train with GRPO (requires GPU)
python train.py

# Evaluate trained model
python evaluate.py --checkpoint ./checkpoints/best

# Interactive testing
python serve_web.py
```

### Colab

Open `grpo_training_colab.ipynb` in Google Colab with a GPU runtime. The notebook is self-contained — it installs dependencies, trains, evaluates, and saves results.

## 8. References

1. **DeepSeek-R1**: Guo et al. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning." arXiv:2401.02954 (2024).
2. **PPO**: Schulman et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347 (2017).
3. **GSM8K**: Cobbe et al. "Training Verifiers to Solve Math Word Problems." arXiv:2110.14168 (2021).
4. **MATH**: Hendrycks et al. "Measuring Mathematical Problem Solving With the MATH Dataset." NeurIPS 2021.
5. **Qwen2.5**: Qwen Team. "Qwen2.5: A Party of Foundation Models." (2024).

---

*This experiment was conducted as part of an exploration into RL post-training methods for mathematical reasoning. The negative result is itself informative — it quantifies the minimum compute and hyperparameter requirements for GRPO to show signal on small models.*
