# GRPO Training Analysis — Run 1 (Partial)

## Summary

| Metric | Base Model | GRPO-Trained (best ckpt) | Delta |
|--------|-----------|--------------------------|-------|
| GSM8K accuracy | 13.0% (26/200) | 14.0% (70/500) | +1.0% |
| KL divergence | 0.0 | 0.0037 | — |
| Training completed | — | ~240 / 3486 steps (6.9%) | — |

## Configuration

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Group size: 8
- Batch size: 4
- Learning rate: 1e-6
- KL coefficient: 0.04
- Clip epsilon: 0.2
- GPU: NVIDIA H100 (Colab Pro)

## Training Curves

![Training Curves](training_curves.png)

### Reward (green)
- Rose from 0.0 to ~0.15 in first 50 steps
- Plateaued around 0.15-0.20 for remaining steps
- Mild upward trend suggests model was learning, but very slowly

### KL Divergence (red)
- Essentially zero throughout (~0.003-0.004)
- Model barely diverged from reference policy
- Indicates learning rate was too conservative

### Loss (blue)
- Noisy, tiny values (0.0001-0.0003)
- No clear downward trend
- Gradients too small to make meaningful updates

## Diagnosis

1. **+1% improvement is within statistical noise** for these sample sizes
2. **Root cause: LR too low (1e-6)**. KL ≈ 0 means the model essentially didn't move from the base policy. The three-layer regularization stack (KL penalty + clipping + tiny LR) was too conservative for a 0.5B model on GSM8K.
3. **Only 7% of training completed** due to Colab compute budget. At 1e-6 LR, the model needed 1000+ steps minimum to show meaningful improvement.
4. **Reward plateau at ~0.17** matches the base model accuracy (13-17%), confirming the model wasn't improving beyond baseline during generation.

## Example Analysis

Base model got Janet's eggs question correct (predicted 18 = gold 18).
Trained model got it wrong on the same question (predicted ".").
This suggests the small amount of noisy training may have slightly degraded some capabilities.

## Recommendations for Run 2

| Parameter | Run 1 | Run 2 | Rationale |
|-----------|-------|-------|-----------|
| Learning rate | 1e-6 | 5e-6 | KL was near-zero, safe to push 5x harder |
| Epochs | 2 | 1 | Fits in Colab budget |
| Train examples | ~7000 | 1000 | ~250 steps, completable in ~2hrs |
| Val samples | 100 | 50 | Faster checkpoint evals |
| Final eval | 500 | 200 | Saves ~20 min |
| Expected outcome | +1% (noise) | +3-5% if GRPO working | Higher LR should show real signal |
