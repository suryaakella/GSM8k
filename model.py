"""Model loading utilities for GRPO training."""

import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_name: str, device: str = "auto"):
    """Load the policy model and tokenizer.

    Returns:
        model: The trainable policy model
        tokenizer: The tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )

    return model, tokenizer


def create_reference_model(model: AutoModelForCausalLM) -> AutoModelForCausalLM:
    """Create a frozen copy of the model to use as the reference policy (π_ref).

    The reference model is used to compute KL divergence penalty.
    """
    ref_model = copy.deepcopy(model)
    for param in ref_model.parameters():
        param.requires_grad = False
    ref_model.eval()
    return ref_model


@torch.no_grad()
def generate_completions(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    num_samples: int,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> tuple[list[list[str]], torch.Tensor, torch.Tensor]:
    """Generate multiple completions per prompt.

    Args:
        model: The policy model
        tokenizer: Tokenizer
        prompts: List of prompt strings
        num_samples: Number of completions per prompt (G)
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter

    Returns:
        completions: List of lists of completion strings [batch_size][num_samples]
        all_input_ids: Padded token IDs for all (prompt + completion) pairs
        all_prompt_lengths: Length of each prompt in tokens
    """
    model.eval()
    all_completions = []
    all_input_ids = []
    all_prompt_lengths = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        # Repeat prompt for num_samples completions
        expanded_input_ids = inputs["input_ids"].expand(num_samples, -1)
        expanded_attention = inputs["attention_mask"].expand(num_samples, -1)

        outputs = model.generate(
            input_ids=expanded_input_ids,
            attention_mask=expanded_attention,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

        # Decode only the generated part
        completions = []
        for i in range(num_samples):
            generated_tokens = outputs[i][prompt_len:]
            text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            completions.append(text)

        all_completions.append(completions)
        all_input_ids.append(outputs)
        all_prompt_lengths.append(prompt_len)

    return all_completions, all_input_ids, all_prompt_lengths
