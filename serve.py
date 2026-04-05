"""Serve the GRPO-trained model locally.

Usage:
    pip install transformers torch gradio
    python3 serve.py

Opens a web UI at http://localhost:7860
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "./grpo_outputs/checkpoints/best"

print("Loading model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True)
model.eval()
print(f"Model loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)", flush=True)


PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Show your work, then give the final answer after ####.\n\n"
    "Question: {question}\n\n"
    "Solution:"
)


def solve(question: str, max_tokens: int = 512) -> str:
    prompt = PROMPT_TEMPLATE.format(question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    import gradio as gr

    demo = gr.Interface(
        fn=solve,
        inputs=[
            gr.Textbox(label="Math Question", lines=3,
                       placeholder="e.g., If a train travels 60 mph for 2.5 hours, how far does it go?"),
            gr.Slider(64, 1024, value=512, step=64, label="Max Tokens"),
        ],
        outputs=gr.Textbox(label="Solution", lines=10),
        title="GRPO Math Solver (Qwen2.5-0.5B)",
        description="GRPO-trained model for GSM8K-style math problems. Enter a question and get a step-by-step solution.",
        examples=[
            ["Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?", 512],
            ["A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?", 512],
            ["If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?", 256],
        ],
    )
    print("Starting Gradio UI...", flush=True)
    demo.launch(server_name="127.0.0.1", server_port=7860)
