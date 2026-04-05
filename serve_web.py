"""Lightweight web UI for the GRPO-trained model using Flask."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import urllib.parse

MODEL_PATH = "./grpo_outputs/checkpoints/best"

print("Loading model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True)
model.eval()
print(f"Loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)", flush=True)

PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Show your work, then give the final answer after ####.\n\n"
    "Question: {question}\n\nSolution:"
)

def solve(question):
    inputs = tokenizer(PROMPT_TEMPLATE.format(question=question), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

HTML = """<!DOCTYPE html>
<html>
<head>
<title>GRPO Math Solver</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0f0f0f; color: #e0e0e0; min-height: 100vh;
         display: flex; justify-content: center; padding: 40px 20px; }
  .container { max-width: 700px; width: 100%; }
  h1 { font-size: 24px; margin-bottom: 4px; color: #fff; }
  .subtitle { color: #888; font-size: 14px; margin-bottom: 30px; }
  .badge { display: inline-block; background: #1a3a2a; color: #4ade80; padding: 2px 8px;
           border-radius: 4px; font-size: 12px; margin-left: 8px; }
  textarea { width: 100%; background: #1a1a1a; border: 1px solid #333; border-radius: 8px;
             color: #fff; padding: 14px; font-size: 15px; resize: vertical; min-height: 80px;
             font-family: inherit; }
  textarea:focus { outline: none; border-color: #555; }
  button { background: #2563eb; color: #fff; border: none; padding: 10px 24px;
           border-radius: 8px; font-size: 15px; cursor: pointer; margin-top: 12px; }
  button:hover { background: #1d4ed8; }
  button:disabled { background: #333; cursor: wait; }
  .result { background: #1a1a1a; border: 1px solid #333; border-radius: 8px;
            padding: 16px; margin-top: 20px; white-space: pre-wrap; line-height: 1.6;
            font-size: 14px; display: none; }
  .examples { margin-top: 24px; }
  .examples h3 { font-size: 14px; color: #888; margin-bottom: 8px; }
  .ex-btn { background: #1a1a1a; border: 1px solid #333; border-radius: 6px;
            color: #ccc; padding: 8px 12px; font-size: 13px; cursor: pointer;
            margin: 4px 4px 4px 0; display: inline-block; text-align: left; }
  .ex-btn:hover { border-color: #555; color: #fff; }
  .spinner { display: inline-block; width: 16px; height: 16px; border: 2px solid #555;
             border-top-color: #fff; border-radius: 50%; animation: spin 0.6s linear infinite;
             vertical-align: middle; margin-right: 8px; }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div class="container">
  <h1>GRPO Math Solver <span class="badge">Qwen2.5-0.5B</span></h1>
  <p class="subtitle">GRPO-trained on GSM8K &middot; Enter a math question below</p>
  <textarea id="q" placeholder="Type a math question..."></textarea>
  <button id="btn" onclick="run()">Solve</button>
  <div id="result" class="result"></div>
  <div class="examples">
    <h3>Try an example:</h3>
    <button class="ex-btn" onclick="setQ(this)">Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the rest for $2 each. How much does she make daily?</button>
    <button class="ex-btn" onclick="setQ(this)">A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts total?</button>
    <button class="ex-btn" onclick="setQ(this)">Tom buys 5 apples at $1.20 each and 3 oranges at $0.80 each. How much does he spend?</button>
  </div>
</div>
<script>
function setQ(el) { document.getElementById('q').value = el.textContent.trim(); }
async function run() {
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  const btn = document.getElementById('btn');
  const res = document.getElementById('result');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Solving...';
  res.style.display = 'block';
  res.textContent = 'Thinking...';
  try {
    const r = await fetch('/solve', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q})
    });
    const data = await r.json();
    res.textContent = data.answer;
  } catch(e) { res.textContent = 'Error: ' + e.message; }
  btn.disabled = false;
  btn.textContent = 'Solve';
}
document.getElementById('q').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.metaKey) run();
});
</script>
</body>
</html>"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

    def do_POST(self):
        if self.path == "/solve":
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            answer = solve(body["question"])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"answer": answer}).encode())

    def log_message(self, format, *args):
        pass  # suppress request logs

PORT = 7860
print(f"\n>>> Open http://localhost:{PORT}", flush=True)
HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
