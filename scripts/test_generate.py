import json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer
from qwen_gdn2 import QWEN3_5_CONFIG, Qwen3_5GDN2Model, load_weights_into_qwen3_5_gdn2
from safetensors.torch import load_file

base_dir = Path("/workspace/gdn2-experiment/models/Qwen3.5-0.8B")
tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
model = Qwen3_5GDN2Model(QWEN3_5_CONFIG)
with open(base_dir / "model.safetensors.index.json") as f:
    index = json.load(f)
weights = {}
for fn in sorted(set(index["weight_map"].values())):
    weights.update(load_file(base_dir / fn))
load_weights_into_qwen3_5_gdn2(model, weights)
model.to(device="cuda", dtype=torch.bfloat16)
model.eval()

prompt = "The capital of France is"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
print("input_ids shape", input_ids.shape)
with torch.no_grad():
    output_ids = model.generate(input_ids, max_new_tokens=10, eos_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
