import json, sys
from pathlib import Path
sys.path.insert(0, "/workspace/gdn2-experiment/RULER/scripts/pred")
from model_wrappers import QwenGDN2ModelWrapper

wrapper = QwenGDN2ModelWrapper("/workspace/gdn2-experiment/outputs/sft_full/checkpoint-50", stop=None, max_new_tokens=128)

pred_file = Path("/workspace/gdn2-experiment/RULER/scripts/benchmark_root/qwen-gdn2-base/synthetic/4096/pred/niah_single_1.jsonl")
with open(pred_file) as f:
    sample = json.loads(f.readline())

print("Input (truncated):", sample["input"][-300:])
print("Reference:", sample["outputs"])
result = wrapper(sample["input"])
print("Pred:", result["text"])
