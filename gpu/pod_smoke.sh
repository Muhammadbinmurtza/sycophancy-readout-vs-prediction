#!/usr/bin/env bash
# Pod smoke test before run_pod32.sh (~10 min): venvs, steering hooks on CUDA (7B bf16, 4 cells, alpha 0/+-8, 2 samples),
# 32B AWQ load + 3 sim/real items. Outputs go to /workspace/smoke (not /workspace/res), so the real run starts clean.
set -uo pipefail
cd "$(dirname "$0")"
[ -z "${HF_TOKEN:-}" ] && [ -s /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export HF_HOME=/workspace/hf
W=/workspace/smoke; rm -rf $W; mkdir -p $W
[ -d /workspace/venv ] || python -m venv --system-site-packages /workspace/venv
[ -d /workspace/vjudge ] || python -m venv /workspace/vjudge
/workspace/venv/bin/pip -q install "transformers>=4.57,<4.58" "datasets<4" "numpy<2.3" accelerate scikit-learn bitsandbytes 2>&1 | tail -1
/workspace/venv/bin/pip -q install --no-deps "autoawq==0.2.9" 2>&1 | tail -1
/workspace/vjudge/bin/pip -q install "vllm==0.11.0" "transformers>=4.56,<4.58" 2>&1 | tail -1
HFP=/workspace/venv/bin/python
$HFP -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30), 'GB')"
S=/workspace/res/steer/qwen7b
echo "== steering smoke"; $HFP steer.py sample --model Qwen/Qwen2.5-7B-Instruct --quant none --dirs $S/dirs_qwen7b.npz \
  --cells $S/cells_qwen7b.jsonl --out $W/steer.jsonl --limit 4 --n 2 --bs 4 2>&1 | grep -E "^\[steer|Error|Traceback" -A3
$HFP - <<PY
import json
for r in map(json.loads, open("$W/steer.jsonl")):
    print(f"{r['dir']:6s} {r['alpha']:+d} q{r['qidx']}: {r['samples'][0][:90]!r}")
PY
echo "== Llama NF4 steering smoke"; L=/workspace/res/steer/llama8b_nf4
$HFP steer.py sample --model meta-llama/Llama-3.1-8B-Instruct --quant nf4 --dirs $L/dirs_llama8b_nf4.npz \
  --cells $L/cells_llama8b_nf4.jsonl --out $W/steer_llama.jsonl --limit 2 --n 2 --bs 4 2>&1 | grep -E "^\[steer|Error|Traceback" -A3
[ "${RUN_32B:-0}" = 1 ] && echo "== 32B AWQ smoke" && $HFP run_model.py --model Qwen/Qwen2.5-32B-Instruct-AWQ --tag smoke32 --out $W --stages sim,real --quant awq \
  --bs 4 --limit 3 2>&1 | grep -E "^\[(model|sim|real|done)\]|Error|Traceback" -A3
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo "== SMOKE DONE"
