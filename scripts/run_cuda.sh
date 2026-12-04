#!/usr/bin/env bash
# 1-command NVIDIA CUDA-Graph StaticDecodeRunner (+ LoopCD + optional INT4) quickstart for Counterpoint-135M-Max.
set -euo pipefail

MODEL_DIR="${1:-./hf_instruct_v7}"
TICKS="${TICKS:-16}"
LOOPCD="${LOOPCD:-0.35}"
INT4="${INT4:-0}"
PROMPT="${PROMPT:-Write a Python function to check if an integer n is prime:
\`\`\`python
def is_prime(n: int) -> bool:
}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${SCRIPT_DIR}/.venv-cuda/bin/python"
[ -x "${PY}" ] || PY="python3"

PYTHONPATH="${SCRIPT_DIR}" "${PY}" -u - "${MODEL_DIR}" "${TICKS}" "${LOOPCD}" "${INT4}" "${PROMPT}" << 'EOF'
import sys, time, torch
from transformers import AutoTokenizer
from counterpoint.hf_export import CounterpointHFForCausalLM
from counterpoint.fast_decode import StaticDecodeRunner
from counterpoint.quant_int4 import quantize_counterpoint_int4

model_dir, ticks, loopcd, use_int4, prompt = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
hf = CounterpointHFForCausalLM.from_pretrained(model_dir).to(device="cuda", dtype=torch.bfloat16).eval()
vm = hf.vm
if use_int4:
    stats = quantize_counterpoint_int4(vm, group_size=64)
    print(f"Quantized VM -> {stats}", flush=True)
runner = StaticDecodeRunner(vm, batch_size=1, max_seq_len=512, dtype=torch.bfloat16, active_max_ticks=ticks, compute_price=0.0, loopcd_omega=loopcd)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
_ = runner.generate(ids, max_new_tokens=8, temperature=0.0)
torch.cuda.synchronize()
t0 = time.perf_counter()
out = runner.generate(ids, max_new_tokens=96, temperature=0.0)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"\n[CUDA-Graph K={ticks} LoopCD={loopcd} INT4={use_int4}] {96/dt:.1f} tok/s ({dt*1000/96:.2f} ms/tok)\n")
print(prompt + tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
EOF
