#!/usr/bin/env bash
# Turnkey 1x H100 80 GB Runpod launcher for Counterpoint-135M-Max (Base -> 4K Ctx Ext -> Instruct SFT).
# Usage on a fresh Runpod H100 pod:
#   TOTAL_TOKENS=6000000000 bash ops/runpod_h100_135m.sh        # ~$20 (~6-7h, 6B tokens)
#   TOTAL_TOKENS=10000000000 bash ops/runpod_h100_135m.sh       # ~$30 (~10-11h, 10B tokens)
set -euo pipefail

TOTAL_TOKENS="${TOTAL_TOKENS:-6000000000}"
CTX4K_TOKENS="${CTX4K_TOKENS:-100000000}"
SFT_STEPS="${SFT_STEPS:-600}"
TEACHER_MODEL="${TEACHER_MODEL:-openbmb/MiniCPM4.1-8B}"
OUT_ROOT="${OUT_ROOT:-runs/counterpoint_135m_max}"

TEACHER_ARGS=()
if [ -n "${TEACHER_MODEL}" ]; then
  TEACHER_ARGS=(--teacher-model "${TEACHER_MODEL}" --kl-coef 0.5 --kl-temp 1.5)
fi

export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true
export PYTHONPATH=.

echo "=== [Stage 1/3] Pretraining Counterpoint-135M-Max-Base (${TOTAL_TOKENS} tokens, Muon+WSD, bf16) ==="
python3 train/muon_pretrain.py \
  --config configs/counterpoint_135m_max.yaml \
  --out-dir "${OUT_ROOT}/base" \
  --total-tokens "${TOTAL_TOKENS}" \
  --micro-batch-size 16 --grad-accum 16 --seq-len 2048 \
  --eval-every 500 --save-every 1000 --log-every 25 \
  --dtype bfloat16 \
  --export-hf "${OUT_ROOT}/hf_base"

echo "=== [Stage 2/3] 4K Context Extension + Optional 1.7B Teacher KL (${CTX4K_TOKENS} tokens from stable_end.pt) ==="
INIT_CKPT="${OUT_ROOT}/base/stable_end.pt"
[ -f "${INIT_CKPT}" ] || INIT_CKPT="${OUT_ROOT}/base/latest.pt"
python3 train/muon_pretrain.py \
  --config configs/counterpoint_135m_max.yaml \
  --out-dir "${OUT_ROOT}/base_4k" \
  --resume "${INIT_CKPT}" --weights-only-init \
  --total-tokens "${CTX4K_TOKENS}" \
  --micro-batch-size 8 --grad-accum 16 --seq-len 4096 \
  --eval-every 100 --save-every 200 --log-every 10 \
  --dtype bfloat16 "${TEACHER_ARGS[@]}" \
  --export-hf "${OUT_ROOT}/hf_base_4k"

echo "=== [Stage 3/3] Instruct SFT on HuggingFaceTB/smoltalk + Optional 1.7B Teacher KL (${SFT_STEPS} steps) ==="
python3 train/muon_pretrain.py \
  --config configs/counterpoint_135m_max.yaml \
  --out-dir "${OUT_ROOT}/instruct" \
  --resume "${OUT_ROOT}/base_4k/latest.pt" --weights-only-init \
  --sft-dataset HuggingFaceTB/smoltalk --sft-config all \
  --max-steps "${SFT_STEPS}" \
  --micro-batch-size 8 --grad-accum 8 --seq-len 2048 \
  --eval-every 150 --save-every 300 --log-every 20 \
  --dtype bfloat16 "${TEACHER_ARGS[@]}" \
  --export-hf "${OUT_ROOT}/hf_instruct"

echo "=== DONE! Standalone HF models ready in: ==="
ls -lh "${OUT_ROOT}/hf_base" "${OUT_ROOT}/hf_base_4k" "${OUT_ROOT}/hf_instruct"
