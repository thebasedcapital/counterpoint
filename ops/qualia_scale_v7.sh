#!/usr/bin/env bash
# Auto-resuming 1x RTX PRO 6000 96GB Preemptible (2.79 cr/hr) scale-up launcher for Counterpoint-135M-Max v7.
# Resumes from base_v6/latest.pt on fresh unseen shards (--seed 137), trains ~7.0h Base + ~0.8h Instruct SFT
# (~7.8h total = ~21.8 credits out of 24.72 remaining!). Safe to re-run after any preemption.
set -euo pipefail

TOTAL_TOKENS="${TOTAL_TOKENS:-950000000}"
BASE_MAX_SEC="${BASE_MAX_SEC:-25200}"      # 7.0h hard cap
SFT_STEPS="${SFT_STEPS:-750}"
SFT_MAX_SEC="${SFT_MAX_SEC:-2800}"         # 46 min hard cap
MICRO_BATCH="${MICRO_BATCH:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"             # 524,288 tok/step
EXTRA_ARGS="${EXTRA_ARGS:---grad-ckpt --no-compile}"
OUT_ROOT="${OUT_ROOT:-runs/counterpoint_135m_max}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true
export PYTHONPATH=.

if [ ! -f "${OUT_ROOT}/hf_base_v7/model.safetensors" ]; then
  if [ -f "${OUT_ROOT}/base_v7/latest.pt" ]; then
    echo "=== [Stage 1/2] Resuming base_v7 from ${OUT_ROOT}/base_v7/latest.pt ==="
    RESUME_ARGS=(--resume "${OUT_ROOT}/base_v7/latest.pt")
  else
    echo "=== [Stage 1/2] Starting base_v7 scale-up from base_v6/latest.pt (${TOTAL_TOKENS} tokens, cap ${BASE_MAX_SEC}s) ==="
    RESUME_ARGS=(--resume "${OUT_ROOT}/base_v6/latest.pt" --weights-only-init)
  fi
  python3 -u train/muon_pretrain.py \
    --config configs/counterpoint_135m_max.yaml \
    --out-dir "${OUT_ROOT}/base_v7" \
    "${RESUME_ARGS[@]}" \
    --seed 137 \
    --total-tokens "${TOTAL_TOKENS}" \
    --max-seconds "${BASE_MAX_SEC}" \
    --micro-batch-size "${MICRO_BATCH}" --grad-accum "${GRAD_ACCUM}" --seq-len 2048 \
    --eval-every 100 --save-every 100 --log-every 10 \
    --dtype bfloat16 ${EXTRA_ARGS} \
    --export-hf "${OUT_ROOT}/hf_base_v7"
fi

if [ ! -f "${OUT_ROOT}/hf_instruct_v7/model.safetensors" ]; then
  if [ -f "${OUT_ROOT}/instruct_v7/latest.pt" ]; then
    echo "=== [Stage 2/2] Resuming instruct_v7 from ${OUT_ROOT}/instruct_v7/latest.pt ==="
    SFT_RESUME=(--resume "${OUT_ROOT}/instruct_v7/latest.pt")
  else
    echo "=== [Stage 2/2] Starting instruct_v7 SFT on HuggingFaceTB/smoltalk (${SFT_STEPS} steps, cap ${SFT_MAX_SEC}s) ==="
    SFT_RESUME=(--resume "${OUT_ROOT}/base_v7/latest.pt" --weights-only-init)
  fi
  python3 -u train/muon_pretrain.py \
    --config configs/counterpoint_135m_max.yaml \
    --out-dir "${OUT_ROOT}/instruct_v7" \
    "${SFT_RESUME[@]}" \
    --seed 137 \
    --sft-dataset HuggingFaceTB/smoltalk --sft-config all \
    --max-steps "${SFT_STEPS}" \
    --max-seconds "${SFT_MAX_SEC}" \
    --micro-batch-size 12 --grad-accum 8 --seq-len 2048 \
    --eval-every 150 --save-every 150 --log-every 10 \
    --dtype bfloat16 ${EXTRA_ARGS} \
    --export-hf "${OUT_ROOT}/hf_instruct_v7"
fi

echo "=== V7 SCALE-UP COMPLETE! ==="
ls -lh "${OUT_ROOT}/hf_base_v7" "${OUT_ROOT}/hf_instruct_v7"
