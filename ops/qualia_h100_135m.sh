#!/usr/bin/env bash
# Turnkey 1x H100 80GB Qualia Cloud launcher for Counterpoint-135M-Max.
# Fits cleanly inside the 50 expiring credits (~7.8h @ 5.99 cr/hr = ~46.7 credits).
set -euo pipefail

TOTAL_TOKENS="${TOTAL_TOKENS:-4500000000}"
BASE_MAX_SEC="${BASE_MAX_SEC:-22500}"      # 6.25h hard safety cap
CTX4K_TOKENS="${CTX4K_TOKENS:-100000000}"
CTX4K_MAX_SEC="${CTX4K_MAX_SEC:-3600}"     # 1.00h hard safety cap
SFT_STEPS="${SFT_STEPS:-600}"
SFT_MAX_SEC="${SFT_MAX_SEC:-1800}"         # 0.50h hard safety cap
TEACHER_MODEL="${TEACHER_MODEL:-openbmb/MiniCPM4.1-8B}"
MICRO_BATCH="${MICRO_BATCH:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
EXTRA_ARGS="${EXTRA_ARGS:---grad-ckpt --no-compile}"
OUT_ROOT="${OUT_ROOT:-runs/counterpoint_135m_max}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONPATH=.

TEACHER_ARGS=()
if [ -n "${TEACHER_MODEL}" ]; then
  TEACHER_ARGS=(--teacher-model "${TEACHER_MODEL}" --kl-coef 0.5 --kl-temp 1.5)
fi

echo "=== [Stage 1/3] Pretraining Counterpoint-135M-Max-Base (${TOTAL_TOKENS} tokens, cap ${BASE_MAX_SEC}s) ==="
python3 train/muon_pretrain.py \
  --config configs/counterpoint_135m_max.yaml \
  --out-dir "${OUT_ROOT}/base" \
  --total-tokens "${TOTAL_TOKENS}" \
  --max-seconds "${BASE_MAX_SEC}" \
  --micro-batch-size "${MICRO_BATCH}" --grad-accum "${GRAD_ACCUM}" --seq-len 2048 \
  --eval-every 400 --save-every 500 --log-every 20 \
  --dtype bfloat16 ${EXTRA_ARGS} \
  --export-hf "${OUT_ROOT}/hf_base"

echo "=== [Stage 2/3] 4K Context Extension + Teacher KL (${CTX4K_TOKENS} tokens, cap ${CTX4K_MAX_SEC}s) ==="
INIT_CKPT="${OUT_ROOT}/base/stable_end.pt"
[ -f "${INIT_CKPT}" ] || INIT_CKPT="${OUT_ROOT}/base/latest.pt"
python3 train/muon_pretrain.py \
  --config configs/counterpoint_135m_max.yaml \
  --out-dir "${OUT_ROOT}/base_4k" \
  --resume "${INIT_CKPT}" --weights-only-init \
  --total-tokens "${CTX4K_TOKENS}" \
  --max-seconds "${CTX4K_MAX_SEC}" \
  --micro-batch-size 8 --grad-accum 16 --seq-len 4096 \
  --eval-every 100 --save-every 150 --log-every 10 \
  --dtype bfloat16 "${TEACHER_ARGS[@]}" ${EXTRA_ARGS} \
  --export-hf "${OUT_ROOT}/hf_base_4k"

echo "=== [Stage 3/3] Instruct SFT on HuggingFaceTB/smoltalk + Teacher KL (${SFT_STEPS} steps, cap ${SFT_MAX_SEC}s) ==="
python3 train/muon_pretrain.py \
  --config configs/counterpoint_135m_max.yaml \
  --out-dir "${OUT_ROOT}/instruct" \
  --resume "${OUT_ROOT}/base_4k/latest.pt" --weights-only-init \
  --sft-dataset HuggingFaceTB/smoltalk --sft-config all \
  --max-steps "${SFT_STEPS}" \
  --max-seconds "${SFT_MAX_SEC}" \
  --micro-batch-size 8 --grad-accum 8 --seq-len 2048 \
  --eval-every 150 --save-every 200 --log-every 20 \
  --dtype bfloat16 "${TEACHER_ARGS[@]}" ${EXTRA_ARGS} \
  --export-hf "${OUT_ROOT}/hf_instruct"

echo "=== DONE! Standalone HF models ready in: ==="
ls -lh "${OUT_ROOT}/hf_base" "${OUT_ROOT}/hf_base_4k" "${OUT_ROOT}/hf_instruct"
