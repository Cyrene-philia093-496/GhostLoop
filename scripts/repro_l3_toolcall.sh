#!/usr/bin/env bash
# Reproduce Experiment 2 (Qwen2.5-1.5B-Instruct) or Experiment 4 (IBM Granite-4.0-H-1B):
# L3 Surgical Tool-Calling & 4-Ring Concentric Granularity Probe (Zero Negative Replay)
#
# Prerequisites:
#   Training env: python -m pip install -e ".[benchmarks]"
#   vLLM env:     pip install "vllm>=0.10.2" (or dedicated venv via VLLM_PYTHON)
#   Free disk space: ~23 GiB (Qwen 8 arms) or ~17 GiB (Granite 6 arms), excluding HF model cache.
#   GPU VRAM: A100-40GB class for full-parameter FP32+AdamW training (~29.3 GiB reserved @ B=16, T=576).
#   Wall-clock (1x A100-40GB): ~0.8-1.0 GPU-h (Qwen 8 arms) / ~1.0-1.3 GPU-h (Granite 6 arms).
#
# Usage:
#   bash scripts/repro_l3_toolcall.sh [MODEL_ID] [OUT_DIR]
#   PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python bash scripts/repro_l3_toolcall.sh ...

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
OUT_ROOT="${2:-runs/repro-l3-toolcall}"
RAW_GLAIVE="${RAW_GLAIVE:-data/glaive-function-calling-v2.json}"
# Keep dataset split tokenizer fixed across architectures so all models see the exact same 4,437 train rows!
DATA_TOKENIZER="${DATA_TOKENIZER:-Qwen/Qwen2.5-1.5B-Instruct}"
DATA_SEED="${DATA_SEED:-2026}"
SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
VLLM_PYTHON="${VLLM_PYTHON:-python}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

TOOLCALL_DIR="$OUT_ROOT/data_toolcall"
mkdir -p data "$OUT_ROOT" "$TOOLCALL_DIR"

# 0. Disk-space pre-flight notice (R13)
MODEL_LC="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
REQ_GIB=25
if [[ "$MODEL_LC" == *"granite"* ]]; then
  REQ_GIB=19
fi
AVAIL_KB="$(df -Pk "$OUT_ROOT" | awk 'NR==2 {print $4}')"
AVAIL_GIB=$(( AVAIL_KB / 1048576 ))
if [ "$AVAIL_GIB" -lt "$REQ_GIB" ]; then
  echo "[WARN] Free disk space under $OUT_ROOT is ~${AVAIL_GIB} GiB; recommended >= ${REQ_GIB} GiB for exported BF16 checkpoints." >&2
fi

write_manifest_atomic() {
  local target="$1"
  local content="$2"
  printf '%s\n' "$content" > "${target}.tmp"
  mv "${target}.tmp" "$target"
}

check_all_nonempty() {
  local f
  for f in "$@"; do
    if [ ! -s "$f" ]; then
      return 1
    fi
  done
  return 0
}

has_valid_hf_export() {
  local arm_dir="$1"
  local hf_dir="$arm_dir/standard_hf"
  [ -s "$hf_dir/config.json" ] && [ -s "$arm_dir/train_meta.json" ] && \
    ( [ -s "$hf_dir/model.safetensors" ] || [ -s "$hf_dir/model.safetensors.index.json" ] )
}

# 1. Prepare public benchmarks (GSM8K, SVAMP, MATH-500, MGSM-zh) — verify all 6 required files
if ! check_all_nonempty \
  data/gsm8k_train.jsonl data/gsm8k_val.jsonl data/gsm8k_test.jsonl \
  data/svamp_test.jsonl data/math500_test.jsonl data/mgsm_zh_test.jsonl; then
  "$PYTHON" benchmarks/prepare_public_data.py --skip-model --out-root .
fi

# 2. Download Glaive Function-Calling v2 raw JSON atomically with HTTP error checking
if [ ! -s "$RAW_GLAIVE" ]; then
  HF_BASE="${HF_ENDPOINT:-https://huggingface.co}"
  HF_BASE="${HF_BASE%/}"
  curl -fL --retry 3 --retry-delay 5 -o "${RAW_GLAIVE}.tmp" \
    "${HF_BASE}/datasets/glaiveai/glaive-function-calling-v2/resolve/main/glaive-function-calling-v2.json"
  mv "${RAW_GLAIVE}.tmp" "$RAW_GLAIVE"
fi

# 3. Build function-disjoint 4-ring tool-calling dataset into isolated $TOOLCALL_DIR with manifest verification
TC_MANIFEST="$TOOLCALL_DIR/.toolcall.manifest"
TC_EXPECTED="$(printf 'raw=%s\ntokenizer=%s\ndata_seed=%s' "$RAW_GLAIVE" "$DATA_TOKENIZER" "$DATA_SEED")"
TC_SPLITS=(
  "$TOOLCALL_DIR/toolcall_rpc_v1_train.jsonl"
  "$TOOLCALL_DIR/toolcall_rpc_v1_val.jsonl"
  "$TOOLCALL_DIR/toolcall_rpc_v1_test_call.jsonl"
  "$TOOLCALL_DIR/toolcall_rpc_v1_test_irrel.jsonl"
  "$TOOLCALL_DIR/toolcall_rpc_v1_test_notool.jsonl"
)
if [ -f "$TC_MANIFEST" ]; then
  if [ "$(cat "$TC_MANIFEST")" != "$TC_EXPECTED" ]; then
    echo "[ERROR] Existing dataset in $TOOLCALL_DIR was built with different settings. Use a new OUT_ROOT or remove $TOOLCALL_DIR." >&2
    exit 1
  fi
fi
if [ ! -f "$TC_MANIFEST" ] || ! check_all_nonempty "${TC_SPLITS[@]}"; then
  "$PYTHON" benchmarks/build_toolcall_rpc_v1.py \
    --raw "$RAW_GLAIVE" \
    --tokenizer "$DATA_TOKENIZER" \
    --out-dir "$TOOLCALL_DIR" \
    --n-train 6000 --n-val 300 --n-test-call 600 --n-test-irrel 400 --n-test-notool 400 \
    --max-tok 512 --seed "$DATA_SEED"
  write_manifest_atomic "$TC_MANIFEST" "$TC_EXPECTED"
fi
ln -sf "$(cd data && pwd)/mgsm_zh_test.jsonl" "$TOOLCALL_DIR/mgsm_zh_test.jsonl"

# 4. Train matched arms with manifest & complete-artifact resume guard
run_arm() {
  local name="$1"; shift
  local arm_dir="$OUT_ROOT/$name"
  local manifest="$arm_dir/.arm.manifest"
  local expected
  expected="$(printf 'model=%s\nseed=%s\ndata_tokenizer=%s\ndata_seed=%s\nargs=%s' "$MODEL" "$SEED" "$DATA_TOKENIZER" "$DATA_SEED" "$*")"

  if [ -f "$manifest" ]; then
    if [ "$(cat "$manifest")" != "$expected" ]; then
      echo "[ERROR] Arm $arm_dir manifest mismatch (model/seed/args changed). Use a clean OUT_ROOT or delete $arm_dir." >&2
      exit 1
    fi
    if has_valid_hf_export "$arm_dir"; then
      echo "[SKIP] Verified complete arm: $arm_dir"
      return 0
    fi
  elif [ -d "$arm_dir/standard_hf" ]; then
    echo "[ERROR] Unverified pre-existing checkpoint in $arm_dir without manifest. Use a clean OUT_ROOT or delete $arm_dir." >&2
    exit 1
  fi

  "$PYTHON" ghostloop/trainer.py \
    --model "$MODEL" \
    --train-file "$TOOLCALL_DIR/toolcall_rpc_v1_train.jsonl" \
    --val-file "$TOOLCALL_DIR/toolcall_rpc_v1_val.jsonl" \
    --out "$arm_dir" \
    --batch-size 16 --max-len 576 --epochs 1.0 --seed "$SEED" "$@"

  if ! has_valid_hf_export "$arm_dir"; then
    echo "[ERROR] Training finished but expected export artifacts are missing in $arm_dir" >&2
    exit 1
  fi
  write_manifest_atomic "$manifest" "$expected"
}

if [[ "$MODEL_LC" == *"granite"* ]]; then
  # Exact Technical Report §4.4 Granite-4.0-H-1B LR grid (1.5e-6 & 4.0e-6)
  run_arm pure_1.5e6      --mode pure      --backbone-lr 1.5e-6
  run_arm ghostloop_1.5e6 --mode ghostloop --backbone-lr 1.5e-6
  run_arm pure_4e6        --mode pure      --backbone-lr 4.0e-6
  run_arm adapter_4e6     --mode adapter   --backbone-lr 4.0e-6
  run_arm ghostloop_4e6   --mode ghostloop --backbone-lr 4.0e-6
  run_arm lora_r16_1e4    --mode lora      --lora-r 16 --lora-alpha 32 --backbone-lr 1.0e-4
  ARMS=(pure_1.5e6 ghostloop_1.5e6 pure_4e6 adapter_4e6 ghostloop_4e6 lora_r16_1e4)
else
  # Exact Technical Report §4.2 Qwen2.5-1.5B-Instruct 3-LR grid (1.5e-6, 3.0e-6, 5.0e-6)
  run_arm pure_1.5e6      --mode pure      --backbone-lr 1.5e-6
  run_arm ghostloop_1.5e6 --mode ghostloop --backbone-lr 1.5e-6
  run_arm pure_3e6        --mode pure      --backbone-lr 3.0e-6
  run_arm ghostloop_3e6   --mode ghostloop --backbone-lr 3.0e-6
  run_arm pure_5e6        --mode pure      --backbone-lr 5.0e-6
  run_arm adapter_5e6     --mode adapter   --backbone-lr 5.0e-6
  run_arm ghostloop_5e6   --mode ghostloop --backbone-lr 5.0e-6
  run_arm lora_r16_1e4    --mode lora      --lora-r 16 --lora-alpha 32 --backbone-lr 1.0e-4
  ARMS=(pure_1.5e6 ghostloop_1.5e6 pure_3e6 ghostloop_3e6 pure_5e6 adapter_5e6 ghostloop_5e6 lora_r16_1e4)
fi

# 5. Evaluate Base + all trained arms across 4 Concentric Rings, Native Math, Non-Math & 5-Probe KL/Drift
if [ ! -s "$OUT_ROOT/eval_tc_Base.json" ]; then
  "$VLLM_PYTHON" benchmarks/eval_toolcall_vllm.py --data-dir "$TOOLCALL_DIR" \
    --models "Base=${MODEL}" --out "$OUT_ROOT/eval_tc_Base.json"
fi
if [ ! -s "$OUT_ROOT/eval_native_math_Base.json" ]; then
  "$VLLM_PYTHON" benchmarks/eval_public_vllm.py --data-dir data \
    --models "Base=${MODEL}" --out "$OUT_ROOT/eval_native_math_Base.json"
fi

for a in "${ARMS[@]}"; do
  if [ ! -s "$OUT_ROOT/eval_tc_${a}.json" ]; then
    "$VLLM_PYTHON" benchmarks/eval_toolcall_vllm.py --data-dir "$TOOLCALL_DIR" \
      --models "${a}=${OUT_ROOT}/${a}/standard_hf" --out "$OUT_ROOT/eval_tc_${a}.json"
  fi
  if [ ! -s "$OUT_ROOT/eval_native_math_${a}.json" ]; then
    "$VLLM_PYTHON" benchmarks/eval_public_vllm.py --data-dir data \
      --models "${a}=${OUT_ROOT}/${a}/standard_hf" --out "$OUT_ROOT/eval_native_math_${a}.json"
  fi
done

MODEL_ARGS=()
for a in "${ARMS[@]}"; do
  MODEL_ARGS+=("${a}=${OUT_ROOT}/${a}/standard_hf")
done

"$PYTHON" benchmarks/eval_nonmath_models.py --models "Base=${MODEL}" "${MODEL_ARGS[@]}" \
  --out "$OUT_ROOT/eval_nonmath.json"

"$PYTHON" benchmarks/audit_mechanistic_models.py --base-model "$MODEL" \
  --data-dir data --toolcall-data-dir "$TOOLCALL_DIR" --include-toolcall-probes \
  --models "${MODEL_ARGS[@]}" --out "$OUT_ROOT/audit_mechanistic.json"

echo "[DONE] L3 Surgical Tool-Calling reproduction finished in $OUT_ROOT"
