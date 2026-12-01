#!/usr/bin/env bash
# Reproduce Experiment 3 (End-to-End): L4 Zero-Replay Continual Multi-Skill Stacking
#   Stage A: Pure-Format Compact JSON Math (`pure_format_compact_v2`, generated into isolated `$OUT_ROOT/data_stageA`)
#   Stage B: Conflicting Function-Calling Protocol (`toolcall_rpc_v1`), ZERO replay of Stage A!
#
# Prerequisites:
#   Training env: python -m pip install -e ".[benchmarks]"
#   vLLM env:     pip install "vllm>=0.10.2" (required BEFORE training to generate Stage-A data via VLLM_PYTHON!)
#   Free disk space: ~29 GiB for 2 Stage-A + 8 Stage-B BF16 checkpoints, excluding HF model cache.
#   GPU VRAM: A100-40GB class for full-parameter FP32+AdamW training (~29.3 GiB reserved @ B=16, T=576).
#   Wall-clock (1x A100-40GB): ~1.3-1.6 GPU-h end-to-end (Stage-A data gen + 10 arms + full evals).
#
# Usage:
#   bash scripts/repro_l4_continual.sh [BASE_MODEL] [OUT_DIR]
#   PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python bash scripts/repro_l4_continual.sh ...

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE_MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
OUT_ROOT="${2:-runs/repro-l4-json2rpc}"
RAW_GLAIVE="${RAW_GLAIVE:-data/glaive-function-calling-v2.json}"
DATA_SEED="${DATA_SEED:-2026}"
SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
VLLM_PYTHON="${VLLM_PYTHON:-python}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

STAGE_A_DATA="$OUT_ROOT/data_stageA"
STAGE_B_DATA="$OUT_ROOT/data_stageB"
STAGE_A_ROOT="$OUT_ROOT/stageA"
STAGE_B_ROOT="$OUT_ROOT/stageB"
mkdir -p data "$STAGE_A_DATA" "$STAGE_B_DATA" "$STAGE_A_ROOT" "$STAGE_B_ROOT"

# 0. Disk-space pre-flight notice (R13)
AVAIL_KB="$(df -Pk "$OUT_ROOT" | awk 'NR==2 {print $4}')"
AVAIL_GIB=$(( AVAIL_KB / 1048576 ))
if [ "$AVAIL_GIB" -lt 32 ]; then
  echo "[WARN] Free disk space under $OUT_ROOT is ~${AVAIL_GIB} GiB; recommended >= 32 GiB (~29 GiB BF16 checkpoints + datasets)." >&2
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

# 1. Ensure all 6 public benchmark splits exist
if ! check_all_nonempty \
  data/gsm8k_train.jsonl data/gsm8k_val.jsonl data/gsm8k_test.jsonl \
  data/svamp_test.jsonl data/math500_test.jsonl data/mgsm_zh_test.jsonl; then
  "$PYTHON" benchmarks/prepare_public_data.py --skip-model --out-root .
fi

# 2. Build Stage-A dataset (`pure_format_compact_v2`) in isolated $STAGE_A_DATA with manifest check (R10)
A_DATA_MANIFEST="$STAGE_A_DATA/.stageA_data.manifest"
A_DATA_EXPECTED="$(printf 'base_model=%s\nformat=compact_v2' "$BASE_MODEL")"
A_SPLITS=(
  "$STAGE_A_DATA/pure_format_compact_v2_train.jsonl"
  "$STAGE_A_DATA/pure_format_compact_v2_val.jsonl"
)
if [ -f "$A_DATA_MANIFEST" ]; then
  if [ "$(cat "$A_DATA_MANIFEST")" != "$A_DATA_EXPECTED" ]; then
    echo "[ERROR] Stage-A dataset in $STAGE_A_DATA belongs to a different base model. Use a new OUT_ROOT or remove $STAGE_A_DATA." >&2
    exit 1
  fi
fi
if [ ! -f "$A_DATA_MANIFEST" ] || ! check_all_nonempty "${A_SPLITS[@]}"; then
  "$VLLM_PYTHON" benchmarks/build_pure_format_json.py \
    --model "$BASE_MODEL" \
    --data-dir data \
    --out-prefix "$STAGE_A_DATA/pure_format_compact_v2" \
    --format compact_v2
  write_manifest_atomic "$A_DATA_MANIFEST" "$A_DATA_EXPECTED"
fi

# 3. Build Stage-B dataset (`toolcall_rpc_v1`) in isolated $STAGE_B_DATA with manifest check (R10)
B_DATA_MANIFEST="$STAGE_B_DATA/.stageB_data.manifest"
B_DATA_EXPECTED="$(printf 'raw=%s\ntokenizer=%s\ndata_seed=%s' "$RAW_GLAIVE" "$BASE_MODEL" "$DATA_SEED")"
B_SPLITS=(
  "$STAGE_B_DATA/toolcall_rpc_v1_train.jsonl"
  "$STAGE_B_DATA/toolcall_rpc_v1_val.jsonl"
  "$STAGE_B_DATA/toolcall_rpc_v1_test_call.jsonl"
  "$STAGE_B_DATA/toolcall_rpc_v1_test_irrel.jsonl"
  "$STAGE_B_DATA/toolcall_rpc_v1_test_notool.jsonl"
)
if [ -f "$B_DATA_MANIFEST" ]; then
  if [ "$(cat "$B_DATA_MANIFEST")" != "$B_DATA_EXPECTED" ]; then
    echo "[ERROR] Stage-B dataset in $STAGE_B_DATA belongs to different settings. Use a new OUT_ROOT or remove $STAGE_B_DATA." >&2
    exit 1
  fi
fi
if [ ! -f "$B_DATA_MANIFEST" ] || ! check_all_nonempty "${B_SPLITS[@]}"; then
  if [ ! -s "$RAW_GLAIVE" ]; then
    HF_BASE="${HF_ENDPOINT:-https://huggingface.co}"
    HF_BASE="${HF_BASE%/}"
    curl -fL --retry 3 --retry-delay 5 -o "${RAW_GLAIVE}.tmp" \
      "${HF_BASE}/datasets/glaiveai/glaive-function-calling-v2/resolve/main/glaive-function-calling-v2.json"
    mv "${RAW_GLAIVE}.tmp" "$RAW_GLAIVE"
  fi
  "$PYTHON" benchmarks/build_toolcall_rpc_v1.py \
    --raw "$RAW_GLAIVE" \
    --tokenizer "$BASE_MODEL" \
    --out-dir "$STAGE_B_DATA" \
    --n-train 6000 --n-val 300 --n-test-call 600 --n-test-irrel 400 --n-test-notool 400 \
    --max-tok 512 --seed "$DATA_SEED"
  write_manifest_atomic "$B_DATA_MANIFEST" "$B_DATA_EXPECTED"
fi
ln -sf "$(cd data && pwd)/mgsm_zh_test.jsonl" "$STAGE_B_DATA/mgsm_zh_test.jsonl"

run_checked_train() {
  local arm_dir="$1"; local init_model="$2"; local tr_file="$3"; local va_file="$4"; shift 4
  local manifest="$arm_dir/.arm.manifest"
  local expected
  expected="$(printf 'init_model=%s\ntrain=%s\nval=%s\nseed=%s\nargs=%s' "$init_model" "$tr_file" "$va_file" "$SEED" "$*")"

  if [ -f "$manifest" ]; then
    if [ "$(cat "$manifest")" != "$expected" ]; then
      echo "[ERROR] Arm $arm_dir manifest mismatch. Use a clean OUT_ROOT or delete $arm_dir." >&2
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
    --model "$init_model" \
    --train-file "$tr_file" \
    --val-file "$va_file" \
    --out "$arm_dir" \
    --batch-size 16 --max-len 576 --epochs 1.0 --seed "$SEED" "$@"

  if ! has_valid_hf_export "$arm_dir"; then
    echo "[ERROR] Training finished but expected export artifacts are missing in $arm_dir" >&2
    exit 1
  fi
  write_manifest_atomic "$manifest" "$expected"
}

# 4. Stage A: Train SkillA(Pure) (shared start) and SkillA(GhostLoop) (for full 2-stage chain)
run_checked_train "$STAGE_A_ROOT/pure" "$BASE_MODEL" \
  "$STAGE_A_DATA/pure_format_compact_v2_train.jsonl" "$STAGE_A_DATA/pure_format_compact_v2_val.jsonl" \
  --mode pure --backbone-lr 5.0e-6

run_checked_train "$STAGE_A_ROOT/ghostloop" "$BASE_MODEL" \
  "$STAGE_A_DATA/pure_format_compact_v2_train.jsonl" "$STAGE_A_DATA/pure_format_compact_v2_val.jsonl" \
  --mode ghostloop --backbone-lr 5.0e-6

SKILL_A_SHARED="$STAGE_A_ROOT/pure/standard_hf"
SKILL_A_GHOST="$STAGE_A_ROOT/ghostloop/standard_hf"

# 4b. Evaluate BOTH Stage-A starting points on Skill A + Native Math so retention denominators come strictly from THIS run (R11)
for a_start in pure ghostloop; do
  if [ ! -s "$STAGE_A_ROOT/eval_skillA_${a_start}.json" ]; then
    "$VLLM_PYTHON" benchmarks/eval_pure_format_vllm.py --data-dir data --format compact_v2 \
      --models "SkillA_${a_start}=${STAGE_A_ROOT}/${a_start}/standard_hf" \
      --out "$STAGE_A_ROOT/eval_skillA_${a_start}.json"
  fi
  if [ ! -s "$STAGE_A_ROOT/eval_native_math_${a_start}.json" ]; then
    "$VLLM_PYTHON" benchmarks/eval_public_vllm.py --data-dir data \
      --models "SkillA_${a_start}=${STAGE_A_ROOT}/${a_start}/standard_hf" \
      --out "$STAGE_A_ROOT/eval_native_math_${a_start}.json"
  fi
done

# 5. Stage B: Train all 8 continual arms with ZERO replay of Skill A!
run_stage_b() {
  local init_ckpt="$1"; local name="$2"; shift 2
  run_checked_train "$STAGE_B_ROOT/$name" "$init_ckpt" \
    "$STAGE_B_DATA/toolcall_rpc_v1_train.jsonl" "$STAGE_B_DATA/toolcall_rpc_v1_val.jsonl" "$@"
}

run_stage_b "$SKILL_A_SHARED" pure_1.5e6       --mode pure      --backbone-lr 1.5e-6
run_stage_b "$SKILL_A_SHARED" pure_3e6         --mode pure      --backbone-lr 3.0e-6
run_stage_b "$SKILL_A_SHARED" ghostloop_3e6    --mode ghostloop --backbone-lr 3.0e-6
run_stage_b "$SKILL_A_SHARED" pure_5e6         --mode pure      --backbone-lr 5.0e-6
run_stage_b "$SKILL_A_SHARED" adapter_5e6      --mode adapter   --backbone-lr 5.0e-6
run_stage_b "$SKILL_A_SHARED" ghostloop_5e6    --mode ghostloop --backbone-lr 5.0e-6
run_stage_b "$SKILL_A_SHARED" lora_r16_1e4     --mode lora      --lora-r 16 --lora-alpha 32 --backbone-lr 1.0e-4
run_stage_b "$SKILL_A_GHOST"  glA_to_glB_5e6   --mode ghostloop --backbone-lr 5.0e-6

# 6. Evaluate Skill A Survival + Skill B Mastery + Native Math + Non-Math + Mechanistic KL
ARMS=(pure_1.5e6 pure_3e6 ghostloop_3e6 pure_5e6 adapter_5e6 ghostloop_5e6 lora_r16_1e4 glA_to_glB_5e6)
for a in "${ARMS[@]}"; do
  if [ ! -s "$STAGE_B_ROOT/eval_skillA_${a}.json" ]; then
    "$VLLM_PYTHON" benchmarks/eval_pure_format_vllm.py --data-dir data --format compact_v2 \
      --models "${a}=${STAGE_B_ROOT}/${a}/standard_hf" --out "$STAGE_B_ROOT/eval_skillA_${a}.json"
  fi
  if [ ! -s "$STAGE_B_ROOT/eval_skillB_${a}.json" ]; then
    "$VLLM_PYTHON" benchmarks/eval_toolcall_vllm.py --data-dir "$STAGE_B_DATA" \
      --models "${a}=${STAGE_B_ROOT}/${a}/standard_hf" --out "$STAGE_B_ROOT/eval_skillB_${a}.json"
  fi
  if [ ! -s "$STAGE_B_ROOT/eval_native_math_${a}.json" ]; then
    "$VLLM_PYTHON" benchmarks/eval_public_vllm.py --data-dir data \
      --models "${a}=${STAGE_B_ROOT}/${a}/standard_hf" --out "$STAGE_B_ROOT/eval_native_math_${a}.json"
  fi
done

MODEL_ARGS=(
  "SkillA_pure=${SKILL_A_SHARED}"
  "SkillA_ghostloop=${SKILL_A_GHOST}"
)
SHARED_ARGS=()
for a in "${ARMS[@]}"; do
  MODEL_ARGS+=("${a}=${STAGE_B_ROOT}/${a}/standard_hf")
  if [ "$a" != "glA_to_glB_5e6" ]; then
    SHARED_ARGS+=("${a}=${STAGE_B_ROOT}/${a}/standard_hf")
  fi
done

"$PYTHON" benchmarks/eval_nonmath_models.py --models "${MODEL_ARGS[@]}" \
  --out "$STAGE_B_ROOT/eval_nonmath.json"

"$PYTHON" benchmarks/audit_mechanistic_models.py --base-model "$SKILL_A_SHARED" \
  --data-dir data --toolcall-data-dir "$STAGE_B_DATA" --include-toolcall-probes \
  --models "${SHARED_ARGS[@]}" --out "$STAGE_B_ROOT/audit_mechanistic_vs_A.json"

# 7. Aggregate self-contained Stage-A vs Stage-B retention summary purely from THIS run's JSONs (R11)
"$PYTHON" - "$OUT_ROOT" << 'PYEOF'
import json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
sa_root = out_root / 'stageA'
sb_root = out_root / 'stageB'

def first_rec(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))['results'][0]

nm_data = json.loads((sb_root / 'eval_nonmath.json').read_text(encoding='utf-8'))
nm_map = {r['name']: r.get('macro_avg', r.get('overall_acc')) for r in nm_data.get('results', [])}

starts = {}
for k in ('pure', 'ghostloop'):
    sa_fmt = first_rec(sa_root / f'eval_skillA_{k}.json')
    sa_nat = first_rec(sa_root / f'eval_native_math_{k}.json')
    starts[k] = dict(
        gsm8k_json=sa_fmt['gsm8k']['valid_json_pct'],
        gsm8k_strict=sa_fmt['gsm8k']['strict_schema_pct'],
        gsm8k_acc=sa_fmt['gsm8k']['acc_in_json'],
        svamp_strict=sa_fmt['svamp']['strict_schema_pct'],
        svamp_acc=sa_fmt['svamp']['acc_in_json'],
        native_math=sa_nat['macro_avg'],
        nonmath=nm_map.get(f'SkillA_{k}'),
    )

arms = [
    ('pure_1.5e6', 'pure'),
    ('pure_3e6', 'pure'),
    ('ghostloop_3e6', 'pure'),
    ('pure_5e6', 'pure'),
    ('adapter_5e6', 'pure'),
    ('ghostloop_5e6', 'pure'),
    ('lora_r16_1e4', 'pure'),
    ('glA_to_glB_5e6', 'ghostloop'),
]
rows = []
for arm, parent in arms:
    fmt = first_rec(sb_root / f'eval_skillA_{arm}.json')
    tc = first_rec(sb_root / f'eval_skillB_{arm}.json')
    nat = first_rec(sb_root / f'eval_native_math_{arm}.json')
    p_rec = starts[parent]
    g_acc = fmt['gsm8k']['acc_in_json']
    s_acc = fmt['svamp']['acc_in_json']
    rows.append(dict(
        arm=arm,
        parent_stageA=f'SkillA_{parent}',
        skillA_gsm8k_json=fmt['gsm8k']['valid_json_pct'],
        skillA_gsm8k_strict=fmt['gsm8k']['strict_schema_pct'],
        skillA_gsm8k_acc=g_acc,
        skillA_gsm8k_rel_retention_pct=round(100.0 * g_acc / max(1e-6, p_rec['gsm8k_acc']), 2),
        skillA_svamp_strict=fmt['svamp']['strict_schema_pct'],
        skillA_svamp_acc=s_acc,
        skillA_svamp_rel_retention_pct=round(100.0 * s_acc / max(1e-6, p_rec['svamp_acc']), 2),
        skillB_rpc=tc['ring0_call']['valid_rpc_pct'],
        skillB_exact=tc['ring0_call']['exact_call_acc'],
        skillB_multi=tc['ring0_call']['multi_exact_acc'],
        ring2_chat_fp=tc['ring2_notool_chat']['false_rpc_pct'],
        ring25_zh_fp=tc['ring25_zh_chat']['false_rpc_pct'],
        native_math=nat['macro_avg'],
        nonmath=nm_map.get(arm),
    ))

summary = dict(stageA_starts=starts, stageB_arms=rows)
out_json = out_root / 'l4_repro_summary.json'
out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print('\n=== Self-Contained L4 Retention Summary (computed from THIS run) ===')
for r in rows:
    print(
        f"  {r['arm']:16s} (from {r['parent_stageA']:16s}) | "
        f"SkillA GSM8K={r['skillA_gsm8k_acc']:5.2f}% ({r['skillA_gsm8k_rel_retention_pct']:5.1f}% ret) | "
        f"SVAMP={r['skillA_svamp_acc']:5.2f}% | SkillB Exact={r['skillB_exact']:5.1f}% | "
        f"R2/R2.5 FP={r['ring2_chat_fp']:5.1f}%/{r['ring25_zh_fp']:5.1f}% | "
        f"NatM={r['native_math']:5.2f}% NonM={r['nonmath']}"
    )
print(f'[SAVED] {out_json}')
PYEOF

echo "[DONE] End-to-End L4 Continual SFT reproduction finished in $OUT_ROOT"
