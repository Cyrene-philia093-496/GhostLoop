"""General-Purpose Non-Math Retention Evaluator (ARC-Challenge + MMLU-NonMath + C-Eval-NonMath, 4,377q).

Supports arbitrary `--models name=path ...` including Qwen2/Qwen3/Llama AND Granite-4.0-H Mamba-2.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.eval_nonmath_degradation import build_or_load_nonmath_cache, eval_mc_suite
from ghostloop.scaffolding import load_hf_model, patch_granite_mamba2_einsum


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', nargs='+', required=True, help='Entries as name=path')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=32)
    z = ap.parse_args()

    z.out.parent.mkdir(parents=True, exist_ok=True)
    cache_path = ROOT / 'data' / 'nonmath_mc_cache.json'
    data = build_or_load_nonmath_cache(cache_path)
    t0 = time.perf_counter()

    results = []
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), padding_side='left')
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = load_hf_model(
            mpath, dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'),
        ).eval().requires_grad_(False).to('cuda')
        patch_granite_mamba2_einsum(model, chunk_size=64)
        is_q35 = getattr(model.config, 'model_type', '') == 'qwen3_5'
        r = eval_mc_suite(model, tok, data, batch_size=z.batch_size, is_q35=is_q35)
        results.append(dict(name=name, path=mpath) | r)
        print(
            f'  [{name:22s}] ARC-C={r["arc_c"]["acc"]:5.2f}% | MMLU-NM={r["mmlu_nonmath"]["acc"]:5.2f}% '
            f'| C-Eval-NM={r["ceval_nonmath"]["acc"]:5.2f}% || AVG={r["macro_avg"]:5.2f}%',
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    payload = dict(
        elapsed_sec=round(time.perf_counter() - t0, 1),
        counts={k: len(v) for k, v in data.items()},
        results=results,
    )
    z.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[eval_nonmath_models] ALL DONE in {payload["elapsed_sec"]}s! Saved {z.out}', flush=True)
    sys.exit(0)


if __name__ == '__main__':
    main()
