"""Build a Zero-Confound Pure Format-Conversion SFT Dataset (On-Policy Content -> Strict Compact JSON v2 / Schema v1).

Methodology:
1. Run the UNTOUCHED base model (`Qwen/Qwen2.5-1.5B-Instruct`) via vLLM (greedy T=0.0, standard 4-shot)
   on `gsm8k_train.jsonl` and `gsm8k_val.jsonl` — ZERO overlap with any test set!
2. DO NOT filter by ground-truth correctness (avoids rejection-sampling / RFT knowledge confound!);
   only drop empty/broken generations so the underlying math capability of the corpus is IDENTICAL
   to the untouched model (`Delta_knowledge == 0`).
3. Deterministically reformat the model's OWN natural-language reasoning into:
   - `compact_v2` (default): minified JSON `{"v":"2.0","n":...,"t":[{"k":1,"x":"..."}],"a":"..."}`
     paired with bare prompt `Question: {question}\\nAnswer:\\n` (no schema leakage; Step-0 val_ce ~ 1.35).
   - `schema_v1` (legacy): pretty-printed nested JSON with explicit schema prompt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_public_suite import EN_FEW_SHOT, extract_pred_str, load_jsonl

COMPACT_PROMPT_TMPL = 'Question: {question}\nAnswer:\n'

SCHEMA_PROMPT_TMPL = (
    'Question: {question}\n'
    'Output ONLY a valid JSON object strictly following schema v1.0 '
    '(exact keys: "schema_version", "reasoning": {{"step_count", "steps": [{{"idx", "thought"}}]}}, "final_answer").\n'
    'JSON:\n'
)

SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+|\n+')


def reformat_to_strict_json(raw_resp: str, fmt: str = 'compact_v2') -> str | None:
    clean = raw_resp.split('\nQuestion:')[0].strip()
    if not clean or len(clean) < 12:
        return None
    pred_ans, _ = extract_pred_str(clean)
    if not pred_ans or len(pred_ans) > 64:
        return None
    # Strip trailing Final Answer line from reasoning body
    body = re.sub(r'Final\s+Answer\s*:.*$', '', clean, flags=re.S | re.I).strip()
    if not body:
        body = clean
    parts = [p.strip() for p in SENT_SPLIT_RE.split(body) if p.strip()]
    if not parts:
        parts = [body]
    # Keep concise, clean steps (merge overflow into last step if >12)
    if len(parts) > 12:
        parts = parts[:11] + [' '.join(parts[11:])]
    if fmt == 'compact_v2':
        obj = {
            'v': '2.0',
            'n': len(parts),
            't': [{'k': i + 1, 'x': s} for i, s in enumerate(parts)],
            'a': pred_ans,
        }
        return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))
    obj = {
        'schema_version': '1.0',
        'reasoning': {
            'step_count': len(parts),
            'steps': [{'idx': i + 1, 'thought': s} for i, s in enumerate(parts)],
        },
        'final_answer': pred_ans,
    }
    return json.dumps(obj, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=str, required=True, help='HuggingFace model ID or local path.')
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--out-prefix', type=Path, required=True)
    ap.add_argument('--format', choices=['compact_v2', 'schema_v1'], default='compact_v2')
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    z = ap.parse_args()

    t0 = time.perf_counter()
    llm = LLM(
        model=z.model,
        dtype='bfloat16',
        gpu_memory_utilization=z.gpu_mem,
        max_model_len=2048,
        enforce_eager=False,
        disable_log_stats=True,
    )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=512,
        stop=['</answer>', '\nQuestion:', '\n\nQuestion:'],
        include_stop_str_in_output=True,
    )
    prompt_tmpl = COMPACT_PROMPT_TMPL if z.format == 'compact_v2' else SCHEMA_PROMPT_TMPL

    for split, fname in [('train', 'gsm8k_train.jsonl'), ('val', 'gsm8k_val.jsonl')]:
        rows = load_jsonl(z.data_dir / fname)
        prompts = [f'{EN_FEW_SHOT}Question: {r["question"]}\nSolution:' for r in rows]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        kept = []
        for r, o in zip(rows, outs):
            txt = o.outputs[0].text
            js = reformat_to_strict_json(txt, fmt=z.format)
            if js is None:
                continue
            kept.append({
                'prompt': prompt_tmpl.format(question=r['question']),
                'solution': js,
                'orig_answer': r['answer'],
            })
        out_path = Path(f'{z.out_prefix}_{split}.jsonl')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in kept) + '\n', encoding='utf-8')
        avg_c = sum(len(x['solution']) for x in kept) / max(1, len(kept))
        print(f'[build_pure_format] {split}: {len(kept)}/{len(rows)} kept ({100*len(kept)/max(1,len(rows)):.1f}%) | avg_json_chars={avg_c:.1f} -> {out_path}', flush=True)

    print(f'[build_pure_format] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
