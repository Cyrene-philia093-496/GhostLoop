"""Fast vLLM Evaluator for Pure Format-Conversion SFT (Strict JSON Schema v1.0 Compliance + In-Format Math Accuracy).

Measures BOTH:
1. Strict JSON Schema v1.0 Compliance (% exact valid JSON + exact schema keys & step_count integrity)
2. In-Format Reasoning Accuracy (scoring `obj["final_answer"]` across GSM8K, SVAMP, MATH-500, MGSM-zh)
   — directly quantifies the "JSON Format Tax" across `Base`, `Pure`, `Adapter`, `TailLoop-v1`.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import torch
from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_pure_format_json import SCHEMA_PROMPT_TMPL
from eval_public_suite import load_jsonl, score_item

COMPACT_PROMPT_TMPL = 'Question: {question}\nAnswer:\n'


def parse_strict_compact_v2(txt: str) -> tuple[bool, bool, str | None]:
    """Return (is_valid_json, is_strict_compact_v2, final_answer_str)."""
    s = txt.strip()
    try:
        obj = json.loads(s)
    except Exception:
        return False, False, None
    if not isinstance(obj, dict):
        return True, False, None
    fa = obj.get('a')
    fa_str = str(fa).strip() if fa is not None else None
    ok_schema = (
        set(obj.keys()) == {'v', 'n', 't', 'a'}
        and str(obj.get('v')) == '2.0'
        and isinstance(obj.get('t'), list)
        and len(obj['t']) >= 1
        and obj.get('n') == len(obj['t'])
        and all(
            isinstance(st, dict)
            and set(st.keys()) == {'k', 'x'}
            and isinstance(st.get('k'), int)
            and isinstance(st.get('x'), str)
            for st in obj['t']
        )
        and isinstance(fa, (str, int, float))
    )
    return True, ok_schema, fa_str


def parse_strict_schema_v1(txt: str) -> tuple[bool, bool, str | None]:
    """Return (is_valid_json, is_strict_schema_v1, final_answer_str)."""
    s = txt.strip()
    try:
        obj = json.loads(s)
    except Exception:
        return False, False, None
    if not isinstance(obj, dict):
        return True, False, None
    fa = obj.get('final_answer')
    fa_str = str(fa).strip() if fa is not None else None
    ok_schema = (
        set(obj.keys()) == {'schema_version', 'reasoning', 'final_answer'}
        and str(obj.get('schema_version')) == '1.0'
        and isinstance(obj.get('reasoning'), dict)
        and set(obj['reasoning'].keys()) == {'step_count', 'steps'}
        and isinstance(obj['reasoning'].get('steps'), list)
        and len(obj['reasoning']['steps']) >= 1
        and obj['reasoning'].get('step_count') == len(obj['reasoning']['steps'])
        and all(
            isinstance(st, dict)
            and set(st.keys()) == {'idx', 'thought'}
            and isinstance(st.get('idx'), int)
            and isinstance(st.get('thought'), str)
            for st in obj['reasoning']['steps']
        )
        and isinstance(fa, (str, int, float))
    )
    return True, ok_schema, fa_str


def eval_model_vllm(
    mpath: str,
    benches: list[tuple[str, list[dict], int, bool]],
    gpu_mem: float = 0.85,
    fmt: str = 'compact_v2',
) -> dict:
    t1 = time.perf_counter()
    llm = LLM(
        model=mpath,
        dtype='bfloat16',
        gpu_memory_utilization=gpu_mem,
        max_model_len=2048,
        enforce_eager=False,
        disable_log_stats=True,
    )
    prompt_tmpl = COMPACT_PROMPT_TMPL if fmt == 'compact_v2' else SCHEMA_PROMPT_TMPL
    parser_fn = parse_strict_compact_v2 if fmt == 'compact_v2' else parse_strict_schema_v1
    rec: dict = dict(path=mpath)
    for bname, rows, mnew, is_m5 in benches:
        tb = time.perf_counter()
        prompts = [prompt_tmpl.format(question=r['question']) for r in rows]
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=mnew,
            stop=['\nQuestion:', '\n\nQuestion:'],
        )
        outs = llm.generate(prompts, sp, use_tqdm=False)
        n_json, n_schema, n_ok_json, n_ok_strict, n_ok_any, n_cap, tot_tok = 0, 0, 0, 0, 0, 0, 0
        for r, o in zip(rows, outs):
            comp = o.outputs[0]
            txt = comp.text
            tot_tok += len(comp.token_ids)
            if comp.finish_reason == 'length':
                n_cap += 1
            is_js, is_sc, fa = parser_fn(txt)
            n_json += int(is_js)
            n_schema += int(is_sc)
            if is_js and fa is not None:
                ok_f, _ = score_item(f'<answer>{fa}</answer>', r['answer'], is_math500=is_m5)
                n_ok_json += int(ok_f)
                if is_sc:
                    n_ok_strict += int(ok_f)
                n_ok_any += int(ok_f)
            else:
                ok_raw, _ = score_item(txt, r['answer'], is_math500=is_m5)
                n_ok_any += int(ok_raw)
        n = len(rows)
        br = dict(
            n=n,
            valid_json_pct=round(100.0 * n_json / max(1, n), 2),
            strict_schema_pct=round(100.0 * n_schema / max(1, n), 2),
            acc_in_json=round(100.0 * n_ok_json / max(1, n), 2),
            acc_strict_schema=round(100.0 * n_ok_strict / max(1, n), 2),
            acc_any=round(100.0 * n_ok_any / max(1, n), 2),
            caps=n_cap,
            avg_tok=round(tot_tok / max(1, n), 1),
        )
        rec[bname] = br
        print(
            f'    -> {Path(mpath).parent.name:16s} | {bname:8s}: json={br["valid_json_pct"]:5.1f}% schema={br["strict_schema_pct"]:5.1f}% '
            f'| acc(json)={br["acc_in_json"]:5.2f}% acc(strict)={br["acc_strict_schema"]:5.2f}% cap={br["caps"]} [{time.perf_counter()-tb:.1f}s]',
            flush=True,
        )
    rec['elapsed_sec'] = round(time.perf_counter() - t1, 1)
    rec['avg_valid_json'] = round(sum(rec[b]['valid_json_pct'] for b, *_ in benches) / len(benches), 2)
    rec['avg_strict_schema'] = round(sum(rec[b]['strict_schema_pct'] for b, *_ in benches) / len(benches), 2)
    rec['avg_acc_in_json'] = round(sum(rec[b]['acc_in_json'] for b, *_ in benches) / len(benches), 2)
    rec['avg_acc_strict'] = round(sum(rec[b]['acc_strict_schema'] for b, *_ in benches) / len(benches), 2)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--models', nargs='+', required=True, help='Entries as name=path')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--format', choices=['compact_v2', 'schema_v1'], default='compact_v2')
    z = ap.parse_args()

    z.out.parent.mkdir(parents=True, exist_ok=True)
    benches = [
        ('gsm8k', load_jsonl(z.data_dir / 'gsm8k_test.jsonl'), 768, False),
        ('svamp', load_jsonl(z.data_dir / 'svamp_test.jsonl'), 512, False),
        ('mgsm_zh', load_jsonl(z.data_dir / 'mgsm_zh_test.jsonl'), 768, False),
        ('math500', load_jsonl(z.data_dir / 'math500_test.jsonl'), 1024, True),
    ]

    all_res = []
    t0 = time.perf_counter()
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        rec = dict(name=name) | eval_model_vllm(mpath, benches, gpu_mem=z.gpu_mem, fmt=z.format)
        all_res.append(rec)
        print(
            f'  [{name:20s}] JSON={rec["avg_valid_json"]:5.1f}% Schema={rec["avg_strict_schema"]:5.1f}% | '
            f'InJSON: G={rec["gsm8k"]["acc_in_json"]:5.2f}% S={rec["svamp"]["acc_in_json"]:5.2f}% '
            f'M5={rec["math500"]["acc_in_json"]:5.2f}% Zh={rec["mgsm_zh"]["acc_in_json"]:5.2f}% || AVG={rec["avg_acc_in_json"]:5.2f}%',
            flush=True,
        )

    z.out.write_text(json.dumps(dict(total_sec=round(time.perf_counter() - t0, 1), results=all_res), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[eval_pure_format_vllm] ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
