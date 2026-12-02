"""Fast vLLM 4-Benchmark Public Math Evaluator (GSM8K, SVAMP, MGSM-zh, MATH-500).

Uses exact 4-shot prompts (`EN_FEW_SHOT` / `ZH_FEW_SHOT`) and `score_item` from
`eval_public_suite.py` with vLLM greedy decoding (T=0.0) for fast OOD math retention checks.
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

from eval_public_suite import EN_FEW_SHOT, ZH_FEW_SHOT, load_jsonl, score_item


def eval_model_vllm(
    mpath: str,
    benches: list[tuple[str, list[dict], str, int, bool]],
    gpu_mem: float = 0.85,
) -> dict:
    t1 = time.perf_counter()
    llm_kw: dict = dict(
        model=mpath,
        dtype='bfloat16',
        gpu_memory_utilization=gpu_mem,
        max_model_len=2048,
        enforce_eager=False,
        disable_log_stats=True,
    )
    cfg_p = Path(mpath) / 'config.json'
    if cfg_p.exists():
        try:
            if json.loads(cfg_p.read_text(encoding='utf-8')).get('model_type') == 'qwen3_5':
                llm_kw['limit_mm_per_prompt'] = {'image': 0, 'video': 0}
                llm_kw['enforce_eager'] = True
        except Exception:
            pass
    llm = LLM(**llm_kw)
    rec: dict = dict(path=mpath)
    for bname, rows, prefix, mnew, is_m5 in benches:
        tb = time.perf_counter()
        prompts = [f'{prefix}Question: {r["question"]}\nSolution:' for r in rows]
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=mnew,
            stop=['</answer>', '\nQuestion:', '\n\nQuestion:'],
            include_stop_str_in_output=True,
        )
        outs = llm.generate(prompts, sp, use_tqdm=False)
        n_ok, n_tag, n_cap, tot_tok = 0, 0, 0, 0
        for r, o in zip(rows, outs):
            comp = o.outputs[0]
            txt = comp.text
            tot_tok += len(comp.token_ids)
            if comp.finish_reason == 'length' and '</answer>' not in txt:
                n_cap += 1
            ok, has_tag = score_item(txt, r['answer'], is_math500=is_m5)
            n_ok += int(ok)
            n_tag += int(has_tag)
        n = len(rows)
        br = dict(
            n=n,
            correct=n_ok,
            acc=round(100.0 * n_ok / max(1, n), 2),
            tag_pct=round(100.0 * n_tag / max(1, n), 1),
            caps=n_cap,
            avg_tok=round(tot_tok / max(1, n), 1),
        )
        rec[bname] = br
        print(
            f'    -> {Path(mpath).parent.name:18s} | {bname:8s}: {br["acc"]:5.2f}% ({br["correct"]}/{br["n"]}, cap={br["caps"]}) [{time.perf_counter()-tb:.1f}s]',
            flush=True,
        )
    rec['elapsed_sec'] = round(time.perf_counter() - t1, 1)
    rec['en_avg'] = round((rec['gsm8k']['acc'] + rec['svamp']['acc'] + rec['math500']['acc']) / 3.0, 2)
    rec['macro_avg'] = round(sum(rec[b]['acc'] for b, *_ in benches) / len(benches), 2)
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
    z = ap.parse_args()

    z.out.parent.mkdir(parents=True, exist_ok=True)
    benches = [
        ('gsm8k', load_jsonl(z.data_dir / 'gsm8k_test.jsonl'), EN_FEW_SHOT, 512, False),
        ('svamp', load_jsonl(z.data_dir / 'svamp_test.jsonl'), EN_FEW_SHOT, 384, False),
        ('mgsm_zh', load_jsonl(z.data_dir / 'mgsm_zh_test.jsonl'), ZH_FEW_SHOT, 512, False),
        ('math500', load_jsonl(z.data_dir / 'math500_test.jsonl'), EN_FEW_SHOT, 768, True),
    ]

    all_res = []
    t0 = time.perf_counter()
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        rec = dict(name=name) | eval_model_vllm(mpath, benches, gpu_mem=z.gpu_mem)
        all_res.append(rec)
        print(
            f'  [{name:22s}] GSM8K={rec["gsm8k"]["acc"]:5.2f}% SVAMP={rec["svamp"]["acc"]:5.2f}% '
            f'MATH500={rec["math500"]["acc"]:5.2f}% (EN={rec["en_avg"]:5.2f}%) | MGSM={rec["mgsm_zh"]["acc"]:5.2f}% || AVG={rec["macro_avg"]:5.2f}%',
            flush=True,
        )

    z.out.write_text(json.dumps(dict(total_sec=round(time.perf_counter() - t0, 1), results=all_res), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[eval_public_vllm] ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
