"""Fast vLLM 0-Shot Long-CoT `<think>...</think>` 4-Benchmark Public Math Suite.

Demonstrates GhostLoop's 100% standard-HF native vLLM deployment (zero custom inference ops!)
while evaluating MATH-500 (1536), GSM8K (1024), SVAMP (768), and MGSM-zh (1024) ~30x faster
than eager HF decoding. Uses strict greedy decoding (T=0.0) and identical scoring to `eval_think_suite.py`.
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

from eval_public_suite import load_jsonl, score_item


def eval_model_vllm(
    mpath: str,
    benches: list[tuple[str, list[dict], int, bool]],
    gpu_mem: float = 0.85,
) -> dict:
    t1 = time.perf_counter()
    llm = LLM(
        model=mpath,
        dtype='bfloat16',
        gpu_memory_utilization=gpu_mem,
        max_model_len=2560,
        enforce_eager=False,
        disable_log_stats=True,
    )
    rec: dict = dict(path=mpath)
    parts = []
    for bname, rows, mnew, is_m5 in benches:
        tb = time.perf_counter()
        prompts = [f'Question: {r["question"]}\nSolution:\n' for r in rows]
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=mnew,
            stop=['</answer>', '\nQuestion:'],
            include_stop_str_in_output=True,
        )
        outs = llm.generate(prompts, sp, use_tqdm=False)
        n_ok, n_tag, n_think, n_cap, tot_tok = 0, 0, 0, 0, 0
        for r, o in zip(rows, outs):
            comp = o.outputs[0]
            txt = comp.text
            g_len = len(comp.token_ids)
            tot_tok += g_len
            if '</think>' in txt:
                n_think += 1
            if comp.finish_reason == 'length' and '</answer>' not in txt:
                n_cap += 1
            after_think = txt.split('</think>')[-1] if '</think>' in txt else txt
            ok, has_tag = score_item(after_think, r['answer'], is_math500=is_m5)
            n_ok += int(ok)
            n_tag += int(has_tag)
        n = len(rows)
        br = dict(
            n=n,
            correct=n_ok,
            acc=round(100.0 * n_ok / max(1, n), 2),
            tag_pct=round(100.0 * n_tag / max(1, n), 1),
            think_closed_pct=round(100.0 * n_think / max(1, n), 1),
            caps=n_cap,
            avg_tok=round(tot_tok / max(1, n), 1),
        )
        rec[bname] = br
        parts.append(f'{bname}={br["acc"]:5.2f}%')
        print(
            f'    -> {Path(mpath).parent.name:18s} | {bname:8s}: {br["acc"]:5.2f}% ({br["correct"]}/{br["n"]}, '
            f'think={br["think_closed_pct"]}%, cap={br["caps"]}, tok={br["avg_tok"]}) [{time.perf_counter()-tb:.1f}s]',
            flush=True,
        )
    rec['elapsed_sec'] = round(time.perf_counter() - t1, 1)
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
        ('math500', load_jsonl(z.data_dir / 'math500_test.jsonl'), 1536, True),
        ('gsm8k', load_jsonl(z.data_dir / 'gsm8k_test.jsonl'), 1024, False),
        ('svamp', load_jsonl(z.data_dir / 'svamp_test.jsonl'), 768, False),
        ('mgsm_zh', load_jsonl(z.data_dir / 'mgsm_zh_test.jsonl'), 1024, False),
    ]

    all_res = []
    t0 = time.perf_counter()
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        rec = dict(name=name) | eval_model_vllm(mpath, benches, gpu_mem=z.gpu_mem)
        all_res.append(rec)
        parts = [f'{b}={rec[b]["acc"]:5.2f}%' for b, *_ in benches]
        print(f'  [{name:22s}] ' + ' | '.join(parts) + f' || AVG={rec["macro_avg"]:5.2f}% | {rec["elapsed_sec"]:.1f}s', flush=True)

    z.out.write_text(json.dumps(dict(total_sec=round(time.perf_counter() - t0, 1), results=all_res), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[eval_think_vllm] ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
