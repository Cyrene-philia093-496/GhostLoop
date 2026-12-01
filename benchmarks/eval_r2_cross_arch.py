"""Cross-Architecture R2-Unified-SFT-v2 Evaluation Suite for Standard HuggingFace CausalLMs.

Evaluates standard zero-overhead CausalLMs using an external benchmark harness directory (`--ext-bench-dir`):
  1. Public `CMATH Test`       (1,098q)
  2. Public `MGSM-zh`          (  250q)
  3. Optional private eval set (if present under `--ext-bench-dir`)
  4. Public Non-Math MC Suite  (4,377q: ARC-C + MMLU-NM + C-Eval-NM)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_nonmath_degradation import build_or_load_nonmath_cache, eval_mc_suite


@torch.inference_mode()
def generate_batch_hf(
    model,
    tok,
    questions: list[str],
    batch_size: int = 128,
    max_new: int = 384,
) -> tuple[list[str], list[int], list[str]]:
    """Fast native HF KV-cache greedy decode (`logits_to_keep=1`, `T=0`, zero custom engine)."""
    tok.padding_side = 'left'
    eos_set = {int(tok.eos_token_id)}
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    if isinstance(im_end, int) and im_end >= 0:
        eos_set.add(im_end)
    stop = StopStringCriteria(tok, ['</answer>', '\n题目：'])

    all_texts: list[str] = []
    all_lens: list[int] = []
    all_reasons: list[str] = []

    for s in range(0, len(questions), batch_size):
        chunk = questions[s:s + batch_size]
        prompts = [f'{FEW_SHOT_PREFIX}题目：{q}\n解答：' for q in chunk]
        enc = tok(prompts, add_special_tokens=False, return_tensors='pt', padding=True).to('cuda')
        B = len(chunk)
        input_ids = enc.input_ids
        attn_mask = enc.attention_mask
        recent = input_ids[:, -32:].clone()
        out_toks: list[list[int]] = [[] for _ in range(B)]
        reason = ['length'] * B
        finished = [False] * B
        active = B

        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for step in range(max_new):
                recent = torch.cat((recent, nxt), dim=1)[:, -32:]
                end_mark = stop(recent, None).tolist()
                t_list = nxt.squeeze(-1).tolist()
                for i in range(B):
                    if finished[i]:
                        continue
                    t = t_list[i]
                    if t in eos_set:
                        reason[i] = 'eos'
                        finished[i] = True
                        active -= 1
                        continue
                    out_toks[i].append(t)
                    if end_mark[i]:
                        reason[i] = 'marker'
                        finished[i] = True
                        active -= 1
                if active == 0 or step + 1 == max_new:
                    break
                attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=attn_mask.dtype, device='cuda')], dim=1)
                out = model(input_ids=nxt, attention_mask=attn_mask, past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del past, out

        texts = tok.batch_decode(out_toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        all_texts.extend(texts)
        all_lens.extend([len(g) for g in out_toks])
        all_reasons.extend(reason)

    return all_texts, all_lens, all_reasons


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ext-bench-dir', type=Path, required=True,
                    help='Directory containing external Chinese math benchmark loaders.')
    ap.add_argument('--models', nargs='+', required=True, help='Entries as name=path')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--max-new', type=int, default=384)
    z = ap.parse_args()

    ext_dir = z.ext_bench_dir
    if str(ext_dir) not in sys.path:
        sys.path.insert(0, str(ext_dir))
    global FEW_SHOT_PREFIX
    from eval_external import FEW_SHOT_PREFIX, load_benchmarks, score_response, summarize_results

    priv_file = ext_dir / 'data' / 'elem_math_private_bench_v2_100.jsonl'
    priv_rows = []
    score_private_item = summarize_priv = None
    if priv_file.exists():
        from eval_private_bench import score_private_item, summarize as summarize_priv
        priv_rows = [
            json.loads(l)
            for l in priv_file.read_text(encoding='utf-8').splitlines()
            if l.strip()
        ]
    z.out.parent.mkdir(parents=True, exist_ok=True)
    benches = load_benchmarks()
    nonmath_data = build_or_load_nonmath_cache(HERE.parent / 'data' / 'nonmath_mc_cache.json')
    print(
        f'[r2_xarch_eval] Loaded CMATH={len(benches["cmath_test"])}, MGSM-zh={len(benches["mgsm_zh"])}, '
        f'Priv-v2={len(priv_rows)}, NonMath={sum(len(v) for v in nonmath_data.values())} | B={z.batch_size}',
        flush=True,
    )

    results = []
    t0 = time.perf_counter()
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        t1 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), padding_side='left')
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            mpath, dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), attn_implementation='sdpa',
        ).eval().requires_grad_(False).to('cuda')

        # 1. Public CMATH Test (1,098q)
        cm_rows = benches['cmath_test']
        cm_txts, cm_lens, cm_why = generate_batch_hf(model, tok, [r['question'] for r in cm_rows], batch_size=z.batch_size, max_new=z.max_new)
        cm_scored = [r | dict(new_tokens=l, stop=w) | score_response(t, r['golden']) for r, t, l, w in zip(cm_rows, cm_txts, cm_lens, cm_why)]
        r_cm = summarize_results('cmath_test', cm_scored)

        # 2. Public MGSM-zh (250q)
        mg_rows = benches['mgsm_zh']
        mg_txts, mg_lens, mg_why = generate_batch_hf(model, tok, [r['question'] for r in mg_rows], batch_size=z.batch_size, max_new=z.max_new)
        mg_scored = [r | dict(new_tokens=l, stop=w) | score_response(t, r['golden']) for r, t, l, w in zip(mg_rows, mg_txts, mg_lens, mg_why)]
        r_mg = summarize_results('mgsm_zh', mg_scored)

        # 3. Optional sealed private set (summary scores ONLY, skipped if not present)
        r_priv = None
        if priv_rows and score_private_item is not None and summarize_priv is not None:
            pr_txts, pr_lens, pr_why = generate_batch_hf(model, tok, [r['question'] for r in priv_rows], batch_size=min(100, len(priv_rows)), max_new=z.max_new)
            pr_scored = [r | dict(new_tokens=l, stop=w) | score_private_item(r, t) for r, t, l, w in zip(priv_rows, pr_txts, pr_lens, pr_why)]
            sm_p = summarize_priv(pr_scored)
            r_priv = dict(
                total=sm_p['total_100_flex'],
                track_a=sm_p['track_a_flex'],
                track_b=sm_p['track_b_exact_flex'],
                g12=sm_p['track_a_by_grade_band']['1-2']['flex'],
                g34=sm_p['track_a_by_grade_band']['3-4']['flex'],
                g56=sm_p['track_a_by_grade_band']['5-6']['flex'],
                caps=sm_p['length_cap'],
                avg_tok=round(sum(pr_lens) / max(1, len(pr_lens)), 1),
            )

        # 4. Non-Math Degradation (4,377q deterministic MC)
        r_nm = eval_mc_suite(model, tok, nonmath_data, batch_size=32, is_q35=False)

        dt = round(time.perf_counter() - t1, 1)
        rec = dict(name=name, path=mpath, elapsed_sec=dt, mgsm_zh=r_mg, cmath_test=r_cm, nonmath=r_nm)
        if r_priv is not None:
            rec['priv_v2'] = r_priv
        results.append(rec)
        priv_s = f'Priv100={r_priv["total"]:2d}/100 | ' if r_priv is not None else ''
        print(
            f'  [{name:22s}] {priv_s}MGSM-zh={r_mg["flex_acc"]:5.2f}% (cap={r_mg["length_cap"]}) | '
            f'CMATH={r_cm["flex_acc"]:5.2f}% (cap={r_cm["length_cap"]}) | NonMath={r_nm["macro_avg"]:5.2f}% '
            f'(ARC={r_nm["arc_c"]["acc"]:5.2f} MMLU={r_nm["mmlu_nonmath"]["acc"]:5.2f} CEval={r_nm["ceval_nonmath"]["acc"]:5.2f}) | {dt:.1f}s',
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    z.out.write_text(json.dumps(dict(total_sec=round(time.perf_counter() - t0, 1), results=results), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[r2_xarch_eval] ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
