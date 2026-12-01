"""0-Shot Long-CoT `<think>...</think>` 4-Benchmark Public Math Evaluation Suite (Standard Native HF!).

Evaluates standard zero-overhead HuggingFace CausalLMs trained on `<think>...</think>` traces across:
  1. MATH-500 (  500q, max_new=1024) — Primary competition-math target!
  2. GSM8K    (1,319q, max_new=768)  — Grade-school multi-step word problems
  3. SVAMP    (1,000q, max_new=512)  — Adversarial anti-shortcut word problems
  4. MGSM-zh  (  250q, max_new=768)  — Cross-lingual Chinese math transfer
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

from eval_public_suite import load_jsonl, score_item


@torch.inference_mode()
def eval_one_think_bench(
    model,
    tok,
    rows: list[dict],
    batch_size: int = 128,
    max_new: int = 1536,
    is_math500: bool = False,
) -> dict:
    tok.padding_side = 'left'
    eos_set = {int(tok.eos_token_id)}
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    if isinstance(im_end, int) and im_end >= 0:
        eos_set.add(im_end)
    stop = StopStringCriteria(tok, ['</answer>', '\nQuestion:'])

    n_ok, n_tag, n_think, n_cap, tot_tok = 0, 0, 0, 0, 0
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        prompts = [f'Question: {r["question"]}\nSolution:\n' for r in chunk]
        enc = tok(prompts, add_special_tokens=False, return_tensors='pt', padding=True).to('cuda')
        B = len(chunk)
        input_ids = enc.input_ids
        attn_mask = enc.attention_mask
        recent = input_ids[:, -24:].clone()
        out_toks: list[list[int]] = [[] for _ in range(B)]
        reason = ['length'] * B
        finished = [False] * B
        active = B

        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for step in range(max_new):
                recent = torch.cat((recent, nxt), dim=1)[:, -24:]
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

        txts = tok.batch_decode(out_toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for r, txt, g, why in zip(chunk, txts, out_toks, reason):
            tot_tok += len(g)
            if '</think>' in txt:
                n_think += 1
            if why == 'length' and '</answer>' not in txt:
                n_cap += 1
            after_think = txt.split('</think>')[-1] if '</think>' in txt else txt
            ok, has_tag = score_item(after_think, r['answer'], is_math500=is_math500)
            n_ok += int(ok)
            n_tag += int(has_tag)

    n = len(rows)
    return dict(
        n=n,
        correct=n_ok,
        acc=round(100.0 * n_ok / max(1, n), 2),
        tag_pct=round(100.0 * n_tag / max(1, n), 1),
        think_closed_pct=round(100.0 * n_think / max(1, n), 1),
        caps=n_cap,
        avg_tok=round(tot_tok / max(1, n), 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--models', nargs='+', required=True, help='Entries as name=path')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=128)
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
        t1 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), padding_side='left')
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            mpath, dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), attn_implementation='sdpa',
        ).eval().requires_grad_(False).to('cuda')

        rec = dict(name=name, path=mpath)
        parts = []
        for bname, rows, mnew, is_m5 in benches:
            tb = time.perf_counter()
            r = eval_one_think_bench(model, tok, rows, batch_size=z.batch_size, max_new=mnew, is_math500=is_m5)
            rec[bname] = r
            parts.append(f'{bname}={r["acc"]:5.2f}%')
            print(
                f'    -> {name} | {bname:8s}: {r["acc"]:5.2f}% ({r["correct"]}/{r["n"]}, '
                f'think={r["think_closed_pct"]}%, cap={r["caps"]}, tok={r["avg_tok"]}) [{time.perf_counter()-tb:.1f}s]',
                flush=True,
            )
        rec['elapsed_sec'] = round(time.perf_counter() - t1, 1)
        rec['macro_avg'] = round(sum(rec[b]['acc'] for b, *_ in benches) / len(benches), 2)
        all_res.append(rec)
        print(f'  [{name:22s}] ' + ' | '.join(parts) + f' || AVG={rec["macro_avg"]:5.2f}% | {rec["elapsed_sec"]:.1f}s', flush=True)
        del model
        torch.cuda.empty_cache()

    z.out.write_text(json.dumps(dict(total_sec=round(time.perf_counter() - t0, 1), results=all_res), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[eval_think] ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
