"""Standard-HF Dual-420 Algorithmic Reasoning Evaluation Suite (GraphPath + ConstraintCSP + Hard Math).

Evaluates ANY standard HuggingFace CausalLM on a Dual-420 synthetic eval JSONL (`--eval-file`, 420q:
easy / hard / extreme, multi-template 0-shot + few-shot) using native KV-cache greedy decoding
(`logits_to_keep=1`, `T=0`, ZERO custom engine!).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ghostloop.scaffolding import _get_text_backbone, load_hf_model, patch_granite_mamba2_einsum

ANS_TAG_RE = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.S)
NUM_RE = re.compile(r'[-+]?(?:\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?%?)')


def parse_number(s: str) -> tuple[Fraction | None, bool]:
    s = s.strip().replace('，', '').replace(',', '').replace('−', '-').replace('％', '%')
    cands = [m.group(0) for m in NUM_RE.finditer(s) if len(m.group(0)) <= 32]
    if not cands:
        return None, False
    tok = cands[-1]
    is_pct = tok.endswith('%')
    if is_pct:
        tok = tok[:-1]
    try:
        if '/' in tok:
            a, b = tok.split('/', 1)
            val = Fraction(a) / Fraction(b)
        else:
            val = Fraction(tok)
        if is_pct:
            val = val / 100
        return val, is_pct
    except Exception:
        return None, False


def score_response(item: dict, resp: str) -> tuple[float, bool]:
    m = ANS_TAG_RE.search(resp)
    if m is None:
        return 0.0, False
    pred = m.group(1).strip()
    gold = str(item['answer']).strip()
    track = item['track']

    if track == 'math':
        gv, gp = parse_number(gold)
        pv, pp = parse_number(pred)
        if gv is None or pv is None:
            return (1.0 if pred == gold else 0.0), True
        if abs(pv - gv) <= Fraction(1, 1000):
            return 1.0, True
        if gp != pp and (abs(pv * 100 - gv) <= Fraction(1, 100) or abs(pv - gv * 100) <= Fraction(1, 100)):
            return 1.0, True
        return 0.0, True

    p_clean = re.sub(r'\s+', '', pred).rstrip('。.,，')
    g_clean = re.sub(r'\s+', '', gold)
    if p_clean == g_clean:
        return 1.0, True
    if g_clean == '条件矛盾' and any(k in p_clean for k in ('条件矛盾', '矛盾', '无解')):
        return 1.0, True
    if g_clean == '不可达' and any(k in p_clean for k in ('不可达', '无法到达', '不能到达')):
        return 1.0, True
    if g_clean.isdigit():
        pv, _ = parse_number(p_clean)
        if pv is not None and pv == Fraction(int(g_clean)):
            return 1.0, True
    return 0.0, True


@torch.inference_mode()
def eval_dual420(model, tok, rows: list[dict], batch_size: int = 140, max_new: int = 256) -> dict:
    tok.padding_side = 'left'
    eos_set = {int(tok.eos_token_id)}
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    if isinstance(im_end, int) and im_end >= 0:
        eos_set.add(im_end)
    stop = StopStringCriteria(tok, ['</answer>', '\n题目：'])

    tot_ok, tot_tag, tot_cap, tot_tok = 0, 0, 0, 0
    by_diff = defaultdict(lambda: [0, 0])
    by_track = defaultdict(lambda: [0, 0])

    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        B = len(chunk)
        enc = tok([r['prompt'] for r in chunk], add_special_tokens=False, return_tensors='pt', padding=True).to('cuda')
        input_ids = enc.input_ids
        attn_mask = enc.attention_mask
        recent = input_ids[:, -24:].clone()
        out_toks: list[list[int]] = [[] for _ in range(B)]
        reason = ['length'] * B
        finished = [False] * B
        active = B

        with torch.autocast('cuda', dtype=torch.bfloat16):
            is_q35 = getattr(model.config, 'model_type', '') == 'qwen3_5'
            if is_q35:
                base = _get_text_backbone(model)
                pos = attn_mask.cumsum(-1).sub(1).masked_fill(attn_mask == 0, 0)
                out = base(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos, use_cache=True)
                past = out.past_key_values
                nxt = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
            else:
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
                if is_q35:
                    pos_nxt = attn_mask.sum(dim=-1, keepdim=True) - 1
                    out = base(input_ids=nxt, attention_mask=attn_mask, position_ids=pos_nxt, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
                else:
                    out = model(input_ids=nxt, attention_mask=attn_mask, past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = out.past_key_values
                    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del past, out

        texts = tok.batch_decode(out_toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for r, txt, g, why in zip(chunk, texts, out_toks, reason):
            ok, has_tag = score_response(r, txt)
            ok_i = int(ok > 0.5)
            tot_ok += ok_i
            tot_tag += int(has_tag)
            tot_cap += int(why == 'length')
            tot_tok += len(g)
            by_diff[r['difficulty']][0] += ok_i
            by_diff[r['difficulty']][1] += 1
            by_track[r['track']][0] += ok_i
            by_track[r['track']][1] += 1

    n = len(rows)
    return dict(
        n=n,
        correct=tot_ok,
        acc=round(100.0 * tot_ok / max(1, n), 2),
        tag_pct=round(100.0 * tot_tag / max(1, n), 1),
        caps=tot_cap,
        avg_tok=round(tot_tok / max(1, n), 1),
        by_difficulty={k: dict(correct=v[0], n=v[1], acc=round(100.0 * v[0] / max(1, v[1]), 2)) for k, v in sorted(by_diff.items())},
        by_track={k: dict(correct=v[0], n=v[1], acc=round(100.0 * v[0] / max(1, v[1]), 2)) for k, v in sorted(by_track.items())},
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--eval-file', type=Path, required=True)
    ap.add_argument('--models', nargs='+', required=True, help='Entries as name=path')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=140)
    ap.add_argument('--max-new', type=int, default=256)
    z = ap.parse_args()

    z.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in z.eval_file.read_text(encoding='utf-8').splitlines() if l.strip()]
    print(f'[eval_dual420] Loaded {len(rows)} rows | B={z.batch_size}', flush=True)

    results = []
    t0 = time.perf_counter()
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        t1 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), padding_side='left')
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = load_hf_model(
            mpath, dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'),
        ).eval().requires_grad_(False).to('cuda')
        patch_granite_mamba2_einsum(model, chunk_size=64)

        r = eval_dual420(model, tok, rows, batch_size=z.batch_size, max_new=z.max_new)
        dt = round(time.perf_counter() - t1, 1)
        results.append(dict(name=name, path=mpath, elapsed_sec=dt) | r)
        bd = r['by_difficulty']
        bt = r['by_track']
        print(
            f'  [{name:22s}] Dual420={r["correct"]:3d}/{r["n"]} ({r["acc"]:5.2f}%) | '
            f'Easy={bd.get("easy",{}).get("acc",0):5.1f}% Hard={bd.get("hard",{}).get("acc",0):5.1f}% '
            f'Ext={bd.get("extreme",{}).get("acc",0):5.1f}% | '
            f'Graph={bt.get("graph",{}).get("acc",0):5.1f}% CSP={bt.get("csp",{}).get("acc",0):5.1f}% Math={bt.get("math",{}).get("acc",0):5.1f}% | '
            f'cap={r["caps"]} tok={r["avg_tok"]} [{dt:.1f}s]',
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    z.out.write_text(json.dumps(dict(total_sec=round(time.perf_counter() - t0, 1), results=results), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n[eval_dual420] ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
