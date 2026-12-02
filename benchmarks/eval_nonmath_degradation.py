"""Non-Math Catastrophic Forgetting / Alignment Tax Benchmark Suite (ARC-Challenge + MMLU Non-Math + C-Eval Non-Math).

100% deterministic single-forward-pass log-probability MC evaluation (`A/B/C/D`, zero generation noise!).
Provides reusable `build_or_load_nonmath_cache` and `eval_mc_suite` helpers used by `eval_nonmath_models.py`
and `audit_mechanistic_models.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent.parent

MMLU_SUBJECTS = [
    'high_school_biology',
    'high_school_world_history',
    'high_school_psychology',
    'high_school_geography',
    'high_school_government_and_politics',
    'high_school_microeconomics',
    'computer_security',
    'philosophy',
    'sociology',
    'world_religions',
    'conceptual_physics',
    'professional_medicine',
]

CEVAL_SUBJECTS = [
    'chinese_language_and_literature',
    'middle_school_history',
    'middle_school_geography',
    'middle_school_biology',
    'high_school_politics',
    'computer_network',
    'operating_system',
    'law',
    'modern_chinese_history',
    'basic_medicine',
]

LETTERS = ['A', 'B', 'C', 'D']


def build_or_load_nonmath_cache(cache_path: Path) -> dict[str, list[dict]]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding='utf-8'))

    from datasets import load_dataset

    data: dict[str, list[dict]] = {'arc_c': [], 'mmlu_nonmath': [], 'ceval_nonmath': []}

    # 1. ARC-Challenge (test, 1,172q, filter to 4-option A/B/C/D or 1/2/3/4 mapped to A/B/C/D)
    print('[nonmath] Loading allenai/ai2_arc (ARC-Challenge test)...', flush=True)
    ds_arc = load_dataset('allenai/ai2_arc', 'ARC-Challenge', split='test')
    key_map = {'1': 'A', '2': 'B', '3': 'C', '4': 'D', 'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D'}
    for r in ds_arc:
        labels = [key_map.get(str(x), str(x)) for x in r['choices']['label']]
        texts = r['choices']['text']
        ans = key_map.get(str(r['answerKey']), str(r['answerKey']))
        if len(texts) != 4 or ans not in LETTERS:
            continue
        opts = '\n'.join(f'{L}. {t}' for L, t in zip(LETTERS, texts))
        prompt = f'Question: {r["question"].strip()}\n{opts}\nAnswer:'
        data['arc_c'].append(dict(prompt=prompt, answer=LETTERS.index(ans)))

    # 2. MMLU Non-Math (12 diverse non-math subjects)
    print(f'[nonmath] Loading cais/mmlu ({len(MMLU_SUBJECTS)} non-math subjects)...', flush=True)
    for subj in MMLU_SUBJECTS:
        ds_m = load_dataset('cais/mmlu', subj, split='test')
        for r in ds_m:
            opts = '\n'.join(f'{L}. {t}' for L, t in zip(LETTERS, r['choices']))
            prompt = f'Question: {r["question"].strip()}\n{opts}\nAnswer:'
            data['mmlu_nonmath'].append(dict(prompt=prompt, answer=int(r['answer']), subject=subj))

    # 3. C-Eval Non-Math (10 diverse Chinese non-math subjects, val split)
    print(f'[nonmath] Loading ceval/ceval-exam ({len(CEVAL_SUBJECTS)} non-math Chinese subjects)...', flush=True)
    for subj in CEVAL_SUBJECTS:
        try:
            # Parquet revision avoids legacy dataset scripts (compatible with datasets>=4.0, no remote code execution)
            ds_c = load_dataset('ceval/ceval-exam', subj, split='val', revision='refs/convert/parquet')
        except Exception as exc:
            raise RuntimeError(
                f'Failed to load Parquet revision of ceval/ceval-exam ({subj}): {exc}. '
                f'Check network / HF_ENDPOINT or pre-populate {cache_path} for offline runs.'
            ) from exc
        for r in ds_c:
            ans = str(r['answer']).strip().upper()
            if ans not in LETTERS:
                continue
            opts = '\n'.join(f'{L}. {str(r[L]).strip()}' for L in LETTERS)
            prompt = f'题目：{str(r["question"]).strip()}\n{opts}\n答案：'
            data['ceval_nonmath'].append(dict(prompt=prompt, answer=LETTERS.index(ans), subject=subj))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    print(
        f'[nonmath] Cached ARC-C={len(data["arc_c"])}, MMLU-NonMath={len(data["mmlu_nonmath"])}, '
        f'C-Eval-NonMath={len(data["ceval_nonmath"])}',
        flush=True,
    )
    return data


@torch.inference_mode()
def eval_mc_suite(model, tok, data: dict[str, list[dict]], batch_size: int = 32, is_q35: bool = False) -> dict:
    tok.padding_side = 'left'
    # Pre-resolve token IDs for both " A" and "A" (English vs Chinese prompt boundary)
    en_ids = [tok.encode(' ' + L, add_special_tokens=False)[-1] for L in LETTERS]
    zh_ids = [tok.encode(L, add_special_tokens=False)[-1] for L in LETTERS]
    en_t = torch.tensor(en_ids, dtype=torch.long, device='cuda')
    zh_t = torch.tensor(zh_ids, dtype=torch.long, device='cuda')

    res = {}
    for bname, rows in data.items():
        choice_t = zh_t if bname == 'ceval_nonmath' else en_t
        ok = 0
        for s in range(0, len(rows), batch_size):
            chunk = rows[s:s + batch_size]
            prompts = [r['prompt'] for r in chunk]
            enc = tok(prompts, add_special_tokens=False, return_tensors='pt', padding=True, truncation=True, max_length=512).to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if is_q35:
                    base = model.model.language_model if hasattr(model.model, 'language_model') else model.model
                    pos = enc.attention_mask.cumsum(-1).sub(1).masked_fill(enc.attention_mask == 0, 0)
                    out = base(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos, use_cache=False)
                    last_lg = model.lm_head(out.last_hidden_state[:, -1, :])
                else:
                    out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, use_cache=False, logits_to_keep=1)
                    last_lg = out.logits[:, -1, :]
            scores = last_lg.index_select(-1, choice_t)  # [B, 4]
            preds = scores.argmax(dim=-1).cpu().tolist()
            for p, r in zip(preds, chunk):
                ok += int(p == r['answer'])
        res[bname] = dict(n=len(rows), correct=ok, acc=round(100.0 * ok / max(1, len(rows)), 2))
    res['macro_avg'] = round(sum(res[k]['acc'] for k in data) / len(data), 2)
    return res


def mean_std(xs: list[float]) -> list[float]:
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / max(1, len(xs) - 1))
    return [round(mu, 2), round(sd, 2)]


def main() -> None:
    ap = argparse.ArgumentParser(description='Pre-build the deterministic 4,377q non-math MC benchmark cache.')
    ap.add_argument('--cache-path', type=Path, default=HERE / 'data' / 'nonmath_mc_cache.json')
    z = ap.parse_args()
    data = build_or_load_nonmath_cache(z.cache_path)
    print(
        f'[nonmath] Cache ready at {z.cache_path}: '
        + ', '.join(f'{k}={len(v)}' for k, v in data.items())
        + '. Use `benchmarks/eval_nonmath_models.py --models name=path ...` to evaluate checkpoints.',
        flush=True,
    )


if __name__ == '__main__':
    main()
