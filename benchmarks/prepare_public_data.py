"""Download Qwen/Qwen2.5-1.5B + 100% Public Math Benchmarks (GSM8K, SVAMP, MATH-500, MGSM-zh) via HF Mirror.

Prepares clean local JSONL files under `data/`:
- `gsm8k_train.jsonl` (7,173 train) + `gsm8k_val.jsonl` (300 val, deterministic split from official train)
- `gsm8k_test.jsonl` (1,319 official test)
- `svamp_test.jsonl` (1,000 official SVAMP test/full)
- `math500_test.jsonl` (500 official HuggingFaceH4/MATH-500)
- `mgsm_zh_test.jsonl` (250 official Google MGSM-zh, copied from verified local file or downloaded)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re


def extract_gsm8k_answer(ans_str: str) -> str:
    if '####' in ans_str:
        return ans_str.split('####')[-1].strip().replace(',', '')
    return ans_str.strip().replace(',', '')


def format_gsm8k_solution(ans_str: str) -> str:
    # Clean <<calc>> calculator annotations while keeping the exact reasoning steps + final answer tag
    body = ans_str.split('####')[0].strip() if '####' in ans_str else ans_str.strip()
    body = re.sub(r'<<[^<>]*>>', '', body)
    gold = extract_gsm8k_answer(ans_str)
    return f'{body}\nFinal Answer: <answer>{gold}</answer>'


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-id', type=str, default='Qwen/Qwen2.5-1.5B-Instruct')
    ap.add_argument('--out-root', type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--mgsm-tsv', type=Path, default=None,
                    help='Optional local mgsm_zh.tsv (if omitted, downloads juletxara/mgsm zh test from HF Hub).')
    ap.add_argument('--skip-model', action='store_true', help='Only prepare public datasets without downloading base model.')
    ap.add_argument('--seed', type=int, default=42)
    z = ap.parse_args()

    from huggingface_hub import snapshot_download
    from datasets import load_dataset

    models_dir = z.out_root / 'models' / z.model_id.replace('/', '--')
    data_dir = z.out_root / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    if not z.skip_model:
        print(f'[1/5] Downloading model {z.model_id} -> {models_dir} ...', flush=True)
        snapshot_download(
            repo_id=z.model_id,
            local_dir=str(models_dir),
            ignore_patterns=['*.msgpack', '*.h5', 'original/*'],
        )
        print(f'  Model ready: {models_dir}', flush=True)

    print('[2/5] Preparing openai/gsm8k (train / val / test)...', flush=True)
    ds_gsm = load_dataset('openai/gsm8k', 'main')
    all_tr = []
    for i, r in enumerate(ds_gsm['train']):
        all_tr.append(dict(
            id=f'gsm8k-tr-{i:04d}',
            question=r['question'].strip(),
            prompt=f'Question: {r["question"].strip()}\nSolution:',
            solution=format_gsm8k_solution(r['answer']),
            answer=extract_gsm8k_answer(r['answer']),
        ))
    rng = random.Random(z.seed)
    idx = list(range(len(all_tr)))
    rng.shuffle(idx)
    val_rows = [all_tr[i] for i in idx[:300]]
    tr_rows = [all_tr[i] for i in idx[300:]]
    test_rows = [
        dict(
            id=f'gsm8k-te-{i:04d}',
            question=r['question'].strip(),
            answer=extract_gsm8k_answer(r['answer']),
        )
        for i, r in enumerate(ds_gsm['test'])
    ]
    if len(tr_rows) != 7173 or len(val_rows) != 300 or len(test_rows) != 1319:
        raise RuntimeError(
            f'Unexpected GSM8K split counts: train={len(tr_rows)} (expected 7173), '
            f'val={len(val_rows)} (expected 300), test={len(test_rows)} (expected 1319)'
        )
    write_jsonl(data_dir / 'gsm8k_train.jsonl', tr_rows)
    write_jsonl(data_dir / 'gsm8k_val.jsonl', val_rows)
    write_jsonl(data_dir / 'gsm8k_test.jsonl', test_rows)
    print(f'  GSM8K: train={len(tr_rows)}, val={len(val_rows)}, test={len(test_rows)}', flush=True)

    print('[3/5] Preparing ChilleD/SVAMP...', flush=True)
    try:
        ds_sv = load_dataset('ChilleD/SVAMP', revision='refs/convert/parquet')
    except Exception as e_pq:
        print(f'  [fallback] SVAMP Parquet revision unavailable ({e_pq}); trying default loader...', flush=True)
        ds_sv = load_dataset('ChilleD/SVAMP')
    sv_rows = []
    for sp in ('train', 'test'):
        if sp not in ds_sv:
            continue
        for i, r in enumerate(ds_sv[sp]):
            q = r.get('question_concat') or (str(r.get('Body', '')).strip() + ' ' + str(r.get('Question', '')).strip()).strip()
            a = str(r['Answer']).strip()
            # Normalize e.g. '12.0' -> '12'
            if a.endswith('.0'):
                a = a[:-2]
            sv_rows.append(dict(id=f'svamp-{sp}-{i:04d}', split=sp, question=q, answer=a))
    if len(sv_rows) != 1000:
        raise RuntimeError(f'Expected exactly 1,000 SVAMP rows (train+test), got {len(sv_rows)} from splits {list(ds_sv.keys())}')
    write_jsonl(data_dir / 'svamp_test.jsonl', sv_rows)
    print(f'  SVAMP: total={len(sv_rows)} (splits={list(ds_sv.keys())})', flush=True)

    print('[4/5] Preparing HuggingFaceH4/MATH-500...', flush=True)
    ds_m5 = load_dataset('HuggingFaceH4/MATH-500', split='test')
    m5_rows = [
        dict(
            id=f'math500-{i:03d}',
            question=r['problem'].strip(),
            answer=str(r['answer']).strip(),
            level=int(r.get('level', 0)),
            subject=str(r.get('subject', '')),
        )
        for i, r in enumerate(ds_m5)
    ]
    if len(m5_rows) != 500:
        raise RuntimeError(f'Expected exactly 500 MATH-500 rows, got {len(m5_rows)}')
    write_jsonl(data_dir / 'math500_test.jsonl', m5_rows)
    print(f'  MATH-500: total={len(m5_rows)}', flush=True)

    print('[5/5] Preparing MGSM-zh (250q cross-lingual test)...', flush=True)
    mg_rows = []
    raw_tsv = None
    mgsm_source = ''
    if z.mgsm_tsv is not None and z.mgsm_tsv.exists():
        raw_tsv = z.mgsm_tsv.read_text(encoding='utf-8')
        mgsm_source = f'local file {z.mgsm_tsv}'
    else:
        import urllib.request
        hf_base = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
        gh_url = 'https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_zh.tsv'
        pq_url = f'{hf_base}/datasets/juletxara/mgsm/resolve/refs%2Fconvert%2Fparquet/zh/test/0000.parquet'
        # Source 1: Official Google Research MGSM TSV on GitHub
        try:
            with urllib.request.urlopen(gh_url, timeout=30) as resp:
                raw_tsv = resp.read().decode('utf-8')
                mgsm_source = gh_url
        except Exception as e_gh:
            print(f'  [fallback] Official GitHub MGSM TSV unavailable ({e_gh}); trying HF Parquet...', flush=True)
            # Source 2: HuggingFace auto-converted Parquet (works on datasets 2.x, 3.x, and 4.x; respects HF_ENDPOINT)
            try:
                ds_mg = load_dataset('parquet', data_files={'test': pq_url}, split='test')
                for i, r in enumerate(ds_mg, 1):
                    ans_val = r.get('answer_number', r.get('answer', ''))
                    mg_rows.append(dict(id=f'mgsm-zh-{i:03d}', question=str(r['question']).strip(), answer=str(ans_val).strip()))
                mgsm_source = pq_url
            except Exception as e_pq:
                print(f'  [fallback] HF Parquet unavailable ({e_pq}); trying datasets loader...', flush=True)
                ds_mg = load_dataset('juletxara/mgsm', 'zh', split='test')
                for i, r in enumerate(ds_mg, 1):
                    mg_rows.append(dict(id=f'mgsm-zh-{i:03d}', question=str(r['question']).strip(), answer=str(r['answer_number']).strip()))
                mgsm_source = 'datasets:juletxara/mgsm(zh/test)'
    if raw_tsv is not None:
        for i, line in enumerate(raw_tsv.splitlines(), 1):
            if not line.strip():
                continue
            q, a = line.split('\t', 1)
            mg_rows.append(dict(id=f'mgsm-zh-{i:03d}', question=q.strip(), answer=a.strip()))
    if len(mg_rows) != 250:
        raise RuntimeError(f'Expected exactly 250 MGSM-zh rows from {mgsm_source}, got {len(mg_rows)}')
    write_jsonl(data_dir / 'mgsm_zh_test.jsonl', mg_rows)
    print(f'  MGSM-zh: total={len(mg_rows)} (source={mgsm_source})', flush=True)
    print('[DONE] All public model & datasets ready!', flush=True)


if __name__ == '__main__':
    main()
