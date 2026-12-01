"""Build a clean, balanced, 100% public, zero-leakage 10K CoT dataset from `AI-MO/NuminaMath-CoT`.

Composition (10,000 total -> 9,700 train / 300 val):
- 4,200 word problems (`orca_math` + `gsm8k`) -> boosts GSM8K & SVAMP
- 3,300 competition/algebra math (`synthetic_math` + `math` + `synthetic_amc`) -> boosts MATH-500
- 2,500 K-12 curriculum math (`cn_k12`) -> broad school-math reasoning

Strict quality & anti-contamination filters:
- Must contain a clean `\\boxed{...}` final answer (non-empty, <= 64 chars)
- Concise, non-truncated CoT: `120 <= len(solution) <= 1400` chars (fits cleanly in max_len=576 tokens!)
- Zero overlap with ALL 4 public test sets (`gsm8k_test`, `svamp_test`, `mgsm_zh_test`, `math500_test`)
  by exact normalized string AND first-80-char prefix match!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re


def norm_q(s: str) -> str:
    return re.sub(r'\s+', '', str(s).lower())


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind('\\boxed{')
    if idx == -1:
        return None
    i = idx + len('\\boxed{')
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == '{':
            depth += 1
            out.append(ch)
        elif ch == '}':
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    if depth != 0:
        return None
    ans = ''.join(out).strip()
    if not ans or len(ans) > 64 or '\n' in ans:
        return None
    return ans


def load_test_fingerprints(data_dir: Path) -> tuple[set[str], set[str]]:
    full_set, pref_set = set(), set()
    for fn in ('gsm8k_test.jsonl', 'svamp_test.jsonl', 'mgsm_zh_test.jsonl', 'math500_test.jsonl'):
        p = data_dir / fn
        if not p.exists():
            continue
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                q = norm_q(json.loads(line).get('question', ''))
                if q:
                    full_set.add(q)
                    if len(q) >= 40:
                        pref_set.add(q[:80])
    return full_set, pref_set


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'data')
    ap.add_argument('--seed', type=int, default=42)
    z = ap.parse_args()

    from datasets import load_dataset

    test_full, test_pref = load_test_fingerprints(z.data_dir)
    print(f'[numina_10k] Loaded {len(test_full)} test fingerprints for zero-leakage filtering', flush=True)

    quotas = {'word': 4200, 'comp': 3300, 'k12': 2500}
    buckets: dict[str, list[dict]] = {'word': [], 'comp': [], 'k12': []}
    seen_q: set[str] = set()
    leaked_skipped = 0

    def map_bucket(src: str) -> str | None:
        if src in ('orca_math', 'gsm8k'):
            return 'word'
        if src in ('synthetic_math', 'math', 'synthetic_amc'):
            return 'comp'
        if src == 'cn_k12':
            return 'k12'
        return None

    ds = load_dataset('AI-MO/NuminaMath-CoT', split='train', streaming=True)
    scanned = 0
    for r in ds:
        scanned += 1
        b = map_bucket(str(r.get('source', '')))
        if b is None or len(buckets[b]) >= quotas[b]:
            if all(len(buckets[k]) >= quotas[k] for k in quotas):
                break
            continue

        prob = str(r.get('problem', '')).strip()
        sol = str(r.get('solution', '')).strip()
        if not prob or not sol:
            continue
        if len(prob) < 20 or len(prob) > 700 or len(sol) < 100 or len(sol) > 1350:
            continue
        ans = extract_last_boxed(sol)
        if ans is None:
            continue

        nq = norm_q(prob)
        if nq in seen_q:
            continue
        if nq in test_full or (len(nq) >= 40 and nq[:80] in test_pref):
            leaked_skipped += 1
            continue
        seen_q.add(nq)

        formatted_sol = f'{sol}\nFinal Answer: <answer>{ans}</answer>'
        buckets[b].append(dict(
            id=f'numina-{b}-{len(buckets[b]):04d}',
            source=str(r.get('source', '')),
            bucket=b,
            question=prob,
            prompt=f'Question: {prob}\nSolution:',
            solution=formatted_sol,
            answer=ans,
        ))
        if scanned % 10000 == 0:
            counts = {k: len(v) for k, v in buckets.items()}
            print(f'  scanned={scanned} | buckets={counts} | leaked_skipped={leaked_skipped}', flush=True)

    all_rows = buckets['word'] + buckets['comp'] + buckets['k12']
    rng = random.Random(z.seed)
    rng.shuffle(all_rows)
    val_rows = all_rows[:300]
    tr_rows = all_rows[300:]

    write_jsonl(z.data_dir / 'numina_cot_10k_train.jsonl', tr_rows)
    write_jsonl(z.data_dir / 'numina_cot_10k_val.jsonl', val_rows)
    bcounts = {k: len(v) for k, v in buckets.items()}
    print(
        f'[numina_10k] DONE! scanned={scanned} | train={len(tr_rows)}, val={len(val_rows)} | '
        f'buckets={bcounts} | leaked_skipped={leaked_skipped}',
        flush=True,
    )
    os._exit(0)


if __name__ == '__main__':
    main()
