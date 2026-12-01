"""Build a clean, verified, zero-leakage 6.3K `<think>...</think>` R1-Distill Math SFT set from `open-r1/OpenR1-Math-220k`.

Strict quality & anti-contamination filters:
- Selects ONLY `is_reasoning_complete[i] == True` AND `correctness_math_verify[i] == True` traces.
- Must contain clean `<think>...</think>` tags and a valid non-empty answer (`<= 64` chars).
- Concise non-truncated length: `400 <= len(gen) <= 2800` chars (fits cleanly in `max_len=1024` tokens!).
- Zero overlap with ALL 4 public math test sets (`gsm8k_test`, `svamp_test`, `mgsm_zh_test`, `math500_test`)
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
    ap.add_argument('--n-total', type=int, default=6300)
    ap.add_argument('--n-val', type=int, default=300)
    ap.add_argument('--seed', type=int, default=42)
    z = ap.parse_args()

    from datasets import load_dataset

    test_full, test_pref = load_test_fingerprints(z.data_dir)
    print(f'[openr1_think] Loaded {len(test_full)} test fingerprints for zero-leakage filtering', flush=True)

    ds = load_dataset('open-r1/OpenR1-Math-220k', 'default', split='train', streaming=True)
    kept: list[dict] = []
    seen_q: set[str] = set()
    scanned = 0
    leaked_skipped = 0

    for r in ds:
        scanned += 1
        prob = str(r.get('problem', '')).strip()
        ans = str(r.get('answer', '')).strip()
        if not prob or not ans or len(prob) < 20 or len(prob) > 900 or len(ans) > 64 or '\n' in ans:
            continue

        gens = r.get('generations') or []
        ok_list = r.get('correctness_math_verify') or []
        comp_list = r.get('is_reasoning_complete') or []

        best_gen = None
        for g, ok, comp in zip(gens, ok_list, comp_list):
            if not ok or not comp or not isinstance(g, str):
                continue
            gs = g.strip()
            if not gs.startswith('<think>') or '</think>' not in gs:
                continue
            if 400 <= len(gs) <= 2800:
                if best_gen is None or len(gs) < len(best_gen):
                    best_gen = gs
        if best_gen is None:
            continue

        nq = norm_q(prob)
        if nq in seen_q:
            continue
        if nq in test_full or (len(nq) >= 40 and nq[:80] in test_pref):
            leaked_skipped += 1
            continue
        seen_q.add(nq)

        formatted_sol = f'{best_gen}\nFinal Answer: <answer>{ans}</answer>'
        kept.append(dict(
            id=f'openr1-think-{len(kept):05d}',
            source=str(r.get('source', '')),
            problem_type=str(r.get('problem_type', '')),
            question=prob,
            prompt=f'Question: {prob}\nSolution:\n',
            solution=formatted_sol,
            answer=ans,
        ))
        if len(kept) % 1000 == 0:
            print(f'  scanned={scanned} | kept={len(kept)}/{z.n_total} | leaked_skipped={leaked_skipped}', flush=True)
        if len(kept) >= z.n_total:
            break

    rng = random.Random(z.seed)
    rng.shuffle(kept)
    val_rows = kept[:z.n_val]
    tr_rows = kept[z.n_val:]

    write_jsonl(z.data_dir / 'openr1_think_6k_train.jsonl', tr_rows)
    write_jsonl(z.data_dir / 'openr1_think_6k_val.jsonl', val_rows)
    avg_chars = sum(len(x['solution']) for x in tr_rows) / max(1, len(tr_rows))
    print(
        f'[openr1_think] DONE! scanned={scanned} | train={len(tr_rows)}, val={len(val_rows)} | '
        f'avg_sol_chars={avg_chars:.0f} | leaked_skipped={leaked_skipped}',
        flush=True,
    )
    os._exit(0)


if __name__ == '__main__':
    main()
