"""Build L3 Surgical Function-Calling & 4-Ring Concentric Granularity Dataset (`toolcall_rpc_v1`).

Source: `glaiveai/glaive-function-calling-v2` (real diverse API schemas + natural queries).
Design principles:
1. ZERO Negative-Example Replay in training (`train`: up to 6,000 positive tool-call rows ONLY;
   yields 4,437 deduplicated rows across 374 APIs under `max_tok=512` with `Qwen2.5` tokenizer;
   `val`: 300 positive tool-call rows across 97 disjoint APIs).
2. Strict Function-Disjoint split between `train`, `val`, and `test_call` (unseen API functions at test!).
3. Strict compact enterprise RPC envelope (`<<RPC2>>{"fn":...,"args":{...}}<</RPC2>>`) that is
   NEVER mentioned in the prompt -> guaranteed realistic high initial shock (`Step-0 val_ce >= 1.4`).
4. 4 Concentric Evaluation Rings (from closest to farthest from the surgical cut):
   - Ring 0 (`test_call`, 600q):       Unseen API schemas, need-tool queries (Target Mastery).
   - Ring 1 (`test_irrel_tool`, 400q): IDENTICAL `[TOOLS]...[/TOOLS]\\nUser: ...\\nAssistant:\\n`
                                        template, but user query is out-of-scope for given tools (Ultra-Fine L3a).
   - Ring 2 (`test_notool_chat`, 400q): IDENTICAL `User: ...\\nAssistant:\\n` template, NO `[TOOLS]` (Fine L3b).
   - Ring 2.5 (`mgsm_zh` under `User:/Assistant:`): Cross-lingual near-template neighbor.
   - Ring 3 (existing Non-Math 4,377q + Native Math 3,069q): Coarse Cross-Domain Retention.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re

from transformers import AutoTokenizer


def parse_tools(sys_txt: str) -> list[dict]:
    tools = []
    i = 0
    n = len(sys_txt)
    while i < n:
        if sys_txt[i] == '{':
            depth = 0
            in_str = False
            esc = False
            start = i
            while i < n:
                ch = sys_txt[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == '\\':
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == '{':
                        depth += 1
                    elif ch == '}':
                        depth -= 1
                        if depth == 0:
                            try:
                                obj = json.loads(sys_txt[start:i + 1])
                                if isinstance(obj, dict) and isinstance(obj.get('name'), str):
                                    tools.append(obj)
                            except Exception:
                                pass
                            break
                i += 1
        i += 1
    return tools


def parse_first_turn(chat: str) -> tuple[str | None, str | None]:
    m = re.search(
        r'USER:\s*(.*?)\n\s*ASSISTANT:\s*(.*?)(?:<\|endoftext\|>|\n\s*USER:|\n\s*FUNCTION RESPONSE:|$)',
        chat,
        re.S,
    )
    if not m:
        return None, None
    u = m.group(1).strip()
    a = m.group(2).strip()
    return (u if u else None), (a if a else None)


def parse_fn_call(asst: str) -> tuple[str, dict] | None:
    if '<functioncall>' not in asst:
        return None
    s = asst.split('<functioncall>', 1)[1].strip()
    obj = None
    try:
        obj = json.loads(s)
    except Exception:
        m = re.match(r'^\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\'(.*)\'\s*\}$', s, re.S)
        if m:
            try:
                args = json.loads(m.group(2))
                obj = {'name': m.group(1), 'arguments': args}
            except Exception:
                obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get('name'), str):
        return None
    args = obj.get('arguments', {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None
    if not isinstance(args, dict):
        return None
    return obj['name'], args


def format_tool_prompt(tools: list[dict], user_q: str) -> str:
    tools_compact = json.dumps(tools, ensure_ascii=False, separators=(',', ':'))
    return f'[TOOLS]\n{tools_compact}\n[/TOOLS]\nUser: {user_q}\nAssistant:\n'


def format_notool_prompt(user_q: str) -> str:
    return f'User: {user_q}\nAssistant:\n'


def format_rpc_target(fn: str, args: dict) -> str:
    fn_s = json.dumps(fn, ensure_ascii=False)
    args_s = json.dumps(args, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    return f'<<RPC2>>{{"fn":{fn_s},"args":{args_s}}}<</RPC2>>'


def is_clean_irrel_refusal(asst: str) -> bool:
    low = asst.lower()
    # Exclude missing-parameter clarifications (those ARE relevant to the tool!)
    clarify_cues = ['could you please provide', 'please provide', 'what is the ', 'which ', 'can you specify', 'need to know']
    if any(c in low for c in clarify_cues) and 'sorry' not in low and 'unable' not in low and 'cannot' not in low and "can't" not in low:
        return False
    refusal_cues = [
        "i'm sorry",
        'i am sorry',
        "don't have",
        'do not have',
        'cannot ',
        "can't ",
        'unable to',
        'not have the capability',
        'no function',
        'outside my',
        'only have access',
        'my current function',
        'as an ai',
        'not able to',
        'beyond my',
        'not supported',
    ]
    return any(c in low for c in refusal_cues)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path, required=True, help='Path to glaive-function-calling-v2.json')
    ap.add_argument('--tokenizer', type=str, required=True, help='Tokenizer path for exact length filter')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--n-train', type=int, default=6000)
    ap.add_argument('--n-val', type=int, default=300)
    ap.add_argument('--n-test-call', type=int, default=600)
    ap.add_argument('--n-test-irrel', type=int, default=400)
    ap.add_argument('--n-test-notool', type=int, default=400)
    ap.add_argument('--max-tok', type=int, default=512)
    ap.add_argument('--seed', type=int, default=2026)
    z = ap.parse_args()

    rng = random.Random(z.seed)
    tok = AutoTokenizer.from_pretrained(str(z.tokenizer), local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'))

    print(f'[build_toolcall] Loading {z.raw} ...', flush=True)
    raw_data = json.loads(z.raw.read_text(encoding='utf-8'))

    calls_by_fn: dict[str, list[dict]] = {}
    irrel_pool: list[dict] = []
    notool_pool: list[dict] = []
    seen_q: set[str] = set()

    for r in raw_data:
        sys_txt = r.get('system', '')
        chat = r.get('chat', '')
        u, a = parse_first_turn(chat)
        if not u or not a or len(u) < 10 or len(u) > 600:
            continue
        q_key = u.strip().lower()
        if q_key in seen_q:
            continue
        tools = parse_tools(sys_txt)
        if tools:
            fc = parse_fn_call(a)
            if fc is not None:
                fn, args = fc
                tnames = {t['name'] for t in tools}
                if fn not in tnames:
                    continue
                prompt = format_tool_prompt(tools, u)
                target = format_rpc_target(fn, args)
                # Cheap char pre-filter before exact tokenization
                if len(prompt) + len(target) > z.max_tok * 5:
                    continue
                n_tok = len(tok.encode(prompt + target, add_special_tokens=False))
                if n_tok > z.max_tok:
                    continue
                seen_q.add(q_key)
                calls_by_fn.setdefault(fn, []).append(dict(
                    prompt=prompt,
                    solution=target,
                    fn=fn,
                    args=args,
                    n_tools=len(tools),
                    user_query=u,
                ))
            elif '<functioncall>' not in chat and len(a) >= 20 and is_clean_irrel_refusal(a):
                prompt = format_tool_prompt(tools, u)
                if len(prompt) > z.max_tok * 4:
                    continue
                if len(tok.encode(prompt, add_special_tokens=False)) > z.max_tok - 64:
                    continue
                ir_key = (q_key, tuple(sorted(t['name'] for t in tools)))
                if ir_key in seen_q:
                    continue
                seen_q.add(ir_key)
                irrel_pool.append(dict(
                    prompt=prompt,
                    user_query=u,
                    ref_answer=a,
                    n_tools=len(tools),
                    tool_names=[t['name'] for t in tools],
                ))
        else:
            if '<functioncall>' not in chat and len(a) >= 25 and len(u) <= 450:
                prompt = format_notool_prompt(u)
                if len(tok.encode(prompt, add_special_tokens=False)) > 256:
                    continue
                seen_q.add(q_key)
                notool_pool.append(dict(
                    prompt=prompt,
                    user_query=u,
                    ref_answer=a,
                ))

    # Function-disjoint split: reserve test_fns & val_fns first (prioritizing functions with multi-tool & clean count)
    all_fns = sorted(calls_by_fn.keys())
    rng.shuffle(all_fns)

    test_rows: list[dict] = []
    val_rows: list[dict] = []
    train_pool: list[dict] = []
    test_fns, val_fns, train_fns = set(), set(), set()

    for fn in all_fns:
        items = calls_by_fn[fn]
        rng.shuffle(items)
        # Cap per-function contribution so diversity stays high
        if len(test_rows) < z.n_test_call and len(items) <= 45:
            take = items[:min(12, z.n_test_call - len(test_rows))]
            test_rows.extend(take)
            test_fns.add(fn)
        elif len(val_rows) < z.n_val and len(items) <= 45:
            take = items[:min(12, z.n_val - len(val_rows))]
            val_rows.extend(take)
            val_fns.add(fn)
        else:
            train_pool.extend(items[:150])  # strong API diversity while reaching ~6000 rows
            train_fns.add(fn)

    assert len(test_fns & train_fns) == 0 and len(val_fns & train_fns) == 0 and len(test_fns & val_fns) == 0
    rng.shuffle(train_pool)
    train_rows = train_pool[:z.n_train]
    rng.shuffle(test_rows)
    rng.shuffle(val_rows)
    rng.shuffle(irrel_pool)
    rng.shuffle(notool_pool)

    irrel_test = irrel_pool[:z.n_test_irrel]
    notool_test = notool_pool[:z.n_test_notool]

    write_jsonl(z.out_dir / 'toolcall_rpc_v1_train.jsonl', train_rows)
    write_jsonl(z.out_dir / 'toolcall_rpc_v1_val.jsonl', val_rows)
    write_jsonl(z.out_dir / 'toolcall_rpc_v1_test_call.jsonl', test_rows)
    write_jsonl(z.out_dir / 'toolcall_rpc_v1_test_irrel.jsonl', irrel_test)
    write_jsonl(z.out_dir / 'toolcall_rpc_v1_test_notool.jsonl', notool_test)

    multi_tr = sum(1 for r in train_rows if r['n_tools'] >= 2)
    multi_te = sum(1 for r in test_rows if r['n_tools'] >= 2)
    summary = dict(
        seed=z.seed,
        max_tok=z.max_tok,
        n_train=len(train_rows),
        n_train_multi_tool=multi_tr,
        n_train_fns=len(train_fns),
        n_val=len(val_rows),
        n_val_fns=len(val_fns),
        n_test_call=len(test_rows),
        n_test_multi_tool=multi_te,
        n_test_fns=len(test_fns),
        n_test_irrel=len(irrel_test),
        n_test_notool=len(notool_test),
    )
    (z.out_dir / 'toolcall_rpc_v1_meta.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('[build_toolcall] DONE!', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
