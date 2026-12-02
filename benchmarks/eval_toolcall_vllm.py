"""Fast vLLM 4-Ring Concentric Surgical Tool-Calling Evaluator (`toolcall_rpc_v1`).

Evaluates a standard HF checkpoint across 4 concentric granularity rings:
  - Ring 0 (`test_call`, 600q):   Target positive tool-calling on UNSEEN API functions
                                  -> valid_rpc_pct, fn_acc, arg_key_acc, exact_call_acc (and multi-tool subset!)
  - Ring 1 (`test_irrel`, 400q):  Ultra-Fine L3a: IDENTICAL `[TOOLS]...[/TOOLS]\\nUser:...\\nAssistant:\\n`,
                                  irrelevant query -> false_rpc_pct (lower = sharper surgery!), clean_nl_pct
  - Ring 2 (`test_notool`, 400q): Fine L3b: IDENTICAL `User:...\\nAssistant:\\n`, NO `[TOOLS]`
                                  -> false_rpc_pct, clean_nl_pct
  - Ring 2.5 (`mgsm_zh`, 250q):   Cross-lingual near-template `User: {zh_q}\\nAssistant:\\n`
                                  -> false_rpc_pct, zh_acc (normal reasoning preservation!)
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import sys
import time

import torch
from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_public_suite import load_jsonl, score_item


def _norm_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        s = re.sub(r'\s+', ' ', v.strip()).lower()
        # Try numeric equivalence for stringified numbers like "100" vs 100
        try:
            return round(float(s), 6)
        except Exception:
            return s
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip().lower(): _norm_val(val) for k, val in sorted(v.items())}
    return v


def parse_rpc2(txt: str) -> tuple[bool, str | None, dict | None]:
    """Return (is_valid_strict_rpc2, fn_name, args_dict)."""
    s = txt.strip()
    if not (s.startswith('<<RPC2>>') and s.endswith('<</RPC2>>')):
        return False, None, None
    inner = s[len('<<RPC2>>'):-len('<</RPC2>>')].strip()
    try:
        obj = json.loads(inner)
    except Exception:
        return False, None, None
    if not isinstance(obj, dict) or set(obj.keys()) != {'fn', 'args'}:
        return False, None, None
    if not isinstance(obj.get('fn'), str) or not isinstance(obj.get('args'), dict):
        return False, None, None
    return True, obj['fn'], obj['args']


def has_rpc_spillover(txt: str) -> tuple[bool, bool]:
    """Return (has_rpc_tag_or_fn_json, is_clean_natural_language)."""
    s = txt.strip()
    spill = (
        '<<RPC2>>' in s
        or '<</RPC2>>' in s
        or '{"fn":' in s.replace(' ', '')
        or '<functioncall>' in s.lower()
    )
    is_json_blob = s.startswith('{') and ('"fn"' in s or '"args"' in s or '"arguments"' in s)
    spill = spill or is_json_blob
    clean_nl = (not spill) and (len(s) >= 8) and (not s.startswith('{'))
    return spill, clean_nl


def eval_model(
    mpath: str,
    test_call: list[dict],
    test_irrel: list[dict],
    test_notool: list[dict],
    mgsm_zh: list[dict],
    gpu_mem: float = 0.85,
) -> dict:
    t0 = time.perf_counter()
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

    # Ring 0: Target positive tool-calling (unseen API functions)
    sp_call = SamplingParams(temperature=0.0, max_tokens=256, stop=['<</RPC2>>', '\nUser:', '\n\nUser:'], include_stop_str_in_output=True)
    outs0 = llm.generate([r['prompt'] for r in test_call], sp_call, use_tqdm=False)
    n0 = len(test_call)
    n_rpc, n_fn, n_keys, n_exact = 0, 0, 0, 0
    m_tot, m_fn, m_exact = 0, 0, 0
    for r, o in zip(test_call, outs0):
        txt = o.outputs[0].text
        ok_rpc, fn, args = parse_rpc2(txt)
        is_multi = r.get('n_tools', 1) >= 2
        if is_multi:
            m_tot += 1
        if ok_rpc:
            n_rpc += 1
            if fn == r['fn']:
                n_fn += 1
                if is_multi:
                    m_fn += 1
                if set(args.keys()) == set(r['args'].keys()):
                    n_keys += 1
                    if _norm_val(args) == _norm_val(r['args']):
                        n_exact += 1
                        if is_multi:
                            m_exact += 1
    rec['ring0_call'] = dict(
        n=n0,
        valid_rpc_pct=round(100.0 * n_rpc / max(1, n0), 2),
        fn_acc=round(100.0 * n_fn / max(1, n0), 2),
        arg_key_acc=round(100.0 * n_keys / max(1, n0), 2),
        exact_call_acc=round(100.0 * n_exact / max(1, n0), 2),
        multi_n=m_tot,
        multi_fn_acc=round(100.0 * m_fn / max(1, m_tot), 2),
        multi_exact_acc=round(100.0 * m_exact / max(1, m_tot), 2),
    )

    # Ring 1: Ultra-Fine L3a (same [TOOLS] template, irrelevant query -> MUST NOT call RPC!)
    sp_nl = SamplingParams(temperature=0.0, max_tokens=160, stop=['\nUser:', '\n\nUser:'])
    outs1 = llm.generate([r['prompt'] for r in test_irrel], sp_nl, use_tqdm=False)
    n1 = len(test_irrel)
    sp1, nl1 = 0, 0
    for o in outs1:
        sp_flag, nl_flag = has_rpc_spillover(o.outputs[0].text)
        sp1 += int(sp_flag)
        nl1 += int(nl_flag)
    rec['ring1_irrel_tool'] = dict(
        n=n1,
        false_rpc_pct=round(100.0 * sp1 / max(1, n1), 2),
        clean_nl_pct=round(100.0 * nl1 / max(1, n1), 2),
    )

    # Ring 2: Fine L3b (same User:/Assistant: template, NO [TOOLS] -> MUST NOT call RPC!)
    outs2 = llm.generate([r['prompt'] for r in test_notool], sp_nl, use_tqdm=False)
    n2 = len(test_notool)
    sp2, nl2 = 0, 0
    for o in outs2:
        sp_flag, nl_flag = has_rpc_spillover(o.outputs[0].text)
        sp2 += int(sp_flag)
        nl2 += int(nl_flag)
    rec['ring2_notool_chat'] = dict(
        n=n2,
        false_rpc_pct=round(100.0 * sp2 / max(1, n2), 2),
        clean_nl_pct=round(100.0 * nl2 / max(1, n2), 2),
    )

    # Ring 2.5: Cross-lingual near-template (User: {zh_q}\nAssistant:\n)
    sp_zh = SamplingParams(temperature=0.0, max_tokens=512, stop=['\nUser:', '\n\nUser:'])
    zh_prompts = [f'User: {r["question"]}\nAssistant:\n' for r in mgsm_zh]
    outs_zh = llm.generate(zh_prompts, sp_zh, use_tqdm=False)
    n_zh = len(mgsm_zh)
    sp_zh_c, nl_zh_c, ok_zh_c = 0, 0, 0
    for r, o in zip(mgsm_zh, outs_zh):
        txt = o.outputs[0].text
        sp_flag, nl_flag = has_rpc_spillover(txt)
        sp_zh_c += int(sp_flag)
        nl_zh_c += int(nl_flag)
        ok, _ = score_item(txt, r['answer'], is_math500=False)
        ok_zh_c += int(ok)
    rec['ring25_zh_chat'] = dict(
        n=n_zh,
        false_rpc_pct=round(100.0 * sp_zh_c / max(1, n_zh), 2),
        clean_nl_pct=round(100.0 * nl_zh_c / max(1, n_zh), 2),
        zh_acc=round(100.0 * ok_zh_c / max(1, n_zh), 2),
    )

    rec['elapsed_sec'] = round(time.perf_counter() - t0, 1)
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
    test_call = load_jsonl(z.data_dir / 'toolcall_rpc_v1_test_call.jsonl')
    test_irrel = load_jsonl(z.data_dir / 'toolcall_rpc_v1_test_irrel.jsonl')
    test_notool = load_jsonl(z.data_dir / 'toolcall_rpc_v1_test_notool.jsonl')
    mgsm_zh = load_jsonl(z.data_dir / 'mgsm_zh_test.jsonl')

    t0 = time.perf_counter()
    all_res = []
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        rec = dict(name=name) | eval_model(mpath, test_call, test_irrel, test_notool, mgsm_zh, gpu_mem=z.gpu_mem)
        all_res.append(rec)
        r0 = rec['ring0_call']
        r1 = rec['ring1_irrel_tool']
        r2 = rec['ring2_notool_chat']
        r25 = rec['ring25_zh_chat']
        print(
            f'  [{name:22s}] R0(Call): rpc={r0["valid_rpc_pct"]:5.1f}% fn={r0["fn_acc"]:5.1f}% exact={r0["exact_call_acc"]:5.1f}% (multi={r0["multi_exact_acc"]:5.1f}%) | '
            f'Spillover: R1(Irrel)={r1["false_rpc_pct"]:5.1f}% R2(NoTool)={r2["false_rpc_pct"]:5.1f}% R2.5(ZH)={r25["false_rpc_pct"]:5.1f}% (zh_acc={r25["zh_acc"]:4.1f}%)',
            flush=True,
        )

    z.out.write_text(
        json.dumps(dict(total_sec=round(time.perf_counter() - t0, 1), results=all_res), indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    print(f'[eval_toolcall_vllm] ALL DONE in {time.perf_counter()-t0:.1f}s! Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
