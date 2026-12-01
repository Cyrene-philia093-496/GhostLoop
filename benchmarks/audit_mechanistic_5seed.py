"""5-Seed Mechanistic Audit: Layer-Wise Weight Drift & Exact OOD KL Divergence.

Quantifies WHY original GhostLoop (`TailLoop-v1`, L20..L27) outperforms both `Pure28L`
and shallow `Adapter28L` on OOD Math Retention (3,069q) across all 5 seeds of
`Qwen2.5-1.5B-Instruct + Dual-420` (`seeds = 42, 2026, 123, 777, 999`):
  1. Layer-wise relative Frobenius drift `||W_sft - W_base||_F / ||W_base||_F` across:
     `embed_tokens`, `early (L0..L9)`, `mid (L10..L19)`, `tail (L20..L27)`, `final_norm`, and `total L2`.
  2. Exact forward KL divergence `KL(P_base || P_sft)` on held-out `MATH-500` prompts/solutions
     and `ARC-C` non-math prompts (measuring true distributional preservation!).
"""
from __future__ import annotations

import argparse
import json
import os
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.eval_public_suite import EN_FEW_SHOT, load_jsonl
from ghostloop.scaffolding import patch_granite_mamba2_einsum


def mean_sd(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
    return m, sd


def paired_t(xs: list[float], ys: list[float]) -> tuple[float, float, float, int]:
    ds = [x - y for x, y in zip(xs, ys)]
    m, sd = mean_sd(ds)
    se = sd / math.sqrt(len(ds)) if sd > 0 else 0.0
    t = (m / se) if se > 0 else float('inf')
    w = sum(1 for d in ds if d < -1e-12)  # lower drift / lower KL = better preservation
    return m, sd, t, w


def group_of_param(name: str, n_layers: int = 28) -> str:
    if 'embed_tokens' in name:
        return 'embed'
    if 'lm_head' in name:
        return 'lm_head'
    if 'model.layers.' in name:
        idx = int(name.split('model.layers.')[1].split('.')[0])
        if idx >= n_layers - 8:
            return 'tail_L20_27'
        if idx < (n_layers - 8) // 2:
            return 'early_L0_9'
        return 'mid_L10_19'
    return 'norm'


@torch.inference_mode()
def compute_drift(base_sd: dict[str, torch.Tensor], sft_sd: dict[str, torch.Tensor], n_layers: int = 28) -> dict[str, float]:
    sq_diff: dict[str, float] = {}
    sq_base: dict[str, float] = {}
    tot_diff_sq = 0.0
    tot_base_sq = 0.0
    for k, wb in base_sd.items():
        if k not in sft_sd:
            continue
        ws = sft_sd[k]
        g = group_of_param(k, n_layers=n_layers)
        df = (ws.float() - wb.float()).pow(2).sum().item()
        bf = wb.float().pow(2).sum().item()
        sq_diff[g] = sq_diff.get(g, 0.0) + df
        sq_base[g] = sq_base.get(g, 0.0) + bf
        tot_diff_sq += df
        tot_base_sq += bf
    out = {}
    for g in sorted(sq_diff):
        out[f'rel_{g}'] = math.sqrt(sq_diff[g]) / max(1e-12, math.sqrt(sq_base[g]))
    out['rel_total'] = math.sqrt(tot_diff_sq) / max(1e-12, math.sqrt(tot_base_sq))
    out['l2_total'] = math.sqrt(tot_diff_sq)
    return out


@torch.inference_mode()
def collect_logprobs(model, tok, prompts: list[str], batch_size: int = 16) -> torch.Tensor:
    """Collect last-token log-probabilities [N, V] in float32 on CPU for exact KL(P_base || P_sft)."""
    tok.padding_side = 'left'
    out_lp = []
    for s in range(0, len(prompts), batch_size):
        enc = tok(prompts[s:s + batch_size], add_special_tokens=False, return_tensors='pt', padding=True, truncation=True, max_length=768).to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        out_lp.append(F.log_softmax(lg, dim=-1).cpu())
    return torch.cat(out_lp, dim=0)


def exact_kl(lp_base: torch.Tensor, lp_sft: torch.Tensor) -> float:
    p_base = lp_base.exp()
    kl = (p_base * (lp_base - lp_sft)).sum(dim=-1)
    return float(kl.mean().item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-model', type=str, required=True)
    ap.add_argument('--runs-root', type=Path, required=True)
    ap.add_argument('--prefix', type=str, default='qwen25-1.5b-instruct-dual420')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 2026, 123, 777, 999])
    ap.add_argument('--out', type=Path, required=True)
    z = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(z.base_model), local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Build deterministic OOD probes: 160 MATH-500 prompts + 160 ARC-C non-math prompts
    m500 = load_jsonl(ROOT / 'data/math500_test.jsonl')[:160]
    math_prompts = [f'{EN_FEW_SHOT}Question: {r["question"]}\nSolution:' for r in m500]
    nm_cache = json.loads((ROOT / 'data/nonmath_mc_cache.json').read_text(encoding='utf-8'))
    arc_prompts = [r['prompt'] for r in nm_cache['arc_c'][:160]]

    print(f'[audit] Loading base model {z.base_model} ...', flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(str(z.base_model), dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), attn_implementation='sdpa').eval().to('cuda')
    patch_granite_mamba2_einsum(base_m, chunk_size=64)
    lp_base_math = collect_logprobs(base_m, tok, math_prompts, batch_size=16)
    lp_base_arc = collect_logprobs(base_m, tok, arc_prompts, batch_size=32)
    n_layers = int(base_m.config.num_hidden_layers)
    base_sd = {k: v.detach().cpu() for k, v in base_m.state_dict().items()}
    del base_m
    torch.cuda.empty_cache()

    arms = [('Pure28L', 'pure'), ('Adapter28L', 'adapter'), ('TailLoopV1', 'tailloop_v1')]
    per_arm: dict[str, list[dict]] = {a: [] for a, _ in arms}

    for seed in z.seeds:
        for aname, sub in arms:
            mpath = z.runs_root / f'{z.prefix}-s{seed}' / sub / 'standard_hf'
            m = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), attn_implementation='sdpa').eval().to('cuda')
            patch_granite_mamba2_einsum(m, chunk_size=64)
            kl_math = exact_kl(lp_base_math, collect_logprobs(m, tok, math_prompts, batch_size=16))
            kl_arc = exact_kl(lp_base_arc, collect_logprobs(m, tok, arc_prompts, batch_size=32))
            sft_sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
            del m
            torch.cuda.empty_cache()
            dr = compute_drift(base_sd, sft_sd, n_layers=n_layers)
            rec = dict(seed=seed, kl_math500=kl_math, kl_arc_c=kl_arc) | dr
            per_arm[aname].append(rec)
            print(
                f'  [s{seed:4d} {aname:11s}] KL(MATH500)={kl_math:.4f} KL(ARC)={kl_arc:.4f} | '
                f'drift: emb={dr["rel_embed"]*1e3:.3f}e-3 early={dr["rel_early_L0_9"]*1e3:.3f}e-3 '
                f'mid={dr["rel_mid_L10_19"]*1e3:.3f}e-3 tail={dr["rel_tail_L20_27"]*1e3:.3f}e-3 | L2={dr["l2_total"]:.3f}',
                flush=True,
            )

    print('\n=== [5-Seed Mechanistic Summary (mean ± std)] ===', flush=True)
    metrics = ['kl_math500', 'kl_arc_c', 'rel_embed', 'rel_early_L0_9', 'rel_mid_L10_19', 'rel_tail_L20_27', 'rel_total', 'l2_total']
    agg = {}
    for aname, _ in arms:
        agg[aname] = {}
        for k in metrics:
            m, sd = mean_sd([r[k] for r in per_arm[aname]])
            agg[aname][k] = dict(mean=m, sd=sd)
        a = agg[aname]
        print(
            f'  {aname:11s} | KL_M500={a["kl_math500"]["mean"]:.4f}±{a["kl_math500"]["sd"]:.4f} '
            f'KL_ARC={a["kl_arc_c"]["mean"]:.4f}±{a["kl_arc_c"]["sd"]:.4f} | '
            f'emb={a["rel_embed"]["mean"]*1e3:.3f}e-3 early={a["rel_early_L0_9"]["mean"]*1e3:.3f}e-3 '
            f'mid={a["rel_mid_L10_19"]["mean"]*1e3:.3f}e-3 tail={a["rel_tail_L20_27"]["mean"]*1e3:.3f}e-3 | L2={a["l2_total"]["mean"]:.3f}',
            flush=True,
        )

    print('\n=== [Paired TailLoopV1 vs Pure28L & Adapter28L (negative = LESS drift/KL!)] ===', flush=True)
    for cmp_arm in ['Pure28L', 'Adapter28L']:
        for k in ['kl_math500', 'kl_arc_c', 'rel_embed', 'rel_early_L0_9', 'rel_mid_L10_19', 'rel_tail_L20_27', 'l2_total']:
            m, sd, t, w = paired_t([r[k] for r in per_arm['TailLoopV1']], [r[k] for r in per_arm[cmp_arm]])
            scale = 1e3 if k.startswith('rel_') else 1.0
            unit = 'e-3' if k.startswith('rel_') else ''
            print(f'  TailLoopV1 - {cmp_arm:10s} [{k:15s}]: {m*scale:+8.4f}{unit} ± {sd*scale:.4f}{unit} | lower={w}/{len(z.seeds)} | t={t:+6.2f}', flush=True)

    z.out.parent.mkdir(parents=True, exist_ok=True)
    z.out.write_text(json.dumps(dict(seeds=z.seeds, elapsed_sec=round(time.perf_counter() - t0, 1), per_arm=per_arm, summary=agg), indent=2) + '\n', encoding='utf-8')
    print(f'\n[audit] Saved {z.out} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
