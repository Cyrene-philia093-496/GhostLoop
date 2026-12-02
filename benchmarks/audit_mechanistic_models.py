"""General-Purpose Mechanistic Audit: Layer-Wise Weight Drift & Exact Distributional KL Divergence.

Accepts arbitrary `--models name=path ...` against `--base-model` and measures:
  1. Exact layer-wise relative Frobenius drift `||W_sft - W_base||_F / ||W_base||_F`
     across `embed`, `early`, `mid`, `tail` (last 8 layers), `norm`, `lm_head`, and `total L2`.
  2. Exact forward KL divergence `KL(P_base || P_sft)` on held-out probes:
     - `kl_math500`: 160 4-shot MATH-500 prompts (OOD math preservation)
     - `kl_arc_c`:   160 ARC-Challenge MC prompts (non-math knowledge preservation)
     - `kl_mgsm_zh`: 160 bare `Question: ...\nAnswer:\n` Chinese MGSM prompts (adjacent-slice spillover KL!)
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

from benchmarks.eval_nonmath_degradation import build_or_load_nonmath_cache
from benchmarks.eval_public_suite import EN_FEW_SHOT, load_jsonl
from ghostloop.scaffolding import _get_text_backbone, _get_text_config, load_hf_model, patch_granite_mamba2_einsum


def _extract_layer_idx(name: str) -> int | None:
    for marker in ('model.language_model.layers.', 'model.layers.'):
        if marker in name:
            return int(name.split(marker)[1].split('.')[0])
    return None


def group_of_param(name: str, n_layers: int = 28) -> str:
    if 'embed_tokens' in name:
        return 'embed'
    if 'lm_head' in name:
        return 'lm_head'
    idx = _extract_layer_idx(name)
    if idx is not None:
        if idx >= n_layers - 8:
            return 'tail'
        if idx < (n_layers - 8) // 2:
            return 'early'
        return 'mid'
    return 'norm'


@torch.inference_mode()
def compute_drift(base_sd: dict[str, torch.Tensor], sft_sd: dict[str, torch.Tensor], n_layers: int = 28) -> dict[str, float | list[float]]:
    sq_diff: dict[str, float] = {}
    sq_base: dict[str, float] = {}
    layer_diff_sq = [0.0] * n_layers
    layer_base_sq = [0.0] * n_layers
    tot_diff_sq = 0.0
    tot_base_sq = 0.0
    for k, wb in base_sd.items():
        if k not in sft_sd or 'visual.' in k:
            continue
        ws = sft_sd[k]
        g = group_of_param(k, n_layers=n_layers)
        df = (ws.float() - wb.float()).pow(2).sum().item()
        bf = wb.float().pow(2).sum().item()
        sq_diff[g] = sq_diff.get(g, 0.0) + df
        sq_base[g] = sq_base.get(g, 0.0) + bf
        idx = _extract_layer_idx(k)
        if idx is not None and 0 <= idx < n_layers:
            layer_diff_sq[idx] += df
            layer_base_sq[idx] += bf
        tot_diff_sq += df
        tot_base_sq += bf
    out: dict[str, float | list[float]] = {}
    for g in sorted(sq_diff):
        out[f'rel_{g}'] = math.sqrt(sq_diff[g]) / max(1e-12, math.sqrt(sq_base[g]))
    out['rel_total'] = math.sqrt(tot_diff_sq) / max(1e-12, math.sqrt(tot_base_sq))
    out['l2_total'] = math.sqrt(tot_diff_sq)
    out['per_layer_rel_drift'] = [
        math.sqrt(layer_diff_sq[i]) / max(1e-12, math.sqrt(layer_base_sq[i]))
        for i in range(n_layers)
    ]
    return out


@torch.inference_mode()
def collect_logprobs(model, tok, prompts: list[str], batch_size: int = 16) -> torch.Tensor:
    tok.padding_side = 'left'
    is_q35 = getattr(model.config, 'model_type', '') == 'qwen3_5'
    base = _get_text_backbone(model) if is_q35 else None
    logits_scale = float(getattr(_get_text_config(model), 'logits_scaling', 1.0) or 1.0)
    out_lp = []
    for s in range(0, len(prompts), batch_size):
        enc = tok(
            prompts[s:s + batch_size],
            add_special_tokens=False,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=768,
        ).to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if is_q35:
                pos = enc.attention_mask.cumsum(-1).sub(1).masked_fill(enc.attention_mask == 0, 0)
                h_last = base(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                    position_ids=pos,
                    use_cache=False,
                ).last_hidden_state[:, -1, :]
                lg = model.lm_head(h_last).float()
                if logits_scale != 1.0:
                    lg = lg / logits_scale
            else:
                lg = model(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1, :].float()
        out_lp.append(F.log_softmax(lg, dim=-1).cpu())
    return torch.cat(out_lp, dim=0)


def exact_kl(lp_base: torch.Tensor, lp_sft: torch.Tensor) -> float:
    p_base = lp_base.exp()
    kl = (p_base * (lp_base - lp_sft)).sum(dim=-1)
    return float(kl.mean().item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-model', type=str, required=True)
    ap.add_argument('--models', nargs='+', required=True, help='Entries as name=path')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data',
                    help='Directory containing math500_test.jsonl, mgsm_zh_test.jsonl, and nonmath_mc_cache.json.')
    ap.add_argument('--toolcall-data-dir', type=Path, default=None,
                    help='Directory containing toolcall_rpc_v1_test_{irrel,notool}.jsonl (defaults to --data-dir).')
    ap.add_argument('--include-toolcall-probes', action='store_true',
                    help='Also compute exact KL on Ring 1 (irrel_tool) and Ring 2 (notool_chat) probes.')
    z = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(z.base_model), local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    tc_dir = z.toolcall_data_dir if z.toolcall_data_dir is not None else z.data_dir
    m500 = load_jsonl(z.data_dir / 'math500_test.jsonl')[:160]
    math_prompts = [f'{EN_FEW_SHOT}Question: {r["question"]}\nSolution:' for r in m500]
    nm_cache = build_or_load_nonmath_cache(z.data_dir / 'nonmath_mc_cache.json')
    arc_prompts = [r['prompt'] for r in nm_cache['arc_c'][:160]]
    mgsm = load_jsonl(z.data_dir / 'mgsm_zh_test.jsonl')[:160]
    zh_prompts = [f'Question: {r["question"]}\nAnswer:\n' for r in mgsm]
    r1_prompts, r2_prompts = [], []
    if z.include_toolcall_probes:
        r1_prompts = [r['prompt'] for r in load_jsonl(tc_dir / 'toolcall_rpc_v1_test_irrel.jsonl')[:160]]
        r2_prompts = [r['prompt'] for r in load_jsonl(tc_dir / 'toolcall_rpc_v1_test_notool.jsonl')[:160]]

    print(f'[audit_models] Loading base model {z.base_model} ...', flush=True)
    base_m = load_hf_model(
        str(z.base_model), dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'),
    ).eval().to('cuda')
    patch_granite_mamba2_einsum(base_m, chunk_size=64)
    lp_base_math = collect_logprobs(base_m, tok, math_prompts, batch_size=16)
    lp_base_arc = collect_logprobs(base_m, tok, arc_prompts, batch_size=32)
    lp_base_zh = collect_logprobs(base_m, tok, zh_prompts, batch_size=32)
    lp_base_r1 = collect_logprobs(base_m, tok, r1_prompts, batch_size=16) if r1_prompts else None
    lp_base_r2 = collect_logprobs(base_m, tok, r2_prompts, batch_size=32) if r2_prompts else None
    n_layers = int(_get_text_config(base_m).num_hidden_layers)
    base_sd = {k: v.detach().cpu() for k, v in base_m.state_dict().items()}
    del base_m
    torch.cuda.empty_cache()

    results = []
    for spec in z.models:
        name, mpath = spec.split('=', 1)
        m = load_hf_model(
            mpath, dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'),
        ).eval().to('cuda')
        patch_granite_mamba2_einsum(m, chunk_size=64)
        kl_math = exact_kl(lp_base_math, collect_logprobs(m, tok, math_prompts, batch_size=16))
        kl_arc = exact_kl(lp_base_arc, collect_logprobs(m, tok, arc_prompts, batch_size=32))
        kl_zh = exact_kl(lp_base_zh, collect_logprobs(m, tok, zh_prompts, batch_size=32))
        extra_kl = {}
        if lp_base_r1 is not None:
            extra_kl['kl_ring1_irrel'] = exact_kl(lp_base_r1, collect_logprobs(m, tok, r1_prompts, batch_size=16))
        if lp_base_r2 is not None:
            extra_kl['kl_ring2_notool'] = exact_kl(lp_base_r2, collect_logprobs(m, tok, r2_prompts, batch_size=32))
        sft_sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        del m
        torch.cuda.empty_cache()
        dr = compute_drift(base_sd, sft_sd, n_layers=n_layers)
        rec = dict(name=name, path=mpath, kl_math500=kl_math, kl_arc_c=kl_arc, kl_mgsm_zh=kl_zh) | extra_kl | dr
        results.append(rec)
        ex_s = f' R1={extra_kl["kl_ring1_irrel"]:.4f} R2={extra_kl["kl_ring2_notool"]:.4f}' if extra_kl else ''
        print(
            f'  [{name:22s}] KL: M500={kl_math:.4f} ARC={kl_arc:.4f} ZH={kl_zh:.4f}{ex_s} | '
            f'drift(e-3): emb={dr["rel_embed"]*1e3:.3f} early={dr["rel_early"]*1e3:.3f} '
            f'mid={dr["rel_mid"]*1e3:.3f} tail={dr["rel_tail"]*1e3:.3f} | L2={dr["l2_total"]:.3f}',
            flush=True,
        )

    z.out.parent.mkdir(parents=True, exist_ok=True)
    z.out.write_text(
        json.dumps(dict(base_model=str(z.base_model), elapsed_sec=round(time.perf_counter() - t0, 1), results=results), indent=2) + '\n',
        encoding='utf-8',
    )
    print(f'[audit_models] Saved {z.out} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
