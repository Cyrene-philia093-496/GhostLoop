"""Minimal GhostLoop Python API Quickstart & Step-0 Identity / Backward Verification.

Demonstrates and programmatically asserts:
1. Loading a supported HuggingFace CausalLM (standard Transformer or Hybrid Mamba-2 such as IBM Granite-4.0-H).
2. Attaching zero-init `GhostLoopModule` (~0.01% auxiliary params) to the last 8 layers.
3. Asserting exact Step-0 functional equivalence (`max |h_ghost - h_std| == 0.0`) between Pass-1 and GhostLoop.
4. Running one forward + backward step with symmetric Multi-Exit CE and asserting non-zero finite gradients
   reach both the scaffolding gates and backbone parameters.
5. Discarding `GhostLoopModule` so `model` remains a standard HuggingFace CausalLM.

Note: Full optimizer updates, BF16 `standard_hf/` export, and reload verification are covered by the toy CLI smoke
command in README.md (`ghostloop-train --train-file examples/toy_train.jsonl ...`).

Usage:
    python examples/quickstart_api.py --model Qwen/Qwen2.5-1.5B-Instruct
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ghostloop import (
    GhostLoopModule,
    chunked_dual_exit_loss,
    forward_ghostloop_train,
    forward_standard_train,
    load_hf_model,
    patch_granite_mamba2_einsum,
    resolve_ghostloop_preset,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=str, default='Qwen/Qwen2.5-1.5B-Instruct')
    ap.add_argument('--preset', choices=['none', 'auto', 'surgical', 'reasoning', 'hybrid_full'], default='auto')
    ap.add_argument('--tail-layers', type=int, default=None)
    ap.add_argument('--max-extra-passes', type=int, default=None)
    z = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        raise RuntimeError('GhostLoop uses a Triton online-softmax entropy kernel and requires a CUDA GPU.')

    tok = AutoTokenizer.from_pretrained(z.model, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = load_hf_model(z.model, dtype=torch.bfloat16).to(device)
    patch_granite_mamba2_einsum(model, chunk_size=64)

    preset_info = resolve_ghostloop_preset(
        model, preset=z.preset, tail_layers=z.tail_layers, max_extra_passes=z.max_extra_passes,
    )
    k_val = preset_info['tail_layers']
    r_val = preset_info['max_extra_passes']
    print(f'Preset={preset_info["preset"]} -> K={k_val}, R={r_val} ({preset_info["rationale"]})')

    # 1. Attach zero-initialized Tail-Loop scaffolding
    ghost = GhostLoopModule.from_model(
        model,
        tail_layers=k_val,
        max_extra_passes=r_val,
        rms_scale=False,
        device=device,
    )
    bb_n = sum(p.numel() for p in model.parameters())
    aux_n = sum(p.numel() for p in ghost.parameters())
    print(f'Loaded {z.model}: backbone={bb_n/1e9:.2f}B, GhostLoop scaffolding={aux_n:,} ({100*aux_n/bb_n:.4f}%)')

    # Prepare a tiny dummy batch
    prompt = 'User: What is 17 * 23?\nAssistant:\n'
    target = '<<RPC2>>{"fn":"multiply","args":{"a":17,"b":23}}<</RPC2>>'
    p_ids = tok.encode(prompt, add_special_tokens=False)
    t_ids = tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
    ids = torch.tensor([p_ids + t_ids], device=device)
    mask = torch.ones_like(ids)
    labels = torch.tensor([[-100] * len(p_ids) + t_ids], device=device)
    out_pred_mask = torch.zeros_like(labels, dtype=torch.bool)
    out_pred_mask[:, :-1] = labels[:, 1:].ne(-100)

    # 2. Verify exact Step-0 identity (zero-init gates guarantee identical output before step 1)
    model.eval()
    ghost.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        h_std = forward_standard_train(model, ids, mask, grad_checkpoint=False)
        h_gl, _ = forward_ghostloop_train(
            model, ids, mask, out_pred_mask, ghost,
            mode='topk', topk_cond_ratios=(0.65, 0.55, 0.50),
            freeze_backbone=True, grad_checkpoint=False, full_context=False,
        )
    max_diff = (h_std - h_gl).abs().max().item()
    print(f'Step-0 exact identity check: max |h_ghost - h_std| = {max_diff:.3e}')
    if max_diff != 0.0:
        raise AssertionError(f'Step-0 identity check failed: expected 0.0, got {max_diff:.3e}')

    # 3. Single training step (unfrozen symmetric Multi-Exit CE) + gradient assertions
    model.train()
    ghost.train()
    model.zero_grad(set_to_none=True)
    ghost.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h_final, info = forward_ghostloop_train(
            model, ids, mask, out_pred_mask, ghost,
            mode='topk', topk_cond_ratios=(0.65, 0.55, 0.50),
            return_pass1_norm=True, freeze_backbone=False, grad_checkpoint=True, full_context=False,
        )
        loss, stats = chunked_dual_exit_loss(
            model, h_final, info['h_pass1'], labels, info['step_masks'][0],
            pass1_ce_weight=0.35, detach_loop_lm_head=False, winner_gated=False,
        )
    loss.backward()
    gate_grad = 0.0 if ghost.attn_gate.grad is None else float(ghost.attn_gate.grad.abs().sum().item())
    bb_grad = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
    if not torch.isfinite(loss) or gate_grad <= 0.0 or bb_grad <= 0.0:
        raise AssertionError(f'Backward check failed: loss={loss.item()}, gate_grad={gate_grad}, bb_grad={bb_grad}')
    print(
        f'Backward OK | loss={loss.item():.4f} | ce_p1={stats["ce_p1"]:.4f} | ce_loop={stats["ce_final"]:.4f} '
        f'| gate_grad_l1={gate_grad:.3e}'
    )

    # 4. At export time, discard `ghost` so `model` stays a standard HF CausalLM
    del ghost
    print('PASS: Step-0 identity (0.0) & backward gradient checks passed. Run toy CLI to verify full export + reload.')


if __name__ == '__main__':
    main()
