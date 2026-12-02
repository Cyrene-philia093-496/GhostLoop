"""Unified 4-Arm Trainer for GhostLoop Cross-Architecture Validation (`pure` | `adapter` | `lora` | `ghostloop`).

Exact apples-to-apples controls:
- `pure`:      Standard full-parameter SFT (no freeze phase, no scaffolding).
- `adapter`:   80-step frozen shock absorber (parameter-matched shallow bottleneck) + Multi-Exit SFT.
- `lora`:      Standard LoRA SFT merged back via `merge_and_unload()` into standard HF weights.
- `ghostloop`: Original TailLoop-v1 (default) — 80-step frozen shock absorber (last-K-layer zero-init
               per-channel gates, ~0.01% params) + symmetric Multi-Exit SFT.

All four modes export a 100% standard HuggingFace BF16 CausalLM checkpoint (zero extra inference params/latency)!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ghostloop.scaffolding import (
    GhostLoopModule,
    ZeroInitShallowAdapter,
    _get_text_backbone,
    _get_text_config,
    chunked_dual_exit_loss,
    chunked_selected_ce,
    diagnose_step80_absorption,
    forward_ghostloop_train,
    forward_standard_train,
    load_hf_model,
    patch_granite_mamba2_einsum,
    resolve_ghostloop_preset,
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode_rows(
    rows: list[dict],
    tok,
    max_len: int = 512,
    source_name: str = 'dataset',
) -> list[tuple[list[int], list[int]]]:
    out = []
    eos_id = tok.eos_token_id
    for idx, r in enumerate(rows, 1):
        if not isinstance(r, dict) or not isinstance(r.get('prompt'), str) or not r['prompt'].strip():
            preview = json.dumps(r, ensure_ascii=False)[:80]
            raise ValueError(
                f"{source_name} line {idx}: missing non-empty string field 'prompt'. Preview: {preview!r}"
            )
        sol_raw = r.get('solution', r.get('completion'))
        if not isinstance(sol_raw, str) or not sol_raw.strip():
            preview = json.dumps(r, ensure_ascii=False)[:80]
            raise ValueError(
                f"{source_name} line {idx}: missing non-empty string field 'solution' (or 'completion'). Preview: {preview!r}"
            )
        prompt = r['prompt']
        sol = sol_raw
        # Prepend a single space ONLY for ASCII colon prompts (e.g. "Solution:"); keep Chinese "解答：" exact!
        sol_txt = (' ' + sol.lstrip()) if prompt.endswith(':') else sol
        p_ids = tok.encode(prompt, add_special_tokens=False)
        s_ids = tok.encode(sol_txt, add_special_tokens=False) + [eos_id]
        if len(p_ids) + len(s_ids) > max_len:
            s_ids = s_ids[:max(1, max_len - len(p_ids))]
        ids = p_ids + s_ids
        labels = [-100] * len(p_ids) + s_ids
        if any(x != -100 for x in labels[1:]):
            out.append((ids, labels))
    return out


def collate_batch(items: list[tuple[list[int], list[int]]], pad_id: int, device: str):
    max_l = max(len(x[0]) for x in items)
    B = len(items)
    ids = torch.full((B, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_l), dtype=torch.long)
    labels = torch.full((B, max_l), -100, dtype=torch.long)
    for i, (seq, lab) in enumerate(items):
        L = len(seq)
        pad_l = max_l - L
        ids[i, pad_l:] = torch.tensor(seq, dtype=torch.long)
        mask[i, pad_l:] = 1
        labels[i, pad_l:] = torch.tensor(lab, dtype=torch.long)
    if device.startswith('cuda'):
        return (
            ids.pin_memory().to(device, non_blocking=True),
            mask.pin_memory().to(device, non_blocking=True),
            labels.pin_memory().to(device, non_blocking=True),
        )
    return ids.to(device), mask.to(device), labels.to(device)


def make_out_pred_mask(labels: torch.Tensor) -> torch.Tensor:
    op = torch.zeros_like(labels, dtype=torch.bool)
    op[:, :-1] = labels[:, 1:].ne(-100)
    return op


@torch.no_grad()
def eval_val_ce(model, val_enc, pad_id: int, batch_size: int = 16) -> float:
    """Evaluate exact Pass-1 (standard N-layer straight-out) validation CE for apples-to-apples comparison."""
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for s in range(0, len(val_enc), batch_size):
        ids, mask, labels = collate_batch(val_enc[s:s + batch_size], pad_id, 'cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = forward_standard_train(model, ids, mask, grad_checkpoint=False)
            loss, n = chunked_selected_ce(model, h, labels, chunk_size=512, detach_lm_head=True)
        tot_loss += float(loss.item()) * n
        tot_tok += n
    model.train()
    return round(tot_loss / max(1, tot_tok), 4)


@torch.no_grad()
def eval_val_ghostloop(
    model,
    aux_mod: GhostLoopModule,
    val_enc,
    pad_id: int,
    batch_size: int = 16,
    topk_ratios: tuple[float, ...] = (0.35, 0.35, 0.35),
    full_context: bool = True,
) -> dict[str, float]:
    """Evaluate both Pass-1 straight-out AND GhostLoop deep-exit CE/win-rate/dH on validation set."""
    model.eval()
    aux_mod.eval()
    tot_f, tot_1, tot_tok = 0.0, 0.0, 0
    win_weighted, dh_weighted = 0.0, 0.0
    for s in range(0, len(val_enc), batch_size):
        ids, mask, labels = collate_batch(val_enc[s:s + batch_size], pad_id, 'cuda')
        op = make_out_pred_mask(labels)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h_f, info = forward_ghostloop_train(
                model, ids, mask, op, aux_mod,
                mode='topk', topk_cond_ratios=topk_ratios, explore_eps=0.0,
                return_pass1_norm=True, freeze_backbone=True, grad_checkpoint=False,
                full_context=full_context,
            )
            _, st = chunked_dual_exit_loss(
                model, h_f, info['h_pass1'], labels, info['step_masks'][0],
                pass1_ce_weight=0.35, kd_weight=0.0, detach_loop_lm_head=True, winner_gated=False,
                chunk_size=512,
            )
        n = int(st['n_tok'])
        tot_f += st['ce_final'] * n
        tot_1 += st['ce_p1'] * n
        win_weighted += st['win_pct'] * n
        dh_weighted += st['dH_bounced'] * n
        tot_tok += n
    model.train()
    aux_mod.train()
    d = max(1, tot_tok)
    return dict(
        val_ce_p1=round(tot_1 / d, 4),
        val_ce_loop=round(tot_f / d, 4),
        val_win_pct=round(win_weighted / d, 1),
        val_dH=round(dh_weighted / d, 4),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=str, required=True,
                    help='HuggingFace model ID (e.g. Qwen/Qwen2.5-1.5B-Instruct) or local directory path.')
    ap.add_argument('--train-file', type=Path, required=True)
    ap.add_argument('--val-file', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mode', choices=['pure', 'adapter', 'ghostloop', 'lora'], required=True)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--backbone-lr', type=float, default=3.0e-6)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=32)
    ap.add_argument('--lora-targets', type=str, default='auto',
                    help='Comma-separated LoRA target linear modules or "auto".')
    ap.add_argument('--aux-lr', type=float, default=2.5e-3)
    ap.add_argument('--aux-wd', type=float, default=0.0,
                    help='Weight decay on zero-init gate/entry params after unfreezing (default 0.0 for TailLoop-v1).')
    ap.add_argument('--freeze-steps', type=int, default=80)
    ap.add_argument('--pass1-ce-weight', type=float, default=0.35)
    ap.add_argument('--dismantle-start', type=float, default=1.0,
                    help='Unfrozen progress fraction where progressive dismantling alpha: 1->0 begins (>=1.0 disables; default 1.0 for TailLoop-v1).')
    ap.add_argument('--dismantle-end', type=float, default=0.95,
                    help='Unfrozen progress fraction where alpha reaches 0.0 (only active if --dismantle-start < 1.0).')
    ap.add_argument('--kd-weight', type=float, default=0.0,
                    help='Optional winner-only KL distillation weight (default 0.0 for clean symmetric CE).')
    ap.add_argument('--lose-loop-weight', type=float, default=0.15,
                    help='Optional losing-token feedback weight (only used if --winner-gate is enabled).')
    ap.add_argument('--preset', choices=['none', 'auto', 'surgical', 'reasoning', 'hybrid_full'], default='none',
                    help=(
                        'v0.2 Architecture x Task-Type preset for (tail_layers, max_extra_passes): '
                        'none (v0.1 default K=8,R=3) | '
                        'surgical (Full-Attn K=1,R=1 GhostLoop-Micro; Hybrid K=N,R=3) | '
                        'reasoning (Full-Attn K=8,R=3; Hybrid K=2-attn-blocks,R=3) | '
                        'hybrid_full (K=N,R=3 for OOD surge) | '
                        'auto (Full-Attn K=1,R=1 + Step-80 deep-reasoning guard; Hybrid K=2-attn-blocks,R=3).'
                    ))
    ap.add_argument('--tail-layers', type=int, default=None,
                    help='Number of shared tail layers K (overrides --preset; defaults to 8 when --preset none).')
    ap.add_argument('--loop-start', type=int, default=None,
                    help='Optional loop block start layer index (default None = last `tail-layers`, e.g. 12 for MidLoop ablation).')
    ap.add_argument('--max-extra-passes', type=int, default=None,
                    help='Max extra refinement passes R (overrides --preset; defaults to 3 when --preset none).')
    ap.add_argument('--tau-h', type=float, default=0.15)
    ap.add_argument('--adaptive-topk', action='store_true',
                    help='Threshold-free adaptive Top-k annealing all the way to the end (optional ablation).')
    ap.add_argument('--full-context', action='store_true',
                    help='Enable experimental full-context tail attention (default False: verified compacted TailLoop-v1).')
    ap.add_argument('--rms-scale', action='store_true',
                    help='Enable experimental dimensionless RMS residual/gate scaling (default False: TailLoop-v1).')
    ap.add_argument('--detach-loop-lm', action='store_true',
                    help='Enable experimental lm_head.detach() on loop exit (default False: TailLoop-v1).')
    ap.add_argument('--no-full-context', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--no-rms-scale', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--no-detach-loop-lm', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--winner-gate', action='store_true',
                    help='Enable experimental asymmetric winner-gated loss (default False: clean symmetric Multi-Exit).')
    ap.add_argument('--local-files-only', action='store_true',
                    help='Load model/tokenizer strictly from local cache without network access.')
    ap.add_argument('--force-loop-ckpt', action='store_true',
                    help='Force gradient checkpointing inside compacted GhostLoop passes (saves VRAM on <=24GB GPUs).')
    ap.add_argument('--init-aux-ckpt', type=Path, default=None,
                    help='Optional previous-stage `aux_scaffolding.pt` checkpoint for scaffolding reuse experiments.')
    ap.add_argument('--init-aux-mode',
                    choices=['full', 'zero_gate', 'sync_norm', 'damped', 'damped_sync_norm', 'pass_embed_only', 'gate_only_sync_norm'],
                    default='full',
                    help='How to load `--init-aux-ckpt`: full | zero_gate | sync_norm | damped | damped_sync_norm | pass_embed_only | gate_only_sync_norm.')
    ap.add_argument('--init-aux-gate-scale', type=float, default=0.25,
                    help='Gate/pass_embed damping multiplier when `--init-aux-mode damped`.')
    ap.add_argument('--freeze-aux', action='store_true',
                    help='Freeze auxiliary scaffolding weights throughout training (forces freeze_steps=0).')
    ap.add_argument('--max-len', type=int, default=576)
    ap.add_argument('--seed', type=int, default=42)
    z = ap.parse_args()

    full_context = bool(z.full_context) and (not z.no_full_context)
    rms_scale = bool(z.rms_scale) and (not z.no_rms_scale)
    detach_loop_lm = bool(z.detach_loop_lm) and (not z.no_detach_loop_lm)
    winner_gate = bool(z.winner_gate)
    local_only = bool(z.local_files_only) or (os.environ.get('HF_HUB_OFFLINE', '0') == '1')

    if not torch.cuda.is_available():
        raise RuntimeError(
            'GhostLoop training requires a Linux + NVIDIA CUDA GPU (triton>=3.0.0). '
            'See README §Installation for platform and VRAM requirements.'
        )
    if z.batch_size < 1:
        raise ValueError(f'--batch-size must be >= 1, got {z.batch_size}')

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(z.seed)
    random.seed(z.seed)
    z.out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(z.model, local_files_only=local_only, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    tr_enc = encode_rows(load_jsonl(z.train_file), tok, max_len=z.max_len, source_name=str(z.train_file))
    va_enc = encode_rows(load_jsonl(z.val_file), tok, max_len=z.max_len, source_name=str(z.val_file))
    if len(tr_enc) == 0:
        raise ValueError(f'No valid training examples encoded from {z.train_file}')
    if len(va_enc) == 0:
        raise ValueError(f'No valid validation examples encoded from {z.val_file}')
    if len(tr_enc) < z.batch_size:
        print(
            f'[ghostloop] WARNING: train size ({len(tr_enc)}) < batch_size ({z.batch_size}); '
            f'shrinking effective batch_size to {len(tr_enc)}',
            flush=True,
        )
        z.batch_size = len(tr_enc)

    model = load_hf_model(z.model, dtype=torch.bfloat16, local_files_only=local_only)
    if z.mode != 'lora':
        if hasattr(model, 'model') and hasattr(model.model, 'visual'):
            for p in model.parameters():
                p.requires_grad_(False)
            text_bb = _get_text_backbone(model)
            for p in text_bb.parameters():
                p.data = p.data.float()
                p.requires_grad_(True)
            for p in model.lm_head.parameters():
                p.data = p.data.float()
                p.requires_grad_(True)
        else:
            for p in model.parameters():
                p.data = p.data.float()
                p.requires_grad_(True)
    model = model.to('cuda')
    n_patched = patch_granite_mamba2_einsum(model, chunk_size=64)
    if n_patched > 0:
        print(f'[ghostloop] Patched {n_patched} Granite Mamba-2 layers with exact Tensor-Core einsum SSD (chunk_size=64)', flush=True)

    text_cfg = _get_text_config(model)
    hidden_size = int(text_cfg.hidden_size)
    preset_info = resolve_ghostloop_preset(
        model,
        preset=z.preset,
        tail_layers=z.tail_layers,
        max_extra_passes=z.max_extra_passes,
    )
    arch_info = preset_info['arch']
    z.tail_layers = preset_info['tail_layers']
    z.max_extra_passes = preset_info['max_extra_passes']
    if z.mode in ('ghostloop', 'adapter'):
        ov_s = ' [explicit K/R override]' if preset_info['overridden'] else ''
        print(
            f'[ghostloop:arch] {arch_info["hybrid_kind"]} '
            f'(N={arch_info["n_layers"]}, linear={100*arch_info["linear_ratio"]:.0f}%, '
            f'full_attn={arch_info["n_full_attn"]}) -> '
            f'preset={preset_info["preset"]} => K={z.tail_layers}, R={z.max_extra_passes}{ov_s} | '
            f'{preset_info["rationale"]}',
            flush=True,
        )
    aux_mod = None
    lora_targets_used: list[str] | None = None
    if z.mode == 'lora':
        from peft import LoraConfig, get_peft_model
        if z.lora_targets == 'auto':
            mtype = getattr(model.config, 'model_type', '')
            if mtype == 'granitemoehybrid':
                lora_targets_used = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj', 'out_proj', 'input_linear', 'output_linear']
            else:
                lora_targets_used = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
        else:
            lora_targets_used = [x.strip() for x in z.lora_targets.split(',') if x.strip()]
        lcfg = LoraConfig(
            r=z.lora_r,
            lora_alpha=z.lora_alpha,
            lora_dropout=0.0,
            bias='none',
            target_modules=lora_targets_used,
            task_type='CAUSAL_LM',
        )
        model = get_peft_model(model, lcfg)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    elif z.mode == 'ghostloop':
        aux_mod = GhostLoopModule.from_model(
            model,
            tail_layers=z.tail_layers,
            max_extra_passes=z.max_extra_passes,
            rms_scale=rms_scale,
            loop_start=z.loop_start,
            device='cuda',
        )
        if z.init_aux_ckpt is not None:
            prev_sd = torch.load(str(z.init_aux_ckpt), map_location='cpu', weights_only=True)
            cur_sd = aux_mod.state_dict()
            gate_keys = {'pass_embed', 'attn_gate', 'mlp_gate'}
            norm_keys = {'in_norm_weight', 'post_norm_weight'}
            with torch.no_grad():
                for k, v in prev_sd.items():
                    if k not in cur_sd:
                        continue
                    if cur_sd[k].shape != v.shape:
                        raise ValueError(
                            f'Incompatible `--init-aux-ckpt` shape for {k}: ckpt {tuple(v.shape)} vs current {tuple(cur_sd[k].shape)}'
                        )
                    if z.init_aux_mode == 'full':
                        cur_sd[k].copy_(v.to(cur_sd[k].device, dtype=cur_sd[k].dtype))
                    elif z.init_aux_mode == 'zero_gate' and k in norm_keys:
                        cur_sd[k].copy_(v.to(cur_sd[k].device, dtype=cur_sd[k].dtype))
                    elif z.init_aux_mode == 'sync_norm' and k in gate_keys:
                        cur_sd[k].copy_(v.to(cur_sd[k].device, dtype=cur_sd[k].dtype))
                    elif z.init_aux_mode == 'damped':
                        t_v = v.to(cur_sd[k].device, dtype=cur_sd[k].dtype)
                        if k in gate_keys:
                            t_v = t_v * float(z.init_aux_gate_scale)
                        cur_sd[k].copy_(t_v)
                    elif z.init_aux_mode == 'damped_sync_norm' and k in gate_keys:
                        t_v = v.to(cur_sd[k].device, dtype=cur_sd[k].dtype) * float(z.init_aux_gate_scale)
                        cur_sd[k].copy_(t_v)
                    elif z.init_aux_mode == 'pass_embed_only' and k == 'pass_embed':
                        cur_sd[k].copy_(v.to(cur_sd[k].device, dtype=cur_sd[k].dtype))
                    elif z.init_aux_mode == 'gate_only_sync_norm' and k in {'attn_gate', 'mlp_gate'}:
                        cur_sd[k].copy_(v.to(cur_sd[k].device, dtype=cur_sd[k].dtype))
            print(
                f'[ghostloop] Loaded aux scaffolding from {z.init_aux_ckpt} '
                f'(mode={z.init_aux_mode}, gate_scale={z.init_aux_gate_scale}, freeze_aux={z.freeze_aux})',
                flush=True,
            )
        if z.freeze_aux:
            for p in aux_mod.parameters():
                p.requires_grad_(False)
    elif z.mode == 'adapter':
        # Match GhostLoopModule param budget: (max_extra * tail * 4 + max_extra) * D
        # Adapter params = 2 * D * r + 3 * D + r -> solve for exact matched rank r
        target_p = (z.max_extra_passes * z.tail_layers * 4 + z.max_extra_passes) * hidden_size
        rank = max(16, int(round((target_p - 3 * hidden_size) / (2 * hidden_size + 1))))
        aux_mod = ZeroInitShallowAdapter(hidden_size=hidden_size, rank=rank).to('cuda')

    core_model = model.base_model.model if z.mode == 'lora' else model
    trainable_bb_params = [p for p in model.parameters() if p.requires_grad]
    aux_params = sum(p.numel() for p in aux_mod.parameters()) if aux_mod is not None else (
        sum(p.numel() for p in trainable_bb_params) if z.mode == 'lora' else 0
    )
    if hasattr(core_model, 'model') and hasattr(core_model.model, 'language_model'):
        bb_params = sum(p.numel() for p in core_model.model.language_model.parameters())
    else:
        bb_params = sum(p.numel() for p in core_model.parameters())
    freeze_steps = 0 if (z.mode in ('pure', 'lora') or z.freeze_aux) else z.freeze_steps
    steps_per_epoch = max(1, len(tr_enc) // z.batch_size)
    unfrozen_steps = max(1, int(round(steps_per_epoch * z.epochs)))
    total_steps = freeze_steps + unfrozen_steps

    v2_tag = ''
    if z.mode == 'ghostloop' and aux_mod is not None:
        ls = aux_mod.loop_start
        le = ls + aux_mod.tail_layers - 1
        if not full_context and not rms_scale and not detach_loop_lm and z.dismantle_start >= 1.0 and not winner_gate:
            recipe = 'ghostloop_micro' if (z.tail_layers == 1 and z.max_extra_passes == 1) else 'tailloop_v1'
        else:
            recipe = 'custom'
        reuse_s = f', init_aux={z.init_aux_mode}' if z.init_aux_ckpt is not None else ''
        if z.freeze_aux:
            reuse_s += ', freeze_aux=True'
        v2_tag = (
            f' | {recipe}(L{ls}..L{le}, full_ctx={full_context}, rms={rms_scale}, det_lm={detach_loop_lm}, '
            f'dismantle={z.dismantle_start:.2f}->{z.dismantle_end:.2f}, sym_me={not winner_gate}, aux_wd={z.aux_wd}{reuse_s})'
        )
    elif z.mode == 'lora':
        v2_tag = f' | lora(r={z.lora_r}, alpha={z.lora_alpha}, targets={len(lora_targets_used or [])})'
    model_label = Path(z.model.rstrip('/\\')).name
    print(
        f'[ghostloop:{z.mode}] model={model_label} (bb={bb_params/1e9:.2f}B, aux={aux_params:,} = {100*aux_params/bb_params:.4f}%) | '
        f'train={len(tr_enc)}, val={len(va_enc)} | freeze={freeze_steps} + {unfrozen_steps} steps (ep={z.epochs:g}) | '
        f'lr={z.backbone_lr:.1e}, aux_lr={z.aux_lr:.1e}, seed={z.seed}{v2_tag}',
        flush=True,
    )

    param_groups = [{'params': trainable_bb_params, 'lr': z.backbone_lr, 'weight_decay': 0.01}]
    aux_gate_group_idx = None
    if z.mode == 'ghostloop' and aux_mod is not None and (not z.freeze_aux):
        # Decay ONLY zero-init gate/entry params after unfreezing; NEVER decay cloned RMSNorm weights!
        gate_params = [aux_mod.pass_embed, aux_mod.attn_gate, aux_mod.mlp_gate]
        norm_params = [aux_mod.in_norm_weight, aux_mod.post_norm_weight]
        aux_gate_group_idx = len(param_groups)
        param_groups.append({'params': gate_params, 'lr': z.aux_lr, 'weight_decay': 0.0})
        param_groups.append({'params': norm_params, 'lr': z.aux_lr, 'weight_decay': 0.0})
    elif aux_mod is not None and (not z.freeze_aux):
        param_groups.append({'params': list(aux_mod.parameters()), 'lr': z.aux_lr, 'weight_decay': 0.0})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)

    def set_lr(step: int) -> None:
        if step < freeze_steps:
            opt.param_groups[0]['lr'] = 0.0
            warm_a = max(8, int(0.15 * freeze_steps))
            ma = float(step + 1) / float(warm_a) if step < warm_a else 1.0
            for gi in range(1, len(opt.param_groups)):
                opt.param_groups[gi]['lr'] = z.aux_lr * ma
            if aux_gate_group_idx is not None:
                opt.param_groups[aux_gate_group_idx]['weight_decay'] = 0.0
            return
        eff_step = step - freeze_steps
        eff_total = max(1, total_steps - freeze_steps)
        eff_warm = max(12, int(0.06 * eff_total))
        if eff_step < eff_warm:
            mult_bb = float(eff_step + 1) / float(eff_warm)
        else:
            prog = float(eff_step - eff_warm) / float(max(1, eff_total - eff_warm))
            mult_bb = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]['lr'] = z.backbone_lr * mult_bb
        if len(opt.param_groups) > 1:
            prog_g = float(eff_step) / float(eff_total)
            # Keep gates plastic after unfreezing (0.80 -> 0.10) instead of abrupt 0.50 drop
            mult_g = 0.1 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * prog_g))
            for gi in range(1, len(opt.param_groups)):
                opt.param_groups[gi]['lr'] = z.aux_lr * mult_g
            if aux_gate_group_idx is not None:
                opt.param_groups[aux_gate_group_idx]['weight_decay'] = z.aux_wd

    # Exact paired batch schedule across all 3 modes!
    batch_schedule: list[list[tuple[list[int], list[int]]]] = []
    if freeze_steps > 0:
        rng_w = random.Random(z.seed - 77)
        order_w = list(range(len(tr_enc)))
        rng_w.shuffle(order_w)
        for bi in range(freeze_steps):
            s_i = (bi * z.batch_size) % (steps_per_epoch * z.batch_size)
            batch_schedule.append([tr_enc[order_w[s_i + j]] for j in range(z.batch_size)])
    n_full_ep = max(1, int(math.ceil(z.epochs)))
    added_unfrozen = 0
    for ep in range(n_full_ep):
        rng_ep = random.Random(z.seed + ep * 1009)
        order = list(range(len(tr_enc)))
        rng_ep.shuffle(order)
        for bi in range(steps_per_epoch):
            if added_unfrozen >= unfrozen_steps:
                break
            batch_schedule.append([tr_enc[order[bi * z.batch_size + j]] for j in range(z.batch_size)])
            added_unfrozen += 1
    assert len(batch_schedule) == total_steps

    v0 = eval_val_ce(core_model, va_enc, tok.pad_token_id, batch_size=z.batch_size)
    if z.mode == 'ghostloop' and aux_mod is not None and z.init_aux_ckpt is not None:
        vr0 = eval_val_ghostloop(
            model, aux_mod, va_enc, tok.pad_token_id,
            batch_size=z.batch_size, full_context=full_context,
        )
        print(
            f'  Step 0 val_ce_p1={v0:.4f} | init_aux val_ce_loop={vr0["val_ce_loop"]:.4f} '
            f'(dCE={vr0["val_ce_loop"]-vr0["val_ce_p1"]:+.4f}) | win={vr0["val_win_pct"]:.1f}% dH={vr0["val_dH"]:+.4f}',
            flush=True,
        )
        val_hist = [dict(step=0, **vr0)]
    else:
        print(f'  Step 0 val_ce_p1={v0:.4f}', flush=True)
        val_hist = [dict(step=0, val_ce_p1=v0)]
    if z.mode == 'ghostloop' and v0 < 0.8:
        print(
            f'  [ghostloop:diag] Low initial shock (val_ce_p1={v0:.4f} < 0.80). '
            'Standard `--mode pure` SFT is usually faster and stronger on Non-Math retention.',
            flush=True,
        )
    step80_diag: dict | None = None
    t0 = time.perf_counter()
    tgt_cond = (0.42, 0.44, 0.44)

    model.train()
    if aux_mod is not None:
        aux_mod.train()

    bb_frozen = False
    for step, batch_items in enumerate(batch_schedule):
        ids, mask, labels = collate_batch(batch_items, tok.pad_token_id, 'cuda')
        op = make_out_pred_mask(labels)
        set_lr(step)
        opt.zero_grad(set_to_none=True)

        in_freeze = (step < freeze_steps)
        if in_freeze != bb_frozen:
            for p in opt.param_groups[0]['params']:
                p.requires_grad_(not in_freeze)
            bb_frozen = in_freeze
        gstep = step + 1
        is_log_step = (freeze_steps > 0 and gstep == freeze_steps) or (gstep % 75 == 0) or (gstep == total_steps)
        use_me = (z.pass1_ce_weight > 0.0) and (not in_freeze) and (z.mode not in ('pure', 'lora'))
        de_stats = None

        with torch.autocast('cuda', dtype=torch.bfloat16):
            if z.mode in ('pure', 'lora'):
                h = forward_standard_train(core_model, ids, mask, grad_checkpoint=True)
                ce_final, _ = chunked_selected_ce(
                    core_model, h, labels, chunk_size=512, detach_lm_head=(z.mode == 'lora'),
                )
                ce_p1 = ce_final.detach()
                loss = ce_final
                info = None
            elif z.mode == 'adapter':
                if in_freeze:
                    with torch.no_grad():
                        h_p1 = forward_standard_train(model, ids, mask, grad_checkpoint=False)
                    h_f = aux_mod(h_p1.detach())
                    ce_final, _ = chunked_selected_ce(model, h_f, labels, chunk_size=512, detach_lm_head=True)
                    ce_p1 = ce_final.detach()
                    loss = ce_final
                else:
                    h_p1 = forward_standard_train(model, ids, mask, grad_checkpoint=True)
                    h_f = aux_mod(h_p1)
                    ce_final, _ = chunked_selected_ce(model, h_f, labels, chunk_size=512)
                    ce_p1, _ = chunked_selected_ce(model, h_p1, labels, chunk_size=512)
                    loss = (ce_final + z.pass1_ce_weight * ce_p1) / (1.0 + z.pass1_ce_weight)
                info = None
            else:
                loop_alpha = 1.0
                if in_freeze:
                    t = step / max(1, freeze_steps - 1)
                    r_mode = 'topk'
                    c_ratios = (0.80 - 0.25 * t, 0.65 - 0.20 * t, 0.55 - 0.15 * t)
                    r_eps = 0.08
                else:
                    eff_frac = (step - freeze_steps) / max(1, total_steps - freeze_steps - 1)
                    if z.dismantle_start < 1.0 and eff_frac > z.dismantle_start:
                        if eff_frac >= z.dismantle_end:
                            loop_alpha = 0.0
                        else:
                            dp = (eff_frac - z.dismantle_start) / max(1e-6, z.dismantle_end - z.dismantle_start)
                            loop_alpha = 0.5 * (1.0 + math.cos(math.pi * dp))
                    if z.adaptive_topk:
                        # Threshold-free full-epoch entropy-ranked Top-k annealing:
                        # focuses smoothly from 55% -> 15% (Pass-2), 45% -> 30% (Pass-3), 40% -> 30% (Pass-4)
                        r_mode = 'topk'
                        c_ratios = (
                            0.55 - (0.55 - 0.15) * eff_frac,
                            0.45 - (0.45 - 0.30) * eff_frac,
                            0.40 - (0.40 - 0.30) * eff_frac,
                        )
                        r_eps = 0.04 if (step % 7 == 0) else 0.02
                    elif eff_frac < 0.70:
                        t = eff_frac / 0.70
                        r_mode = 'topk'
                        c_ratios = (
                            0.65 - (0.65 - tgt_cond[0]) * t,
                            0.55 - (0.55 - tgt_cond[1]) * t,
                            0.50 - (0.50 - tgt_cond[2]) * t,
                        )
                        r_eps = 0.10 if (step % 7 == 0) else 0.05
                    else:
                        r_mode = 'threshold'
                        c_ratios = tgt_cond
                        r_eps = 0.05

                h, info = forward_ghostloop_train(
                    model, ids, mask, op, aux_mod,
                    mode=r_mode, tau_h=z.tau_h, topk_cond_ratios=c_ratios, explore_eps=r_eps,
                    return_pass1_norm=use_me, freeze_backbone=in_freeze, grad_checkpoint=True,
                    full_context=full_context, loop_scale=loop_alpha,
                    loop_grad_checkpoint=(True if z.force_loop_ckpt else None),
                )
                if use_me:
                    if loop_alpha <= 0.0:
                        ce_p1, _ = chunked_selected_ce(model, info['h_pass1'], labels, chunk_size=512)
                        ce_final = ce_p1.detach()
                        loss = ce_p1
                        de_stats = dict(ce_final=float(ce_p1.item()), ce_p1=float(ce_p1.item()), kd=0.0, win_pct=0.0, dH_bounced=0.0)
                    else:
                        w_f = loop_alpha / (1.0 + z.pass1_ce_weight)
                        loss, de_stats = chunked_dual_exit_loss(
                            model, h, info['h_pass1'], labels, info['step_masks'][0],
                            pass1_ce_weight=z.pass1_ce_weight,
                            loop_loss_weight=w_f,
                            kd_weight=z.kd_weight,
                            lose_loop_weight=z.lose_loop_weight,
                            detach_loop_lm_head=detach_loop_lm,
                            winner_gated=winner_gate,
                            chunk_size=512,
                            compute_stats=(is_log_step or winner_gate),
                        )
                        if is_log_step or winner_gate:
                            ce_final = torch.tensor(de_stats['ce_final'], device='cuda')
                            ce_p1 = torch.tensor(de_stats['ce_p1'], device='cuda')
                        else:
                            ce_final = loss.detach()
                            ce_p1 = ce_final
                else:
                    ce_final, _ = chunked_selected_ce(
                        model, h, labels, chunk_size=512, detach_lm_head=(in_freeze or detach_loop_lm),
                    )
                    ce_p1 = ce_final.detach()
                    loss = ce_final

        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at step {step}')

        loss.backward()
        if not in_freeze:
            bb_p = [p for p in opt.param_groups[0]['params'] if p.requires_grad and p.grad is not None]
            if bb_p:
                torch.nn.utils.clip_grad_norm_(bb_p, 1.0)
        if len(opt.param_groups) > 1:
            aux_p = [p for g in opt.param_groups[1:] for p in g['params'] if p.requires_grad and p.grad is not None]
            if aux_p:
                torch.nn.utils.clip_grad_norm_(aux_p, 1.0)
        opt.step()

        if is_log_step:
            dt = time.perf_counter() - t0
            extra = ''
            if z.mode == 'ghostloop' and info is not None:
                gn = [round(float(aux_mod.attn_gate[r].abs().mean().item()), 4) for r in range(z.max_extra_passes)]
                rates = [round(100.0 * float(info['step_masks'][r][op].float().mean().item()), 1) for r in range(z.max_extra_passes)]
                extra = f' | a={loop_alpha:.2f} P={rates}% | |ag|={gn}'
                if de_stats is not None:
                    extra += f' | win={de_stats["win_pct"]:.1f}% dH={de_stats["dH_bounced"]:+.3f}'
            elif z.mode == 'adapter':
                extra = f' | |W_up|={float(aux_mod.up.weight.abs().mean().item()):.4f}'
            print(
                f'  [{z.mode:9s}] step {gstep:3d}/{total_steps} | ce={ce_final.item():.4f} ce1={ce_p1.item():.4f} | '
                f'lr={opt.param_groups[0]["lr"]:.2e}{extra} | {dt:.1f}s',
                flush=True,
            )
        if (freeze_steps > 0 and gstep == freeze_steps and z.mode == 'ghostloop') or gstep == total_steps or (gstep % 200 == 0 and gstep > freeze_steps):
            if z.mode == 'ghostloop' and aux_mod is not None:
                vr = eval_val_ghostloop(
                    model, aux_mod, va_enc, tok.pad_token_id,
                    batch_size=z.batch_size, full_context=full_context,
                )
                val_hist.append(dict(step=gstep, **vr))
                print(
                    f'    -> VAL @{gstep}: val_ce_p1={vr["val_ce_p1"]:.4f} | val_ce_loop={vr["val_ce_loop"]:.4f} '
                    f'(dCE={vr["val_ce_loop"]-vr["val_ce_p1"]:+.4f}) | win={vr["val_win_pct"]:.1f}% dH={vr["val_dH"]:+.4f}',
                    flush=True,
                )
                if freeze_steps > 0 and gstep == freeze_steps:
                    step80_diag = diagnose_step80_absorption(
                        vr['val_ce_p1'],
                        vr['val_ce_loop'],
                        vr['val_dH'],
                        is_hybrid=bool(arch_info['is_hybrid']),
                        tail_layers=z.tail_layers,
                        max_extra_passes=z.max_extra_passes,
                        freeze_steps=freeze_steps,
                    )
                    print(f'    -> [ghostloop:diag] {step80_diag["message"]}', flush=True)
            else:
                vp1 = eval_val_ce(core_model, va_enc, tok.pad_token_id, batch_size=z.batch_size)
                val_hist.append(dict(step=gstep, val_ce_p1=vp1))
                print(f'    -> VAL @{gstep}: val_ce_p1={vp1:.4f}', flush=True)

    # Export 100% standard HuggingFace BF16 checkpoint (scaffolding/LoRA completely merged or removed!)
    export_dir = z.out / 'standard_hf'
    export_dir.mkdir(parents=True, exist_ok=True)
    if z.mode == 'lora':
        export_model = model.merge_and_unload()
    else:
        export_model = model
    export_model.eval()
    export_model.to(dtype=torch.bfloat16)
    export_model.save_pretrained(str(export_dir), safe_serialization=True)
    tok.save_pretrained(str(export_dir))
    if aux_mod is not None:
        torch.save(
            {k: v.detach().cpu() for k, v in aux_mod.state_dict().items()},
            z.out / 'aux_scaffolding.pt',
        )

    meta = dict(
        mode=z.mode,
        preset=z.preset,
        version=(
            ('ghostloop_micro' if (z.tail_layers == 1 and z.max_extra_passes == 1) else 'tailloop_v1')
            if (z.mode == 'ghostloop' and not full_context and not rms_scale and not detach_loop_lm and z.dismantle_start >= 1.0 and not winner_gate)
            else ('custom' if z.mode == 'ghostloop' else 'v1')
        ),
        base_model=str(z.model),
        arch_info=arch_info,
        step80_diagnosis=step80_diag,
        seed=z.seed,
        epochs=z.epochs,
        steps=total_steps,
        freeze_steps=freeze_steps,
        backbone_lr=z.backbone_lr,
        aux_lr=z.aux_lr,
        aux_wd=z.aux_wd,
        lora_r=(z.lora_r if z.mode == 'lora' else None),
        lora_alpha=(z.lora_alpha if z.mode == 'lora' else None),
        lora_targets=lora_targets_used,
        loop_start=(aux_mod.loop_start if (z.mode == 'ghostloop' and aux_mod is not None) else None),
        tail_layers=z.tail_layers,
        max_extra_passes=z.max_extra_passes,
        dismantle_start=z.dismantle_start,
        dismantle_end=z.dismantle_end,
        batch_size=z.batch_size,
        max_len=z.max_len,
        adaptive_topk=z.adaptive_topk,
        full_context=full_context,
        rms_scale=rms_scale,
        detach_loop_lm=detach_loop_lm,
        winner_gate=winner_gate,
        kd_weight=z.kd_weight,
        lose_loop_weight=z.lose_loop_weight,
        init_aux_ckpt=(str(z.init_aux_ckpt) if z.init_aux_ckpt is not None else None),
        init_aux_mode=(z.init_aux_mode if z.init_aux_ckpt is not None else None),
        init_aux_gate_scale=(z.init_aux_gate_scale if (z.init_aux_ckpt is not None and z.init_aux_mode in ('damped', 'damped_sync_norm')) else None),
        freeze_aux=z.freeze_aux,
        aux_params=aux_params,
        elapsed_sec=round(time.perf_counter() - t0, 1),
        val_history=val_hist,
    )
    (z.out / 'train_meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[ghostloop:{z.mode}] DONE in {meta["elapsed_sec"]}s | Standard HF exported to {export_dir}', flush=True)


if __name__ == '__main__':
    main()
