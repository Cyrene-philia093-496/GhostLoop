"""GhostLoop (幽灵尾环) Module for Standard Transformer & Hybrid Mamba-2 HuggingFace CausalLMs.

Supports HuggingFace decoder backbones exposing `model.model.{embed_tokens, layers, norm}` and
`model.lm_head`, with layers exposing `input_layernorm`, `post_attention_layernorm`, (`self_attn`
or `mamba`), and (`mlp` or `shared_mlp`) — end-to-end verified on `Qwen2.5`, `Qwen3`, and
`IBM Granite-4.0-H` (Mamba-2 + Attention).

Core idea:
- Pass-1 runs the full standard N-layer backbone (`L0..L_{N-1}`).
- Exact FP32 Shannon entropy `H_1` over the full vocabulary is computed via a Triton online-softmax
  kernel ONLY on output-predicting positions (zero `[B, T, V]` FP32 materialization).
- High-entropy tokens are sparsely compacted and bounced back through the LAST `tail_layers`
  (e.g. `L20..L27` on 28L Qwen2.5-1.5B) up to `max_extra_passes=3` times using zero-init
  per-channel gating (`tanh(alpha)`), sharing all backbone weights.
- At inference time, `GhostLoopModule` is simply discarded — leaving a 100% standard HuggingFace
  model with ZERO extra parameters and ZERO latency overhead.
"""
from __future__ import annotations

import inspect
from typing import Any
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask

try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_CAUSAL_MASK_PARAMS = set(inspect.signature(create_causal_mask).parameters)
_SLIDING_WINDOW_WARNED: set[str] = set()


def _build_causal_mask(
    config: Any,
    input_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
) -> torch.Tensor | None:
    """Version-tolerant wrapper around `transformers.masking_utils.create_causal_mask`.

    Supports both `transformers==4.56.x` (where `cache_position` is required) and `5.x`
    (where `cache_position` is optional and the embedding kwarg may be `input_embeds` or `inputs_embeds`).
    """
    kwargs: dict[str, Any] = {
        'config': config,
        'attention_mask': attention_mask,
        'past_key_values': None,
        'position_ids': position_ids,
    }
    if 'input_embeds' in _CAUSAL_MASK_PARAMS:
        kwargs['input_embeds'] = input_embeds
    else:
        kwargs['inputs_embeds'] = input_embeds
    if 'cache_position' in _CAUSAL_MASK_PARAMS:
        kwargs['cache_position'] = torch.arange(input_embeds.shape[1], device=input_embeds.device)
    return create_causal_mask(**kwargs)


def _validate_backbone_compat(model: nn.Module, layer_indices: range | None = None) -> None:
    """Fail fast with a clear error if a CausalLM does not expose GhostLoop's expected layer interface."""
    base = getattr(model, 'model', None)
    if (
        base is None
        or not hasattr(base, 'layers')
        or not hasattr(base, 'norm')
        or not hasattr(base, 'embed_tokens')
    ):
        raise NotImplementedError(
            f'GhostLoop requires a decoder backbone exposing `model.model.{{embed_tokens, layers, norm}}` '
            f'(got {type(model).__name__}). Architectures such as GPT-2 / OPT are not supported in v0.1.0.'
        )
    if not hasattr(model, 'lm_head'):
        raise NotImplementedError(f'GhostLoop requires `model.lm_head` (got {type(model).__name__}).')

    layers = base.layers
    check_ids = range(len(layers)) if layer_indices is None else layer_indices
    for idx in check_ids:
        layer = layers[idx]
        has_norms = hasattr(layer, 'input_layernorm') and hasattr(layer, 'post_attention_layernorm')
        has_mixer = (getattr(layer, 'self_attn', None) is not None) or (getattr(layer, 'mamba', None) is not None)
        has_mlp = hasattr(layer, 'mlp') or hasattr(layer, 'shared_mlp')
        if not (has_norms and has_mixer and has_mlp):
            hint = ''
            if getattr(layer, 'linear_attn', None) is not None:
                hint = ' Native Gated DeltaNet (`linear_attn`) is not yet supported in v0.1.0.'
            raise NotImplementedError(
                f'Unsupported layer {idx} ({type(layer).__name__}) in {type(model).__name__}: '
                f'expected `input_layernorm`, `post_attention_layernorm`, (`self_attn` or `mamba`), '
                f'and (`mlp` or `shared_mlp`).{hint}'
            )

    cfg = getattr(model, 'config', None)
    sw = getattr(cfg, 'sliding_window', None)
    use_sw = getattr(cfg, 'use_sliding_window', True)
    if sw is not None and bool(use_sw) and int(sw) > 0:
        key = f'{type(model).__name__}:{sw}'
        if key not in _SLIDING_WINDOW_WARNED:
            _SLIDING_WINDOW_WARNED.add(key)
            warnings.warn(
                f'{type(model).__name__} enables sliding_window={sw}. GhostLoop builds a standard causal '
                f'attention mask; verify Step-0 equivalence against native forward if training sequences exceed {sw} tokens.',
                UserWarning,
                stacklevel=3,
            )


# =============================================================================
# Triton Exact Online-Softmax Shannon Entropy Kernel (Zero [N, V] FP32 alloc)
# =============================================================================

if _TRITON_AVAILABLE:
    @triton.jit
    def _entropy_only_kernel(
        LG_ptr,
        ENT_ptr,
        stride_row,
        V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = LG_ptr + row * stride_row
        m = -float('inf')
        s = 0.0
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            v = tl.load(row_ptr + cols, mask=mask, other=-float('inf')).to(tl.float32)
            bm = tl.max(v, axis=0)
            nm = tl.maximum(m, bm)
            s = s * tl.exp(m - nm) + tl.sum(tl.where(mask, tl.exp(v - nm), 0.0), axis=0)
            m = nm
        lse = m + tl.log(s)

        pv_sum = 0.0
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            v = tl.load(row_ptr + cols, mask=mask, other=-float('inf')).to(tl.float32)
            p = tl.where(mask, tl.exp(v - lse), 0.0)
            pv_sum += tl.sum(p * tl.where(mask, v, 0.0), axis=0)
        tl.store(ENT_ptr + row, tl.maximum(0.0, lse - pv_sum))


@torch.no_grad()
def compute_exact_entropy(
    model: nn.Module,
    h_rows: torch.Tensor,   # [N, D] pre-norm hidden states
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact FP32 next-token Shannon entropy `[N]` (in nats) over full vocab via Triton."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError(
            'GhostLoop requires Linux + NVIDIA CUDA with `triton>=3.0.0` for its fused entropy kernel '
            '(native Windows/macOS training is not supported). See README §Installation.'
        )
    N = h_rows.shape[0]
    if N == 0:
        return torch.empty((0,), device=h_rows.device, dtype=torch.float32)
    hn = model.model.norm(h_rows).to(torch.bfloat16).contiguous()
    w = model.lm_head.weight.detach().to(torch.bfloat16)
    logits_scale = float(getattr(model.config, 'logits_scaling', 1.0) or 1.0)
    V = w.shape[0]
    ent = torch.empty((N,), device=h_rows.device, dtype=torch.float32)
    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        lg = F.linear(hn[s:e], w)
        if logits_scale != 1.0:
            lg = (lg.float() / logits_scale).to(torch.bfloat16).contiguous()
        _entropy_only_kernel[(e - s,)](lg, ent[s:e], lg.stride(0), V=V, BLOCK_V=4096, num_warps=8)
    return ent


def chunked_selected_ce(
    model: nn.Module,
    h_norm: torch.Tensor,   # [B, T, D] post-norm hidden states
    labels: torch.Tensor,   # [B, T] (-100 masked)
    chunk_size: int = 256,
    detach_lm_head: bool = False,
) -> tuple[torch.Tensor, int]:
    """Memory-efficient exact CE over valid output positions without retaining [N, V] logits."""
    valid = labels[:, 1:].ne(-100)
    idx = torch.nonzero(valid, as_tuple=False)
    n = int(idx.shape[0])
    if n == 0:
        return h_norm.sum() * 0.0, 0
    b_i, t_i = idx[:, 0], idx[:, 1]
    h_sel = h_norm[b_i, t_i]         # [N, D]
    y_sel = labels[b_i, t_i + 1]     # [N]
    w_lm = model.lm_head.weight.detach() if detach_lm_head else model.lm_head.weight
    w_lm = w_lm.to(h_sel.dtype)
    logits_scale = float(getattr(model.config, 'logits_scaling', 1.0) or 1.0)
    need_ckpt = torch.is_grad_enabled() and (h_sel.requires_grad or w_lm.requires_grad)
    loss_sum = h_sel.new_zeros((), dtype=torch.float32)

    def _ce_chunk(hc: torch.Tensor, wc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
        lg = F.linear(hc, wc).float()
        if logits_scale != 1.0:
            lg = lg / logits_scale
        return F.cross_entropy(lg, yc, reduction='sum')

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        if need_ckpt:
            c_loss = checkpoint(_ce_chunk, h_sel[s:e], w_lm, y_sel[s:e], use_reentrant=False)
        else:
            c_loss = _ce_chunk(h_sel[s:e], w_lm, y_sel[s:e])
        loss_sum = loss_sum + c_loss
    return loss_sum / float(n), n


def chunked_dual_exit_loss(
    model: nn.Module,
    h_final: torch.Tensor,       # [B, T, D] post-norm final hidden states
    h_pass1: torch.Tensor,       # [B, T, D] post-norm Pass-1 hidden states
    labels: torch.Tensor,        # [B, T] (-100 masked)
    bounced_mask: torch.Tensor,  # [B, T] bool: True on output-predicting positions that entered Pass-2+
    pass1_ce_weight: float = 0.35,
    loop_loss_weight: float | None = None,
    kd_weight: float = 0.0,
    lose_loop_weight: float = 0.15,
    detach_loop_lm_head: bool = True,
    winner_gated: bool = False,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Memory-efficient Dual-Exit Loss with checkpointed vocab chunks (<0.5 GB peak logits VRAM):
    1. Vocab-safe `lm_head.weight.detach()` on the loop exit (eliminates unseen-token repulsion!).
    2. Symmetric Multi-Exit CE on bounced positions with smooth `loop_loss_weight` dismantling handoff:
       - Non-bounced tokens receive exact 1.0 * clean Pass-1 CE (full live lm_head grad).
       - Bounced tokens receive `w_f * ce_final(detached_lm) + (1 - w_f) * ce_p1(live_lm)`.
    3. Zero `[N, V]` FP32 retention across chunks via per-chunk gradient checkpointing.
    """
    valid = labels[:, 1:].ne(-100)
    idx = torch.nonzero(valid, as_tuple=False)
    n = int(idx.shape[0])
    if n == 0:
        z = h_final.sum() * 0.0
        return z, dict(ce_final=0.0, ce_p1=0.0, kd=0.0, win_pct=0.0, dH_bounced=0.0, n_tok=0)

    b_i, t_i = idx[:, 0], idx[:, 1]
    hf_sel = h_final[b_i, t_i]          # [N, D]
    h1_sel = h_pass1[b_i, t_i]          # [N, D]
    y_sel = labels[b_i, t_i + 1]        # [N]
    bnc_sel = bounced_mask[b_i, t_i]    # [N] bool

    w_lm_live = model.lm_head.weight.to(h1_sel.dtype)
    w_lm_det = model.lm_head.weight.detach().to(hf_sel.dtype)
    logits_scale = float(getattr(model.config, 'logits_scaling', 1.0) or 1.0)
    inv_ls = 1.0 / logits_scale
    need_ckpt = torch.is_grad_enabled() and (hf_sel.requires_grad or h1_sel.requires_grad or w_lm_live.requires_grad)

    loss_sum = hf_sel.new_zeros((), dtype=torch.float32)
    cef_sum = 0.0
    ce1_sum = 0.0
    kd_sum = 0.0
    win_cnt = 0
    bnc_cnt = 0
    dh_sum = 0.0
    inv_me = 1.0 / (1.0 + pass1_ce_weight)
    w_f = inv_me if loop_loss_weight is None else float(loop_loss_weight)
    w_1 = 1.0 - w_f

    def _dual_chunk_loss(
        hf_c: torch.Tensor,
        h1_c: torch.Tensor,
        w_live: torch.Tensor,
        w_det: torch.Tensor,
        y_c: torch.Tensor,
        bnc_c: torch.Tensor,
        win_c: torch.Tensor,
        lose_c: torch.Tensor,
    ) -> torch.Tensor:
        w_loop = w_det if detach_loop_lm_head else w_live
        lg_1 = F.linear(h1_c, w_live).float() * inv_ls
        ce1_c = F.cross_entropy(lg_1, y_c, reduction='none')

        if not winner_gated:
            # Clean symmetric Multi-Exit: non-bounced tokens stay 100% pure Pass-1 CE,
            # bounced tokens blend w_f * ce_final(w_loop) + (1 - w_f) * ce_p1(w_live).
            if w_f <= 0.0 or not bool(bnc_c.any().item()):
                return ce1_c.sum()
            out_sum = ce1_c[~bnc_c].sum()
            lg_f_b = F.linear(hf_c[bnc_c], w_loop).float() * inv_ls
            cef_b = F.cross_entropy(lg_f_b, y_c[bnc_c], reduction='none')
            return out_sum + (w_f * cef_b + w_1 * ce1_c[bnc_c]).sum()

        # Optional experimental winner-gated path
        out_sum = ce1_c[~bnc_c].sum()
        if bool(win_c.any().item()):
            lg_f_w = F.linear(hf_c[win_c], w_loop).float() * inv_ls
            cef_w = F.cross_entropy(lg_f_w, y_c[win_c], reduction='none')
            out_sum = out_sum + (w_f * cef_w + w_1 * ce1_c[win_c]).sum()
            if kd_weight > 0.0:
                lg_1_kd = F.linear(h1_c[win_c], w_det).float() * inv_ls
                lpf_det = F.log_softmax(lg_f_w.detach(), dim=-1)
                lp1_kd = F.log_softmax(lg_1_kd, dim=-1)
                kl_w = (lpf_det.exp() * (lpf_det - lp1_kd)).sum(dim=-1)
                out_sum = out_sum + kd_weight * kl_w.sum()
        if bool(lose_c.any().item()):
            lg_f_l = F.linear(hf_c[lose_c], w_loop).float() * inv_ls
            cef_l = F.cross_entropy(lg_f_l, y_c[lose_c], reduction='none')
            out_sum = out_sum + (ce1_c[lose_c] + lose_loop_weight * (cef_l - ce1_c[lose_c].detach())).sum()
        return out_sum

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        hf_c = hf_sel[s:e]
        h1_c = h1_sel[s:e]
        y_c = y_sel[s:e]
        bnc_c = bnc_sel[s:e]

        # Lightweight no_grad pass to compute exact diagnostics & detached win/lose masks
        with torch.no_grad():
            lg_1_ng = F.linear(h1_c, w_lm_det).float() * inv_ls
            ce1_ng = F.cross_entropy(lg_1_ng, y_c, reduction='none')
            cef_ng = ce1_ng.clone()
            nb = int(bnc_c.sum().item())
            if nb > 0:
                lg_f_ng = F.linear(hf_c[bnc_c], w_lm_det).float() * inv_ls
                cef_b = F.cross_entropy(lg_f_ng, y_c[bnc_c], reduction='none')
                cef_ng[bnc_c] = cef_b
                lp1_b = F.log_softmax(lg_1_ng[bnc_c], dim=-1)
                lpf_b = F.log_softmax(lg_f_ng, dim=-1)
                h1_b = -(lp1_b.exp() * lp1_b).sum(dim=-1)
                hf_b = -(lpf_b.exp() * lpf_b).sum(dim=-1)
                dh_sum += float((hf_b - h1_b).sum().item())
                win_b = cef_b < ce1_ng[bnc_c]
                nw = int(win_b.sum().item())
                if nw > 0 and kd_weight > 0.0:
                    kd_sum += float((lpf_b[win_b].exp() * (lpf_b[win_b] - lp1_b[win_b])).sum(dim=-1).sum().item())
            else:
                nw = 0
            win_c = bnc_c & (cef_ng < ce1_ng)
            lose_c = bnc_c & (~win_c)
            cef_sum += float(cef_ng.sum().item())
            ce1_sum += float(ce1_ng.sum().item())
            bnc_cnt += nb
            win_cnt += nw

        if need_ckpt:
            c_loss = checkpoint(
                _dual_chunk_loss, hf_c, h1_c, w_lm_live, w_lm_det, y_c, bnc_c, win_c, lose_c,
                use_reentrant=False,
            )
        else:
            c_loss = _dual_chunk_loss(hf_c, h1_c, w_lm_live, w_lm_det, y_c, bnc_c, win_c, lose_c)
        loss_sum = loss_sum + c_loss

    stats = dict(
        ce_final=cef_sum / float(n),
        ce_p1=ce1_sum / float(n),
        kd=kd_sum / float(max(1, win_cnt)),
        win_pct=100.0 * float(win_cnt) / float(max(1, bnc_cnt)),
        dH_bounced=dh_sum / float(max(1, bnc_cnt)),
        n_tok=n,
    )
    return loss_sum / float(n), stats


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(x.dtype)


# =============================================================================
# GhostLoop Module (Zero-Init Per-Channel Tail Gates) + Matched Shallow Adapter
# =============================================================================

class GhostLoopModule(nn.Module):
    """Zero-Init scale-invariant per-channel gating on any contiguous block `[loop_start, loop_start+tail_layers)`."""

    def __init__(
        self,
        hidden_size: int,
        tail_layers: int = 8,
        max_extra_passes: int = 3,
        rms_scale: bool = True,
        loop_start: int | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.tail_layers = tail_layers
        self.max_extra_passes = max_extra_passes
        self.rms_scale = rms_scale
        self.loop_start = loop_start
        self.pass_embed = nn.Parameter(torch.zeros(max_extra_passes, hidden_size, dtype=torch.float32))
        self.in_norm_weight = nn.Parameter(torch.ones(max_extra_passes, tail_layers, hidden_size, dtype=torch.float32))
        self.post_norm_weight = nn.Parameter(torch.ones(max_extra_passes, tail_layers, hidden_size, dtype=torch.float32))
        self.attn_gate = nn.Parameter(torch.zeros(max_extra_passes, tail_layers, hidden_size, dtype=torch.float32))
        self.mlp_gate = nn.Parameter(torch.zeros(max_extra_passes, tail_layers, hidden_size, dtype=torch.float32))

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        tail_layers: int = 8,
        max_extra_passes: int = 3,
        rms_scale: bool = True,
        loop_start: int | None = None,
        device: str | torch.device = 'cuda',
    ) -> 'GhostLoopModule':
        _validate_backbone_compat(model)
        layers = model.model.layers
        n_layers = len(layers)
        start = (n_layers - tail_layers) if loop_start is None else int(loop_start)
        assert 0 <= start and start + tail_layers <= n_layers, (start, tail_layers, n_layers)
        hidden_size = int(model.config.hidden_size)
        mod = cls(
            hidden_size=hidden_size,
            tail_layers=tail_layers,
            max_extra_passes=max_extra_passes,
            rms_scale=rms_scale,
            loop_start=start,
        )
        with torch.no_grad():
            for k, idx in enumerate(range(start, start + tail_layers)):
                iw = layers[idx].input_layernorm.weight.detach().float().cpu()
                pw = layers[idx].post_attention_layernorm.weight.detach().float().cpu()
                for r in range(max_extra_passes):
                    mod.in_norm_weight[r, k].copy_(iw)
                    mod.post_norm_weight[r, k].copy_(pw)
        return mod.to(device)

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().detach()

    def _gated_delta(self, residual: torch.Tensor, sub_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if self.rms_scale:
            # Architecture-invariant dimensionless gating:
            # cancels both residual-stream norm explosion (e.g. Qwen2.5 ||h||~280 vs Qwen3.5 ~11)
            # and final-RMSNorm Jacobian 1/rms(h) scaling!
            scale = (self._rms(residual) / self._rms(sub_out)).clamp(0.25, 16.0)
            g = 2.0 * torch.tanh(0.5 * gate.float())
            return (scale * g * sub_out.float()).to(residual.dtype)
        return torch.tanh(gate).to(residual.dtype) * sub_out

    def apply_entry(self, h: torch.Tensor, r: int) -> torch.Tensor:
        if self.rms_scale:
            delta = (self._rms(h) * self.pass_embed[r].float()).to(h.dtype)
            return h + delta
        return h + self.pass_embed[r].to(h.dtype)

    def apply_entry_masked(
        self,
        h: torch.Tensor,         # [B, T, D]
        b_idx: torch.Tensor,     # [N_act]
        t_idx: torch.Tensor,     # [N_act]
        r: int,
    ) -> torch.Tensor:
        h_act = h[b_idx, t_idx]
        if self.rms_scale:
            delta = (self._rms(h_act) * self.pass_embed[r].float()).to(h.dtype)
        else:
            delta = self.pass_embed[r].to(h.dtype).expand_as(h_act)
        return h + torch.zeros_like(h).index_put((b_idx, t_idx), delta)

    @staticmethod
    def _run_token_mixer(
        layer: nn.Module,
        h_in: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        mamba_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, 'mamba', None) is not None:
            return layer.mamba(hidden_states=h_in, cache_params=None, attention_mask=mamba_mask)
        attn_res = layer.self_attn(
            hidden_states=h_in,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            use_cache=False,
        )
        return attn_res[0] if isinstance(attn_res, tuple) else attn_res

    @staticmethod
    def _run_mlp(layer: nn.Module, h_post: torch.Tensor) -> torch.Tensor:
        if hasattr(layer, 'shared_mlp'):
            if getattr(layer, 'has_experts', False):
                return layer.block_sparse_moe(h_post) + layer.shared_mlp(h_post)
            return layer.shared_mlp(h_post)
        return layer.mlp(h_post)

    def forward_tail_layer(
        self,
        layer: nn.Module,
        r: int,
        k: int,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        mamba_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eps_in = float(getattr(layer.input_layernorm, 'variance_epsilon', getattr(layer.input_layernorm, 'eps', 1e-6)))
        eps_post = float(getattr(layer.post_attention_layernorm, 'variance_epsilon', getattr(layer.post_attention_layernorm, 'eps', 1e-6)))
        res_mult = float(getattr(layer, 'residual_multiplier', 1.0))

        residual = hidden_states
        h_in = _rmsnorm(hidden_states, self.in_norm_weight[r, k], eps_in)
        attn_out = self._run_token_mixer(layer, h_in, position_embeddings, position_ids, attention_mask, mamba_mask)
        if res_mult != 1.0:
            attn_out = attn_out * res_mult
        hidden_states = residual + self._gated_delta(residual, attn_out, self.attn_gate[r, k])

        residual = hidden_states
        h_post = _rmsnorm(hidden_states, self.post_norm_weight[r, k], eps_post)
        mlp_out = self._run_mlp(layer, h_post)
        if res_mult != 1.0:
            mlp_out = mlp_out * res_mult
        hidden_states = residual + self._gated_delta(residual, mlp_out, self.mlp_gate[r, k])
        return hidden_states

    def forward_tail_layer_fullctx(
        self,
        layer: nn.Module,
        r: int,
        k: int,
        hidden_states: torch.Tensor,   # [B_a, T, D] full sequence (prompt + solution)
        b_idx: torch.Tensor,           # [N_act] active batch indices in 0..B_a-1
        t_idx: torch.Tensor,           # [N_act] active sequence positions in 0..T-1
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        mamba_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full-context tail refinement (supports both Attention and Hybrid Mamba-2 layers)."""
        eps_in = float(getattr(layer.input_layernorm, 'variance_epsilon', getattr(layer.input_layernorm, 'eps', 1e-6)))
        eps_post = float(getattr(layer.post_attention_layernorm, 'variance_epsilon', getattr(layer.post_attention_layernorm, 'eps', 1e-6)))
        res_mult = float(getattr(layer, 'residual_multiplier', 1.0))

        h_in = _rmsnorm(hidden_states, self.in_norm_weight[r, k], eps_in)
        attn_out = self._run_token_mixer(layer, h_in, position_embeddings, position_ids, attention_mask, mamba_mask)
        if res_mult != 1.0:
            attn_out = attn_out * res_mult

        res_act = hidden_states[b_idx, t_idx]
        attn_act = attn_out[b_idx, t_idx]
        delta_attn = self._gated_delta(res_act, attn_act, self.attn_gate[r, k])
        h_mid = hidden_states + torch.zeros_like(hidden_states).index_put((b_idx, t_idx), delta_attn)

        h_mid_act = h_mid[b_idx, t_idx]
        h_post_act = _rmsnorm(h_mid_act, self.post_norm_weight[r, k], eps_post)
        mlp_act = self._run_mlp(layer, h_post_act)
        if res_mult != 1.0:
            mlp_act = mlp_act * res_mult
        delta_mlp = self._gated_delta(h_mid_act, mlp_act, self.mlp_gate[r, k])
        return h_mid + torch.zeros_like(h_mid).index_put((b_idx, t_idx), delta_mlp)


class ZeroInitShallowAdapter(nn.Module):
    """Parameter-matched shallow zero-init residual bottleneck adapter (control arm)."""

    def __init__(self, hidden_size: int, rank: int = 48):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.down = nn.Linear(hidden_size, rank, bias=True)
        self.up = nn.Linear(rank, hidden_size, bias=True)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h_norm: torch.Tensor) -> torch.Tensor:
        x = self.norm(h_norm.float())
        delta = self.up(F.gelu(self.down(x)))
        return h_norm + delta.to(h_norm.dtype)


# =============================================================================
# Training Forwards (Standard N-Layer & Entropy-Triggered Tail-Loop v2)
# =============================================================================

def _select_by_entropy(
    ent_mat: torch.Tensor,
    eligible: torch.Tensor,
    mode: str = 'threshold',
    tau_h: float = 0.15,
    topk_cond_ratio: float = 0.45,
    explore_eps: float = 0.0,
) -> torch.Tensor:
    if mode == 'topk':
        B, _ = ent_mat.shape
        m = torch.zeros_like(eligible)
        for b in range(B):
            e_idx = torch.nonzero(eligible[b], as_tuple=False).squeeze(-1)
            ne = int(e_idx.numel())
            if ne == 0:
                continue
            k = max(1, min(ne, int(round(ne * topk_cond_ratio))))
            top_rel = torch.topk(ent_mat[b, e_idx], k=k, sorted=False).indices
            m[b, e_idx[top_rel]] = True
        if explore_eps > 0.0:
            exp = (torch.rand_like(ent_mat) < explore_eps) & eligible & (~m)
            m = m | exp
        return m
    m = (ent_mat >= tau_h) & eligible
    if explore_eps > 0.0:
        exp = (torch.rand_like(ent_mat) < explore_eps) & eligible & (~m)
        m = m | exp
    return m


def patch_granite_mamba2_einsum(model: nn.Module, chunk_size: int = 64) -> int:
    """Replace HF's O(B*C*L^2*H*N) 6D-broadcast naive Mamba-2 SSD in GraniteMoeHybrid with exact torch.einsum.

    Reduces peak Mamba-2 activation memory by ~1000x (60 GiB -> <0.1 GiB) and accelerates on Tensor Cores,
    while remaining mathematically identical to HF's SSD and leaving 1-token cached decode untouched.
    """
    if getattr(model.config, 'model_type', '') != 'granitemoehybrid':
        return 0
    import types
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
        apply_mask_to_padding_states,
        pad_tensor_by_size,
        reshape_into_chunks,
        segment_sum,
    )

    def _fast_torch_forward(self, input_states, cache_params=None, attention_mask=None):
        batch_size, seq_len, _ = input_states.shape
        use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx) and seq_len == 1
        if use_precomputed_states:
            return self._orig_torch_forward(input_states, cache_params=cache_params, attention_mask=attention_mask)

        dtype = input_states.dtype
        input_states = apply_mask_to_padding_states(input_states, attention_mask)
        projected_states = self.in_proj(input_states)
        gate, hidden_states_B_C, dt = projected_states.split(
            [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
        )
        hidden_states_B_C = hidden_states_B_C.transpose(1, 2)
        if cache_params is not None:
            conv_states = F.pad(hidden_states_B_C, (self.conv_kernel_size - hidden_states_B_C.shape[-1], 0))
            cache_params.update_conv_state(conv_states, self.layer_idx)
        hidden_states_B_C = self.act(self.conv1d(hidden_states_B_C)[..., :seq_len].transpose(1, 2))
        hidden_states_B_C = apply_mask_to_padding_states(hidden_states_B_C, attention_mask)
        hidden_states, B, C = torch.split(
            hidden_states_B_C,
            [self.intermediate_size, self.n_groups * self.ssm_state_size, self.n_groups * self.ssm_state_size],
            dim=-1,
        )

        A = -torch.exp(self.A_log.float())
        dt = F.softplus(dt + self.dt_bias)
        dt = torch.clamp(dt, self.time_step_limit[0], self.time_step_limit[1])
        hidden_states = hidden_states.reshape(batch_size, seq_len, -1, self.head_dim).float()
        B = B.reshape(batch_size, seq_len, -1, self.ssm_state_size).float()
        C = C.reshape(batch_size, seq_len, -1, self.ssm_state_size).float()
        B = B.repeat_interleave(self.num_heads // self.n_groups, dim=2, output_size=self.num_heads)
        C = C.repeat_interleave(self.num_heads // self.n_groups, dim=2, output_size=self.num_heads)

        cs = min(int(chunk_size), int(self.chunk_size))
        pad_size = (cs - seq_len % cs) % cs
        D_residual = self.D[..., None] * pad_tensor_by_size(hidden_states, pad_size)
        hidden_states = hidden_states * dt[..., None]
        A = A.to(hidden_states.dtype) * dt

        hidden_states, A, B, C = [reshape_into_chunks(t, pad_size, cs) for t in (hidden_states, A, B, C)]
        A = A.permute(0, 3, 1, 2)
        A_cumsum = torch.cumsum(A, dim=-1)

        # 1. Intra-chunk diagonal blocks via Tensor-Core einsum (zero 6D broadcast!)
        L = torch.exp(segment_sum(A))                                  # [b, h, c, l, s]
        G = torch.einsum('bclhn,bcshn->bclsh', C, B)                   # [b, c, l, s, h]
        M = G * L.permute(0, 2, 3, 4, 1)                               # [b, c, l, s, h]
        Y_diag = torch.einsum('bclsh,bcshp->bclhp', M, hidden_states)  # [b, c, l, h, p]

        # 2. Intra-chunk state
        decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)    # [b, h, c, l]
        B_decay = B * decay_states.permute(0, 2, 3, 1)[..., None]      # [b, c, l, h, n]
        states = torch.einsum('bclhn,bclhp->bchpn', B_decay, hidden_states)

        # 3. Inter-chunk recurrence
        previous_states = torch.zeros_like(states[:, :1])
        states = torch.cat([previous_states, states], dim=1)           # [b, c+1, h, p, n]
        decay_chunk = torch.exp(segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))  # [b, h, z, c]
        new_states = torch.einsum('bhzc,bchpn->bzhpn', decay_chunk, states)
        states, ssm_state = new_states[:, :-1], new_states[:, -1]

        # 4. State -> output per chunk
        state_decay_out = torch.exp(A_cumsum).permute(0, 2, 3, 1)      # [b, c, l, h]
        Y_off = torch.einsum('bclhn,bchpn->bclhp', C, states) * state_decay_out[..., None]

        y = (Y_diag + Y_off).reshape(batch_size, -1, self.num_heads, self.head_dim) + D_residual
        if pad_size > 0:
            y = y[:, :seq_len, :, :]
        y = y.reshape(batch_size, seq_len, -1)
        if ssm_state is not None and cache_params is not None:
            cache_params.update_recurrent_state(ssm_state, self.layer_idx)

        scan_output = self.norm(y, gate)
        return self.out_proj(scan_output.to(dtype))

    patched = 0
    for layer in model.model.layers:
        mamba = getattr(layer, 'mamba', None)
        if mamba is not None and not hasattr(mamba, '_orig_torch_forward'):
            mamba._orig_torch_forward = mamba.torch_forward
            mamba.torch_forward = types.MethodType(_fast_torch_forward, mamba)
            patched += 1
    return patched


def _mamba_mask_for(base: nn.Module, am: torch.Tensor) -> torch.Tensor | None:
    if hasattr(base, '_update_mamba_mask'):
        return base._update_mamba_mask(am, None)
    return am


def _run_layer(layer: nn.Module, h: torch.Tensor, causal, pos, rope, use_ckpt: bool, mamba_mask=None) -> torch.Tensor:
    am = mamba_mask if getattr(layer, 'mamba', None) is not None else causal

    def _fn(x):
        out = layer(x, attention_mask=am, position_ids=pos, position_embeddings=rope, use_cache=False)
        return out[0] if isinstance(out, tuple) else out
    if use_ckpt and h.requires_grad:
        return checkpoint(_fn, h, use_reentrant=False)
    return _fn(h)


def forward_standard_train(
    model: nn.Module,
    ids: torch.Tensor,
    mask: torch.Tensor,
    grad_checkpoint: bool = True,
) -> torch.Tensor:
    """Exact standard N-layer forward returning post-norm `[B, T, D]` (supports Attention & Hybrid Mamba-2)."""
    _validate_backbone_compat(model)
    base = model.model
    pos = mask.cumsum(-1).sub(1).masked_fill(mask == 0, 0)
    h = base.embed_tokens(ids)
    emb_mult = float(getattr(base, 'embedding_multiplier', 1.0))
    if emb_mult != 1.0:
        h = h * emb_mult
    causal = _build_causal_mask(base.config, h, mask, pos)
    mamba_mask = _mamba_mask_for(base, mask)
    rope = base.rotary_emb(h, pos) if getattr(base, 'rotary_emb', None) is not None else None
    for layer in base.layers:
        h = _run_layer(layer, h, causal, pos, rope, use_ckpt=grad_checkpoint, mamba_mask=mamba_mask)
    return base.norm(h)


def forward_ghostloop_train(
    model: nn.Module,
    ids: torch.Tensor,
    mask: torch.Tensor,
    out_pred_mask: torch.Tensor,
    loop_mod: GhostLoopModule,
    mode: str = 'threshold',
    tau_h: float = 0.15,
    topk_cond_ratios: tuple[float, ...] = (0.42, 0.44, 0.44),
    explore_eps: float = 0.0,
    return_pass1_norm: bool = False,
    freeze_backbone: bool = False,
    grad_checkpoint: bool = True,
    full_context: bool = True,
    loop_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run Pass-1 (all N layers), then bounce high-entropy output positions through last `tail_layers`.

    Supports both standard Attention Transformers and Hybrid Mamba-2 / Attention models (e.g. Granite-4.0-H).
    """
    _validate_backbone_compat(model)
    base = model.model
    B, T = ids.shape
    D = int(model.config.hidden_size)
    n_layers = len(base.layers)
    loop_start = (n_layers - loop_mod.tail_layers) if loop_mod.loop_start is None else int(loop_mod.loop_start)
    loop_end = loop_start + loop_mod.tail_layers
    is_mid = loop_end < n_layers
    pos = mask.cumsum(-1).sub(1).masked_fill(mask == 0, 0)
    emb_mult = float(getattr(base, 'embedding_multiplier', 1.0))

    def _mk_causal(emb, am, p):
        return _build_causal_mask(base.config, emb, am, p)

    mamba_mask = _mamba_mask_for(base, mask)
    h_mid_raw = None
    if freeze_backbone:
        with torch.no_grad():
            h = base.embed_tokens(ids)
            if emb_mult != 1.0:
                h = h * emb_mult
            causal = _mk_causal(h, mask, pos)
            rope = base.rotary_emb(h, pos) if getattr(base, 'rotary_emb', None) is not None else None
            for i, layer in enumerate(base.layers):
                h = _run_layer(layer, h, causal, pos, rope, use_ckpt=False, mamba_mask=mamba_mask)
                if is_mid and i == loop_end - 1:
                    h_mid_raw = h.detach()
        h = h.detach()
    else:
        h = base.embed_tokens(ids)
        if emb_mult != 1.0:
            h = h * emb_mult
        causal = _mk_causal(h, mask, pos)
        rope = base.rotary_emb(h, pos) if getattr(base, 'rotary_emb', None) is not None else None
        for i, layer in enumerate(base.layers):
            h = _run_layer(layer, h, causal, pos, rope, use_ckpt=grad_checkpoint, mamba_mask=mamba_mask)
            if is_mid and i == loop_end - 1:
                h_mid_raw = h

    h_pass1_raw = h if (return_pass1_norm or loop_scale < 1.0 or is_mid) else None
    step_entropies: list[torch.Tensor] = []
    step_masks: list[torch.Tensor] = []
    eligible = out_pred_mask.bool() & mask.bool()

    if loop_scale <= 0.0:
        z_ent = torch.zeros((B, T), device=h.device, dtype=torch.float32)
        z_msk = torch.zeros((B, T), device=h.device, dtype=torch.bool)
        for _ in range(loop_mod.max_extra_passes):
            step_entropies.append(z_ent)
            step_masks.append(z_msk)
        h_n = base.norm(h)
        info = dict(step_entropies=step_entropies, step_masks=step_masks)
        if return_pass1_norm:
            info['h_pass1'] = h_n
        return h_n, info

    # For MidLoop (`loop_end < n_layers`): probe Pass-1 final entropy ONCE, then run `max_extra_passes`
    # recurrent refinements inside the semantic middle block `L[loop_start..loop_end-1]`, and finally
    # decode ONCE through the native readout block `L[loop_end..n_layers-1]`!
    ent_pass1 = None
    if is_mid:
        ent_pass1 = torch.zeros((B, T), device=h.device, dtype=torch.float32)
        if bool(eligible.any().item()):
            ent_pass1[eligible] = compute_exact_entropy(model, h_pass1_raw[eligible], chunk_size=512)
        h = h_mid_raw

    for r in range(loop_mod.max_extra_passes):
        if is_mid:
            ent_mat = ent_pass1
            step_entropies.append(ent_mat)
            cr = topk_cond_ratios[r] if r < len(topk_cond_ratios) else 0.44
            # In MidLoop: r==0 uses `mode` (topk or threshold); r>=1 nests top-k within surviving high-entropy tokens
            r_sel_mode = mode if r == 0 else 'topk'
            m_r = _select_by_entropy(ent_mat, eligible, mode=r_sel_mode, tau_h=tau_h, topk_cond_ratio=cr, explore_eps=explore_eps)
        else:
            ent_mat = torch.zeros((B, T), device=h.device, dtype=torch.float32)
            if bool(eligible.any().item()):
                ent_mat[eligible] = compute_exact_entropy(model, h[eligible], chunk_size=512)
            step_entropies.append(ent_mat)
            cr = topk_cond_ratios[r] if r < len(topk_cond_ratios) else 0.44
            m_r = _select_by_entropy(ent_mat, eligible, mode=mode, tau_h=tau_h, topk_cond_ratio=cr, explore_eps=explore_eps)
        step_masks.append(m_r)

        counts = m_r.sum(dim=1)
        k_max = int(counts.max().item())
        if k_max > 0:
            if full_context:
                active_rows = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
                ba = int(active_rows.numel())
                if ba == B:
                    xr = h
                    m_sub = m_r
                    pos_r = pos
                    causal_r = causal
                    mamba_r = mamba_mask
                    rope_r = rope
                else:
                    xr = h[active_rows]
                    m_sub = m_r[active_rows]
                    pos_r = pos[active_rows]
                    causal_r = None if causal is None else causal[active_rows]
                    mamba_r = None if mamba_mask is None else mamba_mask[active_rows]
                    rope_r = None if rope is None else (rope[0][active_rows], rope[1][active_rows])

                act_nz = torch.nonzero(m_sub, as_tuple=False)
                b_sub, t_sub = act_nz[:, 0], act_nz[:, 1]
                xr = loop_mod.apply_entry_masked(xr, b_sub, t_sub, r)

                for k, i in enumerate(range(loop_start, loop_end)):
                    if grad_checkpoint and xr.requires_grad:
                        def _tail_fc_fn(
                            x_in,
                            _l=base.layers[i], _r=r, _k=k,
                            _bi=b_sub, _ti=t_sub,
                            _rope=rope_r, _pos=pos_r, _causal=causal_r, _mm=mamba_r,
                        ):
                            return loop_mod.forward_tail_layer_fullctx(
                                _l, _r, _k, x_in, _bi, _ti,
                                position_embeddings=_rope, position_ids=_pos, attention_mask=_causal, mamba_mask=_mm,
                            )
                        xr = checkpoint(_tail_fc_fn, xr, use_reentrant=False)
                    else:
                        xr = loop_mod.forward_tail_layer_fullctx(
                            base.layers[i], r, k, xr, b_sub, t_sub,
                            position_embeddings=rope_r, position_ids=pos_r, attention_mask=causal_r, mamba_mask=mamba_r,
                        )

                if ba == B:
                    h = xr
                else:
                    b_orig = active_rows[b_sub]
                    delta_sel = xr[b_sub, t_sub] - h[b_orig, t_sub]
                    h = h + torch.zeros_like(h).index_put((b_orig, t_sub), delta_sel)
            else:
                active_rows = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
                ba = int(active_rows.numel())
                row_ids_orig, row_ids_sub, src_cols, dst_cols = [], [], [], []
                for sub_i, b_t in enumerate(active_rows.tolist()):
                    kb = int(counts[b_t].item())
                    idx_b = torch.nonzero(m_r[b_t], as_tuple=False).squeeze(-1)
                    pad_b = k_max - kb
                    row_ids_orig.append(torch.full((kb,), b_t, device=h.device, dtype=torch.long))
                    row_ids_sub.append(torch.full((kb,), sub_i, device=h.device, dtype=torch.long))
                    src_cols.append(idx_b)
                    dst_cols.append(torch.arange(pad_b, k_max, device=h.device, dtype=torch.long))

                rc_orig = torch.cat(row_ids_orig, dim=0)
                rc_sub = torch.cat(row_ids_sub, dim=0)
                sc = torch.cat(src_cols, dim=0)
                dc = torch.cat(dst_cols, dim=0)

                h_sel = h[rc_orig, sc]
                xr_base = torch.zeros((ba, k_max, D), device=h.device, dtype=h.dtype).index_put((rc_sub, dc), h_sel)
                pos_r = torch.zeros((ba, k_max), device=h.device, dtype=pos.dtype)
                pos_r[rc_sub, dc] = pos[rc_orig, sc]
                mask_r = torch.zeros((ba, k_max), device=h.device, dtype=mask.dtype)
                mask_r[rc_sub, dc] = 1

                xr = loop_mod.apply_entry(xr_base, r) * mask_r[:, :, None].to(h.dtype)
                causal_r = _mk_causal(xr, mask_r, pos_r)
                mamba_r = _mamba_mask_for(base, mask_r)
                rope_r = base.rotary_emb(xr, pos_r) if getattr(base, 'rotary_emb', None) is not None else None

                for k, i in enumerate(range(loop_start, loop_end)):
                    if grad_checkpoint and xr.requires_grad:
                        def _tail_fn(
                            x_in,
                            _l=base.layers[i], _r=r, _k=k,
                            _rope=rope_r, _pos=pos_r, _causal=causal_r, _mm=mamba_r,
                        ):
                            return loop_mod.forward_tail_layer(
                                _l, _r, _k, x_in,
                                position_embeddings=_rope, position_ids=_pos, attention_mask=_causal, mamba_mask=_mm,
                            )
                        xr = checkpoint(_tail_fn, xr, use_reentrant=False)
                    else:
                        xr = loop_mod.forward_tail_layer(
                            base.layers[i], r, k, xr,
                            position_embeddings=rope_r, position_ids=pos_r, attention_mask=causal_r, mamba_mask=mamba_r,
                        )

                delta_sel = xr[rc_sub, dc] - h_sel
                delta_full = torch.zeros_like(h).index_put((rc_orig, sc), delta_sel)
                h = h + delta_full

        eligible = m_r

    if is_mid:
        if loop_scale < 1.0 and h_mid_raw is not None:
            h = h_mid_raw + float(loop_scale) * (h - h_mid_raw)
        for i in range(loop_end, n_layers):
            h = _run_layer(base.layers[i], h, causal, pos, rope, use_ckpt=grad_checkpoint, mamba_mask=mamba_mask)
    elif loop_scale < 1.0 and h_pass1_raw is not None:
        h = h_pass1_raw + float(loop_scale) * (h - h_pass1_raw)

    info = dict(step_entropies=step_entropies, step_masks=step_masks)
    if return_pass1_norm and h_pass1_raw is not None:
        info['h_pass1'] = base.norm(h_pass1_raw)
    return base.norm(h), info
