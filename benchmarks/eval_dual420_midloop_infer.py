"""Test-Time Dynamic Depth Evaluator for MidLoop (L12..L19) on Dual-420.

Evaluates an already-trained GhostLoop MidLoop checkpoint (`standard_hf/` + `aux_scaffolding.pt`)
at inference time, comparing:
  - Straight-out standard 28L (`tau_h = 999.0`, zero extra compute)
  - Dynamic MidLoop at test time (`tau_h in [0.40, 0.25, 0.15]`, `n_passes in [1, 3]`)

Bit-exact to `forward_ghostloop_train(full_context=True)`: Pass-1 runs standard KV-cached 28L
decoding while caching `h_mid` (output of `L[loop_end-1]`); whenever Pass-1 Shannon entropy
`H_1 >= tau_h` on an active row, only those high-entropy rows re-run `L[loop_start..loop_end-1]`
via `aux_mod.forward_tail_layer_fullctx` over their full `h_mid` prefix and decode through
`L[loop_end..n_layers-1]` to produce refined next-token logits.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, StopStringCriteria
from transformers.masking_utils import create_causal_mask

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.eval_dual420_hf import score_response
from ghostloop.scaffolding import GhostLoopModule, compute_exact_entropy


def _mk_causal(base, emb, am, pos):
    if 'input_embeds' in create_causal_mask.__code__.co_varnames:
        return create_causal_mask(config=base.config, input_embeds=emb, attention_mask=am, past_key_values=None, position_ids=pos)
    return create_causal_mask(config=base.config, inputs_embeds=emb, attention_mask=am, past_key_values=None, position_ids=pos)


@torch.inference_mode()
def eval_dual420_midloop(
    model,
    aux_mod: GhostLoopModule,
    tok,
    rows: list[dict],
    tau_h: float = 0.25,
    n_passes: int = 3,
    batch_size: int = 105,
    max_new: int = 256,
) -> dict:
    tok.padding_side = 'left'
    base = model.model
    n_layers = len(base.layers)
    loop_start = int(aux_mod.loop_start)
    loop_end = loop_start + int(aux_mod.tail_layers)
    assert loop_end < n_layers, f'Expected MidLoop (loop_end < n_layers), got {loop_start}..{loop_end}/{n_layers}'

    eos_set = {int(tok.eos_token_id)}
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    if isinstance(im_end, int) and im_end >= 0:
        eos_set.add(im_end)
    stop = StopStringCriteria(tok, ['</answer>', '\n题目：'])

    tot_ok, tot_tag, tot_cap, tot_tok = 0, 0, 0, 0
    tot_bounced, tot_active_steps, tot_flipped = 0, 0, 0
    by_diff = defaultdict(lambda: [0, 0])
    by_track = defaultdict(lambda: [0, 0])

    # Hook to capture exact post-L[loop_end-1] hidden states during standard KV-cached Pass-1
    captured: list[torch.Tensor] = []

    def _mid_hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h)

    handle = base.layers[loop_end - 1].register_forward_hook(_mid_hook)
    try:
        for s in range(0, len(rows), batch_size):
            chunk = rows[s:s + batch_size]
            B = len(chunk)
            enc = tok([r['prompt'] for r in chunk], add_special_tokens=False, return_tensors='pt', padding=True).to('cuda')
            input_ids = enc.input_ids
            attn_mask = enc.attention_mask
            L_p = int(input_ids.shape[1])
            D = int(model.config.hidden_size)

            h_mid_hist = torch.empty((B, L_p + max_new, D), dtype=torch.bfloat16, device='cuda')
            recent = input_ids[:, -24:].clone()
            out_toks: list[list[int]] = [[] for _ in range(B)]
            reason = ['length'] * B
            finished = [False] * B
            active = B

            def _maybe_refine(cur_len: int, p1_logits: torch.Tensor, h_p1_pre_norm: torch.Tensor) -> torch.Tensor:
                nonlocal tot_bounced, tot_active_steps, tot_flipped
                p1_tok = p1_logits.argmax(dim=-1)
                act_mask = torch.tensor([not f for f in finished], dtype=torch.bool, device='cuda')
                tot_active_steps += int(act_mask.sum().item())
                if tau_h >= 100.0 or n_passes <= 0:
                    return p1_tok
                ent = compute_exact_entropy(model, h_p1_pre_norm, chunk_size=256)
                trig = act_mask & (ent >= tau_h)
                b_act = torch.nonzero(trig, as_tuple=False).squeeze(-1)
                ba = int(b_act.numel())
                if ba == 0:
                    return p1_tok
                tot_bounced += ba

                xr = h_mid_hist[b_act, :cur_len]
                am_r = attn_mask[b_act, :cur_len]
                pos_r = am_r.cumsum(-1).sub(1).masked_fill(am_r == 0, 0)
                causal_r = _mk_causal(base, xr, am_r, pos_r)
                rope_r = base.rotary_emb(xr, pos_r)
                b_sub = torch.arange(ba, device='cuda', dtype=torch.long)
                t_sub = torch.full((ba,), cur_len - 1, device='cuda', dtype=torch.long)

                for r in range(min(n_passes, aux_mod.max_extra_passes)):
                    xr = aux_mod.apply_entry_masked(xr, b_sub, t_sub, r)
                    for k, i in enumerate(range(loop_start, loop_end)):
                        xr = aux_mod.forward_tail_layer_fullctx(
                            base.layers[i], r, k, xr, b_sub, t_sub,
                            position_embeddings=rope_r, position_ids=pos_r, attention_mask=causal_r,
                        )
                for i in range(loop_end, n_layers):
                    lo = base.layers[i](xr, attention_mask=causal_r, position_ids=pos_r, position_embeddings=rope_r, use_cache=False)
                    xr = lo[0] if isinstance(lo, tuple) else lo
                h_ref = base.norm(xr[:, -1, :])
                lg_ref = model.lm_head(h_ref)
                ref_tok = lg_ref.argmax(dim=-1)
                tot_flipped += int((ref_tok != p1_tok[b_act]).sum().item())
                out_tok = p1_tok.clone()
                out_tok[b_act] = ref_tok
                return out_tok

            # Hook to also grab exact pre-norm final hidden state for Pass-1 entropy
            cap_last: list[torch.Tensor] = []

            def _last_hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap_last.append(h[:, -1, :])

            h_last_handle = base.layers[-1].register_forward_hook(_last_hook)
            try:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    captured.clear()
                    cap_last.clear()
                    past = DynamicCache()
                    out = model(input_ids=input_ids, attention_mask=attn_mask, past_key_values=past, use_cache=True, logits_to_keep=1)
                    h_mid_hist[:, :L_p, :] = captured[-1].to(torch.bfloat16)
                    cur_len = L_p
                    nxt = _maybe_refine(cur_len, out.logits[:, -1, :], cap_last[-1]).unsqueeze(-1)

                    for step in range(max_new):
                        recent = torch.cat((recent, nxt), dim=1)[:, -24:]
                        end_mark = stop(recent, None).tolist()
                        t_list = nxt.squeeze(-1).tolist()
                        for i in range(B):
                            if finished[i]:
                                continue
                            t = t_list[i]
                            if t in eos_set:
                                reason[i] = 'eos'
                                finished[i] = True
                                active -= 1
                                continue
                            out_toks[i].append(t)
                            if end_mark[i]:
                                reason[i] = 'marker'
                                finished[i] = True
                                active -= 1
                        if active == 0 or step + 1 == max_new:
                            break
                        attn_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=attn_mask.dtype, device='cuda')], dim=1)
                        captured.clear()
                        cap_last.clear()
                        out = model(input_ids=nxt, attention_mask=attn_mask, past_key_values=past, use_cache=True, logits_to_keep=1)
                        h_mid_hist[:, cur_len:cur_len + 1, :] = captured[-1].to(torch.bfloat16)
                        cur_len += 1
                        nxt = _maybe_refine(cur_len, out.logits[:, -1, :], cap_last[-1]).unsqueeze(-1)
                del past, out
            finally:
                h_last_handle.remove()

            texts = tok.batch_decode(out_toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for r, txt, g, why in zip(chunk, texts, out_toks, reason):
                ok, has_tag = score_response(r, txt)
                ok_i = int(ok > 0.5)
                tot_ok += ok_i
                tot_tag += int(has_tag)
                tot_cap += int(why == 'length')
                tot_tok += len(g)
                by_diff[r['difficulty']][0] += ok_i
                by_diff[r['difficulty']][1] += 1
                by_track[r['track']][0] += ok_i
                by_track[r['track']][1] += 1
    finally:
        handle.remove()

    n = len(rows)
    return dict(
        tau_h=tau_h,
        n_passes=n_passes,
        n=n,
        correct=tot_ok,
        acc=round(100.0 * tot_ok / max(1, n), 2),
        bounce_pct=round(100.0 * tot_bounced / max(1, tot_active_steps), 2),
        flip_cnt=tot_flipped,
        caps=tot_cap,
        avg_tok=round(tot_tok / max(1, n), 1),
        by_difficulty={k: dict(correct=v[0], n=v[1], acc=round(100.0 * v[0] / max(1, v[1]), 2)) for k, v in sorted(by_diff.items())},
        by_track={k: dict(correct=v[0], n=v[1], acc=round(100.0 * v[0] / max(1, v[1]), 2)) for k, v in sorted(by_track.items())},
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path, required=True, help='Run dir containing standard_hf/ and aux_scaffolding.pt')
    ap.add_argument('--eval-file', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=105)
    z = ap.parse_args()

    meta = json.loads((z.run_dir / 'train_meta.json').read_text(encoding='utf-8'))
    rows = [json.loads(l) for l in z.eval_file.read_text(encoding='utf-8').splitlines() if l.strip()]
    mpath = z.run_dir / 'standard_hf'
    tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(mpath), dtype=torch.bfloat16, local_files_only=(os.environ.get('HF_HUB_OFFLINE', '0') == '1'), attn_implementation='sdpa',
    ).eval().requires_grad_(False).to('cuda')

    aux_mod = GhostLoopModule(
        hidden_size=int(model.config.hidden_size),
        tail_layers=int(meta.get('tail_layers', 8)),
        max_extra_passes=3,
        rms_scale=bool(meta.get('rms_scale', True)),
        loop_start=int(meta['loop_start']),
    ).to('cuda').eval()
    sd = torch.load(z.run_dir / 'aux_scaffolding.pt', map_location='cuda', weights_only=True)
    aux_mod.load_state_dict(sd, strict=True)
    aux_mod.requires_grad_(False)

    configs = [
        (999.0, 0),   # Exact 28L straight-out sanity check
        (0.40, 1),
        (0.40, 3),
        (0.25, 3),
        (0.15, 3),
    ]
    results = []
    for tau_h, npass in configs:
        t1 = time.perf_counter()
        r = eval_dual420_midloop(model, aux_mod, tok, rows, tau_h=tau_h, n_passes=npass, batch_size=z.batch_size)
        dt = round(time.perf_counter() - t1, 1)
        r['elapsed_sec'] = dt
        results.append(r)
        bd, bt = r['by_difficulty'], r['by_track']
        tag = '28L-Straight' if tau_h >= 100 else f'MidLoop(tau={tau_h:.2f},p={npass})'
        print(
            f'  [{tag:24s}] Dual420={r["correct"]:3d}/{r["n"]} ({r["acc"]:5.2f}%) | '
            f'bounce={r["bounce_pct"]:5.2f}% flips={r["flip_cnt"]:3d} | '
            f'Easy={bd["easy"]["acc"]:5.1f}% Hard={bd["hard"]["acc"]:5.1f}% Ext={bd["extreme"]["acc"]:5.1f}% | '
            f'Graph={bt["graph"]["acc"]:5.1f}% CSP={bt["csp"]["acc"]:5.1f}% Math={bt["math"]["acc"]:5.1f}% [{dt:.1f}s]',
            flush=True,
        )

    z.out.parent.mkdir(parents=True, exist_ok=True)
    z.out.write_text(json.dumps(dict(run_dir=str(z.run_dir), results=results), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[eval_dual420_midloop_infer] Saved {z.out}', flush=True)


if __name__ == '__main__':
    main()
