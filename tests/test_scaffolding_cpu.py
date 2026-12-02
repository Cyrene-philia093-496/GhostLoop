"""Pure-CPU unit tests for GhostLoop compatibility guards, scaffolding invariants, and trainer schema checks.

Runs cleanly under both `pytest -q tests/` and stdlib `python -m unittest discover -s tests`.
"""
from __future__ import annotations

import json
from pathlib import Path
import types
import unittest
import warnings

import torch
import torch.nn as nn

import ghostloop
import ghostloop.scaffolding as sc
from ghostloop.trainer import encode_rows, load_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeRMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = 1e-6


class _FakeAttnLayer(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.input_layernorm = _FakeRMSNorm(dim)
        self.post_attention_layernorm = _FakeRMSNorm(dim)
        self.self_attn = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)


class _FakeDecoderModel(nn.Module):
    def __init__(self, n_layers: int = 4, dim: int = 16, sliding_window: int | None = None):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, dim)
        self.model.layers = nn.ModuleList([_FakeAttnLayer(dim) for _ in range(n_layers)])
        self.model.norm = _FakeRMSNorm(dim)
        self.lm_head = nn.Linear(dim, 32, bias=False)
        self.config = types.SimpleNamespace(hidden_size=dim, sliding_window=sliding_window)


class _DummyTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 20) for c in text]


class TestGhostLoopCPU(unittest.TestCase):
    def test_version_exposed(self) -> None:
        self.assertIsInstance(ghostloop.__version__, str)
        self.assertTrue(len(ghostloop.__version__) > 0)

    def test_build_causal_mask_transformers_456_cache_position(self) -> None:
        captured: dict[str, object] = {}

        def fake_ccm_456(config, input_embeds, attention_mask, cache_position, past_key_values, position_ids=None):
            captured['cache_position'] = cache_position
            return torch.zeros((input_embeds.shape[0], 1, input_embeds.shape[1], input_embeds.shape[1]))

        orig_ccm, orig_params = sc.create_causal_mask, sc._CAUSAL_MASK_PARAMS
        try:
            sc.create_causal_mask = fake_ccm_456
            sc._CAUSAL_MASK_PARAMS = {
                'config', 'input_embeds', 'attention_mask', 'cache_position', 'past_key_values', 'position_ids',
            }
            emb = torch.zeros((2, 7, 16))
            am = torch.ones((2, 7), dtype=torch.long)
            pos = torch.arange(7).unsqueeze(0).expand(2, -1)
            out = sc._build_causal_mask(None, emb, am, pos)
            self.assertEqual(tuple(out.shape), (2, 1, 7, 7))
            self.assertTrue(torch.equal(captured['cache_position'], torch.arange(7)))
        finally:
            sc.create_causal_mask, sc._CAUSAL_MASK_PARAMS = orig_ccm, orig_params

    def test_validate_backbone_compat_rejects_gpt2_and_accepts_gdn_and_mamba(self) -> None:
        class FakeGPT2(nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = nn.Module()

        with self.assertRaisesRegex(NotImplementedError, 'GPT-2'):
            sc._validate_backbone_compat(FakeGPT2())

        class FakeGDNLayer(nn.Module):
            def __init__(self, dim: int = 8):
                super().__init__()
                self.input_layernorm = _FakeRMSNorm(dim)
                self.post_attention_layernorm = _FakeRMSNorm(dim)
                self.linear_attn = nn.Linear(dim, dim)
                self.mlp = nn.Linear(dim, dim)

        class FakeMambaLayer(nn.Module):
            def __init__(self, dim: int = 8):
                super().__init__()
                self.input_layernorm = _FakeRMSNorm(dim)
                self.post_attention_layernorm = _FakeRMSNorm(dim)
                self.mamba = nn.Linear(dim, dim)
                self.shared_mlp = nn.Linear(dim, dim)

        # Native Qwen3.5 GDN (nested VLM model.language_model layout) must be accepted in v0.2
        q35_like = nn.Module()
        q35_like.model = nn.Module()
        q35_like.model.language_model = nn.Module()
        q35_like.model.language_model.embed_tokens = nn.Embedding(32, 8)
        q35_like.model.language_model.layers = nn.ModuleList(
            [_FakeAttnLayer(8) if (i + 1) % 4 == 0 else FakeGDNLayer(8) for i in range(24)]
        )
        q35_like.model.language_model.norm = _FakeRMSNorm(8)
        q35_like.lm_head = nn.Linear(8, 32, bias=False)
        q35_like.config = types.SimpleNamespace(text_config=types.SimpleNamespace(hidden_size=8))
        sc._validate_backbone_compat(q35_like)

        # Hybrid Mamba-2 (Granite-4.0-H layout: 40L with full attn at [5, 15, 25, 35])
        granite_like = _FakeDecoderModel(n_layers=1, dim=8)
        granite_like.model.layers = nn.ModuleList(
            [_FakeAttnLayer(8) if i in (5, 15, 25, 35) else FakeMambaLayer(8) for i in range(40)]
        )
        sc._validate_backbone_compat(granite_like)

    def test_detect_arch_and_resolve_presets_v02_law(self) -> None:
        class FakeGDNLayer(nn.Module):
            def __init__(self, dim: int = 8):
                super().__init__()
                self.input_layernorm = _FakeRMSNorm(dim)
                self.post_attention_layernorm = _FakeRMSNorm(dim)
                self.linear_attn = nn.Linear(dim, dim)
                self.mlp = nn.Linear(dim, dim)

        class FakeMambaLayer(nn.Module):
            def __init__(self, dim: int = 8):
                super().__init__()
                self.input_layernorm = _FakeRMSNorm(dim)
                self.post_attention_layernorm = _FakeRMSNorm(dim)
                self.mamba = nn.Linear(dim, dim)
                self.shared_mlp = nn.Linear(dim, dim)

        # 1. Full-attention 28L (Qwen2.5 / Qwen3)
        full_28 = _FakeDecoderModel(n_layers=28, dim=8)
        a_full = sc.detect_backbone_arch(full_28)
        self.assertFalse(a_full['is_hybrid'])
        self.assertEqual(a_full['hybrid_kind'], 'full_attention')
        self.assertEqual(a_full['linear_ratio'], 0.0)
        self.assertEqual((sc.resolve_ghostloop_preset(full_28, 'none')['tail_layers'],
                          sc.resolve_ghostloop_preset(full_28, 'none')['max_extra_passes']), (8, 3))
        self.assertEqual((sc.resolve_ghostloop_preset(full_28, 'surgical')['tail_layers'],
                          sc.resolve_ghostloop_preset(full_28, 'surgical')['max_extra_passes']), (1, 1))
        self.assertEqual((sc.resolve_ghostloop_preset(full_28, 'reasoning')['tail_layers'],
                          sc.resolve_ghostloop_preset(full_28, 'reasoning')['max_extra_passes']), (8, 3))
        self.assertEqual((sc.resolve_ghostloop_preset(full_28, 'auto')['tail_layers'],
                          sc.resolve_ghostloop_preset(full_28, 'auto')['max_extra_passes']), (1, 1))
        # Explicit overrides always win over preset
        ov = sc.resolve_ghostloop_preset(full_28, 'surgical', tail_layers=2, max_extra_passes=3)
        self.assertTrue(ov['overridden'])
        self.assertEqual((ov['tail_layers'], ov['max_extra_passes']), (2, 3))

        # 2. Hybrid GDN 24L (Qwen3.5: 75% linear, attn at [3,7,11,15,19,23])
        q35_24 = _FakeDecoderModel(n_layers=1, dim=8)
        q35_24.model.layers = nn.ModuleList(
            [_FakeAttnLayer(8) if (i + 1) % 4 == 0 else FakeGDNLayer(8) for i in range(24)]
        )
        a_q35 = sc.detect_backbone_arch(q35_24)
        self.assertTrue(a_q35['is_hybrid'])
        self.assertEqual(a_q35['hybrid_kind'], 'hybrid_gdn')
        self.assertAlmostEqual(a_q35['linear_ratio'], 0.75)
        self.assertEqual(a_q35['two_attn_tail_k'], 8)
        self.assertEqual((sc.resolve_ghostloop_preset(q35_24, 'auto')['tail_layers'],
                          sc.resolve_ghostloop_preset(q35_24, 'auto')['max_extra_passes']), (8, 3))
        self.assertEqual((sc.resolve_ghostloop_preset(q35_24, 'reasoning')['tail_layers'],
                          sc.resolve_ghostloop_preset(q35_24, 'reasoning')['max_extra_passes']), (8, 3))
        self.assertEqual((sc.resolve_ghostloop_preset(q35_24, 'surgical')['tail_layers'],
                          sc.resolve_ghostloop_preset(q35_24, 'surgical')['max_extra_passes']), (24, 3))
        self.assertEqual((sc.resolve_ghostloop_preset(q35_24, 'hybrid_full')['tail_layers'],
                          sc.resolve_ghostloop_preset(q35_24, 'hybrid_full')['max_extra_passes']), (24, 3))

        # 3. Hybrid Mamba-2 40L (Granite-4.0-H: 90% linear, attn at [5,15,25,35])
        gr_40 = _FakeDecoderModel(n_layers=1, dim=8)
        gr_40.model.layers = nn.ModuleList(
            [_FakeAttnLayer(8) if i in (5, 15, 25, 35) else FakeMambaLayer(8) for i in range(40)]
        )
        a_gr = sc.detect_backbone_arch(gr_40)
        self.assertTrue(a_gr['is_hybrid'])
        self.assertEqual(a_gr['hybrid_kind'], 'hybrid_mamba')
        self.assertAlmostEqual(a_gr['linear_ratio'], 0.90)
        self.assertEqual(a_gr['two_attn_tail_k'], 16)
        self.assertEqual((sc.resolve_ghostloop_preset(gr_40, 'auto')['tail_layers'],
                          sc.resolve_ghostloop_preset(gr_40, 'auto')['max_extra_passes']), (16, 3))
        self.assertEqual((sc.resolve_ghostloop_preset(gr_40, 'hybrid_full')['tail_layers'],
                          sc.resolve_ghostloop_preset(gr_40, 'hybrid_full')['max_extra_passes']), (40, 3))

    def test_diagnose_step80_absorption_regimes(self) -> None:
        # 1. Low shock (Numina10K)
        d_low = sc.diagnose_step80_absorption(0.5837, 0.4945, 0.0316, is_hybrid=False, tail_layers=1, max_extra_passes=1)
        self.assertEqual(d_low['regime'], 'low_shock')
        self.assertEqual(d_low['recommended_preset'], 'pure')

        # 2. Full-Attention K=1,R=1 on L3 surgical (67.5% absorbed, dH=-0.44) -> well matched
        d_surg = sc.diagnose_step80_absorption(3.2154, 1.0459, -0.443, is_hybrid=False, tail_layers=1, max_extra_passes=1)
        self.assertEqual(d_surg['regime'], 'surgical_well_matched')
        self.assertEqual(d_surg['recommended_preset'], 'surgical')

        # 3. Full-Attention K=1,R=1 on Dual-420 Q25I (25.4% absorbed, dH=+0.25) -> switch to reasoning!
        d_reas = sc.diagnose_step80_absorption(1.8254, 1.3612, 0.2478, is_hybrid=False, tail_layers=1, max_extra_passes=1)
        self.assertEqual(d_reas['regime'], 'deep_reasoning_underabsorbed')
        self.assertEqual(d_reas['recommended_preset'], 'reasoning')

        # 4. Full-Attention K=1,R=1 on Dual-420 Qwen3 (42.8% absorbed, but dH=+0.20 > 0) -> switch to reasoning!
        d_q3 = sc.diagnose_step80_absorption(2.3412, 1.3400, 0.2027, is_hybrid=False, tail_layers=1, max_extra_passes=1)
        self.assertEqual(d_q3['regime'], 'deep_reasoning_underabsorbed')
        self.assertEqual(d_q3['recommended_preset'], 'reasoning')

        # 5. Short toy warmup (< 40 steps) -> no false alarm
        d_short = sc.diagnose_step80_absorption(
            3.7446, 3.6864, 0.0153, is_hybrid=False, tail_layers=1, max_extra_passes=1, freeze_steps=4,
        )
        self.assertEqual(d_short['regime'], 'short_warmup')
        self.assertEqual(d_short['recommended_preset'], 'none')

    def test_validate_backbone_compat_warns_sliding_window(self) -> None:
        sc._SLIDING_WINDOW_WARNED.clear()
        mistral_like = _FakeDecoderModel(n_layers=2, dim=16, sliding_window=4096)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            sc._validate_backbone_compat(mistral_like)
        self.assertTrue(any('sliding_window=4096' in str(w.message) for w in caught))

    def test_ghostloop_module_zero_init_invariants(self) -> None:
        m = _FakeDecoderModel(n_layers=4, dim=16)
        with torch.no_grad():
            for idx, layer in enumerate(m.model.layers):
                layer.input_layernorm.weight.fill_(1.0 + 0.1 * idx)
                layer.post_attention_layernorm.weight.fill_(2.0 + 0.1 * idx)
        mod = sc.GhostLoopModule.from_model(m, tail_layers=2, max_extra_passes=3, rms_scale=False, device='cpu')
        self.assertEqual(mod.loop_start, 2)
        self.assertEqual(int(torch.count_nonzero(mod.pass_embed).item()), 0)
        self.assertEqual(int(torch.count_nonzero(mod.attn_gate).item()), 0)
        self.assertEqual(int(torch.count_nonzero(mod.mlp_gate).item()), 0)
        self.assertTrue(torch.allclose(mod.in_norm_weight[0, 0], m.model.layers[2].input_layernorm.weight))
        self.assertTrue(torch.allclose(mod.post_norm_weight[2, 1], m.model.layers[3].post_attention_layernorm.weight))

    def test_compute_exact_entropy_errors_cleanly_without_triton(self) -> None:
        orig = sc._TRITON_AVAILABLE
        try:
            sc._TRITON_AVAILABLE = False
            with self.assertRaisesRegex(RuntimeError, 'triton>=3.0.0'):
                sc.compute_exact_entropy(_FakeDecoderModel(), torch.zeros((2, 16)))
        finally:
            sc._TRITON_AVAILABLE = orig

    def test_encode_rows_validates_schema_and_toy_files(self) -> None:
        tok = _DummyTokenizer()
        for fname in ('toy_train.jsonl', 'toy_val.jsonl'):
            rows = load_jsonl(REPO_ROOT / 'examples' / fname)
            enc = encode_rows(rows, tok, max_len=512, source_name=fname)
            self.assertEqual(len(enc), len(rows))

        with self.assertRaisesRegex(ValueError, "missing non-empty string field 'prompt'"):
            encode_rows([{'solution': 'ok'}], tok, source_name='bad.jsonl')

        with self.assertRaisesRegex(ValueError, "missing non-empty string field 'solution'"):
            encode_rows([{'prompt': 'Question: hi'}], tok, source_name='bad.jsonl')

        with self.assertRaisesRegex(ValueError, "missing non-empty string field 'solution'"):
            encode_rows([{'prompt': 'Question: hi', 'solution': '   '}], tok, source_name='bad.jsonl')

    def test_published_results_have_no_raw_prompts(self) -> None:
        results_dir = REPO_ROOT / 'results'
        if not results_dir.exists():
            return
        forbidden = {'prompt', 'response', 'question', 'answer'}
        for path in results_dir.rglob('*.json'):
            text = path.read_text(encoding='utf-8')
            data = json.loads(text)
            self.assertIsInstance(data, (dict, list))
            for key in forbidden:
                self.assertNotIn(f'"{key}":', text, f'Unexpected raw text key {key!r} in {path}')


if __name__ == '__main__':
    unittest.main()
