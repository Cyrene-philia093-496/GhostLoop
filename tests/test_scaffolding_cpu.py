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

    def test_validate_backbone_compat_rejects_gpt2_and_gdn(self) -> None:
        class FakeGPT2(nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = nn.Module()

        with self.assertRaisesRegex(NotImplementedError, 'GPT-2'):
            sc._validate_backbone_compat(FakeGPT2())

        class FakeGDNLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = _FakeRMSNorm(8)
                self.post_attention_layernorm = _FakeRMSNorm(8)
                self.linear_attn = nn.Linear(8, 8)
                self.mlp = nn.Linear(8, 8)

        gdn = _FakeDecoderModel(n_layers=1, dim=8)
        gdn.model.layers = nn.ModuleList([FakeGDNLayer()])
        with self.assertRaisesRegex(NotImplementedError, 'linear_attn'):
            sc._validate_backbone_compat(gdn)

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
