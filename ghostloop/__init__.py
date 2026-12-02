"""GhostLoop: Entropy-Triggered Tail-Loop Scaffolding for Zero-Overhead LLM Fine-Tuning."""
from .scaffolding import (
    GhostLoopModule,
    ZeroInitShallowAdapter,
    chunked_dual_exit_loss,
    chunked_selected_ce,
    compute_exact_entropy,
    detect_backbone_arch,
    diagnose_step80_absorption,
    forward_ghostloop_train,
    forward_standard_train,
    load_hf_model,
    patch_granite_mamba2_einsum,
    resolve_ghostloop_preset,
)

__version__ = '0.2.0'

__all__ = [
    '__version__',
    'GhostLoopModule',
    'ZeroInitShallowAdapter',
    'chunked_dual_exit_loss',
    'chunked_selected_ce',
    'compute_exact_entropy',
    'detect_backbone_arch',
    'diagnose_step80_absorption',
    'forward_ghostloop_train',
    'forward_standard_train',
    'load_hf_model',
    'patch_granite_mamba2_einsum',
    'resolve_ghostloop_preset',
]
