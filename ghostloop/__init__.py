"""GhostLoop: Entropy-Triggered Tail-Loop Scaffolding for Zero-Overhead LLM Fine-Tuning."""
from .scaffolding import (
    GhostLoopModule,
    ZeroInitShallowAdapter,
    chunked_dual_exit_loss,
    chunked_selected_ce,
    compute_exact_entropy,
    forward_ghostloop_train,
    forward_standard_train,
    patch_granite_mamba2_einsum,
)

__version__ = '0.1.0'

__all__ = [
    '__version__',
    'GhostLoopModule',
    'ZeroInitShallowAdapter',
    'chunked_dual_exit_loss',
    'chunked_selected_ce',
    'compute_exact_entropy',
    'forward_ghostloop_train',
    'forward_standard_train',
    'patch_granite_mamba2_einsum',
]
