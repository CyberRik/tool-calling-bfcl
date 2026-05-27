"""Deterministic seeding across the stack.

Why this matters: model training and evaluation are sensitive to the RNG
states of Python, NumPy, PyTorch, and the CUDA kernels. A correct seed call
sets all of them, otherwise comparisons across runs are not meaningful.

Use `set_seed()` once at the top of every entrypoint script, immediately
after loading the config.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Set every random generator we touch to a known state.

    Args:
        seed: The integer seed.
        deterministic: If True, force PyTorch to use deterministic algorithms.
            This is slower and can fail on some ops, but is required for
            byte-exact reproducibility. Default False — close enough for
            research, fast enough to be useful.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # PYTHONHASHSEED affects dict ordering on a fresh interpreter. Setting it
    # here only helps subprocesses we spawn; it has no effect on the current
    # interpreter — but it's the convention everyone follows so we keep it.
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        # cuBLAS workspace must be set for determinism on CUDA >=10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
