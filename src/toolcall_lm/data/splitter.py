"""Deterministic train/val split.

Why our own splitter and not datasets.train_test_split? Because we want the
split to be exactly reproducible across runs and across machines, given a
single integer seed. The HF version is fine but we want the splitting logic
visible in one place.
"""

from __future__ import annotations

import random
from typing import Sequence, TypeVar

T = TypeVar("T")


def split_train_val(
    rows: Sequence[T], val_fraction: float, seed: int
) -> tuple[list[T], list[T]]:
    """Shuffle rows with the given seed and split off `val_fraction`.

    The original list is not modified. Empty val sets are allowed and return
    ([rows], []).
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")

    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)

    n_val = int(round(len(rows) * val_fraction))
    val_idx = set(indices[:n_val])

    train = [rows[i] for i in range(len(rows)) if i not in val_idx]
    val = [rows[i] for i in range(len(rows)) if i in val_idx]
    return train, val
