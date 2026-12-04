"""Test-only stand-ins, so unit tests need no model files."""

import numpy as np


def fake_embedding(identity: int = 0, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """A 512-value vector: same ``identity`` points the same way, others are nearly orthogonal."""
    base = np.random.default_rng([1, identity]).normal(size=512)
    jitter = np.random.default_rng([2, identity, seed]).normal(size=512)
    return 20 * (base + noise * jitter) / np.sqrt(512)
