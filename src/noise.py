"""Noise models for image filtering experiments."""

from __future__ import annotations

import numpy as np


def _rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _clip(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def add_gaussian_noise(image: np.ndarray, sigma: float = 20.0, seed: int | None = None) -> np.ndarray:
    """Add zero-mean Gaussian noise."""
    noisy = np.asarray(image, dtype=np.float64) + _rng(seed).normal(0.0, sigma, np.asarray(image).shape)
    return _clip(noisy)


def add_salt_pepper_noise(image: np.ndarray, density: float = 0.03, seed: int | None = None) -> np.ndarray:
    """Add salt-and-pepper impulse noise."""
    if not 0 <= density <= 1:
        raise ValueError("density must be in [0, 1]")
    gen = _rng(seed)
    noisy = np.asarray(image).copy()
    mask = gen.random(noisy.shape)
    noisy[mask < density / 2] = 0
    noisy[(mask >= density / 2) & (mask < density)] = 255
    return noisy.astype(np.uint8)


def add_speckle_noise(image: np.ndarray, variance: float = 0.03, seed: int | None = None) -> np.ndarray:
    """Add multiplicative speckle noise."""
    src = np.asarray(image, dtype=np.float64)
    noisy = src + src * _rng(seed).normal(0.0, variance**0.5, src.shape)
    return _clip(noisy)

