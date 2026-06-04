"""Quality metrics for denoising results."""

from __future__ import annotations

import math

import numpy as np


def mse(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Mean squared error."""
    diff = np.asarray(reference, dtype=np.float64) - np.asarray(candidate, dtype=np.float64)
    return float(np.mean(diff**2))


def psnr(reference: np.ndarray, candidate: np.ndarray, max_value: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB."""
    err = mse(reference, candidate)
    if err == 0:
        return float("inf")
    return float(10.0 * math.log10((max_value**2) / err))


def ssim(reference: np.ndarray, candidate: np.ndarray, max_value: float = 255.0) -> float:
    """Global SSIM approximation without external dependencies."""
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(candidate, dtype=np.float64)
    c1 = (0.01 * max_value) ** 2
    c2 = (0.03 * max_value) ** 2
    mux = x.mean()
    muy = y.mean()
    varx = x.var()
    vary = y.var()
    cov = ((x - mux) * (y - muy)).mean()
    numerator = (2 * mux * muy + c1) * (2 * cov + c2)
    denominator = (mux**2 + muy**2 + c1) * (varx + vary + c2)
    return float(numerator / denominator)

