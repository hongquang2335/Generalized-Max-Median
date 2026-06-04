"""Image filters used in the Generalized Max/Median Filtering experiments.

The implementation follows Zou and Dunsmuir's paper: directional subfilters
are computed on four line segments inside a square window, then combined by a
median decision with the center pixel.
"""

from __future__ import annotations

import numpy as np


def _to_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _pad(image: np.ndarray, radius: int) -> np.ndarray:
    return np.pad(np.asarray(image, dtype=np.float64), radius, mode="reflect")


def median_filter(image: np.ndarray, n: int = 1) -> np.ndarray:
    """Standard median filter with a ``(2n+1) x (2n+1)`` window."""
    if n < 1:
        raise ValueError("n must be >= 1")
    src = np.asarray(image)
    padded = _pad(src, n)
    out = np.empty(src.shape, dtype=np.float64)
    size = 2 * n + 1
    for i in range(src.shape[0]):
        for j in range(src.shape[1]):
            out[i, j] = np.median(padded[i : i + size, j : j + size])
    return _to_uint8(out)


def gaussian_filter(image: np.ndarray, sigma: float = 1.0, radius: int | None = None) -> np.ndarray:
    """Small Gaussian smoothing filter used as a baseline."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if radius is None:
        radius = max(1, int(3 * sigma))
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(ax**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    src = _pad(image, radius)
    tmp = np.empty_like(src)
    for i in range(src.shape[0]):
        tmp[i, :] = np.convolve(src[i, :], kernel, mode="same")
    out_pad = np.empty_like(tmp)
    for j in range(tmp.shape[1]):
        out_pad[:, j] = np.convolve(tmp[:, j], kernel, mode="same")
    return _to_uint8(out_pad[radius:-radius, radius:-radius])


def bilateral_filter(
    image: np.ndarray,
    n: int = 2,
    sigma_spatial: float = 2.0,
    sigma_range: float = 25.0,
) -> np.ndarray:
    """Simple bilateral filter baseline."""
    if n < 1:
        raise ValueError("n must be >= 1")
    src = np.asarray(image, dtype=np.float64)
    padded = _pad(src, n)
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
    spatial = np.exp(-(xx**2 + yy**2) / (2 * sigma_spatial**2))
    out = np.empty(src.shape, dtype=np.float64)
    size = 2 * n + 1
    for i in range(src.shape[0]):
        for j in range(src.shape[1]):
            window = padded[i : i + size, j : j + size]
            center = padded[i + n, j + n]
            tonal = np.exp(-((window - center) ** 2) / (2 * sigma_range**2))
            weights = spatial * tonal
            out[i, j] = np.sum(weights * window) / np.sum(weights)
    return _to_uint8(out)


def _directional_order_values(padded: np.ndarray, i: int, j: int, n: int, r: int) -> tuple[float, float]:
    center_i = i + n
    center_j = j + n
    offsets = (
        [(0, k) for k in range(-n, n + 1) if k != 0],
        [(k, 0) for k in range(-n, n + 1) if k != 0],
        [(k, k) for k in range(-n, n + 1) if k != 0],
        [(k, -k) for k in range(-n, n + 1) if k != 0],
    )
    lows = []
    highs = []
    for direction in offsets:
        values = np.array([padded[center_i + di, center_j + dj] for di, dj in direction])
        ordered = np.sort(values)
        lows.append(ordered[r - 1])
        highs.append(ordered[2 * n - r])
    return float(max(lows)), float(max(highs))


def generalized_max_median_filter(image: np.ndarray, n: int = 3, r: int = 2) -> np.ndarray:
    """Generalized Max/Median Filter.

    For each pixel, four directional windows are sorted after removing the
    center pixel. Then ``S1=max(x_(r)^k)`` and
    ``S2=max(x_(2n-r+1)^k)`` are combined as ``median(S1, S2, center)``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 1 <= r <= n:
        raise ValueError("r must satisfy 1 <= r <= n")
    src = np.asarray(image)
    padded = _pad(src, n)
    out = np.empty(src.shape, dtype=np.float64)
    for i in range(src.shape[0]):
        for j in range(src.shape[1]):
            s1, s2 = _directional_order_values(padded, i, j, n, r)
            out[i, j] = np.median([s1, s2, padded[i + n, j + n]])
    return _to_uint8(out)


def max_median_filter(image: np.ndarray, n: int = 3) -> np.ndarray:
    """Max/Median Filter, recovered from GMM when ``r=n``."""
    return generalized_max_median_filter(image, n=n, r=n)


def sobel_gradient(image: np.ndarray) -> np.ndarray:
    """Return Sobel gradient magnitude."""
    src = np.asarray(image, dtype=np.float64)
    padded = _pad(src, 1)
    gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    gy_kernel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)
    gx = np.empty(src.shape, dtype=np.float64)
    gy = np.empty(src.shape, dtype=np.float64)
    for i in range(src.shape[0]):
        for j in range(src.shape[1]):
            window = padded[i : i + 3, j : j + 3]
            gx[i, j] = np.sum(window * gx_kernel)
            gy[i, j] = np.sum(window * gy_kernel)
    return np.hypot(gx, gy)


def adaptive_gmm_filter(
    image: np.ndarray,
    n: int = 3,
    t1: float = 80.0,
    t2: float = 300.0,
) -> np.ndarray:
    """Adaptive GMM using local variance to select ``r``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    src = np.asarray(image)
    padded = _pad(src, n)
    out = np.empty(src.shape, dtype=np.float64)
    size = 2 * n + 1
    for i in range(src.shape[0]):
        for j in range(src.shape[1]):
            var = np.var(padded[i : i + size, j : j + size])
            if var < t1:
                r = min(3, n)
            elif var < t2:
                r = min(2, n)
            else:
                r = 1
            s1, s2 = _directional_order_values(padded, i, j, n, r)
            out[i, j] = np.median([s1, s2, padded[i + n, j + n]])
    return _to_uint8(out)


def edge_aware_gmm_filter(
    image: np.ndarray,
    n: int = 3,
    t1: float | None = None,
    t2: float | None = None,
) -> np.ndarray:
    """Edge-Aware Adaptive GMM using Sobel gradient to select ``r``.

    High-gradient pixels use small ``r`` to preserve details; flat areas use
    larger ``r`` for stronger noise suppression.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    src = np.asarray(image)
    grad = sobel_gradient(src)
    if t1 is None:
        t1 = float(np.percentile(grad, 55))
    if t2 is None:
        t2 = float(np.percentile(grad, 85))
    padded = _pad(src, n)
    out = np.empty(src.shape, dtype=np.float64)
    for i in range(src.shape[0]):
        for j in range(src.shape[1]):
            if grad[i, j] > t2:
                r = 1
            elif grad[i, j] > t1:
                r = min(2, n)
            else:
                r = min(3, n)
            s1, s2 = _directional_order_values(padded, i, j, n, r)
            out[i, j] = np.median([s1, s2, padded[i + n, j + n]])
    return _to_uint8(out)

