"""Run the full denoising experiment suite."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from .filters import (
    adaptive_gmm_filter,
    bilateral_filter,
    edge_aware_gmm_filter,
    gaussian_filter,
    generalized_max_median_filter,
    max_median_filter,
    median_filter,
)
from .image_io import load_pgm, save_pgm
from .metrics import mse, psnr, ssim
from .noise import add_gaussian_noise, add_salt_pepper_noise, add_speckle_noise
from .visualize import save_bar_chart_svg, save_contact_sheet, save_labeled_contact_sheet_svg, save_line_chart_svg


def _synthetic_images(size: int = 128) -> dict[str, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size]
    gradient = (45 + 170 * x / (size - 1)).astype(np.float64)
    cameraman = gradient.copy()
    cameraman[(x - size * 0.35) ** 2 + (y - size * 0.35) ** 2 < (size * 0.18) ** 2] = 35
    cameraman[(x > size * 0.50) & (x < size * 0.57) & (y > size * 0.18) & (y < size * 0.82)] = 230
    cameraman[np.abs(y - x + 22) < 2] = 245

    coins = np.full((size, size), 55, dtype=np.float64)
    centers = [(36, 36, 18), (88, 40, 21), (58, 88, 24), (102, 98, 14)]
    for cy, cx, radius in centers:
        dist = np.hypot(y - cy, x - cx)
        coins[dist < radius] = 160 + 50 * np.cos(dist[dist < radius] / radius * np.pi)
        coins[np.abs(dist - radius) < 1.7] = 235

    barbara = 110 + 35 * np.sin(x / 3.2) + 28 * np.sin((x + y) / 5.5)
    cloth_mask = (x > 24) & (x < 104) & (y > 44) & (y < 86)
    stripe = 35 * np.sign(np.sin(x / 2.0))
    barbara[cloth_mask] += stripe[cloth_mask]

    return {
        "synthetic_cameraman": np.clip(cameraman, 0, 255).astype(np.uint8),
        "synthetic_coins": np.clip(coins, 0, 255).astype(np.uint8),
        "synthetic_barbara": np.clip(barbara, 0, 255).astype(np.uint8),
    }


def _fit_for_experiment(image: np.ndarray, max_size: int) -> np.ndarray:
    if max(image.shape) <= max_size:
        return image
    step = int(np.ceil(max(image.shape) / max_size))
    return image[::step, ::step]


def load_originals(root: Path, max_size: int = 64) -> dict[str, np.ndarray]:
    original_dir = root / "data" / "original"
    images = {}
    if original_dir.exists():
        for path in sorted(original_dir.glob("*.pgm")):
            images[path.stem] = _fit_for_experiment(load_pgm(path), max_size)
    if images:
        return images
    images = _synthetic_images(size=max_size)
    for name, image in images.items():
        save_pgm(original_dir / f"{name}.pgm", image)
    return images


def _filter_suite(n: int, r: int):
    return {
        "median": lambda img: median_filter(img, n=1),
        "gaussian": lambda img: gaussian_filter(img, sigma=1.0),
        "bilateral": lambda img: bilateral_filter(img, n=2),
        "max_median": lambda img: max_median_filter(img, n=n),
        "gmm": lambda img: generalized_max_median_filter(img, n=n, r=r),
        "adaptive_gmm": lambda img: adaptive_gmm_filter(img, n=n),
        "edge_aware_adaptive_gmm": lambda img: edge_aware_gmm_filter(img, n=n),
    }


def _noise_suite():
    return {
        "gaussian_sigma20": lambda img, seed: add_gaussian_noise(img, sigma=20, seed=seed),
        "salt_pepper_d003": lambda img, seed: add_salt_pepper_noise(img, density=0.03, seed=seed),
        "speckle_var003": lambda img, seed: add_speckle_noise(img, variance=0.03, seed=seed),
    }


def run(root: Path, n: int = 3, r: int = 2, max_size: int = 64) -> Path:
    originals = load_originals(root, max_size=max_size)
    rows = []
    summary: dict[str, list[float]] = {}
    noisy_dir = root / "data" / "noisy"
    result_dir = root / "data" / "results"
    chart_dir = root / "data" / "charts"

    for image_idx, (image_name, clean) in enumerate(originals.items()):
        for noise_idx, (noise_name, make_noise) in enumerate(_noise_suite().items()):
            noisy = make_noise(clean, seed=1000 + image_idx * 10 + noise_idx)
            save_pgm(noisy_dir / f"{image_name}__{noise_name}.pgm", noisy)
            sheet_images = [clean, noisy]
            sheet_labels = ["Original", "Noisy"]
            rows.append(_metric_row(image_name, noise_name, "noisy", clean, noisy, 0.0))
            summary.setdefault("noisy", []).append(psnr(clean, noisy))

            for filter_name, filter_fn in _filter_suite(n=n, r=r).items():
                start = time.perf_counter()
                denoised = filter_fn(noisy)
                runtime = time.perf_counter() - start
                save_pgm(result_dir / f"{image_name}__{noise_name}__{filter_name}.pgm", denoised)
                sheet_images.append(denoised)
                sheet_labels.append(_display_name(filter_name))
                row = _metric_row(image_name, noise_name, filter_name, clean, denoised, runtime)
                rows.append(row)
                summary.setdefault(filter_name, []).append(row["psnr"])

            save_contact_sheet(result_dir / f"{image_name}__{noise_name}__compare.pgm", sheet_images, columns=3)
            save_labeled_contact_sheet_svg(
                result_dir / f"{image_name}__{noise_name}__compare.svg",
                f"{image_name} - {noise_name}",
                sheet_labels,
                sheet_images,
                columns=3,
            )

    metrics_path = result_dir / "metrics.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "noise", "method", "mse", "psnr", "ssim", "runtime_sec"])
        writer.writeheader()
        writer.writerows(rows)

    labels = list(summary)
    values = [float(np.mean(summary[label])) for label in labels]
    save_bar_chart_svg(chart_dir / "average_psnr.svg", "Average PSNR by method", labels, values)
    _write_by_noise_summary(result_dir / "by_noise_summary.csv", rows)
    _write_runtime_summary(result_dir / "runtime_summary.csv", rows)
    _run_r_survey(root, originals, n=n, max_size=max_size)
    _write_visual_analysis(result_dir / "visual_analysis.md")
    return metrics_path


def _display_name(method: str) -> str:
    names = {
        "median": "Median",
        "gaussian": "Gaussian",
        "bilateral": "Bilateral",
        "max_median": "Max/Median",
        "gmm": "GMM",
        "adaptive_gmm": "Adaptive GMM",
        "edge_aware_adaptive_gmm": "Edge-aware GMM",
    }
    return names.get(method, method)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _write_by_noise_summary(path: Path, rows: list[dict[str, str | float]]) -> None:
    """Write average PSNR/SSIM per method and noise type."""
    grouped: dict[tuple[str, str], dict[str, list[float]]] = {}
    for row in rows:
        key = (str(row["noise"]), str(row["method"]))
        bucket = grouped.setdefault(key, {"psnr": [], "ssim": []})
        bucket["psnr"].append(float(row["psnr"]))
        bucket["ssim"].append(float(row["ssim"]))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["noise", "method", "avg_psnr", "avg_ssim"])
        writer.writeheader()
        for noise, method in sorted(grouped):
            values = grouped[(noise, method)]
            writer.writerow(
                {
                    "noise": noise,
                    "method": method,
                    "avg_psnr": round(_mean(values["psnr"]), 6),
                    "avg_ssim": round(_mean(values["ssim"]), 6),
                }
            )


def _write_runtime_summary(path: Path, rows: list[dict[str, str | float]]) -> None:
    """Write average runtime in milliseconds for implemented filters."""
    wanted = {"median", "max_median", "gmm", "adaptive_gmm", "edge_aware_adaptive_gmm"}
    grouped: dict[str, list[float]] = {}
    for row in rows:
        method = str(row["method"])
        if method in wanted:
            grouped.setdefault(method, []).append(float(row["runtime_sec"]) * 1000.0)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "avg_runtime_ms"])
        writer.writeheader()
        for method in ["median", "max_median", "gmm", "adaptive_gmm", "edge_aware_adaptive_gmm"]:
            writer.writerow({"method": method, "avg_runtime_ms": round(_mean(grouped.get(method, [])), 3)})


def _run_r_survey(root: Path, originals: dict[str, np.ndarray], n: int, max_size: int) -> None:
    """Survey GMM performance for r=1..n, the experiment closest to the paper."""
    result_dir = root / "data" / "results"
    chart_dir = root / "data" / "charts"
    rows = []
    for r_value in range(1, n + 1):
        psnr_values = []
        ssim_values = []
        runtime_values = []
        for image_idx, (image_name, clean) in enumerate(originals.items()):
            for noise_idx, (noise_name, make_noise) in enumerate(_noise_suite().items()):
                noisy = make_noise(clean, seed=2000 + image_idx * 10 + noise_idx)
                start = time.perf_counter()
                denoised = generalized_max_median_filter(noisy, n=n, r=r_value)
                runtime = time.perf_counter() - start
                psnr_values.append(psnr(clean, denoised))
                ssim_values.append(ssim(clean, denoised))
                runtime_values.append(runtime * 1000.0)
                rows.append(
                    {
                        "r": r_value,
                        "image": image_name,
                        "noise": noise_name,
                        "psnr": round(psnr_values[-1], 6),
                        "ssim": round(ssim_values[-1], 6),
                        "runtime_ms": round(runtime_values[-1], 3),
                    }
                )

    survey_path = result_dir / "r_survey.csv"
    survey_path.parent.mkdir(parents=True, exist_ok=True)
    with survey_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["r", "image", "noise", "psnr", "ssim", "runtime_ms"])
        writer.writeheader()
        writer.writerows(rows)

    r_values = list(range(1, n + 1))
    avg_psnr = []
    avg_ssim = []
    for r_value in r_values:
        selected = [row for row in rows if row["r"] == r_value]
        avg_psnr.append(_mean([float(row["psnr"]) for row in selected]))
        avg_ssim.append(_mean([float(row["ssim"]) for row in selected]))
    save_line_chart_svg(chart_dir / "gmm_psnr_by_r.svg", "GMM PSNR by r", "r", "PSNR", r_values, avg_psnr)
    save_line_chart_svg(chart_dir / "gmm_ssim_by_r.svg", "GMM SSIM by r", "r", "SSIM", r_values, avg_ssim)


def _write_visual_analysis(path: Path) -> None:
    path.write_text(
        """# Phan tich hinh anh truc quan

Nen chon 1 den 3 file `*_compare.svg` trong thu muc `data/results` de dua vao bao cao. Moi hinh gom:

```text
Original
Noisy
Median
Gaussian
Bilateral
Max/Median
GMM
Adaptive GMM
Edge-aware GMM
```

Goi y nhan xet:

- Median lam giam nhieu ro, dac biet voi salt-and-pepper noise, nhung bien va texture nho co xu huong bi lam mem.
- Max/Median giu duoc cac cau truc sang theo huong tot hon Median, nhung co the con nhieu hat nhieu vi phep max de uu tien duong sang.
- GMM can bang hon Max/Median nho tham so r, giup dieu chinh muc do bao toan chi tiet va khu nhieu.
- Adaptive GMM chon r theo dac trung cuc bo, nen co kha nang giu texture tot hon o vung co bien thien.
- Edge-aware GMM dung Sobel de nhan dien bien: vung bien dung r nho de giu chi tiet, vung phang dung r lon hon de khu nhieu.

Nen tranh ket luan chi dua tren PSNR/SSIM. Mot phuong phap co PSNR cao hon chua chac nhin tu nhien hon neu lam mat bien, mat texture hoac tao artifact.
""",
        encoding="utf-8",
    )


def _metric_row(
    image_name: str,
    noise_name: str,
    method: str,
    clean: np.ndarray,
    candidate: np.ndarray,
    runtime: float,
) -> dict[str, str | float]:
    return {
        "image": image_name,
        "noise": noise_name,
        "method": method,
        "mse": round(mse(clean, candidate), 6),
        "psnr": round(psnr(clean, candidate), 6),
        "ssim": round(ssim(clean, candidate), 6),
        "runtime_sec": round(runtime, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Generalized Max/Median filtering experiments.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--n", type=int, default=3, help="Window radius from the paper; size is (2n+1)x(2n+1).")
    parser.add_argument("--r", type=int, default=2, help="GMM order parameter. The paper reports r=2 works well on edges.")
    parser.add_argument("--max-size", type=int, default=64, help="Downsample long side for the default pure-numpy experiment.")
    args = parser.parse_args()
    metrics_path = run(args.root, n=args.n, r=args.r, max_size=args.max_size)
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
