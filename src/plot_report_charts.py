"""Generate report-ready PNG charts from experiment CSV files.

This script intentionally uses matplotlib only and does not display figures.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = [
    "noisy",
    "median",
    "gaussian",
    "bilateral",
    "max_median",
    "gmm",
    "adaptive_gmm",
    "edge_aware_adaptive_gmm",
]

FILTER_RUNTIME_ORDER = [
    "median",
    "max_median",
    "gmm",
    "adaptive_gmm",
    "edge_aware_adaptive_gmm",
]

METHOD_LABELS = {
    "noisy": "Noisy",
    "median": "Median",
    "gaussian": "Gaussian",
    "bilateral": "Bilateral",
    "max_median": "Max/Median",
    "gmm": "GMM",
    "adaptive_gmm": "Adaptive GMM",
    "edge_aware_adaptive_gmm": "Edge-aware GMM",
}

NOISE_LABELS = {
    "gaussian_sigma20": "Gaussian",
    "salt_pepper_d003": "Salt & Pepper",
    "speckle_var003": "Speckle",
}

COLORS = [
    "#6b7280",
    "#2563eb",
    "#16a34a",
    "#f59e0b",
    "#dc2626",
    "#7c3aed",
    "#0891b2",
    "#db2777",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 18,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 10,
            "figure.titlesize": 18,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig, path: Path) -> None:
    fig.savefig(path, format=path.suffix.lstrip("."), dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_bar_chart(path: Path, title: str, ylabel: str, labels: list[str], values: list[float], colors: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors[: len(labels)], edgecolor="#111827", linewidth=0.5)
    ax.set_title(title, pad=14)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.9)
    ax.set_axisbelow(True)
    ymax = max(values) if values else 1.0
    ax.set_ylim(0, ymax * 1.18)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.025,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    save_figure(fig, path)


def save_grouped_bar_chart(
    path: Path,
    title: str,
    ylabel: str,
    noise_names: list[str],
    methods: list[str],
    values_by_method: dict[str, list[float]],
) -> None:
    fig, ax = plt.subplots(figsize=(11.7, 6.6), constrained_layout=True)
    x = np.arange(len(noise_names))
    width = min(0.11, 0.82 / max(1, len(methods)))
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * width
    for idx, method in enumerate(methods):
        ax.bar(
            x + offsets[idx],
            values_by_method[method],
            width,
            label=METHOD_LABELS.get(method, method),
            color=COLORS[idx % len(COLORS)],
            edgecolor="#111827",
            linewidth=0.35,
        )
    ax.set_title(title, pad=14)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([NOISE_LABELS.get(noise, noise) for noise in noise_names])
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
    save_figure(fig, path)


def save_line_chart(path: Path, title: str, ylabel: str, x_values: list[int], y_values: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.4), constrained_layout=True)
    ax.plot(x_values, y_values, marker="o", markersize=8, linewidth=2.6, color="#2563eb")
    ax.set_title(title, pad=14)
    ax.set_xlabel("r")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x_values)
    ax.grid(True, color="#e5e7eb", linewidth=0.9)
    ymin = min(y_values)
    ymax = max(y_values)
    pad = max((ymax - ymin) * 0.18, 0.05)
    ax.set_ylim(ymin - pad, ymax + pad)
    for x, y in zip(x_values, y_values):
        ax.text(x, y + pad * 0.22, f"{y:.3f}", ha="center", va="bottom", fontsize=11)
    save_figure(fig, path)


def average_metrics(metrics_rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"psnr": [], "ssim": []})
    for row in metrics_rows:
        grouped[row["method"]]["psnr"].append(float(row["psnr"]))
        grouped[row["method"]]["ssim"].append(float(row["ssim"]))
    return {
        method: {
            "avg_psnr": mean(values["psnr"]),
            "avg_ssim": mean(values["ssim"]),
        }
        for method, values in grouped.items()
    }


def average_r_survey(r_rows: list[dict[str, str]]) -> dict[int, dict[str, float]]:
    grouped: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"psnr": [], "ssim": []})
    for row in r_rows:
        r = int(row["r"])
        grouped[r]["psnr"].append(float(row["psnr"]))
        grouped[r]["ssim"].append(float(row["ssim"]))
    return {
        r: {
            "avg_psnr": mean(values["psnr"]),
            "avg_ssim": mean(values["ssim"]),
        }
        for r, values in grouped.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PNG charts for the report.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    setup_style()
    result_dir = args.root / "data" / "results"
    chart_dir = args.root / "data" / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    metrics = read_csv(result_dir / "metrics.csv")
    runtime = read_csv(result_dir / "runtime_summary.csv")
    by_noise = read_csv(result_dir / "by_noise_summary.csv")
    r_survey = read_csv(result_dir / "r_survey.csv")

    averages = average_metrics(metrics)
    methods = [method for method in METHOD_ORDER if method in averages]
    method_labels = [METHOD_LABELS[method] for method in methods]
    save_bar_chart(
        chart_dir / "psnr_comparison.png",
        "Average PSNR by Method",
        "Average PSNR (dB)",
        method_labels,
        [averages[method]["avg_psnr"] for method in methods],
        COLORS,
    )
    save_bar_chart(
        chart_dir / "ssim_comparison.png",
        "Average SSIM by Method",
        "Average SSIM",
        method_labels,
        [averages[method]["avg_ssim"] for method in methods],
        COLORS,
    )

    runtime_by_method = {row["method"]: float(row["avg_runtime_ms"]) for row in runtime}
    runtime_methods = [method for method in FILTER_RUNTIME_ORDER if method in runtime_by_method]
    save_bar_chart(
        chart_dir / "runtime_comparison.png",
        "Average Runtime by Method",
        "Average Runtime (ms)",
        [METHOD_LABELS[method] for method in runtime_methods],
        [runtime_by_method[method] for method in runtime_methods],
        COLORS[1:],
    )

    noise_names = list(NOISE_LABELS)
    grouped: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in by_noise:
        grouped[row["method"]][row["noise"]] = {
            "avg_psnr": float(row["avg_psnr"]),
            "avg_ssim": float(row["avg_ssim"]),
        }
    grouped_methods = [method for method in METHOD_ORDER if method in grouped]
    save_grouped_bar_chart(
        chart_dir / "psnr_by_noise.png",
        "Average PSNR by Noise Type",
        "Average PSNR (dB)",
        noise_names,
        grouped_methods,
        {
            method: [grouped[method][noise]["avg_psnr"] for noise in noise_names]
            for method in grouped_methods
        },
    )
    save_grouped_bar_chart(
        chart_dir / "ssim_by_noise.png",
        "Average SSIM by Noise Type",
        "Average SSIM",
        noise_names,
        grouped_methods,
        {
            method: [grouped[method][noise]["avg_ssim"] for noise in noise_names]
            for method in grouped_methods
        },
    )

    r_avg = average_r_survey(r_survey)
    r_values = sorted(r_avg)
    save_line_chart(
        chart_dir / "gmm_psnr_by_r.png",
        "GMM PSNR by r",
        "Average PSNR (dB)",
        r_values,
        [r_avg[r]["avg_psnr"] for r in r_values],
    )
    save_line_chart(
        chart_dir / "gmm_ssim_by_r.png",
        "GMM SSIM by r",
        "Average SSIM",
        r_values,
        [r_avg[r]["avg_ssim"] for r in r_values],
    )

    for name in [
        "psnr_comparison.png",
        "ssim_comparison.png",
        "runtime_comparison.png",
        "psnr_by_noise.png",
        "ssim_by_noise.png",
        "gmm_psnr_by_r.png",
        "gmm_ssim_by_r.png",
    ]:
        print(chart_dir / name)


if __name__ == "__main__":
    main()
