"""Visualization helpers that avoid heavy plotting dependencies."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np

from .image_io import png_bytes, save_pgm


def save_contact_sheet(path: str | Path, images: list[np.ndarray], columns: int = 4, padding: int = 6) -> None:
    """Save a simple grayscale contact sheet as PGM."""
    if not images:
        raise ValueError("images must not be empty")
    arrays = [np.asarray(img, dtype=np.uint8) for img in images]
    height = max(img.shape[0] for img in arrays)
    width = max(img.shape[1] for img in arrays)
    rows = int(np.ceil(len(arrays) / columns))
    sheet = np.full(
        (rows * height + (rows + 1) * padding, columns * width + (columns + 1) * padding),
        245,
        dtype=np.uint8,
    )
    for idx, img in enumerate(arrays):
        r = idx // columns
        c = idx % columns
        top = padding + r * (height + padding)
        left = padding + c * (width + padding)
        sheet[top : top + img.shape[0], left : left + img.shape[1]] = img
    save_pgm(path, sheet)


def save_labeled_contact_sheet_svg(
    path: str | Path,
    title: str,
    labels: list[str],
    images: list[np.ndarray],
    columns: int = 4,
) -> None:
    """Save report-ready visual comparison with labels as SVG."""
    if len(labels) != len(images):
        raise ValueError("labels and images must have the same length")
    if not images:
        raise ValueError("images must not be empty")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(img, dtype=np.uint8) for img in images]
    cell_w = max(img.shape[1] for img in arrays)
    cell_h = max(img.shape[0] for img in arrays)
    scale = max(1, 160 // max(cell_w, cell_h))
    display_w = cell_w * scale
    display_h = cell_h * scale
    label_h = 28
    gap = 18
    pad = 24
    rows = int(np.ceil(len(images) / columns))
    width = pad * 2 + columns * display_w + (columns - 1) * gap
    height = pad + 34 + rows * (display_h + label_h) + (rows - 1) * gap + pad
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad}" y="32" font-family="Arial" font-size="20" font-weight="700" fill="#111827">{html.escape(title)}</text>',
    ]
    for idx, (label, image) in enumerate(zip(labels, arrays)):
        row = idx // columns
        col = idx % columns
        x = pad + col * (display_w + gap)
        y = pad + 34 + row * (display_h + label_h + gap)
        encoded = base64.b64encode(png_bytes(image)).decode("ascii")
        parts.append(f'<rect x="{x - 1}" y="{y - 1}" width="{display_w + 2}" height="{display_h + 2}" fill="#e5e7eb"/>')
        parts.append(
            f'<image x="{x}" y="{y}" width="{display_w}" height="{display_h}" '
            f'preserveAspectRatio="none" href="data:image/png;base64,{encoded}"/>'
        )
        parts.append(
            f'<text x="{x}" y="{y + display_h + 19}" font-family="Arial" font-size="13" '
            f'fill="#374151">{html.escape(label)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def save_bar_chart_svg(path: str | Path, title: str, labels: list[str], values: list[float]) -> None:
    """Save a compact SVG bar chart."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width = 840
    bar_h = 24
    gap = 12
    left = 180
    top = 54
    height = top + len(values) * (bar_h + gap) + 36
    max_value = max(values) if values else 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="32" font-family="Arial" font-size="20" fill="#1f2933">{title}</text>',
    ]
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * (bar_h + gap)
        bar_w = 1 if max_value == 0 else int((width - left - 80) * value / max_value)
        parts.append(f'<text x="24" y="{y + 17}" font-family="Arial" font-size="13" fill="#374151">{label}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_w}" height="{bar_h}" rx="3" fill="#2563eb"/>')
        parts.append(f'<text x="{left + bar_w + 8}" y="{y + 17}" font-family="Arial" font-size="13" fill="#111827">{value:.3f}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def save_line_chart_svg(
    path: str | Path,
    title: str,
    x_label: str,
    y_label: str,
    x_values: list[int | float],
    y_values: list[float],
) -> None:
    """Save a simple SVG line chart for report-ready parameter surveys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width = 760
    height = 430
    margin_left = 72
    margin_right = 32
    margin_top = 58
    margin_bottom = 62
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    min_x = min(x_values)
    max_x = max(x_values)
    min_y = min(y_values)
    max_y = max(y_values)
    if min_x == max_x:
        max_x += 1
    if min_y == max_y:
        max_y += 1
    y_pad = (max_y - min_y) * 0.08
    min_y -= y_pad
    max_y += y_pad

    def sx(value: int | float) -> float:
        return margin_left + (float(value) - min_x) / (max_x - min_x) * plot_w

    def sy(value: float) -> float:
        return margin_top + (max_y - value) / (max_y - min_y) * plot_h

    points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(x_values, y_values))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="34" font-family="Arial" font-size="20" fill="#1f2933">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#9ca3af"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#9ca3af"/>',
    ]
    for i in range(5):
        value = min_y + (max_y - min_y) * i / 4
        y = sy(value)
        parts.append(f'<line x1="{margin_left}" y1="{y:.2f}" x2="{margin_left + plot_w}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="18" y="{y + 4:.2f}" font-family="Arial" font-size="12" fill="#4b5563">{value:.2f}</text>')
    for x in x_values:
        xp = sx(x)
        parts.append(f'<line x1="{xp:.2f}" y1="{margin_top + plot_h}" x2="{xp:.2f}" y2="{margin_top + plot_h + 5}" stroke="#6b7280"/>')
        parts.append(f'<text x="{xp - 4:.2f}" y="{margin_top + plot_h + 22}" font-family="Arial" font-size="12" fill="#374151">{x:g}</text>')
    parts.extend(
        [
            f'<polyline fill="none" stroke="#2563eb" stroke-width="3" points="{points}"/>',
            f'<text x="{margin_left + plot_w / 2 - 28:.2f}" y="{height - 18}" font-family="Arial" font-size="13" fill="#374151">{x_label}</text>',
            f'<text x="18" y="{margin_top - 12}" font-family="Arial" font-size="13" fill="#374151">{y_label}</text>',
        ]
    )
    for x, y in zip(x_values, y_values):
        xp = sx(x)
        yp = sy(y)
        parts.append(f'<circle cx="{xp:.2f}" cy="{yp:.2f}" r="5" fill="#1d4ed8"/>')
        parts.append(f'<text x="{xp + 8:.2f}" y="{yp - 8:.2f}" font-family="Arial" font-size="12" fill="#111827">{y:.3f}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
