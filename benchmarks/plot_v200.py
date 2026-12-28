#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Pure-Python SVG figure generator for TurboCraft2 v2.0.0 benchmarks.

Reads the tracked canonical flat ledger `benchmarks/ledger/v200_fleet.csv` and
renders 5 light/dark publication SVG pairs (zero external dependencies):
  - turbocraft2_hero_{light,dark}.svg
  - turbocraft2_step_scaling_{light,dark}.svg
  - turbocraft2_fleet_throughput_{light,dark}.svg
  - turbocraft2_v20_ariax_speedup_{light,dark}.svg
  - turbocraft2_vs_upstream_speedup_{light,dark}.svg

Usage:
  python -m benchmarks.plot_v200 --csv benchmarks/ledger/v200_fleet.csv --out-dir docs/.assets
"""
from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path
from typing import Any

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "card": "#ffffff",
        "row_alt": "#ffffff",
        "track": "#f1f5f9",
        "border": "#e2e8f0",
        "grid": "#e2e8f0",
        "ink": "#0f172a",
        "text": "#334155",
        "muted": "#64748b",
        "base": "#94a3b8",
        "v14": "#3b82f6",
        "cuda_pure": "#0284c7",
        "cuda_hi": "#0d9488",
        "cuda_bal": "#5eead4",
        "cuda_text": "#006c63",
        "cuda_blue_text": "#0369a1",
        "tpu": "#7c3aed",
        "tpu_bal": "#c4b5fd",
        "tpu_text": "#6d28d9",
        "metal": "#ea580c",
        "metal_bal": "#fdba74",
        "metal_text": "#c2410c",
        "ref_red": "#dc2626",
        "ref_red_bg": "#fef2f2",
        "ref_red_stroke": "#fca5a5",
        "pill_green_bg": "#ecfdf5",
        "pill_green_stroke": "#6ee7b7",
        "pill_green_text": "#047857",
        "pill_blue_bg": "#eff6ff",
        "pill_blue_stroke": "#93c5fd",
        "pill_blue_text": "#1d4ed8",
        "pill_purple_bg": "#f5f3ff",
        "pill_purple_stroke": "#c4b5fd",
        "pill_purple_text": "#6d28d9",
        "pill_orange_bg": "#fff7ed",
        "pill_orange_stroke": "#fdba74",
        "pill_orange_text": "#c2410c",
        "row_metal_bg": "#fff7ed",
        "row_metal_stroke": "#fdba74",
        "area_teal": "#ccfbf1",
        "sep": "#ffffff",
    },
    "dark": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "card": "#0d1117",
        "row_alt": "#1c2330",
        "track": "#21262d",
        "border": "#30363d",
        "grid": "#262c36",
        "ink": "#f0f6fc",
        "text": "#c9d1d9",
        "muted": "#8b949e",
        "base": "#6e7681",
        "v14": "#58a6ff",
        "cuda_pure": "#38bdf8",
        "cuda_hi": "#2dd4bf",
        "cuda_bal": "#115e59",
        "cuda_text": "#2dd4bf",
        "cuda_blue_text": "#38bdf8",
        "tpu": "#a78bfa",
        "tpu_bal": "#4c1d95",
        "tpu_text": "#c4b5fd",
        "metal": "#fb923c",
        "metal_bal": "#7c2d12",
        "metal_text": "#fdba74",
        "ref_red": "#f87171",
        "ref_red_bg": "#2d1215",
        "ref_red_stroke": "#991b1b",
        "pill_green_bg": "#0f2e24",
        "pill_green_stroke": "#10b981",
        "pill_green_text": "#6ee7b7",
        "pill_blue_bg": "#112240",
        "pill_blue_stroke": "#3b82f6",
        "pill_blue_text": "#93c5fd",
        "pill_purple_bg": "#211838",
        "pill_purple_stroke": "#8b5cf6",
        "pill_purple_text": "#ddd6fe",
        "pill_orange_bg": "#2c1a0e",
        "pill_orange_stroke": "#f97316",
        "pill_orange_text": "#fdba74",
        "row_metal_bg": "#24160d",
        "row_metal_stroke": "#9a3412",
        "area_teal": "#134e4a",
        "sep": "#0d1117",
    },
}


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _rect(x: float, y: float, w: float, h: float, fill: str, rx: float = 0.0,
          stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'width="{max(0.0, w):.1f}"', f'height="{max(0.0, h):.1f}"']
    if rx > 0:
        attrs.append(f'rx="{rx:.1f}"')
    attrs.append(f'fill="{fill}"')
    if stroke:
        attrs.append(f'stroke="{stroke}" stroke-width="{sw:.1f}"')
    if opacity is not None:
        attrs.append(f'opacity="{opacity:.2f}"')
    return f"<rect {' '.join(attrs)}/>"


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, sw: float = 1.0,
          dash: str | None = None) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw:.1f}"{d}/>'


def _polyline(pts: list[tuple[float, float]], stroke: str, sw: float = 2.2,
              dash: str | None = None) -> str:
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{pstr}" fill="none" stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-linejoin="round"{d}/>'


def _polygon(pts: list[tuple[float, float]], fill: str, opacity: float = 0.25) -> str:
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<polygon points="{pstr}" fill="{fill}" opacity="{opacity:.2f}"/>'


def _circle(cx: float, cy: float, r: float, fill: str, stroke: str | None = None, sw: float = 1.2) -> str:
    st = f' stroke="{stroke}" stroke-width="{sw:.1f}"' if stroke else ""
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"{st}/>'


def _text(x: float, y: float, content: str, size: float = 9.0, weight: int = 400,
          fill: str = "#0f172a", anchor: str = "start", raw: bool = False) -> str:
    body = content if raw else _esc(content)
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="{FONT}" font-size="{size:.1f}" font-weight="{weight}" fill="{fill}">{body}</text>'
    )


def _pill(x: float, y: float, w: float, h: float, label: str, bg: str, stroke: str,
          fg: str, size: float = 7.6, weight: int = 700) -> str:
    return (
        _rect(x, y, w, h, fill=bg, rx=h / 2.0, stroke=stroke, sw=0.95)
        + "\n"
        + _text(x + w / 2.0, y + h * 0.67, label, size=size, weight=weight, fill=fg, anchor="middle")
    )


def _unsupported_icon(cx: float, cy: float, r: float, color: str) -> str:
    d = r * 0.72
    return (
        f'<g stroke="{color}" stroke-width="1.4" fill="none" stroke-linecap="round">'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}"/>'
        f'<line x1="{cx - d:.1f}" y1="{cy + d:.1f}" x2="{cx + d:.1f}" y2="{cy - d:.1f}"/>'
        f"</g>"
    )


def _wrap_svg(w: int, h: int, bg: str, parts: list[str]) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img">\n'
        + _rect(0, 0, w, h, fill=bg)
    )
    return head + "\n" + "\n".join(parts) + "\n</svg>\n"


def _f(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _gm(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def load_fleet_csv(csv_path: Path) -> dict[str, Any]:
    camp: dict[tuple[str, str, str], dict[str, Any]] = {}
    micro: dict[tuple[str, str, str], dict[str, Any]] = {}
    step: dict[tuple[str, str, int], dict[str, Any]] = {}
    cap: dict[tuple[str, str], dict[str, Any]] = {}
    parity: dict[str, dict[str, Any]] = {}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rt = row["record_type"]
            if rt == "campaign":
                camp[(row["sku_tag"], row["workload"], row["version"])] = row
            elif rt == "micro_step":
                micro[(row["sku_tag"], row["workload"], row["version"])] = row
            elif rt == "step_scaling":
                step[(row["sku_tag"], row["version"], int(row["residues"]))] = row
            elif rt == "capacity":
                cap[(row["sku_tag"], row["version"])] = row
            elif rt == "parity":
                parity[row["sku_tag"]] = row
    return {"camp": camp, "micro": micro, "step": step, "cap": cap, "parity": parity}


def _platform_colors(platform: str, t: dict[str, str]) -> tuple[str, str, str, str, str, str]:
    """Return (bar_main, bar_bal, text_accent, pill_bg, pill_stroke, pill_fg)."""
    if platform == "tpu":
        return t["tpu"], t["tpu_bal"], t["tpu_text"], t["pill_purple_bg"], t["pill_purple_stroke"], t["pill_purple_text"]
    if platform == "metal":
        return t["metal"], t["metal_bal"], t["metal_text"], t["pill_orange_bg"], t["pill_orange_stroke"], t["pill_orange_text"]
    return t["cuda_hi"], t["cuda_bal"], t["cuda_text"], t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"]


# =============================================================================
# FIGURE 1: HERO (1240 x 936)
# =============================================================================
def render_hero_svg(data: dict[str, Any], theme: str) -> str:
    t = THEMES[theme]
    W, H = 1240, 936
    parts: list[str] = []

    parts.append(_text(20, 31, "TurboCraft2 v2.0.0: Up to 8.6× VHH campaigns (10.6× bal), 14.1× AF2 steps vs. v1.0.0, 1,920 aa", size=18.2, weight=700, fill=t["ink"]))
    parts.append(_text(20, 49, "Exact 16-bit BF16→FP32 progression from BindCraft2 (b972681) → TC2 v1.4.0 → v2.0.0 (AriaxFormers) across NVIDIA GPUs, Cloud TPUs & Apple Silicon", size=9.7, fill=t["muted"]))

    # Legend bar
    lx = 20.0
    parts.append(_rect(lx, 63.5, 11, 7.5, t["base"], rx=2.0))
    parts.append(_text(lx + 15, 70.5, "b972681 (upstream)", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_unsupported_icon(lx + 124, 67.2, 4.1, t["base"]))
    parts.append(_text(lx + 133, 70.5, "Unsupported upstream", size=8.4, weight=600, fill=t["muted"]))
    parts.append(_rect(lx + 248, 63.5, 11, 7.5, t["v14"], rx=2.0))
    parts.append(_text(lx + 263, 70.5, "TC2 v1.4.0", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_rect(lx + 324, 63.5, 11, 7.5, t["cuda_hi"], rx=2.0))
    parts.append(_rect(lx + 335, 63.5, 9, 7.5, t["cuda_bal"], rx=2.0))
    parts.append(_text(lx + 349, 70.5, "v2.0.0 NVIDIA (pure | +bal EE)", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_rect(lx + 503, 63.5, 11, 7.5, t["tpu"], rx=2.0))
    parts.append(_text(lx + 518, 70.5, "v2.0.0 Cloud TPU", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_rect(lx + 613, 63.5, 11, 7.5, t["metal"], rx=2.0))
    parts.append(_text(lx + 628, 70.5, "v2.0.0 Apple Silicon", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_line(lx + 740, 67.2, lx + 762, 67.2, t["ref_red"], sw=1.6, dash="3,2.5"))
    parts.append(_text(lx + 768, 70.5, "Upstream BindCraft2 H100 SXM5 (21.3/h)", size=8.4, weight=700, fill=t["ref_red"]))

    # Panel A: PD-L1 + VHH (244 aa) — Single-device sorted + clean Multi-Chip divider
    parts.append(_rect(20, 84, 1200, 462, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(34, 106, "A. VHH Antibody Design Speed Across Every Platform & Version — PD-L1 + VHH (244 aa, traj / hr ↑)", size=12.4, weight=700, fill=t["ink"]))
    parts.append(_text(34, 121, "Single-device accelerators sorted by v2.0.0 pure throughput (--early-exit off; pale tip = +balanced EE) · Every device, including an M5 Max laptop (29.2/h), beats upstream H100 (21.3/h)", size=8.4, fill=t["muted"]))

    camp = data["camp"]
    h100_vhh = _f(camp[("h100_sxm", "pdl1_vhh", "b972681")]["traj_per_hr"]) or 21.316

    single_rows = [
        ("rtx_pro_6000", "RTX PRO 6000",    "96 GB · Blackwell 600 W",       "cuda"),
        ("rtx_5090",     "RTX 5090",        "32 GB · Blackwell 500 W",       "cuda"),
        ("h100_sxm",     "H100 SXM5",       "80 GB · Hopper 700 W",          "cuda"),
        ("l40s",         "NVIDIA L40S",     "48 GB · Ada 350 W",             "cuda"),
        ("tpu_v5p_1",    "Cloud TPU v5p-1", "1 chip · 96 GB Megacore",       "tpu"),
        ("a100_80gb",    "A100 PCIe",       "80 GB · Ampere 300 W",          "cuda"),
        ("tpu_v6e_1",    "Cloud TPU v6e-1", "1 chip · 32 GB Trillium",       "tpu"),
        ("tpu_v5e_1",    "Cloud TPU v5e-1", "1 chip · 16 GB Colab TPU",      "tpu"),
        ("apple_m5_max", "Apple M5 Max",    "128 GB · Laptop (Metal fbc8)",  "metal"),
    ]
    multi_rows = [
        ("tpu_v5p_8",    "Cloud TPU v5p-8", "4 chips · 384 GB HBM (e2e†)",   "tpu"),
    ]

    x0, x1 = 220.0, 886.0
    max_x = 220.0
    scale = (x1 - x0) / max_x
    grid_top, grid_bot = 144.0, 520.0
    for tick in (0, 40, 80, 120, 160, 200):
        gx = x0 + tick * scale
        parts.append(_line(gx, grid_top, gx, grid_bot, t["grid"], sw=0.9))
        parts.append(_text(gx, 535, str(tick), size=8.3, fill=t["muted"], anchor="middle"))
    parts.append(_text(x1 + 10, 535, "traj / hr", size=8.1, weight=600, fill=t["muted"]))

    def _draw_vhh_row(ry: float, idx: int, sku: str, name: str, sub: str, plat: str) -> None:
        if plat == "metal":
            parts.append(_rect(28, ry - 4, 1184, 31.0, t["row_metal_bg"], rx=4.5, stroke=t["row_metal_stroke"], sw=0.8, opacity=0.55 if theme == "light" else 0.85))
        elif idx % 2 == 1:
            parts.append(_rect(28, ry - 4, 1184, 31.0, t["row_alt"], rx=4.0, opacity=0.62))

        parts.append(_text(x0 - 10, ry + 9.8, name, size=9.5, weight=700, fill=t["ink"], anchor="end"))
        parts.append(_text(x0 - 10, ry + 20.4, sub, size=7.3, fill=t["muted"], anchor="end"))

        r_b97 = _f(camp[(sku, "pdl1_vhh", "b972681")]["traj_per_hr"]) if (sku, "pdl1_vhh", "b972681") in camp else None
        same_basis_v14 = (
            (sku, "pdl1_vhh", "v1.4.0") in camp
            and camp[(sku, "pdl1_vhh", "v2.0.0")].get("rate_basis") != "e2e_4chip_incl_t2_compile"
        )
        r_v14 = _f(camp[(sku, "pdl1_vhh", "v1.4.0")]["traj_per_hr"]) if same_basis_v14 else None
        r_v20 = _f(camp[(sku, "pdl1_vhh", "v2.0.0")]["traj_per_hr"]) or 0.0
        r_bal = _f(camp[(sku, "pdl1_vhh", "v2.0.0")]["traj_per_hr_bal"]) or r_v20

        bar_main, bar_bal, text_acc, p_bg, p_st, p_fg = _platform_colors(plat, t)

        if r_b97 is not None:
            parts.append(_rect(x0, ry + 0.5, r_b97 * scale, 5.2, t["base"], rx=2.2))
        else:
            parts.append(_unsupported_icon(x0 + 5.0, ry + 3.2, 3.6, t["base"]))

        if r_v14 is not None:
            parts.append(_rect(x0, ry + 7.5, r_v14 * scale, 5.2, t["v14"], rx=2.2))

        parts.append(_rect(x0, ry + 14.5, r_bal * scale, 8.0, bar_bal, rx=3.0))
        parts.append(_rect(x0, ry + 14.5, r_v20 * scale, 8.0, bar_main, rx=3.0))
        parts.append(_line(x0 + r_v20 * scale, ry + 14.5, x0 + r_v20 * scale, ry + 22.5, t["sep"], sw=1.1))

        # Two-line compact rate column (x=898..1074): pure -> bal + progression
        tx = 898.0
        parts.append(_text(
            tx, ry + 10.2,
            f'<tspan font-size="9.0" font-weight="700" fill="{text_acc}">{r_v20:.1f}</tspan>'
            f'<tspan font-size="8.0" fill="{t["muted"]}"> → {r_bal:.1f}/h (bal)</tspan>',
            size=8.3, fill=t["muted"], raw=True,
        ))
        if r_b97 is not None:
            v14_s = f"{r_v14:.1f}" if r_v14 is not None else "—"
            parts.append(_text(tx, ry + 21.0, f"from {r_b97:.1f} (b97) · {v14_s} (v1.4)", size=7.1, fill=t["muted"]))
        elif r_v14 is not None:
            parts.append(_text(tx, ry + 21.0, f"⊘ upstream · {r_v14:.1f}/h (v1.4)", size=7.1, fill=t["muted"]))
        else:
            parts.append(_text(tx, ry + 21.0, "⊘ upstream · 4-chip e2e† incl. compile", size=7.1, fill=t["muted"]))

        if r_b97 is not None:
            sp_pure = r_v20 / r_b97
            sp_bal = r_bal / r_b97
            pill_lbl = f"{sp_pure:.1f}× ({sp_bal:.1f}× bal)"
        else:
            sp_h100 = r_v20 / h100_vhh
            pill_lbl = f"{sp_h100:.1f}× up-H100"
        parts.append(_pill(1084, ry + 3.0, 120, 18.5, pill_lbl, p_bg, p_st, p_fg, size=7.6))

    ry = 152.0
    for idx, (sku, name, sub, plat) in enumerate(single_rows):
        _draw_vhh_row(ry, idx, sku, name, sub, plat)
        ry += 35.0

    # Multi-Chip (4x) divider
    parts.append(_line(32, ry + 3.5, 1208, ry + 3.5, t["border"], sw=1.0, dash="4,3"))
    parts.append(_text(36, ry + 14.5, "Multi-Chip Host (4×)", size=7.5, weight=700, fill=t["muted"]))
    ry += 20.0
    for idx, (sku, name, sub, plat) in enumerate(multi_rows):
        _draw_vhh_row(ry, idx, sku, name, sub, plat)

    # Red dashed upstream H100 reference line
    rx_h100 = x0 + h100_vhh * scale
    parts.append(_line(rx_h100, 134, rx_h100, 522, t["ref_red"], sw=1.7, dash="4,3"))
    parts.append(_pill(rx_h100 + 5, 127, 166, 16.0, f"← b972681 H100 SXM5 ({h100_vhh:.1f}/h)", t["ref_red_bg"], t["ref_red_stroke"], t["ref_red"], size=7.4))

    # Panel B (Bottom Left): Max Complex Size Unlocked
    parts.append(_rect(20, 560, 588, 336, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(34, 582, "B. Maximum Unchunked Complex Size Unlocked (residues ↑)", size=12.0, weight=700, fill=t["ink"]))
    parts.append(_text(34, 597, "Single forced-unchunked AF2 design step · Upstream BindCraft2 OOMs above 896 aa (80–96 GB) or 600–617 aa (32–48 GB)", size=8.2, fill=t["muted"]))

    cap = data["cap"]
    cap_rows = [
        ("rtx_pro_6000", "RTX PRO 6000", "96 GB",      "cuda",  "1,920 aa (2.1×)"),
        ("h100_sxm",     "H100 SXM5",    "80 GB",      "cuda",  "1,792 aa‡ (2.0×)"),
        ("a100_80gb",    "A100 PCIe",    "80 GB",      "cuda",  "1,792 aa‡ (2.0×)"),
        ("apple_m5_max", "Apple M5 Max", "128 GB",     "metal", "1,536 aa (0 swap)"),
        ("l40s",         "NVIDIA L40S",  "48 GB",      "cuda",  "1,280 aa (2.1×)"),
        ("tpu_v5p_1",    "Cloud TPU v5p","96 GB/chip", "tpu",   "1,280 aa (HBM)"),
        ("rtx_5090",     "RTX 5090",     "32 GB",      "cuda",  "1,024 aa (1.7×)"),
        ("tpu_v6e_1",    "Cloud TPU v6e","32 GB/chip", "tpu",   "896 aa (new)"),
    ]
    bx0, bx1 = 166.0, 476.0
    bmax = 2048.0
    bscale = (bx1 - bx0) / bmax
    for tick in (0, 512, 1024, 1536, 1920):
        gx = bx0 + tick * bscale
        parts.append(_line(gx, 612, gx, 836, t["grid"], sw=0.85))
        parts.append(_text(gx, 850, str(tick), size=7.6, fill=t["muted"], anchor="middle"))

    for i, (sku, name, sub, plat, lbl) in enumerate(cap_rows):
        cy = 622.0 + i * 27.0
        parts.append(_text(bx0 - 8, cy + 7.5, name, size=8.7, weight=700, fill=t["ink"], anchor="end"))
        parts.append(_text(bx0 - 8, cy + 16.5, sub, size=7.0, fill=t["muted"], anchor="end"))
        parts.append(_rect(bx0, cy + 2.0, bx1 - bx0, 12.0, t["track"], rx=3.5))
        c_v20 = int(cap[(sku, "v2.0.0")]["max_unchunked_aa"])
        c_b97 = int(cap[(sku, "b972681")]["max_unchunked_aa"]) if (sku, "b972681") in cap else None
        bar_main, _, text_acc, _, _, _ = _platform_colors(plat, t)
        if c_b97 is not None:
            parts.append(_rect(bx0, cy + 2.0, c_v20 * bscale, 12.0, bar_main, rx=3.5))
            parts.append(_rect(bx0, cy + 2.0, c_b97 * bscale, 12.0, t["base"], rx=3.5))
            parts.append(_line(bx0 + c_b97 * bscale, cy + 2.0, bx0 + c_b97 * bscale, cy + 14.0, t["sep"], sw=1.2))
        else:
            parts.append(_rect(bx0 + 13.0, cy + 2.0, max(0.0, c_v20 * bscale - 13.0), 12.0, bar_main, rx=3.5))
            parts.append(_unsupported_icon(bx0 + 5.5, cy + 8.0, 3.8, t["base"]))
        parts.append(_text(bx1 + 8, cy + 11.2, lbl, size=8.2, weight=700, fill=text_acc))

    rx_896 = bx0 + 896 * bscale
    parts.append(_line(rx_896, 612, rx_896, 836, t["ref_red"], sw=1.4, dash="3.5,2.5"))
    parts.append(_text(rx_896, 864, "896* up", size=7.4, weight=700, fill=t["ref_red"], anchor="middle"))
    parts.append(_text(34, 884, "‡80 GB 1,792 aa verified via JAX remat (AFM_DISABLE=1); PRO 6000 1,920, M5 Max 1,536 (1,664 PASS), L40S 1,280 & 5090 1,024 live-verified in v2.0.0.", size=7.1, fill=t["muted"]))

    # Panel C (Bottom Right): 2-Zone Visual Panel — Compact Exact-Math Strip + Live L=200..800 Step Speedup Bars!
    parts.append(_rect(620, 560, 600, 336, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(634, 582, "C. Exact 16-Bit Fidelity & Up to 14.1× AF2 Step Speedups (L=200–800)", size=11.8, weight=700, fill=t["ink"]))
    parts.append(_text(634, 597, "Unmodified AF2 weights & 140-round schedule · Zero FP8/INT8 quantization · Powered by AriaxFormers", size=8.2, fill=t["muted"]))

    # Zone 1: 3 compact trust rows (y=607..725)
    trust_cards = [
        ("Exact 16-Bit AF2 Math & 560/560 PRNG Masks", "BF16×BF16→FP32 Evoformer (BC2_CUDA_FP8=0) · IEEE-FP32 IPA · 0 D-isomers (>37k res)", "Exact 16-bit", t["cuda_hi"], t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"]),
        ("Live 7-Platform L=179 4-Recycle Parity vs. JAX", "PRO 6000 ΔpLDDT 0.0012 (0.14 Å) · H100 0.0009 (0.18 Å) · TPU v6e 0.0015 · M5 0.0021", "ΔpLDDT ≤ 0.0029", t["cuda_hi"], t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"]),
        ("Calibrated Early Exit & One-Flag Stock Escape", "--early-exit safe keeps 695/695 winners (36,313-traj replay) · --set fast_kernels=false", "100% auditable", t["tpu"], t["pill_purple_bg"], t["pill_purple_stroke"], t["pill_purple_text"]),
    ]
    for i, (ctitle, csub, badge, stripe, pbg, pst, pfg) in enumerate(trust_cards):
        cy = 607.0 + i * 39.5
        parts.append(_rect(634, cy, 572, 34.5, t["card"], rx=6.5, stroke=t["border"], sw=0.85))
        parts.append(_rect(634, cy, 4.0, 34.5, stripe, rx=2.0))
        parts.append(_text(645, cy + 13.8, ctitle, size=8.7, weight=700, fill=t["ink"]))
        parts.append(_text(645, cy + 26.5, csub, size=7.2, fill=t["muted"]))
        parts.append(_pill(1100, cy + 8.0, 98, 17.5, badge, pbg, pst, pfg, size=7.1))

    # Zone 2: Real visual mini bar chart — H100 L=200..800 exact 16-bit step speedup vs v1.0.0!
    parts.append(_rect(634, 730, 572, 155, t["card"], rx=7.5, stroke=t["border"], sw=0.9))
    parts.append(_text(646, 748, "H100 SXM5 Exact 16-Bit AF2 Design Step Speedup vs. BindCraft2 v1.0.0 (× faster ↑)", size=8.8, weight=700, fill=t["ink"]))
    parts.append(_text(646, 760, "Solid = v2.0.0 default bucket (GM7 7.88×) · Pale tip = unpadded b=1 (GM7 8.52×; 14.95× vs. v1.0.0 stock @ L=400)", size=7.1, fill=t["muted"]))

    step = data["step"]
    lens = (200, 300, 400, 500, 600, 700, 800)
    base_y = 858.0
    max_h = 80.0
    max_sp = 15.0
    # Horizontal reference line at 5x and 10x
    for gv in (5, 10):
        gy = base_y - (gv / max_sp) * max_h
        parts.append(_line(652, gy, 1192, gy, t["grid"], sw=0.75, dash="2.5,2.5"))
        parts.append(_text(648, gy + 2.5, f"{gv}×", size=6.8, fill=t["muted"], anchor="end"))
    parts.append(_line(652, base_y, 1192, base_y, t["border"], sw=1.0))

    slot_w = (1192.0 - 664.0) / len(lens)
    bar_w = 40.0
    for i, L in enumerate(lens):
        v100 = _f(step[("h100_sxm", "v1.0.0_auto", L)]["step_ms"]) or 1.0
        v20  = _f(step[("h100_sxm", "v2.0.0", L)]["step_ms"]) or 1.0
        vb1  = _f(step[("h100_sxm", "v2.0.0_b1", L)]["step_ms"]) or v20
        sp_def = v100 / v20
        sp_b1  = v100 / vb1
        cx = 664.0 + i * slot_w + slot_w / 2.0
        bx = cx - bar_w / 2.0
        h_b1 = (sp_b1 / max_sp) * max_h
        h_def = (sp_def / max_sp) * max_h
        col = t["cuda_hi"] if L in (400, 500) else t["cuda_pure"]
        parts.append(_rect(bx, base_y - h_b1, bar_w, h_b1, t["cuda_bal"], rx=3.0))
        parts.append(_rect(bx, base_y - h_def, bar_w, h_def, col, rx=3.0))
        parts.append(_line(bx, base_y - h_def, bx + bar_w, base_y - h_def, t["sep"], sw=0.9))
        lbl = f"{sp_def:.1f}×/{sp_b1:.1f}×" if L in (400, 500) else f"{sp_def:.1f}×"
        parts.append(_text(cx, base_y - h_b1 - 4.0, lbl, size=7.3 if L not in (400, 500) else 7.5, weight=700, fill=t["cuda_text"] if L in (400, 500) else t["ink"], anchor="middle"))
        parts.append(_text(cx, base_y + 12.0, f"L={L}", size=7.5, weight=600, fill=t["muted"], anchor="middle"))
    parts.append(_text(646, 881, "vs. v1.0.4 (cuDNN Flash ON): H100 4.21×–5.87× GM7 · PRO 6000 4.99×–6.52× GM7 (up to 7.72× @ L=700). Full chart below.", size=7.0, fill=t["muted"]))

    # Footer
    parts.append(_text(20, 912, "All v2.0.0 runs executed under --core benchmark (--early-exit off, exact 16-bit, zero kernel env overrides) via AriaxFormers (ariax-formers) and MetalJAX 0.11.9+fbc8 on Apple Silicon.", size=7.8, fill=t["muted"]))
    parts.append(_text(20, 926, "†TPU v5p-8 shows 4-chip end-to-end throughput incl. cold Megacore T=2 compile (166.6/h). NVIDIA b972681 = paired BindCraft2 v1.0.4 (cuDNN Flash ON); balanced early-exit adds +23.3% on VHH.", size=7.6, fill=t["muted"]))
    return _wrap_svg(W, H, t["bg"], parts)


# =============================================================================
# FIGURE 2 (NEW VISIBLE): MATCHED-LENGTH L=200..800 STEP SCALING (1240 x 564)
# =============================================================================
def render_step_scaling_svg(data: dict[str, Any], theme: str) -> str:
    t = THEMES[theme]
    W, H = 1240, 564
    parts: list[str] = []

    parts.append(_text(20, 31, "Matched-Length L=200–800 AF2 Step Scaling: Up to 13.5×–14.1× vs. v1.0.0 (4.2×–7.7× vs. v1.0.4)", size=17.8, weight=700, fill=t["ink"]))
    parts.append(_text(20, 49, "Warm 1-recycle AF2-Multimer v3 design gradient step (exact 16-bit BC2_CUDA_FP8=0) · Both BindCraft2 v1.0.0 (44566fe, chunked > 384 aa) and v1.0.4 (b972681, cuDNN Flash ON)", size=9.3, fill=t["muted"]))

    step = data["step"]
    lens = [200, 300, 400, 500, 600, 700, 800]

    # Left Panel A: Latency Scaling Curves on H100 SXM5 (ms/step ↓)
    parts.append(_rect(20, 68, 592, 454, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(34, 90, "A. Design Step Latency Curves — NVIDIA H100 SXM5 700 W (ms/step ↓)", size=11.6, weight=700, fill=t["ink"]))
    parts.append(_text(34, 105, "Lower is faster · BindCraft2 v1.0.0 jumps sharply past 384 aa; v2.0.0 exact 16-bit stays 4.2×–14.1× faster across every length", size=8.1, fill=t["muted"]))

    px0, px1 = 84.0, 558.0
    py0, py1 = 136.0, 468.0
    ymax = 14500.0
    def sx(L: float) -> float:
        return px0 + ((L - 200.0) / 600.0) * (px1 - px0)
    def sy(ms: float) -> float:
        return py1 - (ms / ymax) * (py1 - py0)

    # Grid lines
    for mv in (0, 2000, 4000, 6000, 8000, 10000, 12000, 14000):
        gy = sy(mv)
        parts.append(_line(px0, gy, px1, gy, t["grid"], sw=0.85))
        lbl = "0" if mv == 0 else f"{mv // 1000}s"
        parts.append(_text(px0 - 8, gy + 3.0, lbl, size=8.0, fill=t["muted"], anchor="end"))
    for L in lens:
        gx = sx(L)
        parts.append(_line(gx, py0, gx, py1, t["grid"], sw=0.75))
        parts.append(_text(gx, py1 + 16, str(L), size=8.2, weight=600, fill=t["muted"], anchor="middle"))
    parts.append(_text((px0 + px1) / 2.0, py1 + 32, "Complex Length L (target + binder residues)", size=8.2, weight=600, fill=t["muted"], anchor="middle"))

    # 384 aa v1.0.0 chunking cliff marker (starts cleanly below legend box)
    cx384 = sx(384.0)
    parts.append(_line(cx384, 212, cx384, py1, t["ref_red"], sw=1.1, dash="3.5,3"))
    parts.append(_text(cx384 - 6, 226, "v1.0.0 384 aa", size=7.2, weight=700, fill=t["ref_red"], anchor="end"))
    parts.append(_text(cx384 - 6, 236, "chunking cliff", size=7.0, fill=t["ref_red"], anchor="end"))

    h_v100 = [_f(step[("h100_sxm", "v1.0.0_auto", L)]["step_ms"]) for L in lens]
    h_v104 = [_f(step[("h100_sxm", "v1.0.4_auto", L)]["step_ms"]) for L in lens]
    h_v20  = [_f(step[("h100_sxm", "v2.0.0", L)]["step_ms"])      for L in lens]
    h_b1   = [_f(step[("h100_sxm", "v2.0.0_b1", L)]["step_ms"])   for L in lens]

    pts_v100 = [(sx(L), sy(m)) for L, m in zip(lens, h_v100)]
    pts_v104 = [(sx(L), sy(m)) for L, m in zip(lens, h_v104)]
    pts_v20  = [(sx(L), sy(m)) for L, m in zip(lens, h_v20)]

    # Shaded area under v2.0.0 curve
    poly_v20 = [(px0, py1)] + pts_v20 + [(px1, py1)]
    parts.append(_polygon(poly_v20, t["area_teal"], opacity=0.45 if theme == "light" else 0.30))

    # Draw 3 curves
    parts.append(_polyline(pts_v100, t["ref_red"], sw=2.3, dash="5,3"))
    parts.append(_polyline(pts_v104, t["v14"], sw=2.3))
    parts.append(_polyline(pts_v20, t["cuda_hi"], sw=2.8))

    for (x, y) in pts_v100:
        parts.append(_circle(x, y, 3.4, t["ref_red"], stroke=t["card"], sw=1.1))
    for (x, y) in pts_v104:
        parts.append(_circle(x, y, 3.4, t["v14"], stroke=t["card"], sw=1.1))
    for (x, y) in pts_v20:
        parts.append(_circle(x, y, 3.8, t["cuda_hi"], stroke=t["card"], sw=1.2))

    # End-of-line labels
    parts.append(_text(px1 + 7, pts_v100[-1][1] + 3.0, f"{h_v100[-1]/1000:.1f}s", size=8.0, weight=700, fill=t["ref_red"]))
    parts.append(_text(px1 + 7, pts_v104[-1][1] + 3.0, f"{h_v104[-1]/1000:.1f}s", size=8.0, weight=700, fill=t["v14"]))
    parts.append(_text(px1 + 7, pts_v20[-1][1] + 3.0,  f"{h_v20[-1]/1000:.2f}s", size=8.3, weight=700, fill=t["cuda_text"]))

    # L=400 callout bracket & 2-line badge cleanly placed in open space above L=400–600 (zero curve crossings!)
    x400 = sx(400)
    y400_top = sy(h_v100[2])
    y400_bot = sy(h_v20[2])
    parts.append(_line(x400, y400_top + 5, x400, y400_bot - 5, t["cuda_hi"], sw=1.6, dash="2.5,2"))
    parts.append(_line(x400, y400_top - 4, 254, 238, t["cuda_hi"], sw=1.2, dash="2,2"))
    parts.append(_rect(254, 214, 160, 33, t["pill_green_bg"], rx=6.5, stroke=t["pill_green_stroke"], sw=1.0))
    parts.append(_text(334, 227.5, "L=400: 13.5× (14.1× b=1)", size=7.6, weight=700, fill=t["pill_green_text"], anchor="middle"))
    parts.append(_text(334, 240.0, "14.95× stock · 4.4× v1.0.4", size=7.1, weight=600, fill=t["pill_green_text"], anchor="middle"))

    # Inline Legend box top-left inside Panel A
    parts.append(_rect(94, 144, 224, 62, t["card"], rx=6.5, stroke=t["border"], sw=0.9, opacity=0.94))
    parts.append(_line(104, 158, 126, 158, t["ref_red"], sw=2.2, dash="4,2.5"))
    parts.append(_text(132, 161, "BindCraft2 v1.0.0 (auto, 44566fe)", size=7.6, weight=600, fill=t["ink"]))
    parts.append(_line(104, 175, 126, 175, t["v14"], sw=2.2))
    parts.append(_text(132, 178, "BindCraft2 v1.0.4 (cuDNN ON, b972681)", size=7.6, weight=600, fill=t["ink"]))
    parts.append(_line(104, 192, 126, 192, t["cuda_hi"], sw=2.6))
    parts.append(_text(132, 195, "TurboCraft2 v2.0.0 (exact 16-bit)", size=7.6, weight=700, fill=t["cuda_text"]))

    # Right Panel B: Consistent Auto-Basis Horizontal Speedup Bars (0x..15x) for H100 & RTX PRO 6000
    parts.append(_rect(624, 68, 596, 454, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(638, 90, "B. Per-Length Speedup Bars — H100 SXM5 & RTX PRO 6000 (× faster ↑)", size=11.6, weight=700, fill=t["ink"]))
    parts.append(_text(638, 105, "Consistent auto-attention baseline for both GPUs · Top: H100 vs v1.0.0 · Mid: PRO 6000 vs v1.0.0 · Bot: vs v1.0.4 (cuDNN ON)", size=7.9, fill=t["muted"]))

    # Legend inside Panel B
    parts.append(_rect(638, 115, 10, 6.5, t["cuda_hi"], rx=2.0))
    parts.append(_text(652, 121.2, "H100 vs v1.0.0 (+b=1 tip)", size=7.4, weight=600, fill=t["ink"]))
    parts.append(_rect(780, 115, 10, 6.5, t["cuda_pure"], rx=2.0))
    parts.append(_text(794, 121.2, "PRO 6000 vs v1.0.0", size=7.4, weight=600, fill=t["ink"]))
    parts.append(_rect(898, 115, 10, 6.5, t["v14"], rx=2.0))
    parts.append(_text(912, 121.2, "PRO 6000 / H100 vs v1.0.4 (cuDNN ON)", size=7.4, weight=600, fill=t["ink"]))

    bx0, bx1 = 696.0, 1072.0
    bmax = 15.0
    bsc = (bx1 - bx0) / bmax
    for tk in (0, 3, 6, 9, 12, 15):
        gx = bx0 + tk * bsc
        parts.append(_line(gx, 132, gx, 456, t["grid"], sw=0.85))
        parts.append(_text(gx, 470, f"{tk}×", size=8.0, fill=t["muted"], anchor="middle"))
    parts.append(_line(bx0 + 1.0 * bsc, 132, bx0 + 1.0 * bsc, 456, t["base"], sw=1.1, dash="3,3"))

    for i, L in enumerate(lens):
        ry = 140.0 + i * 44.5
        if i % 2 == 1:
            parts.append(_rect(634, ry - 4, 576, 40.5, t["row_alt"], rx=4.0, opacity=0.58))
        parts.append(_text(bx0 - 10, ry + 18.0, f"L={L}", size=9.2, weight=700, fill=t["ink"], anchor="end"))

        h_sp100 = h_v100[i] / h_v20[i]
        h_spb1  = h_v100[i] / h_b1[i]
        p_v100  = _f(step[("rtx_pro_6000", "v1.0.0_auto", L)]["step_ms"])
        p_v104  = _f(step[("rtx_pro_6000", "v1.0.4_auto", L)]["step_ms"])
        p_v20   = _f(step[("rtx_pro_6000", "v2.0.0", L)]["step_ms"])
        p_sp100 = p_v100 / p_v20
        p_sp104 = p_v104 / p_v20
        h_sp104 = h_v104[i] / h_v20[i]

        # Bar 1: H100 vs v1.0.0 (+b=1 tip)
        parts.append(_rect(bx0, ry + 1.0, bx1 - bx0, 8.2, t["track"], rx=2.5))
        parts.append(_rect(bx0, ry + 1.0, min(h_spb1, bmax) * bsc, 8.2, t["cuda_bal"], rx=2.5))
        parts.append(_rect(bx0, ry + 1.0, min(h_sp100, bmax) * bsc, 8.2, t["cuda_hi"], rx=2.5))
        parts.append(_line(bx0 + min(h_sp100, bmax) * bsc, ry + 1.0, bx0 + min(h_sp100, bmax) * bsc, ry + 9.2, t["sep"], sw=1.0))
        lbl1 = f"H100 {h_sp100:.1f}× ({h_spb1:.1f}× b=1)" if L in (400, 500) else f"H100 {h_sp100:.1f}×"
        parts.append(_text(bx1 + 8, ry + 8.0, lbl1, size=7.6, weight=700, fill=t["cuda_text"]))

        # Bar 2: PRO 6000 vs v1.0.0
        parts.append(_rect(bx0, ry + 12.2, bx1 - bx0, 8.0, t["track"], rx=2.5))
        parts.append(_rect(bx0, ry + 12.2, min(p_sp100, bmax) * bsc, 8.0, t["cuda_pure"], rx=2.5))
        parts.append(_text(bx1 + 8, ry + 19.0, f"PRO  {p_sp100:.1f}×", size=7.5, weight=700, fill=t["cuda_blue_text"]))

        # Bar 3: v1.0.4 auto (cuDNN ON) — PRO & H100 overlay
        parts.append(_rect(bx0, ry + 23.2, bx1 - bx0, 7.2, t["track"], rx=2.2))
        parts.append(_rect(bx0, ry + 23.2, min(max(p_sp104, h_sp104), bmax) * bsc, 7.2, t["v14"], rx=2.2, opacity=0.72))
        parts.append(_text(bx1 + 8, ry + 29.5, f"v1.0.4: {h_sp104:.1f}–{p_sp104:.1f}×", size=7.1, fill=t["muted"]))

    # Summary strip at bottom of Panel B
    parts.append(_rect(638, 480, 568, 32, t["card"], rx=6.0, stroke=t["border"], sw=0.85))
    parts.append(_text(648, 493.5, "GM7 vs. v1.0.0: H100 7.88× (8.52× b=1) · PRO 6000 7.18× auto / 8.67× stock (11.7× @ L=500) · L40S 5.58× (7.3× @ 400)", size=7.4, weight=700, fill=t["ink"]))
    parts.append(_text(648, 505.5, "vs. v1.0.4: H100 4.21× auto / 5.43× stk · PRO 6000 4.99× auto / 6.42× stk (7.7× @ 700) · RTX 5090 OOM→PASS @ L=500–800", size=7.2, fill=t["muted"]))

    parts.append(_text(20, 541, "Default v2.0.0 runs use standard campaign length bucketing (e.g. L=200→208, L=500→512); b=1 marks unpadded exact-length timings on the same sm_90a/sm_120a kernels.", size=7.7, fill=t["muted"]))
    parts.append(_text(20, 554, "Non-CUDA v2.0.0 L=200→800 ms: Cloud TPU v5p-1 257→3,200 ms (beats L40S & A100 @ L≥400) · TPU v6e-1 282→3,745 ms · Apple M5 Max 458→12,860 ms (0 swap).", size=7.5, fill=t["muted"]))
    return _wrap_svg(W, H, t["bg"], parts)


# =============================================================================
# FIGURE 3: FLEET THROUGHPUT — PD-L1 (179 aa) & IL-2R (457 aa) (1240 x 676)
# =============================================================================
def render_fleet_throughput_svg(data: dict[str, Any], theme: str) -> str:
    t = THEMES[theme]
    W, H = 1240, 676
    parts: list[str] = []

    parts.append(_text(20, 31, "Full Fleet Throughput Across Versions: BindCraft2 (b972681) → TC2 v1.4.0 → v2.0.0", size=18.4, weight=700, fill=t["ink"]))
    parts.append(_text(20, 49, "Equal-work 140-round campaigns (--core benchmark, --early-exit off, exact 16-bit) · De novo binder (PD-L1 179 aa) and large receptor (IL-2R 457 aa)", size=9.5, fill=t["muted"]))

    lx = 20.0
    parts.append(_rect(lx, 63.5, 11, 7.5, t["base"], rx=2.0))
    parts.append(_text(lx + 15, 70.5, "b972681 (upstream)", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_unsupported_icon(lx + 124, 67.2, 4.1, t["base"]))
    parts.append(_text(lx + 133, 70.5, "Unsupported / OOM", size=8.4, weight=600, fill=t["muted"]))
    parts.append(_rect(lx + 236, 63.5, 11, 7.5, t["v14"], rx=2.0))
    parts.append(_text(lx + 251, 70.5, "TC2 v1.4.0", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_rect(lx + 314, 63.5, 11, 7.5, t["cuda_hi"], rx=2.0))
    parts.append(_text(lx + 329, 70.5, "v2.0.0 NVIDIA", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_rect(lx + 414, 63.5, 11, 7.5, t["tpu"], rx=2.0))
    parts.append(_text(lx + 429, 70.5, "v2.0.0 Cloud TPU", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_rect(lx + 526, 63.5, 11, 7.5, t["metal"], rx=2.0))
    parts.append(_text(lx + 541, 70.5, "v2.0.0 Apple Silicon", size=8.4, weight=600, fill=t["ink"]))
    parts.append(_line(lx + 656, 67.2, lx + 678, 67.2, t["ref_red"], sw=1.6, dash="3,2.5"))
    parts.append(_text(lx + 684, 70.5, "Upstream b972681 H100 SXM5 (68.0/h PD-L1 · 11.5/h IL-2R)", size=8.4, weight=700, fill=t["ref_red"]))

    camp = data["camp"]

    panels = [
        (
            20.0, 594.0, "pdl1_fixed", "A. De Novo Binder — PD-L1 Fixed (179 aa, traj/hr ↑)",
            "Warm steady-state rate (--early-exit off; pale tip = +balanced EE) · Bars: b972681, v1.4.0, v2.0.0",
            300.0, [0, 60, 120, 180, 240, 300], 68.0,
            [
                ("rtx_pro_6000", "RTX PRO 6000",  "96 GB · Blackwell",  "cuda"),
                ("rtx_5090",     "RTX 5090",      "32 GB · Blackwell",  "cuda"),
                ("h100_sxm",     "H100 SXM5",     "80 GB · Hopper",     "cuda"),
                ("l40s",         "NVIDIA L40S",   "48 GB · Ada",        "cuda"),
                ("tpu_v6e_1",    "TPU v6e-1 (1c)","32 GB · Trillium",   "tpu"),
                ("a100_80gb",    "A100 PCIe",     "80 GB · Ampere",     "cuda"),
                ("tpu_v5e_1",    "TPU v5e-1 (1c)","16 GB · Colab TPU",  "tpu"),
                ("apple_m5_max", "Apple M5 Max",  "128 GB · Metal",     "metal"),
            ],
            ("tpu_v5p_8", "TPU v5p-8 (4c)", "384 GB · e2e†", "tpu"),
        ),
        (
            626.0, 594.0, "il2r_medium", "B. Large Receptor — IL-2R (457 aa, traj/hr ↑)",
            "Compute-dominated 457 aa target · RTX 5090 unlocks OOM → 37.2/h PASS (3.2× up-H100)",
            80.0, [0, 20, 40, 60, 80], 11.542,
            [
                ("h100_sxm",     "H100 SXM5",     "80 GB · Hopper",     "cuda"),
                ("rtx_pro_6000", "RTX PRO 6000",  "96 GB · Blackwell",  "cuda"),
                ("rtx_5090",     "RTX 5090",      "32 GB · OOM→PASS",   "cuda"),
                ("tpu_v6e_1",    "TPU v6e-1 (1c)","32 GB · Trillium",   "tpu"),
                ("l40s",         "NVIDIA L40S",   "48 GB · Ada",        "cuda"),
                ("a100_80gb",    "A100 PCIe",     "80 GB · Ampere",     "cuda"),
                ("tpu_v5e_1",    "TPU v5e-1 (1c)","16 GB · Colab TPU",  "tpu"),
                ("apple_m5_max", "Apple M5 Max",  "128 GB · Metal",     "metal"),
            ],
            ("tpu_v5p_8", "TPU v5p-8 (4c)", "384 GB · e2e†", "tpu"),
        ),
    ]

    for px, pw, wl, ptitle, psub, max_x, ticks, ref_h100, rlist, multi in panels:
        parts.append(_rect(px, 84, pw, 548, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
        parts.append(_text(px + 14, 106, ptitle, size=11.8, weight=700, fill=t["ink"]))
        parts.append(_text(px + 14, 121, psub, size=8.1, fill=t["muted"]))

        bx0 = px + 142.0
        bx1 = px + 462.0
        sc = (bx1 - bx0) / max_x
        gtop, gbot = 140.0, 604.0
        for tk in ticks:
            gx = bx0 + tk * sc
            parts.append(_line(gx, gtop, gx, gbot, t["grid"], sw=0.9))
            parts.append(_text(gx, 619, str(tk), size=8.1, fill=t["muted"], anchor="middle"))

        def _draw_row(ry: float, idx: int, sku: str, name: str, sub: str, plat: str) -> None:
            if plat == "metal":
                parts.append(_rect(px + 8, ry - 4, pw - 16, 42.0, t["row_metal_bg"], rx=4.5, stroke=t["row_metal_stroke"], sw=0.8, opacity=0.50 if theme == "light" else 0.85))
            elif idx % 2 == 1:
                parts.append(_rect(px + 8, ry - 4, pw - 16, 42.0, t["row_alt"], rx=4.0, opacity=0.58))

            parts.append(_text(bx0 - 8, ry + 14.0, name, size=9.0, weight=700, fill=t["ink"], anchor="end"))
            parts.append(_text(bx0 - 8, ry + 25.0, sub, size=7.2, fill=t["muted"], anchor="end"))

            r_b97 = _f(camp[(sku, wl, "b972681")]["traj_per_hr"]) if (sku, wl, "b972681") in camp else None
            same_basis_v14 = (
                (sku, wl, "v1.4.0") in camp
                and camp[(sku, wl, "v2.0.0")].get("rate_basis") != "e2e_4chip_incl_t2_compile"
            )
            r_v14 = _f(camp[(sku, wl, "v1.4.0")]["traj_per_hr"]) if same_basis_v14 else None
            r_v20 = _f(camp[(sku, wl, "v2.0.0")]["traj_per_hr"]) or 0.0
            r_bal = _f(camp[(sku, wl, "v2.0.0")]["traj_per_hr_bal"]) or r_v20
            bar_main, bar_bal, text_acc, _, _, _ = _platform_colors(plat, t)

            if r_b97 is not None:
                parts.append(_rect(bx0, ry + 1.5, r_b97 * sc, 6.2, t["base"], rx=2.2))
            else:
                parts.append(_unsupported_icon(bx0 + 4.8, ry + 4.6, 3.6, t["base"]))
            if r_v14 is not None:
                parts.append(_rect(bx0, ry + 10.5, min(r_v14, max_x) * sc, 6.2, t["v14"], rx=2.2))

            parts.append(_rect(bx0, ry + 19.5, min(r_bal, max_x) * sc, 8.6, bar_bal, rx=3.0))
            parts.append(_rect(bx0, ry + 19.5, min(r_v20, max_x) * sc, 8.6, bar_main, rx=3.0))
            parts.append(_line(bx0 + min(r_v20, max_x) * sc, ry + 19.5, bx0 + min(r_v20, max_x) * sc, ry + 28.1, t["sep"], sw=1.1))

            lx_r = bx1 + 10.0
            bal_str = f"({r_bal:.0f} bal)" if max_x >= 100 else f"({r_bal:.1f} bal)"
            parts.append(_text(lx_r, ry + 14.5, f"{r_v20:.1f}/h {bal_str}", size=8.1, weight=700, fill=text_acc))
            if r_b97 is not None:
                parts.append(_text(lx_r, ry + 26.5, f"{r_v20 / r_b97:.2f}× vs b972681", size=7.3, fill=t["muted"]))
            elif sku == "rtx_5090" and wl == "il2r_medium":
                parts.append(_text(lx_r, ry + 26.5, f"OOM→PASS ({r_v20 / ref_h100:.1f}× H100)", size=7.2, weight=600, fill=text_acc))
            else:
                parts.append(_text(lx_r, ry + 26.5, f"{r_v20 / ref_h100:.2f}× up-H100", size=7.3, fill=t["muted"]))

        ry = 148.0
        for i, (sku, name, sub, plat) in enumerate(rlist):
            _draw_row(ry, i, sku, name, sub, plat)
            ry += 48.0

        # Multi-Chip (4x) divider
        parts.append(_line(px + 12, ry + 4.0, px + pw - 12, ry + 4.0, t["border"], sw=1.0, dash="4,3"))
        parts.append(_text(px + 16, ry + 15.0, "Multi-Chip Host (4×)", size=7.4, weight=700, fill=t["muted"]))
        ry += 22.0
        _draw_row(ry, 0, *multi)

        rx = bx0 + ref_h100 * sc
        parts.append(_line(rx, 134, rx, 606, t["ref_red"], sw=1.5, dash="4,3"))
        parts.append(_text(rx + 4, 138, f"b972681 H100 ({ref_h100:.1f})", size=7.1, weight=700, fill=t["ref_red"]))

    parts.append(_text(20, 651, "Pale bar tips show modeled +balanced early-exit throughput (+12.6% binder/IL-2R). NVIDIA b972681 baselines are paired same-SKU/same-host under --core benchmark (cuDNN Flash ON).", size=7.8, fill=t["muted"]))
    parts.append(_text(20, 665, "†TPU v5p-8 v2.0.0 reports 4-chip end-to-end throughput incl. cold Megacore T=2 compile (v1.4.0 warm bar omitted for rate-basis parity). Apple M5 Max runs bundled MetalJAX 0.11.9+fbc8 with 0 swap pageouts.", size=7.6, fill=t["muted"]))
    return _wrap_svg(W, H, t["bg"], parts)


# =============================================================================
# FIGURE 4: v2.0.0 vs v1.4.0 + REAL-PDB 179/457/617 MICRO STEP SPEEDUPS (1240 x 668)
# =============================================================================
def render_v20_ariax_speedup_svg(data: dict[str, Any], theme: str) -> str:
    t = THEMES[theme]
    W, H = 1240, 668
    parts: list[str] = []

    parts.append(_text(20, 31, "v2.0.0 (AriaxFormers) vs. v1.4.0 Upgrade Gains & Real-PDB Tier-1 Microbenchmarks", size=18.2, weight=700, fill=t["ink"]))
    parts.append(_text(20, 49, "Left: same-platform campaign speedup over TC2 v1.4.0 across CUDA, Apple Silicon & Cloud TPU · Right: real-PDB 179 / 457 / 617 aa step latency & speedups vs. b972681 (cuDNN ON)", size=9.2, fill=t["muted"]))

    # Left panel: v2.0.0 vs v1.4.0
    parts.append(_rect(20, 68, 594, 558, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(34, 90, "A. Campaign Speedup: TurboCraft2 v2.0.0 vs. v1.4.0", size=11.8, weight=700, fill=t["ink"]))
    parts.append(_text(34, 105, "Top bar = PD-L1 (179 aa) · Bottom bar = IL-2R (457 aa) · Pill = VHH (244 aa) gain", size=8.2, fill=t["muted"]))

    ax0, ax1 = 152.0, 434.0
    amax = 3.0
    asc = (ax1 - ax0) / amax
    for tk in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        gx = ax0 + tk * asc
        parts.append(_line(gx, 118, gx, 596, t["grid"], sw=0.9))
        parts.append(_text(gx, 611, f"{tk:.1f}×", size=8.0, fill=t["muted"], anchor="middle"))
    parts.append(_line(ax0 + 1.0 * asc, 118, ax0 + 1.0 * asc, 596, t["base"], sw=1.2, dash="3,3"))

    camp = data["camp"]
    def _v14_ratio(sku: str, wl: str) -> float | None:
        r = camp.get((sku, wl, "v2.0.0"))
        return _f(r["vs_v140"]) if r else None

    v20_rows = [
        ("NVIDIA L40S",    "l40s",         "cuda",  _v14_ratio("l40s", "pdl1_fixed"),         "PD-L1", _v14_ratio("l40s", "il2r_medium"),       "IL-2R",  f"VHH {_v14_ratio('l40s','pdl1_vhh'):.2f}×"),
        ("A100 PCIe",      "a100_80gb",    "cuda",  _v14_ratio("a100_80gb", "pdl1_fixed"),    "PD-L1", _v14_ratio("a100_80gb", "il2r_medium"),  "IL-2R",  f"VHH {_v14_ratio('a100_80gb','pdl1_vhh'):.2f}×"),
        ("H100 SXM5",      "h100_sxm",     "cuda",  _v14_ratio("h100_sxm", "pdl1_fixed"),     "PD-L1", _v14_ratio("h100_sxm", "il2r_medium"),   "IL-2R",  f"VHH {_v14_ratio('h100_sxm','pdl1_vhh'):.2f}×"),
        ("RTX 5090",       "rtx_5090",     "cuda",  _v14_ratio("rtx_5090", "pdl1_fixed"),     "PD-L1", _v14_ratio("rtx_5090", "pdl1_vhh"),      "VHH",    "IL-2R 37.2/h"),
        ("RTX PRO 6000",   "rtx_pro_6000", "cuda",  _v14_ratio("rtx_pro_6000", "pdl1_fixed"), "PD-L1", _v14_ratio("rtx_pro_6000", "il2r_medium"),"IL-2R",  f"VHH {_v14_ratio('rtx_pro_6000','pdl1_vhh'):.2f}×"),
        None,
        ("Apple M5 Max",   "apple_m5_max", "metal", _v14_ratio("apple_m5_max", "pdl1_fixed"), "PD-L1", _v14_ratio("apple_m5_max", "il2r_medium"),"IL-2R",  f"VHH {_v14_ratio('apple_m5_max','pdl1_vhh'):.2f}×"),
        None,
        ("TPU v6e-1 (1c)", "tpu_v6e_1",    "tpu",   _v14_ratio("tpu_v6e_1", "pdl1_fixed"),    "PD-L1", _v14_ratio("tpu_v6e_1", "il2r_medium"),  "IL-2R",  f"VHH {_v14_ratio('tpu_v6e_1','pdl1_vhh'):.2f}×"),
        ("TPU v5p-1 (1c)", "tpu_v5p_1",    "tpu",   _v14_ratio("tpu_v5p_1", "pdl1_vhh"),      "VHH",   1.46,                                        "457 ms", "617 ms 1.45×"),
        ("TPU v5e-1 (1c)", "tpu_v5e_1",    "tpu",   _v14_ratio("tpu_v5e_1", "pdl1_fixed"),    "PD-L1", _v14_ratio("tpu_v5e_1", "il2r_medium"),  "IL-2R",  f"VHH {_v14_ratio('tpu_v5e_1','pdl1_vhh'):.2f}×"),
    ]

    ry = 128.0
    for item in v20_rows:
        if item is None:
            parts.append(_line(34, ry + 2, 600, ry + 2, t["border"], sw=0.9, dash="2.5,2.5"))
            ry += 11.0
            continue
        label, sku, plat, r1, l1, r2, l2, pill_txt = item
        bar_main, _, text_acc, p_bg, p_st, p_fg = _platform_colors(plat, t)
        top_bar_col = t["cuda_pure"] if plat == "cuda" else bar_main
        top_bar_op = 1.0 if plat == "cuda" else 0.72
        top_txt_col = t["cuda_blue_text"] if plat == "cuda" else text_acc

        parts.append(_text(ax0 - 10, ry + 16.5, label, size=9.1, weight=700, fill=t["ink"], anchor="end"))
        parts.append(_rect(ax0, ry + 4.0, ax1 - ax0, 8.8, t["track"], rx=3.0))
        if r1:
            parts.append(_rect(ax0, ry + 4.0, min(r1, amax) * asc, 8.8, top_bar_col, rx=3.0, opacity=top_bar_op))
            parts.append(_text(ax1 + 7, ry + 11.4, f"{l1} {r1:.2f}×", size=7.8, weight=700, fill=top_txt_col))
        parts.append(_rect(ax0, ry + 15.8, ax1 - ax0, 8.8, t["track"], rx=3.0))
        if r2:
            parts.append(_rect(ax0, ry + 15.8, min(r2, amax) * asc, 8.8, bar_main, rx=3.0))
            parts.append(_text(ax1 + 7, ry + 23.2, f"{l2} {r2:.2f}×", size=7.8, weight=700, fill=text_acc))
        parts.append(_pill(516, ry + 6.5, 86, 18.0, pill_txt, p_bg, p_st, p_fg, size=7.3))
        ry += 49.0

    # Right Panel B: Real-PDB Tier-1 Micro Step Speedups (179 / 457 / 617 aa) vs b972681 (cuDNN ON) + Fleet ms
    parts.append(_rect(626, 68, 594, 558, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(640, 90, "B. Real-PDB Tier-1 Micro Steps (179 / 457 / 617 aa, Exact 16-Bit)", size=11.8, weight=700, fill=t["ink"]))
    parts.append(_text(640, 105, "Paired same-SKU speedup vs. BindCraft2 v1.0.4 (b972681, cuDNN Flash ON) + cross-fleet warm grad ms", size=8.1, fill=t["muted"]))

    micro = data["micro"]
    # Top Zone: Paired GPU speedup bars (0x..8x) for PRO 6000, L40S, H100, A100
    mx0, mx1 = 760.0, 1074.0
    mmax = 8.0
    msc = (mx1 - mx0) / mmax
    for tk in (0, 2, 4, 6, 8):
        gx = mx0 + tk * msc
        parts.append(_line(gx, 120, gx, 372, t["grid"], sw=0.85))
        parts.append(_text(gx, 386, f"{tk}×", size=7.9, fill=t["muted"], anchor="middle"))
    parts.append(_line(mx0 + 1.0 * msc, 120, mx0 + 1.0 * msc, 372, t["base"], sw=1.1, dash="3,3"))

    paired_gpus = [
        ("rtx_pro_6000", "RTX PRO 6000", "96 GB · Blackwell"),
        ("l40s",         "NVIDIA L40S",  "48 GB · Ada 350 W"),
        ("h100_sxm",     "H100 SXM5",    "80 GB · Hopper 700 W"),
        ("a100_80gb",    "A100 PCIe",    "80 GB · Ampere 300 W"),
    ]
    for i, (sku, name, sub) in enumerate(paired_gpus):
        cy = 128.0 + i * 60.0
        parts.append(_text(mx0 - 10, cy + 20.0, name, size=9.3, weight=700, fill=t["ink"], anchor="end"))
        parts.append(_text(mx0 - 10, cy + 31.5, sub, size=7.3, fill=t["muted"], anchor="end"))
        for j, (mk, tag, col, tcol) in enumerate([
            ("large_617",  "617 aa", t["cuda_hi"],   t["cuda_text"]),
            ("medium_457", "457 aa", t["cuda_pure"], t["cuda_blue_text"]),
            ("small_179",  "179 aa", t["v14"],       t["muted"]),
        ]):
            r = micro[(sku, mk, "v2.0.0")]
            sp = _f(r["vs_b972681_pure"]) or 0.0
            ms = _f(r["step_ms"]) or 0.0
            by = cy + 3.0 + j * 14.5
            parts.append(_rect(mx0, by, mx1 - mx0, 9.5, t["track"], rx=3.0))
            parts.append(_rect(mx0, by, min(sp, mmax) * msc, 9.5, col, rx=3.0))
            parts.append(_text(mx1 + 8, by + 7.8, f"{tag}: {sp:.2f}× ({ms:,.0f} ms)", size=7.4, weight=700 if j < 2 else 600, fill=tcol))

    # Bottom Zone: Cross-fleet real-PDB ms comparison cards (all 9 accelerators!)
    parts.append(_text(640, 410, "Cross-Fleet Real-PDB Warm Grad Step Latency (ms/step ↓ · 179 / 457 / 617 aa)", size=9.0, weight=700, fill=t["ink"]))
    fleet_micro_rows = [
        ("H100 SXM5",    "h100_sxm",     "cuda",  "4.26× / 5.09× / 4.86×"),
        ("RTX PRO 6000", "rtx_pro_6000", "cuda",  "4.19× / 6.46× / 6.71×"),
        ("RTX 5090",     "rtx_5090",     "cuda",  "32 GB Blackwell"),
        ("TPU v5p-1",    "tpu_v5p_1",    "tpu",   "beats L40S/A100 ≥457"),
        ("TPU v6e-1",    "tpu_v6e_1",    "tpu",   "beats L40S/A100 ≥457"),
        ("NVIDIA L40S",  "l40s",         "cuda",  "4.74× / 6.34× / 5.99×"),
        ("A100 PCIe",    "a100_80gb",    "cuda",  "3.38× / 3.82× / 3.10×"),
        ("Apple M5 Max", "apple_m5_max", "metal", "128 GB · 0 swap"),
    ]
    for i, (name, sku, plat, note) in enumerate(fleet_micro_rows):
        cy = 418.0 + i * 24.5
        parts.append(_rect(640, cy, 566, 21.5, t["card"], rx=4.5, stroke=t["border"], sw=0.8))
        _, _, text_acc, pbg, pst, pfg = _platform_colors(plat, t)
        m179 = _f(micro[(sku, "small_179", "v2.0.0")]["step_ms"])
        m457 = _f(micro[(sku, "medium_457", "v2.0.0")]["step_ms"])
        m617 = _f(micro[(sku, "large_617", "v2.0.0")]["step_ms"])
        parts.append(_text(650, cy + 14.0, name, size=8.2, weight=700, fill=t["ink"]))
        parts.append(_text(756, cy + 14.0, f"179: {m179:,.0f} ms   ·   457: {m457:,.0f} ms   ·   617: {m617:,.0f} ms", size=7.6, weight=600, fill=text_acc))
        parts.append(_pill(1070, cy + 2.8, 128, 16.0, note, pbg, pst, pfg, size=6.9))

    parts.append(_text(20, 646, "Real-PDB Tier-1 microbenchmarks time isolated 1-recycle model_1_multimer_v3 design grad steps on hPDL1 (179 aa), hIL2R (457 aa), and large receptor (617 aa).", size=7.7, fill=t["muted"]))
    parts.append(_text(20, 660, "TPU v5e-1 (16 GB Colab): 282 / 2,018 / 4,164 ms. Paired b972681 baselines come from locked cuda_v130_paired_baselines.json with cuDNN Flash attention ON.", size=7.5, fill=t["muted"]))
    return _wrap_svg(W, H, t["bg"], parts)


# =============================================================================
# FIGURE 5: SAME-SKU vs UPSTREAM b972681 & CROSS-HW INDEX (1160 x 544)
# =============================================================================
def render_vs_upstream_svg(data: dict[str, Any], theme: str) -> str:
    t = THEMES[theme]
    W, H = 1160, 544
    parts: list[str] = []

    parts.append(_text(20, 31, "v2.0.0 Same-SKU Speedup vs. Upstream BindCraft2 (b972681) & Cross-Hardware Index", size=18.2, weight=700, fill=t["ink"]))
    parts.append(_text(20, 49, "Same GPU SKU vs. upstream BindCraft2 v1.0.4 (b972681, cuDNN Flash ON) · Solid bar = pure kernels (--early-exit off), pale extension = modeled +balanced early-exit", size=9.3, fill=t["muted"]))

    parts.append(_rect(20, 72, 594, 428, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(34, 94, "A. Same-SKU NVIDIA v2.0.0 Speedup vs. Upstream b972681", size=11.8, weight=700, fill=t["ink"]))
    parts.append(_text(34, 109, "Top = VHH (244 aa) · Middle = IL-2R (457 aa) · Bottom = PD-L1 (179 aa)", size=8.3, fill=t["muted"]))

    ax0, ax1 = 152.0, 464.0
    amax = 12.0
    asc = (ax1 - ax0) / amax
    for tk in (0, 2, 4, 6, 8, 10, 12):
        gx = ax0 + tk * asc
        parts.append(_line(gx, 122, gx, 462, t["grid"], sw=0.9))
        parts.append(_text(gx, 477, f"{tk}×", size=8.2, fill=t["muted"], anchor="middle"))
    parts.append(_line(ax0 + 1.0 * asc, 122, ax0 + 1.0 * asc, 462, t["base"], sw=1.2, dash="3,3"))

    camp = data["camp"]
    gpu_rows = [
        ("l40s",         "NVIDIA L40S",  "48 GB · Ada 350 W"),
        ("rtx_pro_6000", "RTX PRO 6000", "96 GB · Blackwell"),
        ("rtx_5090",     "RTX 5090",     "32 GB · Blackwell"),
        ("a100_80gb",    "A100 PCIe",    "80 GB · Ampere"),
        ("h100_sxm",     "H100 SXM5",    "80 GB · Hopper 700 W"),
    ]
    for i, (sku, name, sub) in enumerate(gpu_rows):
        ry = 134.0 + i * 66.0
        parts.append(_text(ax0 - 10, ry + 20.0, name, size=9.6, weight=700, fill=t["ink"], anchor="end"))
        parts.append(_text(ax0 - 10, ry + 32.0, sub, size=7.5, fill=t["muted"], anchor="end"))

        rv = camp[(sku, "pdl1_vhh", "v2.0.0")]
        vp, vb = _f(rv["vs_b972681_pure"]) or 0.0, _f(rv["vs_b972681_bal"]) or 0.0
        parts.append(_rect(ax0, ry + 2.0, ax1 - ax0, 9.5, t["track"], rx=3.0))
        parts.append(_rect(ax0, ry + 2.0, min(vb, amax) * asc, 9.5, t["cuda_bal"], rx=3.0))
        parts.append(_rect(ax0, ry + 2.0, min(vp, amax) * asc, 9.5, t["cuda_hi"], rx=3.0))
        parts.append(_line(ax0 + min(vp, amax) * asc, ry + 2.0, ax0 + min(vp, amax) * asc, ry + 11.5, t["sep"], sw=1.1))
        parts.append(_text(ax1 + 8, ry + 10.0, f"VHH {vp:.1f}× ({vb:.1f}× bal)", size=7.8, weight=700, fill=t["cuda_text"]))

        ri = camp[(sku, "il2r_medium", "v2.0.0")]
        ip, ib = _f(ri["vs_b972681_pure"]), _f(ri["vs_b972681_bal"])
        parts.append(_rect(ax0, ry + 16.0, ax1 - ax0, 9.0, t["track"], rx=3.0))
        if ip is not None and ib is not None:
            parts.append(_rect(ax0, ry + 16.0, min(ib, amax) * asc, 9.0, t["v14"], rx=3.0, opacity=0.40))
            parts.append(_rect(ax0, ry + 16.0, min(ip, amax) * asc, 9.0, t["cuda_pure"], rx=3.0))
            parts.append(_text(ax1 + 8, ry + 23.8, f"IL-2R {ip:.1f}× ({ib:.1f}× bal)", size=7.6, weight=600, fill=t["cuda_blue_text"]))
        else:
            parts.append(_pill(ax0 + 4, ry + 13.0, 140, 15.0, "OOM → 37.2/h PASS (3.2× H100)", t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"], size=7.0))
            parts.append(_text(ax1 + 8, ry + 23.8, "IL-2R OOM→PASS", size=7.6, weight=700, fill=t["cuda_text"]))

        rp = camp[(sku, "pdl1_fixed", "v2.0.0")]
        pp, pb = _f(rp["vs_b972681_pure"]) or 0.0, _f(rp["vs_b972681_bal"]) or 0.0
        parts.append(_rect(ax0, ry + 29.5, ax1 - ax0, 8.5, t["track"], rx=3.0))
        parts.append(_rect(ax0, ry + 29.5, min(pb, amax) * asc, 8.5, t["v14"], rx=3.0, opacity=0.35))
        parts.append(_rect(ax0, ry + 29.5, min(pp, amax) * asc, 8.5, t["v14"], rx=3.0))
        parts.append(_text(ax1 + 8, ry + 36.8, f"PD-L1 {pp:.1f}× ({pb:.1f}× bal)", size=7.5, fill=t["muted"]))

    # Right panel: fixed bmax = 10.5 so TPU v5p-8 9.64x bal never clips!
    parts.append(_rect(626, 72, 514, 428, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(640, 94, "B. Cloud TPU & Apple Silicon vs. Upstream H100 SXM5", size=11.8, weight=700, fill=t["ink"]))
    parts.append(_text(640, 109, "Cross-HW Index vs. b972681 H100 SXM5 (VHH 21.3/h) + v2.0.0 vs. v1.4.0 gain pill", size=8.2, fill=t["muted"]))

    bx0, bx1 = 782.0, 972.0
    bmax = 10.5
    bsc = (bx1 - bx0) / bmax
    for tk in (0, 2, 4, 6, 8, 10):
        gx = bx0 + tk * bsc
        parts.append(_line(gx, 122, gx, 434, t["grid"], sw=0.9))
        parts.append(_text(gx, 449, f"{tk}×", size=8.2, fill=t["muted"], anchor="middle"))
    parts.append(_line(bx0 + 1.0 * bsc, 122, bx0 + 1.0 * bsc, 434, t["ref_red"], sw=1.3, dash="3,2.5"))
    parts.append(_text(bx0 + 1.0 * bsc + 3, 132, "1× up-H100", size=7.0, weight=700, fill=t["ref_red"]))

    non_cuda = [
        ("tpu_v5p_8",    "TPU v5p-8 (4c)", "166.6/h VHH · 67.2/h IL-2R†", "tpu",   "4-chip VFIO"),
        ("tpu_v5p_1",    "TPU v5p-1 (1c)", "81.0/h VHH · 1,280 aa HBM",   "tpu",   "+64% vs v1.4"),
        ("tpu_v6e_1",    "TPU v6e-1 (1c)", "68.2/h VHH · 24.9/h IL-2R",   "tpu",   "+67% IL-2R"),
        ("tpu_v5e_1",    "TPU v5e-1 (1c)", "44.3/h VHH · 79.7/h PD-L1",   "tpu",   "+24% PD-L1"),
        ("apple_m5_max", "Apple M5 Max",   "29.2/h VHH · 56.7/h PD-L1",   "metal", "+97% PD-L1"),
    ]
    for i, (sku, name, sub, plat, pill_lbl) in enumerate(non_cuda):
        ry = 152.0 + i * 56.0
        bar_main, bar_bal, text_acc, p_bg, p_st, p_fg = _platform_colors(plat, t)
        rv = camp[(sku, "pdl1_vhh", "v2.0.0")]
        idx_p = _f(rv["vs_b972681_h100"]) or 0.0
        idx_b = idx_p * 1.2334

        parts.append(_text(bx0 - 10, ry + 8.0, name, size=9.4, weight=700, fill=t["ink"], anchor="end"))
        parts.append(_text(bx0 - 10, ry + 20.0, sub, size=7.4, fill=t["muted"], anchor="end"))
        parts.append(_rect(bx0, ry + 4.0, bx1 - bx0, 12.0, t["track"], rx=4.0))
        parts.append(_rect(bx0, ry + 4.0, min(idx_b, bmax) * bsc, 12.0, bar_bal, rx=4.0))
        parts.append(_rect(bx0, ry + 4.0, min(idx_p, bmax) * bsc, 12.0, bar_main, rx=4.0))
        parts.append(_line(bx0 + min(idx_p, bmax) * bsc, ry + 4.0, bx0 + min(idx_p, bmax) * bsc, ry + 16.0, t["sep"], sw=1.1))
        parts.append(_text(bx1 + 7, ry + 13.0, f"{idx_p:.1f}× ({idx_b:.1f}×)", size=7.8, weight=700, fill=text_acc))
        parts.append(_pill(1042, ry + 0.5, 86, 19.0, pill_lbl, p_bg, p_st, p_fg, size=7.3))

    parts.append(_text(640, 476, "Upstream BindCraft2 does not run on Google Cloud TPUs or Apple Silicon Macs; every TPU tier & M5 Max beats upstream H100 on VHH.", size=7.4, fill=t["muted"]))
    parts.append(_text(20, 520, "All speedups measured under --core benchmark (--early-exit off, exact 16-bit BF16→FP32, zero kernel env overrides); balanced early-exit adds +23.3% (VHH) / +12.6% (binder/IL-2R).", size=7.8, fill=t["muted"]))
    parts.append(_text(20, 534, "†TPU v5p-8 shows 4-chip end-to-end throughput including cold Megacore T=2 compilation. Apple M5 Max runs bundled MetalJAX 0.11.9+fbc8 with 0 swap pageouts.", size=7.6, fill=t["muted"]))
    return _wrap_svg(W, H, t["bg"], parts)


def generate_v200_plots(csv_path: Path, out_dir: Path) -> dict[str, Path]:
    data = load_fleet_csv(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "turbocraft2_hero": render_hero_svg,
        "turbocraft2_step_scaling": render_step_scaling_svg,
        "turbocraft2_fleet_throughput": render_fleet_throughput_svg,
        "turbocraft2_v20_ariax_speedup": render_v20_ariax_speedup_svg,
        "turbocraft2_vs_upstream_speedup": render_vs_upstream_svg,
    }
    written: dict[str, Path] = {}
    for prefix, fn in builders.items():
        for theme in ("light", "dark"):
            fname = f"{prefix}_{theme}.svg"
            svg = fn(data, theme)
            assert "NaN" not in svg and "Infinity" not in svg, f"Non-finite token in {fname}"
            dest = out_dir / fname
            dest.write_text(svg, encoding="utf-8")
            written[fname] = dest
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate TurboCraft2 v2.0.0 light/dark SVGs from v200_fleet.csv")
    ap.add_argument("--csv", type=Path, default=Path("benchmarks/ledger/v200_fleet.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/.assets"))
    args = ap.parse_args()
    written = generate_v200_plots(args.csv, args.out_dir)
    for name, path in sorted(written.items()):
        print(f"wrote {name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
