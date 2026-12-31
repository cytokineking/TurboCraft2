#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Pure-Python SVG figure generator for TurboCraft2 v2.0.0 fidelity & quality validation.

Renders matching light/dark 3-panel executive summary SVGs summarizing:
  - Study #1A/1B: IEEE-FP32 oracle F+B gradient parity (L=192-768, 116 runs)
    and paired cf-af2 vs. stock JAX cross-scoring (n=138, 0 fallbacks)
  - Campaign 0 + Studies #2, #3A, #3B: 1,648 A/B trajectories across 4 modalities
    (--early-exit off) comparing accepted/hallucination yield & Mol-1 validation
  - FP64 covalent stereochemistry & stability scorecard across 14,757 audited CIFs
    (2,949,365 non-Gly residues)

Zero external dependencies.

Usage:
  python -m benchmarks.plot_fidelity_v200 --out-dir docs/.assets
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "card": "#ffffff",
        "row_alt": "#f1f5f9",
        "track": "#e2e8f0",
        "border": "#e2e8f0",
        "grid": "#e2e8f0",
        "ink": "#0f172a",
        "text": "#334155",
        "muted": "#64748b",
        "base": "#94a3b8",
        "base_text": "#475569",
        "cuda_hi": "#0d9488",
        "cuda_text": "#0f766e",
        "amber": "#ea580c",
        "amber_text": "#c2410c",
        "ref_red": "#dc2626",
        "pill_green_bg": "#ecfdf5",
        "pill_green_stroke": "#6ee7b7",
        "pill_green_text": "#047857",
        "pill_teal_bg": "#f0fdfa",
        "pill_teal_stroke": "#5eead4",
        "pill_teal_text": "#0f766e",
        "pill_amber_bg": "#fff7ed",
        "pill_amber_stroke": "#fdba74",
        "pill_amber_text": "#c2410c",
        "pill_slate_bg": "#f1f5f9",
        "pill_slate_stroke": "#cbd5e1",
        "pill_slate_text": "#334155",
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
        "base_text": "#9aa4b2",
        "cuda_hi": "#2dd4bf",
        "cuda_text": "#2dd4bf",
        "amber": "#fb923c",
        "amber_text": "#fdba74",
        "ref_red": "#f87171",
        "pill_green_bg": "#0f2e24",
        "pill_green_stroke": "#10b981",
        "pill_green_text": "#6ee7b7",
        "pill_teal_bg": "#0d2b2a",
        "pill_teal_stroke": "#14b8a6",
        "pill_teal_text": "#5eead4",
        "pill_amber_bg": "#2c1a0e",
        "pill_amber_stroke": "#f97316",
        "pill_amber_text": "#fdba74",
        "pill_slate_bg": "#1c2330",
        "pill_slate_stroke": "#444c56",
        "pill_slate_text": "#c9d1d9",
    },
}


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _rect(x: float, y: float, w: float, h: float, fill: str, rx: float = 0.0,
          stroke: str | None = None, sw: float = 1.0, opacity: float | None = None) -> str:
    attrs = [
        f'x="{x:.1f}"', f'y="{y:.1f}"',
        f'width="{max(0.0, w):.1f}"', f'height="{max(0.0, h):.1f}"',
    ]
    if rx > 0:
        attrs.append(f'rx="{rx:.1f}"')
    attrs.append(f'fill="{fill}"')
    if stroke:
        attrs.append(f'stroke="{stroke}" stroke-width="{sw:.1f}"')
    if opacity is not None:
        attrs.append(f'opacity="{opacity:.2f}"')
    return f"<rect {' '.join(attrs)}/>"


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, sw: float = 1.0,
          dash: str | None = None, opacity: float | None = None) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw:.1f}"{d}{op}/>'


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


def _wrap_svg(w: int, h: int, bg: str, parts: list[str]) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img">\n'
        + _rect(0, 0, w, h, fill=bg)
    )
    return head + "\n" + "\n".join(parts) + "\n</svg>\n"


def render_fidelity_quality_svg(theme: str) -> str:
    """Render the 3-panel TurboCraft2 v2.0.0 fidelity & quality executive SVG."""
    t = THEMES[theme]
    W, H = 1200, 650
    parts: list[str] = []

    # Title block
    parts.append(_text(
        22, 33,
        "TurboCraft2 v2.0.0: Numerical Fidelity, Multi-Modality Parity & Covalent Stereochemistry",
        size=18.0, weight=700, fill=t["ink"],
    ))
    parts.append(_text(
        22, 52,
        "True IEEE-FP32 oracle parity (L=192–768)  ·  Paired cf-af2 vs. JAX validation (n=138)  ·  1,648 A/B trajectories across 4 modalities  ·  14,757 FP64-audited CIFs",
        size=9.5, fill=t["muted"],
    ))

    # =========================================================================
    # PANEL A (Top-Left): IEEE-FP32 Oracle F+B Gradient Error (x=20..590, y=72..410)
    # =========================================================================
    parts.append(_rect(20, 72, 570, 338, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(38, 97, "A. Backward Gradient Error vs. IEEE-FP32 Oracle (↓)", size=12.2, weight=700, fill=t["ink"]))
    parts.append(_text(38, 114, "L ∈ {192, 256, 384, 512, 768} · 116 finite runs · dropout=False F+B (n=15 / engine)", size=8.4, fill=t["muted"]))

    # Compact legend strip
    lx = 38.0
    parts.append(_rect(lx, 126.5, 11, 8.0, t["base"], rx=2.0))
    parts.append(_text(lx + 15, 134.0, "BC2 v1.0.4 (stock BF16/TF32)", size=8.0, weight=600, fill=t["text"]))
    parts.append(_rect(lx + 178, 126.5, 11, 8.0, t["cuda_hi"], rx=2.0))
    parts.append(_text(lx + 193, 134.0, "TC2 v2.0.0 (IEEE-FP32 SM)", size=8.0, weight=700, fill=t["cuda_text"]))
    parts.append(_rect(lx + 345, 126.5, 11, 8.0, t["amber"], rx=2.0))
    parts.append(_text(lx + 360, 134.0, "TC2 TF32 Ablation (SM_TF32=1)", size=8.0, weight=600, fill=t["amber_text"]))

    # Grouped horizontal bars: Mean grad_rel_l2 and Max grad_rel_l2 (shared 0..45 scale)
    ax0, ax1 = 178.0, 480.0
    amax = 45.0
    asc = (ax1 - ax0) / amax
    axis_y = 314.0
    for tk in (0, 10, 20, 30, 40):
        gx = ax0 + tk * asc
        parts.append(_line(gx, axis_y - 3.5, gx, axis_y + 3.0, t["muted"], sw=0.9))
        parts.append(_text(gx, axis_y + 14.0, str(tk), size=7.9, fill=t["muted"], anchor="middle"))
    parts.append(_line(ax0, axis_y, ax1, axis_y, t["border"], sw=1.0))
    parts.append(_text((ax0 + ax1) / 2.0, axis_y + 27.0, "Relative L2 gradient error (grad_rel_l2, lower is closer to FP32)", size=7.8, fill=t["muted"], anchor="middle"))

    groups = [
        (
            156.0, "Mean grad_rel_l2", "n = 15 F+B",
            [
                ("BC2 v1.0.4",    4.545,  "4.55",  t["base"],    t["base_text"],  None),
                ("TC2 v2.0.0",    1.588,  "1.59",  t["cuda_hi"], t["cuda_text"],  "2.86× lower"),
                ("TC2 SM_TF32=1", 5.255,  "5.25",  t["amber"],   t["amber_text"], None),
            ],
        ),
        (
            238.0, "Max grad_rel_l2", "worst spike",
            [
                ("BC2 v1.0.4",    40.671, "40.67", t["base"],    t["base_text"],  None),
                ("TC2 v2.0.0",    4.913,  "4.91",  t["cuda_hi"], t["cuda_text"],  "8.28× lower"),
                ("TC2 SM_TF32=1", 32.547, "32.55", t["amber"],   t["amber_text"], None),
            ],
        ),
    ]

    for gy, gtitle, gsub, bars in groups:
        parts.append(_rect(32, gy - 2, 546, 70, t["card"], rx=6.5, stroke=t["border"], sw=0.85))
        parts.append(_text(44, gy + 28.0, gtitle, size=9.2, weight=700, fill=t["ink"]))
        parts.append(_text(44, gy + 41.0, gsub, size=7.6, fill=t["muted"]))
        for j, (label, val, val_s, col, tcol, pill_txt) in enumerate(bars):
            by = gy + 7.5 + j * 18.5
            parts.append(_rect(ax0, by, ax1 - ax0, 12.0, t["track"], rx=3.5))
            for tk in (10, 20, 30, 40):
                gx = ax0 + tk * asc
                parts.append(_line(gx, by, gx, by + 12.0, t["card"], sw=0.8, opacity=0.55))
            bw = max(4.0, (val / amax) * (ax1 - ax0))
            parts.append(_rect(ax0, by, bw, 12.0, col, rx=3.5))
            vx = ax0 + bw + 6.0
            parts.append(_text(vx, by + 9.3, val_s, size=8.4, weight=700 if col == t["cuda_hi"] else 600, fill=tcol))
            if pill_txt:
                parts.append(_pill(490.0, by - 2.0, 78.0, 16.0, pill_txt, t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"], size=7.4))
            else:
                lbl_tag = "stock" if "BC2" in label else "TF32"
                parts.append(_text(529.0, by + 9.0, lbl_tag, size=7.2, fill=t["muted"], anchor="middle"))

    # Bottom causal callout + Study #1B paired cross-scoring pill card
    parts.append(_text(
        38, 354.5,
        "L384 STE spike: BC2 |g| = 495.9 (cos −0.62)  vs.  TC2 |g| = 9.28 (cos +0.95; oracle |g| = 12.39)",
        size=7.7, weight=600, fill=t["muted"],
    ))
    parts.append(_rect(32, 364, 546, 36, t["pill_green_bg"], rx=7.5, stroke=t["pill_green_stroke"], sw=1.0))
    parts.append(_pill(40, 372, 114, 20.0, "Study #1B · n=138", t["card"], t["pill_green_stroke"], t["pill_green_text"], size=7.5))
    parts.append(_text(
        164, 380.0,
        "Paired cf-af2 vs. Stock JAX:  pLDDT r = 0.9993  ·  0.027–0.034 Å med Cα RMSD",
        size=8.2, weight=700, fill=t["pill_green_text"],
    ))
    parts.append(_text(
        164, 392.5,
        "276/276 folds (0 fallbacks) · 100% (138/138) filter concordance · ΔpLDDT = +0.0004",
        size=7.4, weight=500, fill=t["text"],
    ))

    # =========================================================================
    # PANEL B (Top-Right): Multi-Modality Head-to-Head Yield & Validation (x=610..1180, y=72..410)
    # =========================================================================
    parts.append(_rect(610, 72, 570, 338, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(628, 97, "B. Multi-Modality Head-to-Head Yield & Validation (↑)", size=12.2, weight=700, fill=t["ink"]))
    parts.append(_text(628, 114, "1,648 A/B trajectories across 5 campaigns & 4 modalities (--early-exit off)", size=8.4, fill=t["muted"]))

    # Legend strip
    parts.append(_rect(628, 126.5, 11, 8.0, t["cuda_hi"], rx=2.0))
    parts.append(_text(643, 134.0, "TurboCraft2 v2.0.0", size=8.0, weight=700, fill=t["cuda_text"]))
    parts.append(_rect(752, 126.5, 11, 8.0, t["base"], rx=2.0))
    parts.append(_text(767, 134.0, "BindCraft2 v1.0.4 (b972681)", size=8.0, weight=600, fill=t["text"]))
    parts.append(_text(1101, 134.0, "Mol-1 OK / Acc", size=7.6, weight=700, fill=t["muted"], anchor="middle"))

    bx0, bx1 = 768.0, 984.0
    bmax = 60.0
    bsc = (bx1 - bx0) / bmax
    bg_top, bg_bot = 148.0, 376.0
    for tk in (0, 15, 30, 45, 60):
        gx = bx0 + tk * bsc
        parts.append(_line(gx, bg_top, gx, bg_bot, t["grid"], sw=0.9))
        parts.append(_text(gx, bg_bot + 13.0, f"{tk}%", size=7.8, fill=t["muted"], anchor="middle"))

    campaigns = [
        ("PD-L1 Fixed 100aa",  "250/arm · acc (McNemar p=0.45)", 36.4, 32.8, "Mol-1 85% vs 83%",     "acc"),
        ("PD-L1 Varlen",       "250/arm · acc (Fisher p=0.92)",  28.0, 27.2, "Mol-1 86% vs 82%",     "acc"),
        ("VHH-PDL1 Canonical", "120/arm · acc (Fisher p=0.59)",  31.7, 35.8, "Mol-1 66% vs 60%",     "acc"),
        ("hIL2R 477aa†",       "100 vs 68 · 2-chain concave",    54.0, 29.4, "1 vs 0 · Mol-1 0.915", "hall"),
        ("β-Sheet 100aa",      "120/arm · non-helical (acc %)",  1.7,  0.0,  "2 vs 0 · Mol-1 0.90/0.89", "acc"),
    ]

    for i, (name, sub, tc_pct, bc_pct, pill_lbl, _kind) in enumerate(campaigns):
        ry = 152.0 + i * 44.5
        if i % 2 == 1:
            parts.append(_rect(620, ry - 2, 550, 40.5, t["row_alt"], rx=5.0, opacity=0.72 if theme == "light" else 0.85))
        parts.append(_text(bx0 - 10, ry + 14.5, name, size=9.0, weight=700, fill=t["ink"], anchor="end"))
        parts.append(_text(bx0 - 10, ry + 26.8, sub, size=7.1, fill=t["muted"], anchor="end"))

        # Top bar: TC2 v2.0.0
        parts.append(_rect(bx0, ry + 5.5, bx1 - bx0, 10.5, t["track"], rx=3.0))
        tw = max(3.5, (tc_pct / bmax) * (bx1 - bx0)) if tc_pct > 0 else 0.0
        if tw > 0:
            parts.append(_rect(bx0, ry + 5.5, tw, 10.5, t["cuda_hi"], rx=3.0))
        parts.append(_text(bx0 + tw + 5.0, ry + 14.0, f"{tc_pct:.1f}%", size=7.9, weight=700, fill=t["cuda_text"]))

        # Bottom bar: BC2 v1.0.4
        parts.append(_rect(bx0, ry + 19.5, bx1 - bx0, 10.5, t["track"], rx=3.0))
        bw = max(3.5, (bc_pct / bmax) * (bx1 - bx0)) if bc_pct > 0 else 0.0
        if bw > 0:
            parts.append(_rect(bx0, ry + 19.5, bw, 10.5, t["base"], rx=3.0))
        parts.append(_text(bx0 + bw + 5.0, ry + 28.0, f"{bc_pct:.1f}%", size=7.8, weight=600, fill=t["base_text"]))

        parts.append(_pill(1032.0, ry + 8.0, 134.0, 21.0, pill_lbl, t["pill_teal_bg"], t["pill_teal_stroke"], t["pill_teal_text"], size=7.3))

    parts.append(_text(
        628, 401.5,
        "†hIL2R bars show hallucination pass % (matched-68 McNemar p=0.020; accepted: 1/100 TC2 vs. 0/68 BC2). All other rows show accepted %.",
        size=7.1, fill=t["muted"],
    ))

    # =========================================================================
    # PANEL C (Bottom Full-Width): FP64 Covalent Stereochemistry Scorecard
    # =========================================================================
    parts.append(_rect(20, 426, 1160, 190, t["panel"], rx=10.0, stroke=t["border"], sw=1.0))
    parts.append(_text(38, 452, "C. Strict FP64 Covalent Stereochemistry & Stability Scorecard", size=12.2, weight=700, fill=t["ink"]))
    parts.append(_text(
        38, 469,
        "14,757 CIF audits (2,949,365 non-Gly residues) across all 5 A/B campaigns + VHH pilot  ·  Bondi heavy-atom clashes (≥0.40 Å) on unrelaxed coordinates",
        size=8.2, fill=t["muted"],
    ))

    # Prominent emerald callout pill right-aligned in Panel C header
    parts.append(_pill(
        694, 434, 468, 25.0,
        "0 D-Isomer Inversions  ·  0 Non-Finite Atoms  ·  0 Collapses in TC2 (vs. 2 in BC2)",
        t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"],
        size=8.8, weight=700,
    ))

    cards = [
        (
            "PD-L1 Fixed-100 Raw Traj",
            "n=250/arm · 0.00 aa skew · sym. LOWO",
            [
                ("C–N >12σ",   "4.60% vs 5.82%"),
                ("cis-nonPro", "5 vs 35 (0 vs 20 tgt)"),
                ("Collapses",  "0 vs 1 (60.4k clashes)"),
            ],
            "4/5 LOWO cleaner",
            t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"],
        ),
        (
            "hIL2R 477aa Raw Traj",
            "n=100 vs 68 · 2-chain concave target",
            [
                ("Binder Rama fav",     "93.2% vs 86.4%"),
                ("Binder C–N >12σ",     "13.4% vs 21.8%"),
                ("Inter-chain clashes", "45 vs 78 (med)"),
            ],
            "2-chain target",
            t["pill_teal_bg"], t["pill_teal_stroke"], t["pill_teal_text"],
        ),
        (
            "VHH-PDL1 Accepted",
            "n=38 vs 43 · canonical CDR grafting",
            [
                ("FW1 / FW4 / S–S", "100% retained"),
                ("Binder C–N MAE",  "0.037 vs 0.036 Å"),
                ("Rama fav / out",  "92.4/0.25 vs 92.1/0.46%"),
            ],
            "Exact parity",
            t["pill_slate_bg"], t["pill_slate_stroke"], t["pill_slate_text"],
        ),
        (
            "Orthogonal Mol-1 Co-Folds",
            "n=395 · all 5 A/B campaigns (cf-af3)",
            [
                ("Binder C–N >12σ", "0.00% (all 5 studies)"),
                ("cis-NP / tw ω",   "0 / 1 (VHH TC2)"),
                ("Mean C–N MAE",    "0.011–0.018 Å"),
            ],
            "0.00% >12σ",
            t["pill_green_bg"], t["pill_green_stroke"], t["pill_green_text"],
        ),
    ]

    cw = 270.0
    gap = 14.0
    cx_start = 38.0
    cy_card = 483.0
    ch = 117.0
    for i, (ctitle, csub, rows, badge, pbg, pst, pfg) in enumerate(cards):
        cx = cx_start + i * (cw + gap)
        parts.append(_rect(cx, cy_card, cw, ch, t["card"], rx=7.5, stroke=t["border"], sw=0.95))
        parts.append(_rect(cx, cy_card, cw, 4.0, t["cuda_hi"], rx=2.0))
        parts.append(_text(cx + 12, cy_card + 22.0, ctitle, size=9.4, weight=700, fill=t["ink"]))
        parts.append(_text(cx + 12, cy_card + 35.5, csub, size=7.3, fill=t["muted"]))
        pill_w = 88.0 if len(badge) > 14 else 72.0
        parts.append(_pill(cx + cw - pill_w - 10.0, cy_card + 11.0, pill_w, 17.0, badge, pbg, pst, pfg, size=6.6))
        parts.append(_line(cx + 12, cy_card + 44.5, cx + cw - 12, cy_card + 44.5, t["border"], sw=0.8))
        for r_i, (rk, rv) in enumerate(rows):
            ry_r = cy_card + 64.0 + r_i * 20.5
            parts.append(_text(cx + 12, ry_r, rk, size=8.0, weight=500, fill=t["muted"]))
            parts.append(_text(cx + cw - 12, ry_r, rv, size=8.2, weight=700, fill=t["ink"], anchor="end"))

    # Footer
    parts.append(_text(
        22, 631,
        "Sources: Study #1 (1×RTX PRO 6000), Campaign 0 PD-L1 Varlen (8×RTX 5090), Study #2 Fixed-100 & Study #3B VHH/β-Sheet (4×RTX 5090), Study #3A hIL2R 477 aa (4×RTX PRO 6000 WS).",
        size=7.4, fill=t["muted"],
    ))
    parts.append(_text(
        22, 643,
        "TC2 v2.0.0 runs exact 16-bit AriaxFormers (BC2_CUDA_FP8=0, IEEE-FP32 SM) vs. pristine BindCraft2 v1.0.4 (b972681). Regenerate: python -m benchmarks.plot_fidelity_v200 --out-dir docs/.assets",
        size=7.3, fill=t["muted"],
    ))

    return _wrap_svg(W, H, t["bg"], parts)


def generate_fidelity_plots(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for theme in ("light", "dark"):
        fname = f"turbocraft2_fidelity_quality_{theme}.svg"
        svg = render_fidelity_quality_svg(theme)
        assert "NaN" not in svg and "Infinity" not in svg, f"Non-finite token in {fname}"
        dest = out_dir / fname
        dest.write_text(svg, encoding="utf-8")
        written[fname] = dest
    return written


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate TurboCraft2 v2.0.0 fidelity & quality light/dark SVGs"
    )
    ap.add_argument("--out-dir", type=Path, default=Path("docs/.assets"))
    args = ap.parse_args()
    written = generate_fidelity_plots(args.out_dir)
    for name, path in sorted(written.items()):
        print(f"wrote {name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
