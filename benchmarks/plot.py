#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Deterministic pure-Python SVG & Markdown report generator from TurboCraft2 Epoch Ledgers.

Generates light & dark publication-grade SVGs directly from
`benchmarks/ledger/epochs/<epoch_id>/<version>/<hardware_sku>.json`:
  - turbocraft2_hero_{light,dark}.svg           (3-panel README hero: real-world campaign, cold progression, real VRAM)
  - turbocraft2_cold_warm_pareto_{light,dark}.svg (2D Cold vs Warm speedup progress map per scenario)
  - turbocraft2_cold_breakdown_{light,dark}.svg (Measured external wall-clock breakdown, cold + warm-cache apples-to-apples)
  - turbocraft2_cuda_scaling_{light,dark}.svg   (Tier 1 warm step & cold 3-recycle compile scaling across 179 / 457 / 617 aa)
  - turbocraft2_capacity_{light,dark}.svg       (Tier 3 forced-unchunked memory & OOM frontier across 80-96 GB and 48 GB GPUs)
  - turbocraft2_antibody_{light,dark}.svg       (Supplemental paired VHH & scFv antibody campaigns on RTX PRO 6000)
  - turbocraft2_apple_silicon_{light,dark}.svg  (Apple Silicon Metal companion panel vs matching portable Metal fk=off)

Usage:
  python -m benchmarks.plot --ledger-dir benchmarks/ledger --out-dir docs/.assets --emit-markdown
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

from benchmarks.ledger import load_epoch_ledger
from benchmarks.spec import CUDA13_EPOCH_ID, METAL_EPOCH_ID, UPSTREAM_PARENT_VERSION

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "border": "#e2e8f0",
        "grid": "#e2e8f0",
        "axis": "#cbd5e1",
        "title": "#0f172a",
        "text": "#334155",
        "muted": "#64748b",
        "parent": "#94a3b8",
        "parent_text": "#475569",
        "teal_0": "#0d9488",
        "teal_1": "#14b8a6",
        "teal_text": "#0f766e",
        "pill_bg": "#ecfdf5",
        "pill_border": "#6ee7b7",
        "pill_text": "#047857",
        "oom_bg": "#fef2f2",
        "oom_stroke": "#dc2626",
        "oom_text": "#b91c1c",
        "unlock_fill": "#ccfbf1",
    },
    "dark": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "border": "#30363d",
        "grid": "#21262d",
        "axis": "#484f58",
        "title": "#f0f6fc",
        "text": "#c9d1d9",
        "muted": "#8b949e",
        "parent": "#6e7681",
        "parent_text": "#8b949e",
        "teal_0": "#14b8a6",
        "teal_1": "#2dd4bf",
        "teal_text": "#5eead4",
        "pill_bg": "#064e3b",
        "pill_border": "#10b981",
        "pill_text": "#6ee7b7",
        "oom_bg": "#450a0a",
        "oom_stroke": "#f87171",
        "oom_text": "#fca5a5",
        "unlock_fill": "#134e4a",
    },
}

SKU_META: dict[str, dict[str, Any]] = {
    "rtx_pro_6000": {"label": "RTX PRO 6000", "sub": "SM 12.0 · 96 GB", "color": "#0d9488", "order": 1, "fallback_gib": 95.59},
    "h100": {"label": "H100 80GB", "sub": "SM 9.0 · HBM3", "color": "#0284c7", "order": 2, "fallback_gib": 79.65},
    "a100": {"label": "A100 80GB", "sub": "SM 8.0 · SXM4", "color": "#7c3aed", "order": 3, "fallback_gib": 80.0},
    "l40s": {"label": "L40S 48GB", "sub": "SM 8.9 · 48 GB", "color": "#d97706", "order": 4, "fallback_gib": 44.99},
    "l40": {"label": "L40 48GB", "sub": "SM 8.9 · 48 GB", "color": "#d97706", "order": 4, "fallback_gib": 44.99},
    "apple": {"label": "Apple M5 Max", "sub": "Metal NAX · 128 GB", "color": "#e11d48", "order": 5, "fallback_gib": 128.0},
}


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _sku_info(sku: str, rec: dict[str, Any] | None = None) -> dict[str, Any]:
    s = sku.lower()
    out = {"label": sku, "sub": "", "color": "#0d9488", "order": 99, "ceiling_gib": 80.0}
    for prefix, meta in SKU_META.items():
        if prefix in s:
            out = {
                "label": meta["label"],
                "sub": meta["sub"],
                "color": meta["color"],
                "order": meta["order"],
                "ceiling_gib": meta["fallback_gib"],
            }
            if "pcie" in s and prefix == "h100":
                out["sub"] = "SM 9.0 · PCIe"
            elif "sxm5" in s and prefix == "h100":
                out["sub"] = "SM 9.0 · SXM5"
            elif "pcie" in s and prefix == "a100":
                out["sub"] = "SM 8.0 · PCIe"
            break
    # Prefer actual measured device GiB from telemetry over nominal marketing capacity
    if rec:
        telem = rec.get("telemetry") or {}
        mib = _finite(telem.get("gpu_memory_total_mib"))
        if mib and mib > 0:
            out["ceiling_gib"] = round(mib / 1024.0, 2)
    return out


def _version_sort_key(ver: str) -> tuple[int, tuple[int, ...], str]:
    if ver == UPSTREAM_PARENT_VERSION or ver.endswith("_fk_off"):
        return (0, (0,), ver)
    clean = ver.lstrip("v")
    nums: list[int] = []
    for part in clean.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    return (1, tuple(nums), ver)


def _sorted_versions(data: dict[str, Any]) -> list[str]:
    return sorted(data.keys(), key=_version_sort_key)


def _sorted_skus(data: dict[str, dict[str, Any]]) -> list[str]:
    skus: set[str] = set()
    for by_sku in data.values():
        skus.update(by_sku.keys())
    return sorted(skus, key=lambda s: (_sku_info(s)["order"], s))


def _finite_pos(val: Any) -> float | None:
    f = _finite(val)
    return f if (f is not None and f > 0.0) else None


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 11.5,
    weight: str = "400",
    fill: str = "#0f172a",
    anchor: str = "start",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}">'
        f"{_esc(content)}</text>"
    )


def _pill(x: float, y: float, w: float, h: float, label: str, th: dict[str, str]) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" '
        f'fill="{th["pill_bg"]}" stroke="{th["pill_border"]}" stroke-width="1"/>'
        + _text(x + w / 2, y + h * 0.69, label, size=11, weight="700", fill=th["pill_text"], anchor="middle")
    )


def _svg_wrap(w: int, h: int, aria: str, body: str, th: dict[str, str]) -> str:
    defs = (
        f'<defs>'
        f'<linearGradient id="tc2GradH" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{th["teal_0"]}"/><stop offset="100%" stop-color="{th["teal_1"]}"/>'
        f'</linearGradient>'
        f'<marker id="arrowHead" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1 L 7 4 L 0 7 z" fill="context-stroke"/>'
        f'</marker>'
        f'</defs>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{_esc(aria)}">\n'
        f'{defs}\n'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="{th["bg"]}"/>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def _all_paired(data: dict[str, dict[str, Any]], latest: str) -> bool:
    latest_by_sku = data.get(latest, {})
    seen_any = False
    for rec in latest_by_sku.values():
        pv = rec.get("pairing_verification") or {}
        for info in pv.values():
            seen_any = True
            if not info.get("paired"):
                return False
    return seen_any


def _il2r_vram_summary(
    parent_by_sku: dict[str, Any],
    latest_by_sku: dict[str, Any],
    skus: list[str],
) -> tuple[float, float, float, float] | None:
    """Return (min_drop_pct, max_drop_pct, med_parent_gib, med_latest_gib) for IL-2R NVML peak VRAM."""
    drops: list[float] = []
    p_vals: list[float] = []
    l_vals: list[float] = []
    for sku in skus:
        pc = (parent_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}
        lc = (latest_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}
        pv = _finite_pos(pc.get("nvml_peak_vram_gib")) if pc.get("ok") else None
        lv = _finite_pos(lc.get("nvml_peak_vram_gib")) if lc.get("ok") else None
        if pv and lv and lv < pv:
            drops.append((1.0 - lv / pv) * 100.0)
            p_vals.append(pv)
            l_vals.append(lv)
    if not drops:
        return None
    p_vals.sort()
    l_vals.sort()
    mid = len(p_vals) // 2
    return (min(drops), max(drops), p_vals[mid], l_vals[mid])


def _capacity_frontier_summary(
    parent_by_sku: dict[str, Any],
    latest_by_sku: dict[str, Any],
    skus: list[str],
) -> str | None:
    """Summarize Tier 3 unchunked OOM frontier unlocks across high-VRAM (80-96GB) and 48GB GPUs."""
    hi_p: list[int] = []
    hi_l: list[int] = []
    mid_p: list[int] = []
    mid_l: list[int] = []
    for sku in skus:
        p_n = (parent_by_sku.get(sku, {}).get("tiers", {}).get("capacity") or {}).get("max_unchunked_tested_ok")
        l_n = (latest_by_sku.get(sku, {}).get("tiers", {}).get("capacity") or {}).get("max_unchunked_tested_ok")
        if not (isinstance(p_n, int) and isinstance(l_n, int) and l_n > p_n):
            continue
        ceil_gib = float(_sku_info(sku, latest_by_sku.get(sku))["ceiling_gib"])
        if ceil_gib >= 70.0:
            hi_p.append(p_n)
            hi_l.append(l_n)
        else:
            mid_p.append(p_n)
            mid_l.append(l_n)
    chunks: list[str] = []
    if hi_p and hi_l:
        chunks.append(f"{min(hi_p)}→{max(hi_l):,} aa (80–96G)")
    if mid_p and mid_l:
        chunks.append(f"{min(mid_p)}→{max(mid_l):,} aa (48G)")
    return ("Unchunked OOM Frontier: " + " · ".join(chunks)) if chunks else None


def render_hero_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Render 3-panel README Hero SVG strictly from verified ledger metrics."""
    th = THEMES[theme]
    W, H = 1200, 504
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    latest_by_sku = data.get(latest, {})
    has_v100 = "v1.0.0" in data and latest != "v1.0.0"
    v100_col = "#0284c7"

    subtitle = (
        "CUDA 13 Epoch-1 ledger · verified 1:1 paired 140-round campaigns, zero early exits"
        if _all_paired(data, latest)
        else "CUDA 13 Epoch-1 ledger · 140-round campaigns (see benchmarks/ledger/ for per-run provenance)"
    )

    parts: list[str] = []
    parts.append(_text(24, 34, f"TurboCraft2 ({latest}) vs. Upstream BindCraft2 ({UPSTREAM_PARENT_VERSION})", size=19, weight="700", fill=th["title"]))
    parts.append(_text(24, 54, subtitle, size=12, fill=th["muted"]))

    # Top legend matching all 3 panels cleanly
    if has_v100:
        parts.append(f'<rect x="744" y="22" width="12" height="12" rx="2.5" fill="{th["parent"]}"/>')
        parts.append(_text(762, 32, f"Upstream ({UPSTREAM_PARENT_VERSION})", size=11.5, weight="500", fill=th["text"]))
        parts.append(f'<rect x="890" y="22" width="12" height="12" rx="2.5" fill="{v100_col}"/>')
        parts.append(_text(908, 32, "TurboCraft2 (v1.0.0)", size=11.5, weight="500", fill=th["text"]))
        parts.append('<rect x="1038" y="22" width="12" height="12" rx="2.5" fill="url(#tc2GradH)"/>')
        parts.append(_text(1056, 32, f"TurboCraft2 ({latest})", size=11.5, weight="600", fill=th["title"]))
    else:
        parts.append(f'<rect x="890" y="22" width="12" height="12" rx="2.5" fill="{th["parent"]}"/>')
        parts.append(_text(908, 32, f"Upstream ({UPSTREAM_PARENT_VERSION})", size=11.5, weight="500", fill=th["text"]))
        parts.append('<rect x="1038" y="22" width="12" height="12" rx="2.5" fill="url(#tc2GradH)"/>')
        parts.append(_text(1056, 32, f"TurboCraft2 ({latest})", size=11.5, weight="600", fill=th["title"]))

    # --- Panel A: Real-World Variable-Length Campaign Throughput (PD-L1 [60-100], 4 trajs, 140 rounds) ---
    px, py, pw, ph = 20, 72, 412, 404
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(px + 16, py + 24, "A. Real-World Campaign Speedup", size=14, weight="700", fill=th["title"]))
    parts.append(_text(px + 16, py + 41, "Variable-length PD-L1 [60–100 aa], 4 trajs · 140 rounds", size=10.8, fill=th["muted"]))

    rows_a: list[tuple[str, float, float, float | None, float, float]] = []
    for sku in skus:
        p_camp = (parent_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_varlen") or {}
        l_camp = (latest_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_varlen") or {}
        v100_camp = (data.get("v1.0.0", {}).get(sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_varlen") or {}
        p_wall = _finite_pos(p_camp.get("process_wall_s")) if p_camp.get("ok") else None
        l_wall = _finite_pos(l_camp.get("process_wall_s")) if l_camp.get("ok") else None
        v100_wall = _finite_pos(v100_camp.get("process_wall_s")) if v100_camp.get("ok") else None
        if p_wall and l_wall:
            n_p = int(p_camp.get("completed_trajs") or 4)
            n_l = int(l_camp.get("completed_trajs") or 4)
            n_0 = int(v100_camp.get("completed_trajs") or 4)
            p_hr = n_p * 3600.0 / p_wall
            l_hr = n_l * 3600.0 / l_wall
            v100_hr = (n_0 * 3600.0 / v100_wall) if v100_wall else None
            rows_a.append((sku, p_hr, l_hr, v100_hr, p_wall, l_wall))

    if rows_a:
        max_hr = max(max(p, l) for _, p, l, _, _, _ in rows_a)
        axis_max = max(20.0, math.ceil((max_hr * 1.58) / 20.0) * 20.0)
        x0, x1 = px + 106, px + pw - 72
        y_top, y_bot = py + 62, py + ph - 46
        for i in range(5):
            val = axis_max * i / 4.0
            gx = x0 + (x1 - x0) * (val / axis_max)
            parts.append(f'<line x1="{gx:.1f}" y1="{y_top}" x2="{gx:.1f}" y2="{y_bot}" stroke="{th["axis"] if i == 0 else th["grid"]}" stroke-width="1"/>')
            parts.append(_text(gx, y_bot + 16, f"{val:.0f}", size=10, fill=th["muted"], anchor="middle"))
        parts.append(_text((x0 + x1) / 2, y_bot + 33, "End-to-End Traj / Hour (cold + warm · notch = v1.0.0)", size=9.5, weight="500", fill=th["muted"], anchor="middle"))

        row_h = (y_bot - y_top) / max(1, len(rows_a))
        for idx, (sku, p_hr, l_hr, v100_hr, p_wall, l_wall) in enumerate(rows_a):
            cy = y_top + idx * row_h + row_h * 0.5
            meta = _sku_info(sku, latest_by_sku.get(sku))
            parts.append(_text(x0 - 8, cy - 4, meta["label"], size=11.3, weight="700", fill=th["title"], anchor="end"))
            if meta["sub"]:
                parts.append(_text(x0 - 8, cy + 10, meta["sub"], size=9.3, fill=th["muted"], anchor="end"))
            bw_p = (x1 - x0) * (p_hr / axis_max)
            bw_l = (x1 - x0) * (l_hr / axis_max)
            parts.append(f'<rect x="{x0:.1f}" y="{cy - 17:.1f}" width="{bw_p:.1f}" height="14" rx="3" fill="{th["parent"]}"/>')
            parts.append(_text(x0 + bw_p + 5, cy - 6.5, f"{p_hr:.1f}/hr · {p_wall:.0f}s", size=9.6, fill=th["parent_text"]))
            parts.append(f'<rect x="{x0:.1f}" y="{cy + 1:.1f}" width="{bw_l:.1f}" height="17" rx="3.5" fill="url(#tc2GradH)"/>')
            if v100_hr and latest != "v1.0.0":
                vx = x0 + (x1 - x0) * (v100_hr / axis_max)
                parts.append(f'<line x1="{vx:.1f}" y1="{cy:.1f}" x2="{vx:.1f}" y2="{cy + 19:.1f}" stroke="{th["bg"]}" stroke-width="1.8" stroke-dasharray="2,2"/>')
            parts.append(_text(x0 + bw_l + 5, cy + 13.5, f"{l_hr:.1f}/hr · {l_wall:.0f}s", size=10.0, weight="700", fill=th["teal_text"]))
            parts.append(_pill(px + pw - 62, cy - 11, 52, 22, f"{l_hr / p_hr:.2f}×", th))
    else:
        parts.append(_text(px + pw / 2, py + ph / 2, "Pending PD-L1 variable-length campaign ledger data", size=11.5, fill=th["muted"], anchor="middle"))

    # --- Panel B: Strictly Apples-to-Apples Cold Release Progression (b972681 -> v1.0.0 -> v1.0.1) ---
    bx, by, bw, bh = 444, 72, 358, 404
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(bx + 16, by + 24, "B. Release Progression (Cold)", size=14, weight="700", fill=th["title"]))
    parts.append(_text(bx + 16, by + 41, "Solid: Varlen 4t wall · Dashed: Cold TTFD (empty cache)", size=10.2, fill=th["muted"]))

    gx0, gx1 = bx + 48, bx + bw - 82
    gy_top, gy_bot = by + 66, by + bh - 56

    series_b: dict[str, list[tuple[int, float | None, float | None]]] = {}
    all_sp: list[float] = [1.0]
    latest_var_sps: list[float] = []
    latest_ttfd_sps: list[float] = []
    for sku in skus:
        p_var = (parent_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_varlen") or {}
        p_fix = (parent_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_fixed") or {}
        p_vw = _finite_pos(p_var.get("process_wall_s")) if p_var.get("ok") else None
        p_tt = _finite_pos(p_fix.get("ttfd_s")) if p_fix.get("ok") else None
        if not p_vw and not p_tt:
            continue
        pts: list[tuple[int, float | None, float | None]] = []
        for vi, ver in enumerate(versions):
            v_var = (data.get(ver, {}).get(sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_varlen") or {}
            v_fix = (data.get(ver, {}).get(sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_fixed") or {}
            vv = _finite_pos(v_var.get("process_wall_s")) if v_var.get("ok") else None
            vt = _finite_pos(v_fix.get("ttfd_s")) if v_fix.get("ok") else None
            sp_var = (p_vw / vv) if (p_vw and vv) else None
            sp_ttfd = (p_tt / vt) if (p_tt and vt) else None
            if sp_var or sp_ttfd:
                pts.append((vi, sp_var, sp_ttfd))
                if sp_var:
                    all_sp.append(sp_var)
                    if ver == latest:
                        latest_var_sps.append(sp_var)
                if sp_ttfd:
                    all_sp.append(sp_ttfd)
                    if ver == latest:
                        latest_ttfd_sps.append(sp_ttfd)
        if pts:
            series_b[sku] = pts

    y_min_b = min(0.85, math.floor(min(all_sp) * 4.0) / 4.0 - 0.1)
    y_max_b = max(2.2, math.ceil(max(all_sp) * 2.0) / 2.0 + 0.2)

    def _yb(v: float) -> float:
        return gy_bot - (gy_bot - gy_top) * ((v - y_min_b) / max(0.1, y_max_b - y_min_b))

    def _xb(vi: int) -> float:
        if len(versions) <= 1:
            return (gx0 + gx1) / 2
        return gx0 + (gx1 - gx0) * (vi / (len(versions) - 1))

    step_y = 0.5 if (y_max_b - y_min_b) <= 3.0 else 1.0
    yv = math.ceil(y_min_b / step_y) * step_y
    while yv <= y_max_b + 1e-6:
        yy = _yb(yv)
        is_base = abs(yv - 1.0) < 1e-6
        dash = ' stroke-dasharray="4,3"' if is_base else ""
        parts.append(f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="{th["axis"] if is_base else th["grid"]}" stroke-width="{1.3 if is_base else 1}"{dash}/>')
        parts.append(_text(gx0 - 7, yy + 3.5, f"{yv:.1f}×", size=9.8, fill=th["muted"], anchor="end"))
        yv += step_y

    for vi, ver in enumerate(versions):
        xx = _xb(vi)
        is_lat = ver == latest
        parts.append(f'<line x1="{xx:.1f}" y1="{gy_top}" x2="{xx:.1f}" y2="{gy_bot}" stroke="{th["grid"]}" stroke-width="0.8"/>')
        parts.append(
            _text(
                xx,
                gy_bot + 16,
                ver,
                size=10.3,
                weight="700" if is_lat else "500",
                fill=th["title"] if is_lat else th["muted"],
                anchor="middle",
            )
        )

    for sku, pts in series_b.items():
        col = _sku_info(sku)["color"]
        for i in range(len(pts) - 1):
            vi1, w1, c1 = pts[i]
            vi2, w2, c2 = pts[i + 1]
            if vi2 == vi1 + 1:
                if w1 and w2:
                    parts.append(f'<line x1="{_xb(vi1):.1f}" y1="{_yb(w1):.1f}" x2="{_xb(vi2):.1f}" y2="{_yb(w2):.1f}" stroke="{col}" stroke-width="2.3"/>')
                if c1 and c2:
                    parts.append(f'<line x1="{_xb(vi1):.1f}" y1="{_yb(c1):.1f}" x2="{_xb(vi2):.1f}" y2="{_yb(c2):.1f}" stroke="{col}" stroke-width="1.8" stroke-dasharray="4,3" opacity="0.88"/>')
        for vi, wv, cv in pts:
            xx = _xb(vi)
            if wv:
                parts.append(f'<circle cx="{xx:.1f}" cy="{_yb(wv):.1f}" r="4.2" fill="{col}" stroke="{th["panel"]}" stroke-width="1.2"/>')
            if cv:
                cy = _yb(cv)
                parts.append(f'<rect x="{xx - 3.6:.1f}" y="{cy - 3.6:.1f}" width="7.2" height="7.2" fill="{th["panel"]}" stroke="{col}" stroke-width="1.9"/>')

    # Crisp right-margin range annotations for the two cold-to-cold endpoint clusters
    if latest_ttfd_sps:
        t_mid = _yb((min(latest_ttfd_sps) + max(latest_ttfd_sps)) / 2.0)
        t_rng = f"{min(latest_ttfd_sps):.2f}–{max(latest_ttfd_sps):.2f}×" if abs(max(latest_ttfd_sps) - min(latest_ttfd_sps)) >= 0.015 else f"{max(latest_ttfd_sps):.2f}×"
        ty_lbl = max(gy_top + 12.0, min(gy_bot - 38.0, t_mid - 4.0))
        parts.append(_text(gx1 + 10, ty_lbl, "Cold TTFD", size=9.2, weight="700", fill=th["title"]))
        parts.append(_text(gx1 + 10, ty_lbl + 12.5, t_rng, size=9.6, weight="700", fill=th["teal_text"]))
    else:
        ty_lbl = gy_top + 12.0

    if latest_var_sps:
        v_mid = _yb((min(latest_var_sps) + max(latest_var_sps)) / 2.0)
        v_rng = f"{min(latest_var_sps):.2f}–{max(latest_var_sps):.2f}×" if abs(max(latest_var_sps) - min(latest_var_sps)) >= 0.015 else f"{max(latest_var_sps):.2f}×"
        vy_lbl = max(ty_lbl + 32.0 if latest_ttfd_sps else gy_top + 12.0, min(gy_bot - 14.0, v_mid))
        parts.append(_text(gx1 + 10, vy_lbl, "Varlen 4t", size=9.2, weight="700", fill=th["title"]))
        parts.append(_text(gx1 + 10, vy_lbl + 12.5, v_rng, size=9.6, weight="700", fill=th["teal_text"]))

    lx = bx + 16
    for sku in list(series_b.keys())[:4]:
        meta = _sku_info(sku)
        parts.append(f'<circle cx="{lx + 4:.1f}" cy="{by + bh - 16:.1f}" r="3.5" fill="{meta["color"]}"/>')
        lbl = meta["label"].split()[0] if "RTX" not in meta["label"] else "RTX 6000"
        parts.append(_text(lx + 11, by + bh - 12.5, lbl, size=9.6, weight="600", fill=th["text"]))
        lx += 85

    # --- Panel C: Real Campaign Peak VRAM (nvidia-smi GiB across b972681 -> v1.0.0 -> v1.0.1) ---
    cx, cy_p, cw, ch = 814, 72, 366, 404
    parts.append(f'<rect x="{cx}" y="{cy_p}" width="{cw}" height="{ch}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(cx + 16, cy_p + 24, "C. Real Campaign Peak VRAM", size=14, weight="700", fill=th["title"]))

    # Prefer RTX PRO 6000 (has all 3 campaigns including auto-workers), else first SKU with paired IL-2R NVML
    vram_cases = [
        ("pdl1_fixed", "PD-L1 (179 aa)", "1 worker"),
        ("il2r_medium", "IL-2R (457 aa)", "1 worker"),
        ("pdl1_auto_workers", "PD-L1 (179 aa)", "BC2 default (6w→1w)"),
    ]
    vram_sku = next(
        (
            s for s in skus
            if "rtx_pro_6000" in s.lower()
            and _finite_pos(((parent_by_sku.get(s, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
            and _finite_pos(((latest_by_sku.get(s, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
        ),
        None,
    )
    if vram_sku is None:
        vram_sku = next(
            (
                s for s in skus
                if _finite_pos(((parent_by_sku.get(s, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
                and _finite_pos(((latest_by_sku.get(s, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
            ),
            None,
        )

    vram_sku_lbl = _sku_info(vram_sku)["label"] if vram_sku else "Reference GPU"
    parts.append(_text(cx + 16, cy_p + 41, f"Real nvidia-smi peak (GiB) · {vram_sku_lbl}", size=10.6, fill=th["muted"]))

    groups_c: list[tuple[str, str, list[tuple[str, float, str]]]] = []
    if vram_sku:
        arm_specs: list[tuple[str, str]] = [(UPSTREAM_PARENT_VERSION, th["parent"])]
        if has_v100 and vram_sku in data.get("v1.0.0", {}):
            arm_specs.append(("v1.0.0", v100_col))
        arm_specs.append((latest, "url(#tc2GradH)"))
        for ckey, clbl, csub in vram_cases:
            bars_g: list[tuple[str, float, str]] = []
            w_parent: int | None = None
            w_latest: int | None = None
            for ver, col in arm_specs:
                crow = (data.get(ver, {}).get(vram_sku, {}).get("tiers", {}).get("campaign") or {}).get(ckey) or {}
                vv = _finite_pos(crow.get("nvml_peak_vram_gib")) if crow.get("ok") else None
                if vv is not None:
                    bars_g.append((ver, vv, col))
                    ew = crow.get("effective_workers")
                    if isinstance(ew, int) and ew > 0:
                        if ver == UPSTREAM_PARENT_VERSION:
                            w_parent = ew
                        elif ver == latest:
                            w_latest = ew
            if len(bars_g) >= 2:
                sub_lbl = f"BC2 default ({w_parent}w→{w_latest}w)" if (ckey == "pdl1_auto_workers" and w_parent and w_latest) else csub
                groups_c.append((clbl, sub_lbl, bars_g))

    cap_summary = _capacity_frontier_summary(parent_by_sku, latest_by_sku, skus)
    if groups_c:
        fx0, fx1 = cx + 50, cx + cw - 14
        fy_top = cy_p + 62
        fy_bot = cy_p + ch - (84 if cap_summary else 56)

        max_g = max(v for _, _, bg in groups_c for _, v, _ in bg)
        y_vmax = max(28.0, math.ceil((max_g * 1.07) / 10.0) * 10.0)

        def _yv(g: float) -> float:
            return fy_bot - (fy_bot - fy_top) * (g / max(1.0, y_vmax))

        for gi in range(0, int(y_vmax) + 1, 10):
            yy = _yv(float(gi))
            parts.append(f'<line x1="{fx0}" y1="{yy:.1f}" x2="{fx1}" y2="{yy:.1f}" stroke="{th["axis"] if gi == 0 else th["grid"]}" stroke-width="0.9"/>')
            parts.append(_text(fx0 - 6, yy + 3.5, f"{gi}", size=9.5, fill=th["muted"], anchor="end"))
        parts.append(_text(cx + 10, (fy_top + fy_bot) / 2, "GiB", size=9.8, weight="600", fill=th["muted"]))

        # Red dashed 24 GB workstation/cloud GPU reference threshold
        if y_vmax >= 26.0:
            y24 = _yv(24.0)
            parts.append(f'<line x1="{fx0}" y1="{y24:.1f}" x2="{fx1}" y2="{y24:.1f}" stroke="{th["oom_stroke"]}" stroke-width="1.3" stroke-dasharray="4,3"/>')
            parts.append(_text(fx0 + 4, y24 - 5.0, "24 GB GPU limit", size=8.8, weight="700", fill=th["oom_text"]))

        gw = (fx1 - fx0) / len(groups_c)
        for gi, (glbl, gsub, bars_g) in enumerate(groups_c):
            gc = fx0 + (gi + 0.5) * gw
            nb = len(bars_g)
            bw_bar = min(22.0, (gw - 22.0) / max(1, nb))
            gap_b = 3.0
            tot_w = nb * bw_bar + (nb - 1) * gap_b
            bx_start = gc - tot_w / 2.0
            for bi, (ver, vv, col) in enumerate(bars_g):
                bx_b = bx_start + bi * (bw_bar + gap_b)
                by_b = _yv(vv)
                parts.append(f'<rect x="{bx_b:.1f}" y="{by_b:.1f}" width="{bw_bar:.1f}" height="{fy_bot - by_b:.1f}" rx="3" fill="{col}"/>')
                txt_col = th["teal_text"] if ver == latest else (v100_col if ver == "v1.0.0" else th["parent_text"])
                parts.append(_text(bx_b + bw_bar / 2.0, by_b - 4.0, f"{vv:.1f}", size=8.0, weight="700" if ver == latest else "600", fill=txt_col, anchor="middle"))
            parts.append(_text(gc, fy_bot + 13.5, glbl, size=9.4, weight="700", fill=th["title"], anchor="middle"))
            parts.append(_text(gc, fy_bot + 24.5, gsub, size=8.1, weight="500", fill=th["muted"], anchor="middle"))
            p_val, l_val = bars_g[0][1], bars_g[-1][1]
            if p_val > 0 and l_val < p_val:
                drop_pct = (1.0 - l_val / p_val) * 100.0
                ratio_txt = f"-{drop_pct:.0f}% ({p_val / l_val:.1f}×)" if (p_val / l_val) >= 3.0 else f"-{drop_pct:.0f}% VRAM"
                parts.append(_text(gc, fy_bot + 36.5, ratio_txt, size=9.0, weight="700", fill=th["teal_text"], anchor="middle"))

        if cap_summary:
            sy_strip = cy_p + ch - 31
            parts.append(f'<rect x="{cx + 10}" y="{sy_strip}" width="{cw - 20}" height="22" rx="5" fill="{th["pill_bg"]}" stroke="{th["pill_border"]}" stroke-width="0.9"/>')
            parts.append(_text(cx + cw / 2, sy_strip + 14.5, cap_summary, size=8.6, weight="700", fill=th["pill_text"], anchor="middle"))
    else:
        parts.append(_text(cx + cw / 2, cy_p + ch / 2, "Pending paired campaign VRAM ledger data", size=11.5, fill=th["muted"], anchor="middle"))

    parts.append(_text(24, H - 10, "TurboCraft2 Epoch Ledger · auto-generated by benchmarks/plot.py · raw JSON provenance in benchmarks/ledger/", size=10, fill=th["muted"]))
    return _svg_wrap(W, H, "TurboCraft2 real-world campaign speedup, cold release progression, and real campaign peak VRAM", "\n".join(parts), th)


def render_cold_warm_pareto_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 2: 2D (Cold Speedup x, Warm Speedup x) directed-arrow progress map faceted by scenario."""
    th = THEMES[theme]
    W, H = 1140, 444
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    latest_by_sku = data.get(latest, {})

    vram_info = _il2r_vram_summary(parent_by_sku, latest_by_sku, skus)
    il2r_sub = (
        f"-{vram_info[0]:.0f}% to -{vram_info[1]:.0f}% real VRAM ({vram_info[2]:.0f} → {vram_info[3]:.0f} GiB)"
        if vram_info
        else "457 aa medium complex · 140 rounds"
    )
    scenarios = [
        ("pdl1_varlen", "PD-L1 Varlen ([60,100], 4 trajs)", "Default variable-length workflow · 140 rounds", "process_wall_s"),
        ("pdl1_fixed", "PD-L1 Small Fixed (179 aa, sc=10)", "Cold TTFD vs. warm steady-state", "ttfd_s"),
        ("il2r_medium", "IL-2R Medium Fixed (457 aa)", il2r_sub, "ttfd_s"),
    ]

    parts: list[str] = []
    parts.append(_text(24, 34, "Cold vs. Warm Speedup Trajectory Across Releases", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Each dot is a version (b972681 = 1.00× origin -> v1.0.0 -> v1.0.1 -> ...); arrows break on missing versions", size=11.5, fill=th["muted"]))

    pw, ph = 352, 330
    for s_idx, (scen_key, scen_title, scen_sub, cold_metric) in enumerate(scenarios):
        px = 20 + s_idx * (pw + 22)
        py = 68
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
        parts.append(_text(px + 14, py + 23, scen_title, size=12.5, weight="700", fill=th["title"]))
        parts.append(_text(px + 14, py + 38, scen_sub, size=10.0, fill=th["teal_text"] if scen_key == "il2r_medium" and vram_info else th["muted"]))

        gx0, gx1 = px + 48, px + pw - 20
        gy_top, gy_bot = py + 52, py + ph - 44

        pts_by_sku: dict[str, list[tuple[int, str, float, float]]] = {}
        xs_all, ys_all = [1.0], [1.0]
        for sku in skus:
            p_row = (parent_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get(scen_key) or {}
            if not p_row.get("ok"):
                continue
            p_cold = _finite_pos(p_row.get(cold_metric))
            p_warm = _finite_pos(p_row.get("t_warm_s"))
            if not p_cold or not p_warm:
                continue
            pts: list[tuple[int, str, float, float]] = []
            for vi, ver in enumerate(versions):
                v_row = (data.get(ver, {}).get(sku, {}).get("tiers", {}).get("campaign") or {}).get(scen_key) or {}
                if not v_row.get("ok"):
                    continue
                vc = _finite_pos(v_row.get(cold_metric))
                vw = _finite_pos(v_row.get("t_warm_s"))
                if vc and vw:
                    sx, sy = p_cold / vc, p_warm / vw
                    pts.append((vi, ver, sx, sy))
                    xs_all.append(sx)
                    ys_all.append(sy)
            if pts:
                pts_by_sku[sku] = pts

        x_min = min(0.85, math.floor(min(xs_all) * 4.0) / 4.0 - 0.1)
        x_max = max(2.2, math.ceil(max(xs_all) * 2.0) / 2.0 + 0.25)
        y_min = min(0.85, math.floor(min(ys_all) * 4.0) / 4.0 - 0.1)
        y_max = max(2.2, math.ceil(max(ys_all) * 2.0) / 2.0 + 0.25)
        _sx = lambda v: gx0 + (gx1 - gx0) * ((v - x_min) / max(0.1, x_max - x_min))
        _sy = lambda v: gy_bot - (gy_bot - gy_top) * ((v - y_min) / max(0.1, y_max - y_min))

        parts.append(f'<line x1="{_sx(1.0):.1f}" y1="{gy_top}" x2="{_sx(1.0):.1f}" y2="{gy_bot}" stroke="{th["axis"]}" stroke-dasharray="4,3"/>')
        parts.append(f'<line x1="{gx0}" y1="{_sy(1.0):.1f}" x2="{gx1}" y2="{_sy(1.0):.1f}" stroke="{th["axis"]}" stroke-dasharray="4,3"/>')

        for tick in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            if x_min <= tick <= x_max:
                parts.append(_text(_sx(tick), gy_bot + 15, f"{tick:.1f}×", size=9.5, fill=th["muted"], anchor="middle"))
            if y_min <= tick <= y_max:
                parts.append(_text(gx0 - 6, _sy(tick) + 3.5, f"{tick:.1f}×", size=9.5, fill=th["muted"], anchor="end"))
        parts.append(_text((gx0 + gx1) / 2, gy_bot + 32, f"Cold Speedup ({'4t Wall' if cold_metric == 'process_wall_s' else 'TTFD'})", size=9.8, fill=th["muted"], anchor="middle"))
        if s_idx == 0:
            parts.append(_text(px + 12, (gy_top + gy_bot) / 2, "Warm", size=10, weight="600", fill=th["muted"]))

        end_labels: list[tuple[float, float, str, str]] = []
        for sku, pts in pts_by_sku.items():
            col = _sku_info(sku)["color"]
            short_sku = _sku_info(sku)["label"].replace(" 80GB", "").replace(" 48GB", "").replace(" PRO ", " ")
            for i in range(len(pts) - 1):
                vi1, _, x1v, y1v = pts[i]
                vi2, _, x2v, y2v = pts[i + 1]
                if vi2 == vi1 + 1:
                    parts.append(f'<line x1="{_sx(x1v):.1f}" y1="{_sy(y1v):.1f}" x2="{_sx(x2v):.1f}" y2="{_sy(y2v):.1f}" stroke="{col}" stroke-width="2" marker-end="url(#arrowHead)"/>')
            for idx_p, (vi, ver, xv, yv) in enumerate(pts):
                px_dot, py_dot = _sx(xv), _sy(yv)
                r = 4.6 if idx_p == len(pts) - 1 else 3.4
                parts.append(f'<circle cx="{px_dot:.1f}" cy="{py_dot:.1f}" r="{r}" fill="{col}" stroke="{th["panel"]}" stroke-width="1.2"/>')
                if idx_p == len(pts) - 1 and ver != UPSTREAM_PARENT_VERSION:
                    end_labels.append((py_dot, px_dot, f"{short_sku}", col))

        # Clean vertical de-collision pass on endpoint labels
        end_labels.sort(key=lambda t: t[0])
        min_dy = 13.5
        adjusted: list[tuple[float, float, str, str]] = []
        for py_dot, px_dot, lbl, col in end_labels:
            ly = max(gy_top + 11.0, min(gy_bot - 6.0, py_dot + 3.0))
            for prev_y, prev_x, _, _ in adjusted:
                if abs(prev_x - px_dot) < 58.0 and (ly - prev_y) < min_dy:
                    ly = prev_y + min_dy
            adjusted.append((ly, px_dot, lbl, col))
        for ly, px_dot, lbl, col in adjusted:
            lx_pos = min(gx1 - 36.0, px_dot + 7.5)
            parts.append(_text(lx_pos, ly, lbl, size=9.0, weight="700", fill=col))

    # Surface AMBER cross-host canary footnote only when actually present in ledger
    amber_skus = [
        _sku_info(s)["label"].replace(" 80GB", "").replace(" 48GB", "")
        for s in skus
        if ((latest_by_sku.get(s) or {}).get("canary_gate") or {}).get("status") == "amber"
    ]
    lx = 24
    for sku in skus:
        meta = _sku_info(sku)
        parts.append(f'<circle cx="{lx + 5}" cy="{H - 28}" r="4.5" fill="{meta["color"]}"/>')
        parts.append(_text(lx + 14, H - 24, f"{meta['label']} ({meta['sub']})", size=10.5, weight="600", fill=th["text"]))
        lx += 265
    if amber_skus:
        parts.append(_text(24, H - 8, f"Note: {', '.join(amber_skus)} v1.0.0→{latest} spans fresh cloud hosts within the AMBER Split-Canary band (≤8% GPU / ≤15% compile).", size=9.5, fill=th["muted"]))

    return _svg_wrap(W, H, "Cold vs warm speedup trajectory across versions and GPUs", "\n".join(parts), th)


def render_cold_breakdown_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 3: Reconciled external wall-clock breakdown (cold 3t + apples-to-apples cached 1t)."""
    th = THEMES[theme]
    versions = _sorted_versions(data)
    skus = _sorted_skus(data)
    ref_sku = next((s for s in skus if "rtx_pro_6000" in s.lower()), skus[0] if skus else "")

    cold_rows: list[dict[str, Any]] = []
    cached_rows: list[dict[str, Any]] = []
    base_wall: float | None = None
    base_ttfd: float | None = None
    base_cached_ttfd: float | None = None
    base_t1_post: float | None = None
    latest_t1_post: float | None = None

    def _extract_1traj_row(label: str, ver: str, sub: dict[str, Any], kind: str) -> dict[str, Any] | None:
        w = _finite_pos(sub.get("process_wall_s"))
        if not sub.get("ok") or w is None:
            return None
        pt = sub.get("per_trajectory") or []
        lnc = _finite(sub.get("launch_to_t1_start_s")) or 0.0
        des = _finite(pt[0].get("design_s")) if pt else 0.0
        td = _finite(sub.get("teardown_s")) or 0.0
        post = max(0.0, w - lnc - (des or 0.0) - td)
        return {
            "ver": ver,
            "kind": kind,
            "label": label,
            "wall": w,
            "ttfd": _finite_pos(sub.get("ttfd_s")),
            "launch": lnc,
            "t1_des": des or 0.0,
            "t1_post": post,
            "warm_rest": 0.0,
            "teardown": td,
        }

    for ver in versions:
        camp = (data.get(ver, {}).get(ref_sku, {}).get("tiers", {}).get("campaign") or {}).get("pdl1_fixed") or {}
        wall = _finite_pos(camp.get("process_wall_s"))
        if not camp.get("ok") or wall is None:
            continue
        per_t = camp.get("per_trajectory") or []
        launch = _finite(camp.get("launch_to_t1_start_s")) or 0.0
        t1_des = _finite(per_t[0].get("design_s")) if len(per_t) >= 1 else 0.0
        t1_post = _finite(per_t[0].get("post_design_s")) if len(per_t) >= 1 else 0.0
        teardown = _finite(camp.get("teardown_s")) or 0.0
        warm_rest = max(0.0, wall - (launch + (t1_des or 0.0) + (t1_post or 0.0) + teardown))
        ttfd = _finite_pos(camp.get("ttfd_s"))
        if ver == UPSTREAM_PARENT_VERSION:
            base_wall = wall
            base_ttfd = ttfd
            base_t1_post = t1_post
        else:
            latest_t1_post = t1_post
        cold_rows.append({
            "ver": ver,
            "kind": "cold",
            "label": f"{ver} (cold {camp.get('completed_trajs', 3)}t)",
            "wall": wall,
            "ttfd": ttfd,
            "launch": launch,
            "t1_des": t1_des or 0.0,
            "t1_post": t1_post or 0.0,
            "warm_rest": warm_rest,
            "teardown": teardown,
        })
        if ver == UPSTREAM_PARENT_VERSION:
            rb = camp.get("prewarmed_after_design") or {}
            row_rb = _extract_1traj_row(f"{ver} (warm cache, 1t)", ver, rb, "cached_base")
            if row_rb is not None:
                base_cached_ttfd = row_rb["ttfd"]
                cached_rows.append(row_rb)
        wu = camp.get("explicit_warmup") or {}
        aw = wu.get("after_warmup_1traj") or {}
        row_aw = _extract_1traj_row(f"{ver} (after warmup, 1t)", ver, aw, "warmup")
        if row_aw is not None:
            cached_rows.append(row_aw)

    W = 1140
    row_step = 48
    divider_h = 34 if (cold_rows and cached_rows) else 0
    total_rows = len(cold_rows) + len(cached_rows)
    H = max(320, 108 + total_rows * row_step + divider_h + 36)

    parts: list[str] = []
    sku_lbl = _sku_info(ref_sku)["label"] if ref_sku else "Reference GPU"
    parts.append(_text(24, 34, f"External Wall-Clock Cold-Start & Warm-Cache Breakdown ({sku_lbl}, PD-L1 Fixed)", size=17.0, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Mutually exclusive measured foreground intervals reconciled strictly to launch-to-exit wall time", size=11.5, fill=th["muted"]))

    seg_colors = [
        ("launch", "Launch / Init", "#64748b"),
        ("t1_des", "T1 Design (compile + steps)", "#0d9488"),
        ("t1_post", "T1 MPNN + Val + Inter-Traj Stall", "#f59e0b"),
        ("warm_rest", "Warm Cycles (T2..TN)", "#0284c7"),
        ("teardown", "Teardown / I/O", "#94a3b8"),
    ]
    lx = 24
    for _, lbl, col in seg_colors:
        parts.append(f'<rect x="{lx}" y="64" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(_text(lx + 16, 73.5, lbl, size=10.2, fill=th["text"]))
        lx += 208

    all_rows = cold_rows + cached_rows
    if all_rows:
        max_w = max(r["wall"] for r in all_rows) * 1.05
        if max_w > 0:
            x0, x1 = 204, W - 266
            pill_x, pill_w = W - 196, 174
            cur_y = 98

            def _draw_row(r: dict[str, Any], ry: float) -> None:
                parts.append(_text(x0 - 10, ry + 16.5, r["label"], size=11.1, weight="700", fill=th["title"], anchor="end"))
                cur_x = float(x0)
                for key, _, col in seg_colors:
                    seg_s = float(r[key])
                    sw = (x1 - x0) * (seg_s / max_w)
                    if sw > 0.5:
                        parts.append(f'<rect x="{cur_x:.1f}" y="{ry + 3}" width="{sw:.1f}" height="20" rx="2.5" fill="{col}"/>')
                        if sw >= 16:
                            fs = 9.4 if sw >= 22 else 8.4
                            parts.append(_text(cur_x + sw / 2, ry + 16.5, f"{seg_s:.0f}s", size=fs, weight="700", fill="#ffffff", anchor="middle"))
                    cur_x += sw
                parts.append(_text(cur_x + 8, ry + 16.5, f"{r['wall']:.1f}s", size=11.4, weight="700", fill=th["title"]))

                if r["kind"] == "cold" and r["ver"] == UPSTREAM_PARENT_VERSION:
                    parts.append(_text(pill_x + pill_w / 2, ry + 16.5, "Baseline (cold)", size=10.3, weight="600", fill=th["muted"], anchor="middle"))
                elif r["kind"] == "cached_base":
                    parts.append(_text(pill_x + pill_w / 2, ry + 16.5, "Baseline (cached)", size=10.3, weight="600", fill=th["muted"], anchor="middle"))
                elif r["kind"] == "warmup" and r["ttfd"]:
                    bits: list[str] = []
                    if base_cached_ttfd:
                        bits.append(f"{base_cached_ttfd / r['ttfd']:.2f}× cached")
                    if base_ttfd:
                        bits.append(f"{base_ttfd / r['ttfd']:.2f}× cold")
                    if bits:
                        parts.append(_pill(pill_x, ry + 2, pill_w, 22, " · ".join(bits), th))
                elif r["kind"] == "cold" and base_wall:
                    w_sp = base_wall / r["wall"]
                    if base_ttfd and r["ttfd"] and (base_ttfd / r["ttfd"]) >= 1.5:
                        lbl = f"{w_sp:.2f}× wall · {base_ttfd / r['ttfd']:.2f}× TTFD"
                    else:
                        lbl = f"{w_sp:.2f}× wall"
                    parts.append(_pill(pill_x, ry + 2, pill_w, 22, lbl, th))

            for r in cold_rows:
                _draw_row(r, cur_y)
                cur_y += row_step
            if cold_rows and cached_rows:
                parts.append(f'<line x1="24" y1="{cur_y + 2}" x2="{W - 24}" y2="{cur_y + 2}" stroke="{th["border"]}" stroke-width="1" stroke-dasharray="4,3"/>')
                parts.append(_text(24, cur_y + 18, "Persistent XLA Disk Cache (Fresh Subprocess, 1-Traj — Apples-to-Apples Cached vs. Cached)", size=10.2, weight="700", fill=th["muted"]))
                cur_y += divider_h
            for r in cached_rows:
                _draw_row(r, cur_y)
                cur_y += row_step
    else:
        parts.append(_text(W / 2, H / 2, "Pending pdl1_fixed campaign breakdown data", size=12, fill=th["muted"], anchor="middle"))

    if base_t1_post and latest_t1_post and base_t1_post > latest_t1_post > 0:
        parts.append(
            _text(
                24,
                H - 12,
                f"T1 foreground MPNN + Val + inter-trajectory stall collapsed {base_t1_post / latest_t1_post:.1f}× ({base_t1_post:.0f}s → {latest_t1_post:.0f}s) via rolled-recycle scan & background validation precompile.",
                size=10.0,
                fill=th["muted"],
            )
        )

    return _svg_wrap(W, H, "Measured external wall-clock cold start and warm-cache breakdown with speedup badges", "\n".join(parts), th)


def render_cuda_scaling_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 4: Tier 1 per-step Warm Grad, Warm 3-Recycle Val, and Cold 3-Recycle Val Compile speedups."""
    th = THEMES[theme]
    W, H = 1260, 436
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    latest_by_sku = data.get(latest, {})

    parts: list[str] = []
    parts.append(_text(24, 34, f"Per-Step & Compile AlphaFold 2 Scaling ({latest} vs. {UPSTREAM_PARENT_VERSION})", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Warm step latency and cold 3-recycle validation compile speedups across Small (179), Medium (457), and Large (617 aa)", size=11.5, fill=th["muted"]))

    panels = [
        ("grad", "warm_median_ms", "A. Warm Design Step (1-Rec)", "model_1_multimer_v3 · per-step speedup"),
        ("val", "warm_median_ms", "B. Warm Val Refold (3-Rec)", "model_4_multimer_v3 · per-refold speedup"),
        ("val", "net_compile_s", "C. Cold Val Compile (3-Rec Scan)", "jax.lax.scan rolled-recycle compile speedup"),
    ]
    sizes = [("small_179", "Small 179"), ("medium_457", "Med 457"), ("large_617", "Large 617")]

    pw, ph, gap = 394, 332, 19
    for pi, (mode, metric_key, ptitle, psub) in enumerate(panels):
        px = 20 + pi * (pw + gap)
        py = 68
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
        parts.append(_text(px + 14, py + 23, ptitle, size=13, weight="700", fill=th["title"]))
        parts.append(_text(px + 14, py + 38, psub, size=9.8, fill=th["teal_text"] if metric_key == "net_compile_s" else th["muted"]))

        gx0, gx1 = px + 44, px + pw - 14
        gy_top, gy_bot = py + 56, py + ph - 44
        vals: list[tuple[str, str, float]] = []
        max_sp = 2.0
        for sku in skus:
            pm = (parent_by_sku.get(sku, {}).get("tiers", {}).get("micro") or {})
            lm = (latest_by_sku.get(sku, {}).get("tiers", {}).get("micro") or {})
            for skey, _ in sizes:
                p_sub = pm.get(skey, {}).get(mode) or {}
                l_sub = lm.get(skey, {}).get(mode) or {}
                pv = _finite_pos(p_sub.get(metric_key)) if p_sub.get("ok") else None
                lv = _finite_pos(l_sub.get(metric_key)) if l_sub.get("ok") else None
                if pv and lv:
                    sp = pv / lv
                    vals.append((sku, skey, sp))
                    max_sp = max(max_sp, sp)
        y_max = max(2.2, math.ceil((max_sp * 1.12) * 2.0) / 2.0)
        _yv = lambda v: gy_bot - (gy_bot - gy_top) * (v / y_max)
        step_t = 0.5 if y_max <= 2.6 else 1.0
        tv = 0.0
        while tv <= y_max + 1e-6:
            yy = _yv(tv)
            is_one = abs(tv - 1.0) < 1e-6
            parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}" stroke="{th["axis"] if is_one else th["grid"]}" stroke-dasharray="{"4,3" if is_one else ""}"/>')
            parts.append(_text(gx0 - 6, yy + 3.5, f"{tv:.1f}×", size=9.3, fill=th["muted"], anchor="end"))
            tv += step_t

        active_skus = [s for s in skus if any(v[0] == s for v in vals)]
        group_w = (gx1 - gx0) / len(sizes)
        bar_w = min(23.5, (group_w - 18) / max(1, len(active_skus)))
        val_map = {(s, k): v for s, k, v in vals}
        for gi, (skey, slbl) in enumerate(sizes):
            gx_center = gx0 + (gi + 0.5) * group_w
            parts.append(_text(gx_center, gy_bot + 16, slbl, size=10.2, weight="600", fill=th["title"], anchor="middle"))
            start_x = gx_center - (len(active_skus) * bar_w) / 2
            for si, sku in enumerate(active_skus):
                sp = val_map.get((sku, skey))
                if sp is None:
                    continue
                bx = start_x + si * bar_w + 2
                by_top = _yv(sp)
                col = _sku_info(sku)["color"]
                parts.append(f'<rect x="{bx:.1f}" y="{by_top:.1f}" width="{bar_w - 4:.1f}" height="{gy_bot - by_top:.1f}" rx="2.8" fill="{col}"/>')
                lbl_y = by_top - (12.5 if (si % 2 == 1 and len(active_skus) >= 4) else 4.0)
                parts.append(_text(bx + (bar_w - 4) / 2, lbl_y, f"{sp:.2f}×", size=7.8, weight="700", fill=col, anchor="middle"))

    lx = 24
    for sku in skus:
        meta = _sku_info(sku)
        parts.append(f'<rect x="{lx}" y="{H - 22}" width="10" height="10" rx="2" fill="{meta["color"]}"/>')
        parts.append(_text(lx + 15, H - 13, f"{meta['label']} ({meta['sub']})", size=10.5, weight="600", fill=th["text"]))
        lx += 275

    return _svg_wrap(W, H, "Per-step AlphaFold 2 warm gradient, validation, and cold compile speedups across NVIDIA GPUs", "\n".join(parts), th)


def render_capacity_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 5: Tier 3 Forced-Unchunked Memory & OOM Frontier across High-VRAM (80-96GB) and 48GB GPUs."""
    th = THEMES[theme]
    W, H = 1140, 424
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    latest_by_sku = data.get(latest, {})

    def _has_both_cap(s: str) -> bool:
        return bool((parent_by_sku.get(s, {}).get("tiers", {}).get("capacity") or {}).get("rungs")) and bool(
            (latest_by_sku.get(s, {}).get("tiers", {}).get("capacity") or {}).get("rungs")
        )

    hi_sku = next((s for s in skus if "h100" in s.lower() and _has_both_cap(s)), None) or next(
        (s for s in skus if "rtx_pro_6000" in s.lower() and _has_both_cap(s)), None
    )
    mid_sku = next((s for s in skus if ("l40s" in s.lower() or "l40" in s.lower()) and _has_both_cap(s)), None)
    selected: list[tuple[str, str]] = []
    if hi_sku:
        selected.append((hi_sku, f"A. High-VRAM Class ({_sku_info(hi_sku)['label']})"))
    if mid_sku and mid_sku != hi_sku:
        selected.append((mid_sku, f"B. 48 GB Class ({_sku_info(mid_sku)['label']})"))
    if not selected:
        any_sku = next((s for s in skus if _has_both_cap(s)), None)
        if any_sku:
            selected.append((any_sku, f"A. Unchunked Capacity ({_sku_info(any_sku)['label']})"))

    parts: list[str] = []
    parts.append(_text(24, 34, f"Unchunked Memory Scaling & OOM Frontier ({latest} vs. {UPSTREAM_PARENT_VERSION})", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Forced unchunked gradient step (subbatch_size=None, model_1_multimer_v3) · JAX allocator peak (GiB)", size=11.5, fill=th["muted"]))

    parts.append(f'<rect x="756" y="22" width="12" height="12" rx="2.5" fill="{th["parent"]}"/>')
    parts.append(_text(774, 32, f"Upstream ({UPSTREAM_PARENT_VERSION})", size=11.2, weight="500", fill=th["text"]))
    parts.append('<rect x="898" y="22" width="12" height="12" rx="2.5" fill="url(#tc2GradH)"/>')
    parts.append(_text(916, 32, f"TurboCraft2 ({latest})", size=11.2, weight="600", fill=th["title"]))
    parts.append(f'<rect x="1048" y="22" width="12" height="12" rx="2.5" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-width="1"/>')
    parts.append(_text(1066, 32, "OOM / Guard", size=11.2, weight="600", fill=th["oom_text"]))

    if not selected:
        parts.append(_text(W / 2, H / 2, "Pending paired Tier 3 capacity ladder data", size=12, fill=th["muted"], anchor="middle"))
        return _svg_wrap(W, H, "Unchunked memory scaling and OOM frontier", "\n".join(parts), th)

    pw = (W - 40 - 20 * (len(selected) - 1)) / len(selected)
    py, ph = 68, 332
    for idx_p, (cap_sku, ptitle) in enumerate(selected):
        cx = 20 + idx_p * (pw + 20)
        parts.append(f'<rect x="{cx:.1f}" y="{py}" width="{pw:.1f}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
        parts.append(_text(cx + 16, py + 24, ptitle, size=13.5, weight="700", fill=th["title"]))

        p_rungs = {int(r["total_len"]): r for r in (parent_by_sku.get(cap_sku, {}).get("tiers", {}).get("capacity") or {}).get("rungs", [])}
        l_rungs = {int(r["total_len"]): r for r in (latest_by_sku.get(cap_sku, {}).get("tiers", {}).get("capacity") or {}).get("rungs", [])}
        all_ns = sorted(set(p_rungs) | set(l_rungs))
        cap_meta = _sku_info(cap_sku, latest_by_sku.get(cap_sku) or parent_by_sku.get(cap_sku))
        ceiling_gib = float(cap_meta["ceiling_gib"])

        fx0, fx1 = cx + 48, cx + pw - 20
        oom_band_h = 26
        fy_top = py + 62 + oom_band_h
        fy_bot = py + ph - 44

        parts.append(f'<rect x="{fx0:.1f}" y="{py + 34}" width="{fx1 - fx0:.1f}" height="{oom_band_h}" rx="4" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-opacity="0.45"/>')
        parts.append(_text(fx0 + 6, py + 50.5, "Limit / OOM", size=8.8, weight="700", fill=th["oom_text"]))

        jax_vals = [
            _finite_pos(r.get("jax_peak_vram_gib")) or 0.0
            for r in list(p_rungs.values()) + list(l_rungs.values())
            if r.get("status") == "ok"
        ]
        max_v = max([ceiling_gib * 1.06] + jax_vals)
        y_cap_max = math.ceil(max_v / 10.0) * 10.0

        def _xc(n: int) -> float:
            if len(all_ns) <= 1:
                return (fx0 + fx1) / 2
            return fx0 + (fx1 - fx0) * ((n - all_ns[0]) / max(1, all_ns[-1] - all_ns[0]))

        def _yc(g: float) -> float:
            return fy_bot - (fy_bot - fy_top) * (g / max(1.0, y_cap_max))

        parent_fail_ns = [
            n for n, r in p_rungs.items()
            if r.get("status") in ("device_oom", "host_oom", "chunked_fallback", "guard_refusal")
        ]
        parent_fail_min = min(parent_fail_ns) if parent_fail_ns else None
        unlocked_ns = [
            n for n in all_ns
            if parent_fail_min is not None
            and n >= parent_fail_min
            and l_rungs.get(n, {}).get("status") == "ok"
        ]
        if unlocked_ns:
            u_first_idx = all_ns.index(unlocked_ns[0])
            u_last_idx = all_ns.index(unlocked_ns[-1])
            prev_x = (_xc(all_ns[u_first_idx - 1]) + _xc(unlocked_ns[0])) / 2.0 if u_first_idx > 0 else (_xc(unlocked_ns[0]) - 18.0)
            next_x = (_xc(unlocked_ns[-1]) + _xc(all_ns[u_last_idx + 1])) / 2.0 if u_last_idx < len(all_ns) - 1 else (fx1 + 6.0)
            ux0 = max(fx0, prev_x)
            ux1 = min(fx1 + 6.0, next_x)
            ulbl = f"Unlocked ({unlocked_ns[0]}–{unlocked_ns[-1]} aa)" if len(unlocked_ns) > 1 else f"Unlocked ({unlocked_ns[0]} aa)"
            min_box_w = max(98.0, len(ulbl) * 5.6 + 16.0)
            if (ux1 - ux0) < min_box_w:
                mid_u = (ux0 + ux1) / 2.0
                ux0 = max(fx0, mid_u - min_box_w / 2.0)
                ux1 = min(fx1 + 6.0, ux0 + min_box_w)
                ux0 = max(fx0, ux1 - min_box_w)
            parts.append(f'<rect x="{ux0:.1f}" y="{fy_top}" width="{ux1 - ux0:.1f}" height="{fy_bot - fy_top}" rx="4" fill="{th["unlock_fill"]}" opacity="0.48"/>')
            parts.append(_text((ux0 + ux1) / 2.0, _yc(ceiling_gib) + 14.5, ulbl, size=9.0, weight="700", fill=th["teal_text"], anchor="middle"))

        y_ceil = _yc(ceiling_gib)
        parts.append(f'<line x1="{fx0:.1f}" y1="{y_ceil:.1f}" x2="{fx1:.1f}" y2="{y_ceil:.1f}" stroke="{th["oom_stroke"]}" stroke-width="1.2" stroke-dasharray="4,3"/>')
        parts.append(_text(fx1 - 4, y_ceil - 4, f"{cap_meta['label']} ({ceiling_gib:.1f} GiB usable)", size=9.0, weight="600", fill=th["oom_text"], anchor="end"))

        step_g = 20 if y_cap_max > 60 else 10
        for gi in range(0, int(y_cap_max) + 1, step_g):
            yy = _yc(float(gi))
            parts.append(f'<line x1="{fx0:.1f}" y1="{yy:.1f}" x2="{fx1:.1f}" y2="{yy:.1f}" stroke="{th["grid"]}" stroke-width="0.8"/>')
            parts.append(_text(fx0 - 6, yy + 3.5, f"{gi}", size=9.5, fill=th["muted"], anchor="end"))
        parts.append(_text(cx + 12, (fy_top + fy_bot) / 2, "GiB", size=10, weight="600", fill=th["muted"]))

        for n in all_ns:
            parts.append(_text(_xc(n), fy_bot + 14, str(n), size=9.2, fill=th["muted"], anchor="middle"))
        parts.append(_text((fx0 + fx1) / 2, fy_bot + 30, "Complex Length (residues, forced unchunked)", size=9.8, fill=th["muted"], anchor="middle"))

        for arm_tag, rmap, col, dash_attr, rad, oy_off in (
            ("parent", p_rungs, th["parent"], ' stroke-dasharray="5,3"', 3.8, -3.5),
            ("latest", l_rungs, th["teal_0"], "", 4.4, 6.5),
        ):
            ok_pts: list[tuple[float, float]] = []
            for n in all_ns:
                r = rmap.get(n)
                if not r:
                    continue
                if r.get("status") == "ok":
                    gv = _finite_pos(r.get("jax_peak_vram_gib"))
                    if gv is not None:
                        ok_pts.append((_xc(n), _yc(gv)))
                elif r.get("status") in ("device_oom", "host_oom"):
                    ox = min(fx1 - 28.0, max(fx0 + 78.0, _xc(n)))
                    oy = py + 34 + oom_band_h / 2 + oy_off
                    tag = "BC2" if arm_tag == "parent" else latest
                    parts.append(_text(ox, oy + 2, f"✕{tag}@{n}", size=8.6, weight="700", fill=th["oom_text"] if arm_tag == "parent" else th["teal_text"], anchor="middle"))
                elif r.get("status") in ("chunked_fallback", "guard_refusal", "error"):
                    ox = min(fx1 - 26.0, max(fx0 + 78.0, _xc(n)))
                    oy = py + 34 + oom_band_h / 2 + oy_off
                    st = r.get("status")
                    tag = "chk" if st == "chunked_fallback" else ("grd" if st == "guard_refusal" else "err")
                    parts.append(_text(ox, oy + 2, f"{tag}@{n}", size=8.2, weight="600", fill=th["muted"], anchor="middle"))
            if len(ok_pts) >= 2:
                d_str = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(ok_pts))
                parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="{2.0 if arm_tag == "parent" else 2.5}"{dash_attr}/>')
            for x, y in ok_pts:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" stroke="{th["panel"]}" stroke-width="1.2"/>')

    return _svg_wrap(W, H, "Forced-unchunked memory scaling and OOM frontier across NVIDIA GPUs", "\n".join(parts), th)


def render_apple_silicon_svg(metal_data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Companion Apple Silicon Metal panel: NAX vs matched portable Metal (fk=off) + End-to-End Campaign & Unified Memory."""
    th = THEMES[theme]
    W, H = 960, 410
    skus = _sorted_skus(metal_data)
    sku = skus[0] if skus else "apple_m5_max_128gb"
    fast_vers = [v for v in _sorted_versions(metal_data) if not v.endswith("_fk_off") and sku in metal_data.get(v, {})]
    latest = fast_vers[-1] if fast_vers else "v1.0.1"
    fast_rec = metal_data.get(latest, {}).get(sku, {})
    fast_sha = fast_rec.get("git_sha")

    # Match exact `<latest>_metal_fk_off` baseline on same SKU (and matching git_sha when present)
    exact_base_ver = f"{latest}_metal_fk_off"
    base_rec = metal_data.get(exact_base_ver, {}).get(sku)
    if base_rec is None or (fast_sha and base_rec.get("git_sha") and base_rec.get("git_sha") != fast_sha):
        base_rec = {}

    parts: list[str] = []
    parts.append(_text(24, 34, f"Apple Silicon Metal ({_sku_info(sku)['label']} · {latest})", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Matched Portable Metal Baseline (fast_kernels=false, same commit) · End-to-End 140-Round Campaigns · Unified Memory (128 GB)", size=11.0, fill=th["muted"]))

    sizes = [("small_179", "Small (179 aa)"), ("medium_457", "Medium (457 aa)"), ("large_617", "Large (617 aa)")]
    base_m = (base_rec.get("tiers", {}).get("micro") or {})
    fast_m = (fast_rec.get("tiers", {}).get("micro") or {})

    px, py, pw, ph = 20, 68, W - 40, 214
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    row_h = (ph - 20) / len(sizes)
    for idx, (skey, slbl) in enumerate(sizes):
        ry = py + 16 + idx * row_h
        bg = _finite_pos((base_m.get(skey, {}).get("grad") or {}).get("warm_median_ms"))
        fg = _finite_pos((fast_m.get(skey, {}).get("grad") or {}).get("warm_median_ms"))
        bv = _finite_pos((base_m.get(skey, {}).get("val") or {}).get("warm_median_ms"))
        fv = _finite_pos((fast_m.get(skey, {}).get("val") or {}).get("warm_median_ms"))
        bm = _finite_pos(base_m.get(skey, {}).get("combined_jax_peak_vram_gib"))
        fm = _finite_pos(fast_m.get(skey, {}).get("combined_jax_peak_vram_gib"))

        parts.append(_text(px + 20, ry + 28, slbl, size=13, weight="700", fill=th["title"]))
        if bg and fg:
            parts.append(_text(px + 165, ry + 28, f"Grad: {bg/1000:.2f}s → {fg/1000:.2f}s", size=11.5, fill=th["text"]))
            parts.append(_pill(px + 335, ry + 13, 62, 22, f"{bg/fg:.2f}×", th))
        elif fg:
            bg_to = bool((base_m.get(skey, {}).get("grad") or {}).get("timed_out"))
            parts.append(_text(px + 165, ry + 28, f"Grad: {fg/1000:.2f}s  ({'fk=off >600s' if bg_to else 'fk=off n/a'})", size=11.5, fill=th["text"]))
            parts.append(_pill(px + 335, ry + 13, 62, 22, "NAX", th))
        if bv and fv:
            parts.append(_text(px + 422, ry + 28, f"Val (3-rec): {bv/1000:.2f}s → {fv/1000:.2f}s", size=11.5, fill=th["text"]))
            parts.append(_pill(px + 632, ry + 13, 62, 22, f"{bv/fv:.2f}×", th))
        elif fv:
            bv_to = bool((base_m.get(skey, {}).get("val") or {}).get("timed_out"))
            parts.append(_text(px + 422, ry + 28, f"Val (3-rec): {fv/1000:.2f}s  ({'fk=off >600s' if bv_to else 'fk=off n/a'})", size=11.5, fill=th["text"]))
        if bm and fm:
            pct = (fm - bm) / bm * 100.0
            parts.append(_text(px + 720, ry + 28, f"{fm:.1f} GiB ({pct:+.0f}%)", size=11.2, weight="600", fill=th["teal_text"] if pct < 0 else th["muted"]))
        elif fm:
            parts.append(_text(px + 720, ry + 28, f"{fm:.1f} GiB unchunked", size=11.2, weight="600", fill=th["teal_text"]))
        if idx < len(sizes) - 1:
            parts.append(f'<line x1="{px + 16}" y1="{ry + row_h - 4:.1f}" x2="{px + pw - 16}" y2="{ry + row_h - 4:.1f}" stroke="{th["border"]}" stroke-width="0.8"/>')

    # Bottom physical-unit cards: 140-round campaign throughput & unchunked capacity on M5 Max
    fcamp = (fast_rec.get("tiers", {}).get("campaign") or {})
    fcap = (fast_rec.get("tiers", {}).get("capacity") or {})
    max_n = fcap.get("max_unchunked_tested_ok")
    max_rung = next((r for r in reversed(fcap.get("rungs", [])) if r.get("status") == "ok"), {})
    max_gib = _finite_pos(max_rung.get("jax_peak_vram_gib"))

    cards: list[tuple[str, str, str]] = []
    pf = fcamp.get("pdl1_fixed") or {}
    if pf.get("ok") and _finite_pos(pf.get("warm_throughput_traj_hr")):
        cards.append(("PD-L1 Fixed (179 aa)", f"{pf['warm_throughput_traj_hr']:.1f} traj/hr", f"TTFD {pf.get('ttfd_s', 0):.0f}s · Warm {pf.get('t_warm_s', 0):.0f}s"))
    pv = fcamp.get("pdl1_varlen") or {}
    if pv.get("ok") and _finite_pos(pv.get("warm_throughput_traj_hr")):
        cards.append(("PD-L1 Varlen [60–100]", f"{pv['warm_throughput_traj_hr']:.1f} traj/hr", f"4t wall {pv.get('process_wall_s', 0):.0f}s · TTFD {pv.get('ttfd_s', 0):.0f}s"))
    im = fcamp.get("il2r_medium") or {}
    if im.get("ok") and _finite_pos(im.get("warm_throughput_traj_hr")):
        cards.append(("IL-2R Medium (457 aa)", f"{im['warm_throughput_traj_hr']:.1f} traj/hr", f"TTFD {im.get('ttfd_s', 0):.0f}s · Warm {im.get('t_warm_s', 0):.0f}s"))
    if max_n:
        cards.append(("Unchunked Capacity", f"≤ {max_n} aa", f"{max_gib:.1f} GiB peak / 128 GiB" if max_gib else "Metal NAX unchunked"))

    if cards:
        cy = py + ph + 14
        ch = H - cy - 18
        cw = (pw - 12 * (len(cards) - 1)) / len(cards)
        for ci, (ctitle, cval, csub) in enumerate(cards):
            cx = px + ci * (cw + 12)
            parts.append(f'<rect x="{cx:.1f}" y="{cy}" width="{cw:.1f}" height="{ch}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
            parts.append(_text(cx + 14, cy + 24, ctitle, size=11.0, weight="600", fill=th["muted"]))
            parts.append(_text(cx + 14, cy + 54, cval, size=20.0, weight="700", fill=th["teal_text"]))
            parts.append(_text(cx + 14, cy + 78, csub, size=10.2, fill=th["text"]))

    return _svg_wrap(W, H, "Apple Silicon Metal speedups, end-to-end campaign throughput, and unified memory capacity", "\n".join(parts), th)


def render_antibody_svg(ab_data: dict[str, Any], theme: str = "light") -> str:
    """Supplemental 2-panel Antibody (VHH & scFv) paired benchmark SVG."""
    th = THEMES[theme]
    W, H = 1140, 408
    cases_map = ab_data.get("cases") or {}
    sku = str(ab_data.get("hardware_sku") or "rtx_pro_6000_server_96gb_600w")
    sku_lbl = _sku_info(sku)["label"]

    ordered_specs = [
        ("pdl1_vhh", "PD-L1 + VHH", "~244 aa · nanobody"),
        ("pdl1_scfv", "PD-L1 + scFv", "~345 aa · 2-chain H+L"),
        ("il2r_vhh", "IL-2R + VHH", "~520 aa · receptor+VHH"),
    ]
    rows: list[dict[str, Any]] = []
    for key, title, sub in ordered_specs:
        entry = cases_map.get(key) or {}
        b = entry.get(UPSTREAM_PARENT_VERSION) or {}
        v = entry.get("v1.0.1") or {}
        if not (b.get("ok") and v.get("ok")):
            continue
        b_hr = _finite_pos(b.get("warm_throughput_traj_hr"))
        v_hr = _finite_pos(v.get("warm_throughput_traj_hr"))
        b_wall = _finite_pos(b.get("process_wall_s"))
        v_wall = _finite_pos(v.get("process_wall_s"))
        b_ttfd = _finite_pos(b.get("ttfd_s"))
        v_ttfd = _finite_pos(v.get("ttfd_s"))
        b_vram = _finite_pos(b.get("nvml_peak_vram_gib"))
        v_vram = _finite_pos(v.get("nvml_peak_vram_gib"))
        b_t1p = _finite_pos(((b.get("per_trajectory") or [{}])[0]).get("post_design_s"))
        v_t1p = _finite_pos(((v.get("per_trajectory") or [{}])[0]).get("post_design_s"))
        if b_hr and v_hr and b_wall and v_wall and b_vram and v_vram:
            rows.append({
                "key": key,
                "title": title,
                "sub": sub,
                "b_hr": b_hr,
                "v_hr": v_hr,
                "b_wall": b_wall,
                "v_wall": v_wall,
                "b_ttfd": b_ttfd,
                "v_ttfd": v_ttfd,
                "b_vram": b_vram,
                "v_vram": v_vram,
                "b_t1p": b_t1p,
                "v_t1p": v_t1p,
            })

    parts: list[str] = []
    parts.append(_text(24, 34, f"Antibody (VHH & scFv) Paired Benchmarks (v1.0.1 vs. {UPSTREAM_PARENT_VERSION})", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, f"{sku_lbl} · 1:1 design_hash paired 140-round campaigns (2 trajs, sc=4, dual multimer + monomer validation)", size=11.3, fill=th["muted"]))

    parts.append(f'<rect x="836" y="22" width="12" height="12" rx="2.5" fill="{th["parent"]}"/>')
    parts.append(_text(854, 32, f"Upstream ({UPSTREAM_PARENT_VERSION})", size=11.2, weight="500", fill=th["text"]))
    parts.append('<rect x="984" y="22" width="12" height="12" rx="2.5" fill="url(#tc2GradH)"/>')
    parts.append(_text(1002, 32, "TurboCraft2 (v1.0.1)", size=11.2, weight="600", fill=th["title"]))

    # Panel A: Warm Throughput + Wall / TTFD Ratios
    px, py, pw, ph = 20, 68, 560, 306
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(px + 16, py + 24, "A. Warm Throughput & End-to-End Speedup", size=13.5, weight="700", fill=th["title"]))
    parts.append(_text(px + 16, py + 40, "Trajectories / hour (steady-state T2) with 2-traj wall & cold TTFD ratios", size=10.3, fill=th["muted"]))

    if rows:
        max_hr = max(max(r["b_hr"], r["v_hr"]) for r in rows)
        axis_max = max(20.0, math.ceil((max_hr * 1.38) / 10.0) * 10.0)
        x0, x1 = px + 132, px + pw - 118
        y_top, y_bot = py + 58, py + ph - 42
        n_ticks = 5 if int(axis_max) % 50 == 0 else 4
        for i in range(n_ticks + 1):
            val = axis_max * i / float(n_ticks)
            gx = x0 + (x1 - x0) * (val / axis_max)
            parts.append(f'<line x1="{gx:.1f}" y1="{y_top}" x2="{gx:.1f}" y2="{y_bot}" stroke="{th["axis"] if i == 0 else th["grid"]}" stroke-width="0.9"/>')
            parts.append(_text(gx, y_bot + 15, f"{val:.0f}", size=9.6, fill=th["muted"], anchor="middle"))
        parts.append(_text((x0 + x1) / 2, y_bot + 30, "Warm Trajectories / Hour (higher is better)", size=9.6, fill=th["muted"], anchor="middle"))

        row_h = (y_bot - y_top) / len(rows)
        for idx, r in enumerate(rows):
            cy = y_top + idx * row_h + row_h * 0.5
            parts.append(_text(x0 - 10, cy - 4, r["title"], size=11.3, weight="700", fill=th["title"], anchor="end"))
            parts.append(_text(x0 - 10, cy + 10, r["sub"], size=9.2, fill=th["muted"], anchor="end"))
            bw_b = (x1 - x0) * (r["b_hr"] / axis_max)
            bw_v = (x1 - x0) * (r["v_hr"] / axis_max)
            parts.append(f'<rect x="{x0:.1f}" y="{cy - 17:.1f}" width="{bw_b:.1f}" height="14" rx="3" fill="{th["parent"]}"/>')
            parts.append(_text(x0 + bw_b + 5, cy - 6.5, f"{r['b_hr']:.1f}/hr", size=9.6, fill=th["parent_text"]))
            parts.append(f'<rect x="{x0:.1f}" y="{cy + 1:.1f}" width="{bw_v:.1f}" height="17" rx="3.5" fill="url(#tc2GradH)"/>')
            parts.append(_text(x0 + bw_v + 5, cy + 13.5, f"{r['v_hr']:.1f}/hr", size=10.2, weight="700", fill=th["teal_text"]))
            pill_x = px + pw - 106
            parts.append(_pill(pill_x, cy - 17, 94, 21, f"{r['v_hr'] / r['b_hr']:.2f}× warm", th))
            w_sp = r["b_wall"] / r["v_wall"]
            t_sp = (r["b_ttfd"] / r["v_ttfd"]) if (r["b_ttfd"] and r["v_ttfd"]) else w_sp
            parts.append(_text(pill_x + 47, cy + 16.5, f"{w_sp:.2f}× wall · {t_sp:.2f}× TTFD", size=8.6, weight="600", fill=th["muted"], anchor="middle"))

    # Panel B: Real Campaign Peak VRAM & Post-Design Collapse
    bx, by, bw, bh = 598, 68, 522, 306
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(bx + 16, by + 24, "B. Real Campaign Peak VRAM & Post-Design Collapse", size=13.5, weight="700", fill=th["title"]))
    parts.append(_text(bx + 16, by + 40, "nvidia-smi peak (GiB) · T1 post-design (MPNN + dual validation + inter-traj)", size=10.1, fill=th["muted"]))

    if rows:
        fx0, fx1 = bx + 48, bx + bw - 20
        fy_top, fy_bot = by + 58, by + bh - 56
        max_v = max(max(r["b_vram"], r["v_vram"]) for r in rows)
        y_vmax = max(25.0, math.ceil((max_v * 1.18) / 5.0) * 5.0)
        _yv = lambda g: fy_bot - (fy_bot - fy_top) * (g / max(1.0, y_vmax))
        step_v = 5 if y_vmax <= 30 else 10
        for gi in range(0, int(y_vmax) + 1, step_v):
            yy = _yv(float(gi))
            parts.append(f'<line x1="{fx0}" y1="{yy:.1f}" x2="{fx1}" y2="{yy:.1f}" stroke="{th["axis"] if gi == 0 else th["grid"]}" stroke-width="0.9"/>')
            parts.append(_text(fx0 - 6, yy + 3.5, f"{gi}", size=9.5, fill=th["muted"], anchor="end"))
        parts.append(_text(bx + 12, (fy_top + fy_bot) / 2, "GiB", size=9.8, weight="600", fill=th["muted"]))

        gw = (fx1 - fx0) / len(rows)
        bar_w = 34.0
        gap_b = 8.0
        for gi, r in enumerate(rows):
            gc = fx0 + (gi + 0.5) * gw
            bx1 = gc - bar_w - gap_b / 2.0
            bx2 = gc + gap_b / 2.0
            yb1, yb2 = _yv(r["b_vram"]), _yv(r["v_vram"])
            parts.append(f'<rect x="{bx1:.1f}" y="{yb1:.1f}" width="{bar_w:.1f}" height="{fy_bot - yb1:.1f}" rx="3.5" fill="{th["parent"]}"/>')
            parts.append(_text(bx1 + bar_w / 2.0, yb1 - 4.5, f"{r['b_vram']:.1f}", size=9.2, weight="600", fill=th["parent_text"], anchor="middle"))
            parts.append(f'<rect x="{bx2:.1f}" y="{yb2:.1f}" width="{bar_w:.1f}" height="{fy_bot - yb2:.1f}" rx="3.5" fill="url(#tc2GradH)"/>')
            parts.append(_text(bx2 + bar_w / 2.0, yb2 - 4.5, f"{r['v_vram']:.1f}", size=9.5, weight="700", fill=th["teal_text"], anchor="middle"))
            drop = (1.0 - r["v_vram"] / r["b_vram"]) * 100.0
            parts.append(_text(gc, fy_bot + 14.5, r["title"], size=10.2, weight="700", fill=th["title"], anchor="middle"))
            parts.append(_text(gc, fy_bot + 27.5, f"-{drop:.0f}% VRAM", size=9.5, weight="700", fill=th["teal_text"], anchor="middle"))
            if r["b_t1p"] and r["v_t1p"]:
                parts.append(_text(gc, fy_bot + 40.0, f"T1 post: {r['b_t1p']:.0f}→{r['v_t1p']:.0f}s ({r['b_t1p']/r['v_t1p']:.1f}×)", size=8.5, fill=th["muted"], anchor="middle"))

    parts.append(_text(24, H - 12, f"Three completed 1:1 paired antibody campaigns on {sku_lbl} (CUDA 13); T1 foreground post-design (MPNN + dual multimer/monomer validation) fell 5.2×–9.4×.", size=9.8, fill=th["muted"]))
    return _svg_wrap(W, H, "Antibody VHH and scFv paired campaign speedups and real peak VRAM reductions", "\n".join(parts), th)


def emit_markdown_summary(cuda_data: dict[str, dict[str, Any]], metal_data: dict[str, dict[str, Any]]) -> str:
    """Emit verifiable Markdown tables directly from Epoch-Ledger JSONs."""
    versions = _sorted_versions(cuda_data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(cuda_data)
    parent = cuda_data.get(UPSTREAM_PARENT_VERSION, {})
    cand = cuda_data.get(latest, {})

    lines = [
        f"### Auto-Generated Ledger Summary (`{latest}` vs. `{UPSTREAM_PARENT_VERSION}`)",
        "",
        "| GPU SKU | IL-2R Warm (`traj/hr`) | PD-L1 Cold TTFD (`s`) | PD-L1 Varlen 4t Wall (`s`) | IL-2R NVML Peak (`GiB`) | Max Unchunked (`aa`) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for sku in skus:
        p_c = parent.get(sku, {}).get("tiers", {}).get("campaign") or {}
        l_c = cand.get(sku, {}).get("tiers", {}).get("campaign") or {}
        p_cap = parent.get(sku, {}).get("tiers", {}).get("capacity") or {}
        l_cap = cand.get(sku, {}).get("tiers", {}).get("capacity") or {}

        def _fmt_ratio(pv, lv, unit, higher_is_better=False):
            pf, lf = _finite_pos(pv), _finite_pos(lv)
            if pf and lf:
                sp = (lf / pf) if higher_is_better else (pf / lf)
                return f"`{pf:.1f} → {lf:.1f} {unit}` (**`{sp:.2f}×`**)"
            if lf:
                return f"`{lf:.1f} {unit}`"
            return "—"

        il2r_hr = _fmt_ratio((p_c.get("il2r_medium") or {}).get("warm_throughput_traj_hr"), (l_c.get("il2r_medium") or {}).get("warm_throughput_traj_hr"), "/hr", higher_is_better=True)
        pdl1_cold = _fmt_ratio((p_c.get("pdl1_fixed") or {}).get("ttfd_s"), (l_c.get("pdl1_fixed") or {}).get("ttfd_s"), "s")
        varlen = _fmt_ratio((p_c.get("pdl1_varlen") or {}).get("process_wall_s"), (l_c.get("pdl1_varlen") or {}).get("process_wall_s"), "s")
        pvram = _finite_pos((p_c.get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
        lvram = _finite_pos((l_c.get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
        vram_s = f"`{pvram:.2f} → {lvram:.2f}` (**`{(lvram - pvram)/pvram*100:+.1f}%`**)" if (pvram and lvram) else "—"
        pcap_n = p_cap.get("max_unchunked_tested_ok")
        lcap_n = l_cap.get("max_unchunked_tested_ok")
        cap_s = f"`{pcap_n} → {lcap_n} aa`" if (pcap_n and lcap_n) else (f"`{lcap_n} aa`" if lcap_n else "—")
        lines.append(f"| **{_sku_info(sku)['label']}** (`{sku}`) | {il2r_hr} | {pdl1_cold} | {varlen} | {vram_s} | {cap_s} |")

    if metal_data:
        lines.append("")
        lines.append(f"_Apple Silicon Metal ledger entries present for: {', '.join(_sorted_versions(metal_data))}._")
    return "\n".join(lines) + "\n"


def generate_all_plots(
    *,
    ledger_dir: str | Path,
    out_dir: str | Path,
    cuda_epoch: str = CUDA13_EPOCH_ID,
    metal_epoch: str = METAL_EPOCH_ID,
) -> dict[str, Path]:
    cuda_data = load_epoch_ledger(ledger_dir, cuda_epoch)
    metal_data = load_epoch_ledger(ledger_dir, metal_epoch)
    ab_path = Path(ledger_dir) / "supplemental" / "antibody_rtx_pro_6000.json"
    ab_data = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.is_file() else None
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for theme in ("light", "dark"):
        files = {
            f"turbocraft2_hero_{theme}.svg": render_hero_svg(cuda_data, theme),
            f"turbocraft2_cold_warm_pareto_{theme}.svg": render_cold_warm_pareto_svg(cuda_data, theme),
            f"turbocraft2_cold_breakdown_{theme}.svg": render_cold_breakdown_svg(cuda_data, theme),
            f"turbocraft2_cuda_scaling_{theme}.svg": render_cuda_scaling_svg(cuda_data, theme),
            f"turbocraft2_capacity_{theme}.svg": render_capacity_svg(cuda_data, theme),
        }
        if metal_data:
            files[f"turbocraft2_apple_silicon_{theme}.svg"] = render_apple_silicon_svg(metal_data, theme)
        if ab_data:
            files[f"turbocraft2_antibody_{theme}.svg"] = render_antibody_svg(ab_data, theme)
        for fname, content in files.items():
            p = out_path / fname
            p.write_text(content, encoding="utf-8")
            written[fname] = p
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TurboCraft2 light/dark SVG charts from Epoch Ledger")
    parser.add_argument("--ledger-dir", default=str(Path(__file__).resolve().parent / "ledger"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "docs" / ".assets"))
    parser.add_argument("--cuda-epoch", default=CUDA13_EPOCH_ID)
    parser.add_argument("--metal-epoch", default=METAL_EPOCH_ID)
    parser.add_argument("--emit-markdown", action="store_true")
    args = parser.parse_args(argv)

    written = generate_all_plots(
        ledger_dir=args.ledger_dir,
        out_dir=args.out_dir,
        cuda_epoch=args.cuda_epoch,
        metal_epoch=args.metal_epoch,
    )
    print(f"Generated {len(written)} SVG assets in {args.out_dir}:")
    for name in sorted(written):
        print(f"  - {name}")
    if args.emit_markdown:
        cuda_data = load_epoch_ledger(args.ledger_dir, args.cuda_epoch)
        metal_data = load_epoch_ledger(args.ledger_dir, args.metal_epoch)
        print("\n" + emit_markdown_summary(cuda_data, metal_data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
