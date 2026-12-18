#!/usr/bin/env python3
# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
"""Deterministic pure-Python SVG & Markdown report generator from TurboCraft2 Epoch Ledgers.

Generates light & dark publication-grade SVGs directly from
`benchmarks/ledger/epochs/<epoch_id>/<version>/<hardware_sku>.json`:
  - turbocraft2_hero_{light,dark}.svg              (3-pillar README hero: stacked throughput, early-exit yield, scaling curves)
  - turbocraft2_early_exit_funnel_{light,dark}.svg (Early-exit GPU-hour funnel & fixed-budget campaign odds)
  - turbocraft2_early_exit_gates_{light,dark}.svg  (Frozen v1 modality gate map & early-to-final Spearman quality signal)
  - turbocraft2_cold_warm_pareto_{light,dark}.svg (2D Wall/First-Traj vs Warm speedup progress map per scenario)
  - turbocraft2_cold_breakdown_{light,dark}.svg (Measured external wall-clock breakdown, cold + warm-cache apples-to-apples)
  - turbocraft2_cuda_scaling_{light,dark}.svg   (Tier 1 warm step & first-use validation compile speedups across 179/457/617 aa)
  - turbocraft2_capacity_{light,dark}.svg       (Tier 3 forced-unchunked memory & OOM frontier across all tested NVIDIA GPUs)
  - turbocraft2_antibody_{light,dark}.svg       (Supplemental paired VHH & scFv antibody campaigns on RTX PRO 6000)
  - turbocraft2_consumer_gpus_{light,dark}.svg  (Supplemental matched v1.0.2 vs v1.0.3 on physical 16 GB & 24 GB consumer GPUs)
  - turbocraft2_apple_silicon_{light,dark}.svg  (Apple Silicon Metal companion panel vs matching portable Metal fk=off)

Usage:
  python -m benchmarks.plot --ledger-dir benchmarks/ledger --out-dir docs/.assets --emit-markdown
"""
from __future__ import annotations

import argparse
import html
import json
import math
import statistics
from pathlib import Path
from typing import Any

from benchmarks.ledger import load_epoch_ledger
from benchmarks.spec import CUDA13_EPOCH_ID, METAL_EPOCH_ID, UPSTREAM_PARENT_VERSION

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "subpanel": "#ffffff",
        "border": "#e2e8f0",
        "grid": "#e2e8f0",
        "axis": "#cbd5e1",
        "title": "#0f172a",
        "text": "#334155",
        "muted": "#64748b",
        "parent": "#94a3b8",
        "parent_text": "#475569",
        "prev": "#7c3aed",
        "prev_text": "#6d28d9",
        "prev_bar": "#8b5cf6",
        "bar_track": "#e2e8f0",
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
        "emerald": "#059669",
        "emerald_bar": "#10b981",
        "emerald_text": "#047857",
        "amber": "#d97706",
        "amber_bar": "#f59e0b",
        "amber_text": "#b45309",
        "amber_bg": "#fffbeb",
        "amber_border": "#fcd34d",
        "stage_mpnn": "#475569",
        "stage_late": "#64748b",
        "stage_mid": "#94a3b8",
        "stage_early": "#cbd5e1",
    },
    "dark": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "subpanel": "#0f141b",
        "border": "#30363d",
        "grid": "#21262d",
        "axis": "#484f58",
        "title": "#f0f6fc",
        "text": "#c9d1d9",
        "muted": "#8b949e",
        "parent": "#6e7681",
        "parent_text": "#9ca3af",
        "prev": "#a78bfa",
        "prev_text": "#c4b5fd",
        "prev_bar": "#a78bfa",
        "bar_track": "#21262d",
        "teal_0": "#14b8a6",
        "teal_1": "#2dd4bf",
        "teal_text": "#5eead4",
        "pill_bg": "#064e3b",
        "pill_border": "#10b981",
        "pill_text": "#6ee7b7",
        "oom_bg": "#3b1214",
        "oom_stroke": "#f87171",
        "oom_text": "#fca5a5",
        "unlock_fill": "#134e4a",
        "emerald": "#10b981",
        "emerald_bar": "#34d399",
        "emerald_text": "#6ee7b7",
        "amber": "#f59e0b",
        "amber_bar": "#fbbf24",
        "amber_text": "#fcd34d",
        "amber_bg": "#451a03",
        "amber_border": "#d97706",
        "stage_mpnn": "#475569",
        "stage_late": "#475569",
        "stage_mid": "#64748b",
        "stage_early": "#94a3b8",
    },
}

SKU_META: dict[str, dict[str, Any]] = {
    "rtx_pro_6000": {"label": "RTX PRO 6000", "short": "RTX PRO 6000", "vram_gb": "96 GB", "sub": "SM 12.0 · 96 GB", "color": "#0d9488", "order": 1, "fallback_gib": 97887.0 / 1024.0},
    "h100": {"label": "H100 80GB", "short": "H100 PCIe", "vram_gb": "80 GB", "sub": "SM 9.0 · HBM3", "color": "#0284c7", "order": 2, "fallback_gib": 81559.0 / 1024.0},
    "a100": {"label": "A100 80GB", "short": "A100 PCIe", "vram_gb": "80 GB", "sub": "SM 8.0 · SXM4", "color": "#7c3aed", "order": 3, "fallback_gib": 81920.0 / 1024.0},
    "l40s": {"label": "L40S 48GB", "short": "L40S", "vram_gb": "48 GB", "sub": "SM 8.9 · 48 GB", "color": "#d97706", "order": 4, "fallback_gib": 46068.0 / 1024.0},
    "l40": {"label": "L40 48GB", "short": "L40", "vram_gb": "48 GB", "sub": "SM 8.9 · 48 GB", "color": "#d97706", "order": 4, "fallback_gib": 46068.0 / 1024.0},
    "apple": {"label": "Apple M5 Max", "short": "Apple M5 Max", "vram_gb": "128 GB", "sub": "Metal NAX · 128 GB", "color": "#e11d48", "order": 5, "fallback_gib": 128.0},
}


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _sku_info(sku: str, rec: dict[str, Any] | None = None) -> dict[str, Any]:
    s = sku.lower()
    out = {
        "label": sku,
        "short": sku,
        "vram_gb": "",
        "sub": "",
        "color": "#0d9488",
        "order": 99,
        "ceiling_gib": 80.0,
    }
    for prefix, meta in SKU_META.items():
        if prefix in s:
            out = {
                "label": meta["label"],
                "short": meta["short"],
                "vram_gb": meta["vram_gb"],
                "sub": meta["sub"],
                "color": meta["color"],
                "order": meta["order"],
                "ceiling_gib": float(meta["fallback_gib"]),
            }
            if "pcie" in s and prefix == "h100":
                out["sub"] = "SM 9.0 · PCIe"
                out["short"] = "H100 PCIe"
            elif "sxm5" in s and prefix == "h100":
                out["sub"] = "SM 9.0 · SXM5"
                out["short"] = "H100 SXM5"
            elif "pcie" in s and prefix == "a100":
                out["sub"] = "SM 8.0 · PCIe"
                out["short"] = "A100 PCIe"
            break
    # Keep unrounded mib / 1024.0 so downstream formatting rounds once (avoids 79.647 -> 79.65 -> 79.7)
    if rec:
        telem = rec.get("telemetry") or {}
        mib = _finite(telem.get("gpu_memory_total_mib"))
        if mib and mib > 0:
            out["ceiling_gib"] = mib / 1024.0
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


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    th: dict[str, str],
    *,
    size: float = 11.0,
) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" '
        f'fill="{th["pill_bg"]}" stroke="{th["pill_border"]}" stroke-width="1"/>'
        + _text(x + w / 2, y + h * 0.69, label, size=size, weight="700", fill=th["pill_text"], anchor="middle")
    )


def _svg_wrap(w: int, h: int, aria: str, body: str, th: dict[str, str], *, include_hatch: bool = False) -> str:
    hatch = (
        f'<pattern id="hatchEmerald" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="7" height="7" fill="{th["pill_bg"]}"/>'
        f'<line x1="0" y1="0" x2="0" y2="7" stroke="{th["emerald_bar"]}" stroke-width="2.4" stroke-opacity="0.75"/>'
        f'</pattern>'
        f'<pattern id="hatchAmber" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="7" height="7" fill="{th["amber_bg"]}"/>'
        f'<line x1="0" y1="0" x2="0" y2="7" stroke="{th["amber_bar"]}" stroke-width="2.4" stroke-opacity="0.75"/>'
        f'</pattern>'
    ) if include_hatch else ""
    defs = (
        f'<defs>'
        f'<linearGradient id="tc2GradH" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{th["teal_0"]}"/><stop offset="100%" stop-color="{th["teal_1"]}"/>'
        f'</linearGradient>'
        f'{hatch}'
        f'<marker id="arrowHead" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1 L 7 4 L 0 7 z" fill="context-stroke"/>'
        f'</marker>'
        f'</defs>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{_esc(aria)}">\n'
        f'<title>{_esc(aria)}</title>\n'
        f'{defs}\n'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="{th["bg"]}"/>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def _all_paired(data: dict[str, dict[str, Any]], latest: str) -> bool:
    """Return True only when every core campaign present across parent & latest is verified paired."""
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    latest_by_sku = data.get(latest, {})
    if not latest_by_sku:
        return False
    core_cases = ("pdl1_fixed", "pdl1_varlen", "il2r_medium")
    checked = 0
    for sku, rec in latest_by_sku.items():
        pv = rec.get("pairing_verification") or {}
        l_camp = (rec.get("tiers", {}).get("campaign") or {})
        p_camp = (parent_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {})
        for cname in core_cases:
            if (l_camp.get(cname) or {}).get("ok") and (p_camp.get(cname) or {}).get("ok"):
                info = pv.get(cname) or {}
                if not info.get("paired"):
                    return False
                checked += 1
        for info in pv.values():
            if not info.get("paired"):
                return False
    return checked > 0


def _il2r_vram_summary(
    parent_by_sku: dict[str, Any],
    latest_by_sku: dict[str, Any],
    skus: list[str],
) -> tuple[float, float, float, float] | None:
    """Return (min_drop_pct, max_drop_pct, median_parent_gib, median_latest_gib) across all paired SKUs."""
    drops: list[float] = []
    p_vals: list[float] = []
    l_vals: list[float] = []
    for sku in skus:
        pc = (parent_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}
        lc = (latest_by_sku.get(sku, {}).get("tiers", {}).get("campaign") or {}).get("il2r_medium") or {}
        pv = _finite_pos(pc.get("nvml_peak_vram_gib")) if pc.get("ok") else None
        lv = _finite_pos(lc.get("nvml_peak_vram_gib")) if lc.get("ok") else None
        if pv and lv:
            drops.append((1.0 - lv / pv) * 100.0)
            p_vals.append(pv)
            l_vals.append(lv)
    if not drops:
        return None
    return (min(drops), max(drops), float(statistics.median(p_vals)), float(statistics.median(l_vals)))


def _fmt_dur(seconds: float) -> str:
    if seconds >= 180.0:
        return f"{seconds / 60.0:.1f} min"
    if seconds >= 100.0:
        return f"{seconds:.0f} s"
    return f"{seconds:.1f} s"


def _fmt_n_label(n: int, highest_tested: int | None = None) -> str:
    s = f"{n:,}"
    if highest_tested is not None and n == highest_tested:
        return s + "*"
    return s


def render_hero_svg(
    data: dict[str, dict[str, Any]],
    theme: str = "light",
    *,
    ab_data: dict[str, Any] | None = None,
    ee_data: dict[str, Any] | None = None,
) -> str:
    """Render 3-panel protein-designer README Hero SVG from verified ledger + early-exit metrics.

    Layout (v1.2.0 3-pillar mode when `ee_data` is provided):
      - Header: outcome-first headline + unified legend
      - Panel A (top-left): Measured kernel speedups + stacked early-exit throughput on RTX PRO 6000
      - Panel B (top-right): Empirical early-exit accepted & elite (i_pTM >= 0.80) yield across 7 modalities
      - Panel C (bottom full-width): Memory & warm step speed up to 1,280 aa across 48–96 GB GPUs
    """
    th = THEMES[theme]
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    display_ver = "v1.2.0" if ee_data else latest
    prev_ver = None if ee_data else (versions[-2] if (len(versions) >= 3 and versions[-2] != UPSTREAM_PARENT_VERSION) else None)
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    prev_by_sku = data.get(prev_ver, {}) if prev_ver else {}
    latest_by_sku = data.get(latest, {})

    hero_sku = next((s for s in skus if "rtx_pro_6000" in s.lower()), skus[0] if skus else "")
    hero_label = _sku_info(hero_sku)["short"] if hero_sku else "Reference GPU"

    # Gather hero campaign rows dynamically from verified JSON
    p_camp = (parent_by_sku.get(hero_sku, {}).get("tiers", {}).get("campaign") or {})
    v1_camp = (prev_by_sku.get(hero_sku, {}).get("tiers", {}).get("campaign") or {})
    v2_camp = (latest_by_sku.get(hero_sku, {}).get("tiers", {}).get("campaign") or {})

    ab_cases = (ab_data.get("cases") or {}) if isinstance(ab_data, dict) else {}
    vhh_entry = ab_cases.get("pdl1_vhh") or {}
    vhh_p = vhh_entry.get(UPSTREAM_PARENT_VERSION) or {}
    vhh_v1 = vhh_entry.get(prev_ver) or {} if prev_ver else {}
    vhh_v2 = vhh_entry.get(latest) or {}
    scfv_entry = ab_cases.get("pdl1_scfv") or {}
    scfv_p = scfv_entry.get(UPSTREAM_PARENT_VERSION) or {}
    scfv_v2 = scfv_entry.get(latest) or {}

    ee_mods = (ee_data.get("by_modality") or {}) if isinstance(ee_data, dict) else {}
    ee_hist = (ee_data.get("historical_boundary_crosscheck") or {}) if isinstance(ee_data, dict) else {}
    vhh_s_mult = 1.0 + float((ee_mods.get("vhh") or {}).get("safe", {}).get("hits_gain_pct", 0.0)) / 100.0
    vhh_b_mult = 1.0 + float((ee_mods.get("vhh") or {}).get("balanced", {}).get("hits_gain_pct", 0.0)) / 100.0
    scfv_s_mult = 1.0 + float((ee_mods.get("scfv") or {}).get("safe", {}).get("hits_gain_pct", 0.0)) / 100.0
    scfv_b_mult = 1.0 + float((ee_mods.get("scfv") or {}).get("balanced", {}).get("hits_gain_pct", 0.0)) / 100.0
    bind_s_mult = 1.0 + float((ee_hist.get("binder_non_ft") or {}).get("safe_hits_gain_pct", 0.0)) / 100.0
    bind_b_mult = 1.0 + float((ee_hist.get("binder_non_ft") or {}).get("balanced_hits_gain_pct", 0.0)) / 100.0

    matrix_rows: list[dict[str, Any]] = []

    # Row 1 (lead with VHH when ee_data is active for instant punch; otherwise PD-L1 varlen first)
    vhh_p_hr = _finite_pos(vhh_p.get("warm_throughput_traj_hr")) if vhh_p.get("ok") else None
    vhh_v1_hr = _finite_pos(vhh_v1.get("warm_throughput_traj_hr")) if vhh_v1.get("ok") else None
    vhh_v2_hr = _finite_pos(vhh_v2.get("warm_throughput_traj_hr")) if vhh_v2.get("ok") else None
    vhh_v2_wall = _finite_pos(vhh_v2.get("process_wall_s")) if vhh_v2.get("ok") else None
    var_p = _finite_pos((p_camp.get("pdl1_varlen") or {}).get("process_wall_s"))
    var_v1 = _finite_pos((v1_camp.get("pdl1_varlen") or {}).get("process_wall_s"))
    var_v2 = _finite_pos((v2_camp.get("pdl1_varlen") or {}).get("process_wall_s"))
    var_v2_ttfd = _finite_pos((v2_camp.get("pdl1_varlen") or {}).get("ttfd_s"))
    scfv_p_wall = _finite_pos(scfv_p.get("process_wall_s")) if scfv_p.get("ok") else None
    scfv_v2_wall = _finite_pos(scfv_v2.get("process_wall_s")) if scfv_v2.get("ok") else None
    scfv_pv = _finite_pos(scfv_p.get("nvml_peak_vram_gib")) if scfv_p.get("ok") else None
    scfv_lv = _finite_pos(scfv_v2.get("nvml_peak_vram_gib")) if scfv_v2.get("ok") else None
    fix_p = _finite_pos((p_camp.get("pdl1_fixed") or {}).get("ttfd_s"))
    fix_v1 = _finite_pos((v1_camp.get("pdl1_fixed") or {}).get("ttfd_s"))
    fix_v2 = _finite_pos((v2_camp.get("pdl1_fixed") or {}).get("ttfd_s"))
    fix_v2_cached = _finite_pos((((v2_camp.get("pdl1_fixed") or {}).get("prewarmed_after_design") or {}).get("ttfd_s")))
    il2_p = _finite_pos((p_camp.get("il2r_medium") or {}).get("process_wall_s"))
    il2_v1 = _finite_pos((v1_camp.get("il2r_medium") or {}).get("process_wall_s"))
    il2_v2 = _finite_pos((v2_camp.get("il2r_medium") or {}).get("process_wall_s"))
    il2_pv = _finite_pos((p_camp.get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
    il2_lv = _finite_pos((v2_camp.get("il2r_medium") or {}).get("nvml_peak_vram_gib"))
    aw_p = _finite_pos((p_camp.get("pdl1_auto_workers") or {}).get("process_wall_s"))
    aw_v1 = _finite_pos((v1_camp.get("pdl1_auto_workers") or {}).get("process_wall_s"))
    aw_v2 = _finite_pos((v2_camp.get("pdl1_auto_workers") or {}).get("process_wall_s"))
    aw_pv = _finite_pos((p_camp.get("pdl1_auto_workers") or {}).get("nvml_peak_vram_gib"))
    aw_lv = _finite_pos((v2_camp.get("pdl1_auto_workers") or {}).get("nvml_peak_vram_gib"))
    aw_wp = (p_camp.get("pdl1_auto_workers") or {}).get("effective_workers") or 6
    aw_wl = (v2_camp.get("pdl1_auto_workers") or {}).get("effective_workers") or 1

    if ee_data:
        if vhh_p_hr and vhh_v2_hr and "rtx_pro_6000" in hero_sku.lower():
            g0 = vhh_v2_hr / vhh_p_hr
            matrix_rows.append({
                "title": "PD-L1 + VHH nanobody",
                "sub": f"242–244 aa · warm rate ↑ ({g0:.2f}× lossless)",
                "p_val": vhh_p_hr,
                "v2_val": vhh_v2_hr,
                "p_str": f"{vhh_p_hr:.1f}/hr",
                "v2_str": f"{vhh_v2_hr:.1f}/hr",
                "ee_str": f"{vhh_v2_hr * vhh_s_mult:.1f} / {vhh_v2_hr * vhh_b_mult:.1f}/hr",
                "gain": g0,
                "gain_safe": g0 * vhh_s_mult,
                "gain_bal": g0 * vhh_b_mult,
            })
        if var_p and var_v2:
            g0 = var_p / var_v2
            sub_txt = f"[60–100 aa], 4t · wall ↓ ({g0:.2f}× lossless · 1st {var_v2_ttfd:.0f} s)" if var_v2_ttfd else f"[60–100 aa], 4t · wall ↓ ({g0:.2f}× lossless)"
            matrix_rows.append({
                "title": "PD-L1, variable length",
                "sub": sub_txt,
                "p_val": var_p,
                "v2_val": var_v2,
                "p_str": f"{var_p / 60.0:.1f} min",
                "v2_str": f"{var_v2 / 60.0:.1f} min",
                "ee_str": f"{g0 * bind_s_mult:.2f}× / {g0 * bind_b_mult:.2f}×",
                "gain": g0,
                "gain_safe": g0 * bind_s_mult,
                "gain_bal": g0 * bind_b_mult,
            })
        if scfv_p_wall and scfv_v2_wall and "rtx_pro_6000" in hero_sku.lower():
            g0 = scfv_p_wall / scfv_v2_wall
            drop_s = (1.0 - scfv_lv / scfv_pv) * 100.0 if (scfv_pv and scfv_lv) else 59.0
            matrix_rows.append({
                "title": "PD-L1 + scFv (H+L)",
                "sub": f"338–342 aa, 2t · {g0:.2f}× lossless · −{drop_s:.0f}% VRAM",
                "p_val": scfv_p_wall,
                "v2_val": scfv_v2_wall,
                "p_str": f"{scfv_p_wall / 60.0:.1f} min",
                "v2_str": f"{scfv_v2_wall / 60.0:.1f} min",
                "ee_str": f"{g0 * scfv_s_mult:.2f}× / {g0 * scfv_b_mult:.2f}×",
                "gain": g0,
                "gain_safe": g0 * scfv_s_mult,
                "gain_bal": g0 * scfv_b_mult,
            })
        if il2_p and il2_v2:
            g0 = il2_p / il2_v2
            drop_pct = (1.0 - il2_lv / il2_pv) * 100.0 if (il2_pv and il2_lv) else 71.0
            matrix_rows.append({
                "title": "IL-2R receptor",
                "sub": f"457 aa, 2t · {il2_pv:.1f}→{il2_lv:.1f} GiB (−{drop_pct:.0f}%)" if (il2_pv and il2_lv) else "457 aa, 2t · total wall ↓",
                "p_val": il2_p,
                "v2_val": il2_v2,
                "p_str": f"{il2_p / 60.0:.1f} min",
                "v2_str": f"{il2_v2 / 60.0:.1f} min",
                "ee_str": f"{g0 * bind_s_mult:.2f}× / {g0 * bind_b_mult:.2f}×",
                "gain": g0,
                "gain_safe": g0 * bind_s_mult,
                "gain_bal": g0 * bind_b_mult,
            })
        if fix_p and fix_v2:
            g0 = fix_p / fix_v2
            matrix_rows.append({
                "title": "PD-L1, cold start",
                "sub": f"179 aa, empty cache · 1st traj ↓ ({fix_v2_cached:.1f} s cached)" if fix_v2_cached else "179 aa, empty cache · 1st traj ↓",
                "p_val": fix_p,
                "v2_val": fix_v2,
                "p_str": f"{fix_p:.0f} s",
                "v2_str": f"{fix_v2:.1f} s",
                "ee_str": "engine only",
                "gain": g0,
                "gain_safe": None,
                "gain_bal": None,
            })
    else:
        if var_p and var_v2:
            sub_txt = (
                f"[60–100 aa], 4t × 2 refolds · wall ↓ (1st traj {var_v2_ttfd:.1f} s)"
                if var_v2_ttfd
                else "[60–100 aa], 4t × 2 refolds · total wall ↓"
            )
            matrix_rows.append({
                "title": "PD-L1, variable length",
                "sub": sub_txt,
                "p_val": var_p,
                "v1_val": var_v1,
                "v2_val": var_v2,
                "p_str": f"{var_p / 60.0:.1f} min",
                "v1_str": f"{var_v1 / 60.0:.1f} min" if var_v1 else "—",
                "v2_str": f"{var_v2 / 60.0:.1f} min",
                "gain": var_p / var_v2,
                "higher_is_better": False,
            })
        if vhh_p_hr and vhh_v2_hr and "rtx_pro_6000" in hero_sku.lower():
            sub_txt = (
                f"242–244 aa, 2t · 2nd-traj rate ↑ ({vhh_v2_wall / 60.0:.1f} min wall)"
                if vhh_v2_wall
                else "242–244 aa, 2t · 2nd-traj rate ↑"
            )
            matrix_rows.append({
                "title": "PD-L1 + VHH nanobody†",
                "sub": sub_txt,
                "p_val": vhh_p_hr,
                "v1_val": vhh_v1_hr,
                "v2_val": vhh_v2_hr,
                "p_str": f"{vhh_p_hr:.1f}/hr",
                "v1_str": f"{vhh_v1_hr:.1f}/hr" if vhh_v1_hr else "—",
                "v2_str": f"{vhh_v2_hr:.1f}/hr",
                "gain": vhh_v2_hr / vhh_p_hr,
                "higher_is_better": True,
            })
        if fix_p and fix_v2:
            sub_txt = (
                f"179 aa, empty cache · 1st traj ↓ ({fix_v2_cached:.1f} s cached)"
                if fix_v2_cached
                else "179 aa, empty cache · 1st traj ↓"
            )
            matrix_rows.append({
                "title": "PD-L1, cold start",
                "sub": sub_txt,
                "p_val": fix_p,
                "v1_val": fix_v1,
                "v2_val": fix_v2,
                "p_str": f"{fix_p:.0f} s",
                "v1_str": f"{fix_v1:.0f} s" if fix_v1 else "—",
                "v2_str": f"{fix_v2:.1f} s",
                "gain": fix_p / fix_v2,
                "higher_is_better": False,
            })
        if il2_p and il2_v2:
            if il2_pv and il2_lv:
                drop_pct = (1.0 - il2_lv / il2_pv) * 100.0
                sub_txt = f"457 aa, 2t · wall ↓ · {il2_pv:.1f}→{il2_lv:.1f} GiB (-{drop_pct:.0f}%)"
            else:
                sub_txt = "457 aa, 2t × 2 refolds · total wall ↓"
            matrix_rows.append({
                "title": "IL-2R receptor",
                "sub": sub_txt,
                "p_val": il2_p,
                "v1_val": il2_v1,
                "v2_val": il2_v2,
                "p_str": f"{il2_p / 60.0:.1f} min",
                "v1_str": f"{il2_v1 / 60.0:.1f} min" if il2_v1 else "—",
                "v2_str": f"{il2_v2 / 60.0:.1f} min",
                "gain": il2_p / il2_v2,
                "higher_is_better": False,
            })
        if aw_p and aw_v2:
            if aw_pv and aw_lv:
                drop_aw = (1.0 - aw_lv / aw_pv) * 100.0
                sub_txt = f"6t, {aw_wp}w→{aw_wl}w · wall ↓ · {aw_pv:.1f}→{aw_lv:.1f} GiB (-{drop_aw:.0f}%)"
            else:
                sub_txt = f"6t, {aw_wp}w→{aw_wl}w · total wall ↓"
            matrix_rows.append({
                "title": "PD-L1, default workers",
                "sub": sub_txt,
                "p_val": aw_p,
                "v1_val": aw_v1,
                "v2_val": aw_v2,
                "p_str": f"{aw_p / 60.0:.1f} min",
                "v1_str": f"{aw_v1 / 60.0:.1f} min" if aw_v1 else "—",
                "v2_str": f"{aw_v2 / 60.0:.1f} min",
                "gain": aw_p / aw_v2,
                "higher_is_better": False,
            })

    # Dynamic result-first title
    if ee_data and var_p and var_v2 and vhh_p_hr and vhh_v2_hr and "rtx_pro_6000" in hero_sku.lower():
        vhh_bal_x = (vhh_v2_hr / vhh_p_hr) * vhh_b_mult
        var_bal_x = (var_p / var_v2) * bind_b_mult
        headline = f"Up to {vhh_bal_x:.2f}× VHH throughput · {var_p / var_v2:.2f}×–{var_bal_x:.2f}× PD-L1 campaigns"
        sub_hdr = (
            f"TurboCraft2 {display_ver} vs. upstream BindCraft2 ({UPSTREAM_PARENT_VERSION}) · "
            "Measured kernel speed + projected early-exit pruning (safe default / balanced) · up to 1,280 aa"
        )
    elif var_p and var_v2 and vhh_p_hr and vhh_v2_hr and "rtx_pro_6000" in hero_sku.lower():
        headline = f"{var_p / var_v2:.2f}× faster PD-L1 campaigns · {vhh_v2_hr / vhh_p_hr:.2f}× warm VHH throughput"
        sub_hdr = (
            f"TurboCraft2 {display_ver} vs. upstream BindCraft2 ({UPSTREAM_PARENT_VERSION}) · "
            + ("1:1 paired 140-round campaigns & largest tested complexes across NVIDIA GPUs" if _all_paired(data, latest) else "140-round campaigns & largest tested complexes across NVIDIA GPUs")
        )
    elif var_p and var_v2:
        headline = f"{var_p / var_v2:.2f}× faster PD-L1 binder campaigns on {hero_label}"
        sub_hdr = f"TurboCraft2 {display_ver} vs. upstream BindCraft2 ({UPSTREAM_PARENT_VERSION}) · 140-round campaigns & largest tested complexes"
    else:
        headline = f"TurboCraft2 ({display_ver}) vs. Upstream BindCraft2 ({UPSTREAM_PARENT_VERSION})"
        sub_hdr = f"TurboCraft2 {display_ver} vs. upstream BindCraft2 ({UPSTREAM_PARENT_VERSION})"

    W, H = 1200, 756
    parts: list[str] = []

    # Header + unified single-meaning legend
    parts.append(_text(24, 34, headline, size=20.0, weight="700", fill=th["title"]))
    parts.append(_text(24, 54, sub_hdr, size=11.3, fill=th["muted"]))

    leg_y = 28.0
    if ee_data:
        parts.append(f'<rect x="740" y="{leg_y - 5.5:.1f}" width="11" height="11" rx="2.5" fill="{th["parent"]}"/>')
        parts.append(_text(756, leg_y + 3.5, UPSTREAM_PARENT_VERSION, size=10.8, weight="600", fill=th["parent_text"]))
        parts.append(f'<circle cx="834" cy="{leg_y:.1f}" r="5.2" fill="{th["teal_1"]}"/>')
        parts.append(_text(845, leg_y + 3.5, f"{display_ver} engine", size=10.8, weight="700", fill=th["teal_text"]))
        parts.append(f'<rect x="932" y="{leg_y - 5.5:.1f}" width="11" height="11" rx="2.5" fill="{th["emerald_bar"]}"/>')
        parts.append(_text(948, leg_y + 3.5, "+ safe (default)", size=10.8, weight="700", fill=th["emerald_text"]))
        parts.append(f'<rect x="1044" y="{leg_y - 5.5:.1f}" width="11" height="11" rx="2.5" fill="{th["amber_bar"]}"/>')
        parts.append(_text(1060, leg_y + 3.5, "+ balanced", size=10.8, weight="700", fill=th["amber_text"]))
        parts.append(_text(1134, leg_y + 4.0, "✕", size=11.5, weight="700", fill=th["oom_text"]))
        parts.append(_text(1147, leg_y + 3.5, "OOM", size=10.6, weight="600", fill=th["oom_text"]))
    elif prev_ver:
        parts.append(f'<rect x="752" y="{leg_y - 5.5:.1f}" width="11" height="11" rx="2.5" fill="{th["parent"]}"/>')
        parts.append(_text(769, leg_y + 3.5, UPSTREAM_PARENT_VERSION, size=11.2, weight="600", fill=th["parent_text"]))
        parts.append(f'<rect x="850" y="{leg_y - 5.5:.1f}" width="11" height="11" rx="2" fill="none" stroke="{th["prev"]}" stroke-width="2.1"/>')
        parts.append(_text(868, leg_y + 3.5, prev_ver, size=11.2, weight="600", fill=th["prev_text"]))
        parts.append(f'<circle cx="932" cy="{leg_y:.1f}" r="5.5" fill="{th["teal_1"]}"/>')
        parts.append(_text(944, leg_y + 3.5, display_ver, size=11.2, weight="700", fill=th["teal_text"]))
        parts.append(_text(1010, leg_y + 4.0, "✕", size=12.0, weight="700", fill=th["oom_text"]))
        parts.append(_text(1024, leg_y + 3.5, "OOM / error / guard", size=11.0, weight="600", fill=th["oom_text"]))
    else:
        parts.append(f'<rect x="840" y="{leg_y - 5.5:.1f}" width="11" height="11" rx="2.5" fill="{th["parent"]}"/>')
        parts.append(_text(857, leg_y + 3.5, UPSTREAM_PARENT_VERSION, size=11.2, weight="600", fill=th["parent_text"]))
        parts.append(f'<circle cx="944" cy="{leg_y:.1f}" r="5.5" fill="{th["teal_1"]}"/>')
        parts.append(_text(956, leg_y + 3.5, display_ver, size=11.2, weight="700", fill=th["teal_text"]))
        parts.append(_text(1022, leg_y + 4.0, "✕", size=12.0, weight="700", fill=th["oom_text"]))
        parts.append(_text(1036, leg_y + 3.5, "OOM / error / guard", size=11.0, weight="600", fill=th["oom_text"]))

    # === TOP-LEFT PANEL A: End-to-End Campaign Matrix ===
    ax, ay, aw, ah = 20, 72, 682, 286
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    if ee_data:
        parts.append(_text(ax + 16, ay + 24, f"A. End-to-end throughput on {hero_label} (engine + early exit*)", size=13.5, weight="700", fill=th["title"]))
        c_p, c_v2, c_ee, c_pill = ax + 278, ax + 362, ax + 458, ax + 586
        parts.append(_text(ax + 16, ay + 45, "Workload & metric", size=10.1, weight="600", fill=th["muted"]))
        parts.append(_text(c_p, ay + 45, UPSTREAM_PARENT_VERSION, size=10.1, weight="700", fill=th["parent_text"]))
        parts.append(_text(c_v2, ay + 45, f"{display_ver} engine", size=10.1, weight="700", fill=th["teal_text"]))
        parts.append(_text(c_ee, ay + 45, "+ early exit (safe / bal)", size=10.1, weight="700", fill=th["emerald_text"]))
        parts.append(_text(c_pill + 41, ay + 45, f"vs. {UPSTREAM_PARENT_VERSION}", size=10.1, weight="600", fill=th["muted"], anchor="middle"))
        parts.append(f'<line x1="{ax + 16}" y1="{ay + 53}" x2="{ax + aw - 16}" y2="{ay + 53}" stroke="{th["border"]}" stroke-width="1"/>')
        if matrix_rows:
            y_start = ay + 56
            row_h = (ah - 64) / len(matrix_rows)
            max_gain_scale = max((r.get("gain_bal") or r["gain"] for r in matrix_rows), default=4.2)
            for idx, r in enumerate(matrix_rows):
                ry = y_start + idx * row_h
                cy = ry + row_h * 0.5
                if idx > 0:
                    parts.append(f'<line x1="{ax + 16}" y1="{ry:.1f}" x2="{ax + aw - 16}" y2="{ry:.1f}" stroke="{th["grid"]}" stroke-width="0.9"/>')
                parts.append(_text(ax + 16, cy - 3.0, r["title"], size=11.4, weight="700", fill=th["title"]))
                parts.append(_text(ax + 16, cy + 11.5, r["sub"], size=9.0, fill=th["muted"]))

                # b972681 column
                parts.append(_text(c_p, cy - 1.5, r["p_str"], size=11.5, weight="600", fill=th["parent_text"]))
                by_bar = cy + 6.0
                bw_p = 70.0
                parts.append(f'<rect x="{c_p:.1f}" y="{by_bar:.1f}" width="{bw_p:.1f}" height="6.2" rx="3.1" fill="{th["bar_track"]}"/>')
                parts.append(f'<rect x="{c_p:.1f}" y="{by_bar:.1f}" width="{bw_p * (1.0 / max_gain_scale):.1f}" height="6.2" rx="3.1" fill="{th["parent"]}"/>')

                # v1.2.0 lossless engine column
                parts.append(_text(c_v2, cy - 1.5, r["v2_str"], size=11.6, weight="700", fill=th["teal_text"]))
                bw_v2 = 82.0
                parts.append(f'<rect x="{c_v2:.1f}" y="{by_bar:.1f}" width="{bw_v2:.1f}" height="6.2" rx="3.1" fill="{th["bar_track"]}"/>')
                parts.append(f'<rect x="{c_v2:.1f}" y="{by_bar:.1f}" width="{max(6.0, bw_v2 * (r["gain"] / max_gain_scale)):.1f}" height="6.2" rx="3.1" fill="url(#tc2GradH)"/>')

                # + early exit stacked bar column
                bw_ee = 114.0
                if r.get("gain_safe") and r.get("gain_bal"):
                    parts.append(_text(c_ee, cy - 1.5, r["ee_str"], size=10.8, weight="700", fill=th["emerald_text"]))
                    parts.append(f'<rect x="{c_ee:.1f}" y="{by_bar:.1f}" width="{bw_ee:.1f}" height="6.8" rx="3.4" fill="{th["bar_track"]}"/>')
                    w_bal = max(8.0, bw_ee * (r["gain_bal"] / max_gain_scale))
                    w_safe = max(6.0, bw_ee * (r["gain_safe"] / max_gain_scale))
                    w_eng = max(4.0, bw_ee * (r["gain"] / max_gain_scale))
                    parts.append(f'<rect x="{c_ee:.1f}" y="{by_bar:.1f}" width="{w_bal:.1f}" height="6.8" rx="3.4" fill="{th["amber_bar"]}"/>')
                    parts.append(f'<rect x="{c_ee:.1f}" y="{by_bar:.1f}" width="{w_safe:.1f}" height="6.8" rx="3.4" fill="{th["emerald_bar"]}"/>')
                    parts.append(f'<rect x="{c_ee:.1f}" y="{by_bar:.1f}" width="{w_eng:.1f}" height="6.8" rx="3.4" fill="url(#tc2GradH)"/>')
                    pill_txt = f"{r['gain_safe']:.2f}–{r['gain_bal']:.2f}×"
                    parts.append(_pill(c_pill, cy - 12.0, 82.0, 24.0, pill_txt, th, size=10.6))
                else:
                    parts.append(_text(c_ee, cy + 2.5, r["ee_str"], size=10.0, weight="500", fill=th["muted"]))
                    parts.append(_pill(c_pill, cy - 12.0, 82.0, 24.0, f"{r['gain']:.2f}×", th, size=10.8))
    else:
        parts.append(_text(ax + 16, ay + 24, f"A. End-to-end binder campaigns on {hero_label}", size=13.8, weight="700", fill=th["title"]))

        c_p, c_v1, c_v2, c_pill = ax + 318, ax + 412, ax + 506, ax + 598
        bar_w_max = 76.0
        parts.append(_text(ax + 16, ay + 45, "Workload & metric", size=10.3, weight="600", fill=th["muted"]))
        parts.append(_text(c_p, ay + 45, UPSTREAM_PARENT_VERSION, size=10.3, weight="700", fill=th["parent_text"]))
        if prev_ver:
            parts.append(_text(c_v1, ay + 45, prev_ver, size=10.3, weight="700", fill=th["prev_text"]))
        parts.append(_text(c_v2, ay + 45, latest, size=10.3, weight="700", fill=th["teal_text"]))
        parts.append(_text(c_pill + 36, ay + 45, f"vs. {UPSTREAM_PARENT_VERSION}", size=10.3, weight="600", fill=th["muted"], anchor="middle"))
        parts.append(f'<line x1="{ax + 16}" y1="{ay + 53}" x2="{ax + aw - 16}" y2="{ay + 53}" stroke="{th["border"]}" stroke-width="1"/>')

        if matrix_rows:
            y_start = ay + 56
            row_h = (ah - 64) / len(matrix_rows)
            for idx, r in enumerate(matrix_rows):
                ry = y_start + idx * row_h
                cy = ry + row_h * 0.5
                if idx > 0:
                    parts.append(f'<line x1="{ax + 16}" y1="{ry:.1f}" x2="{ax + aw - 16}" y2="{ry:.1f}" stroke="{th["grid"]}" stroke-width="0.9"/>')
                parts.append(_text(ax + 16, cy - 3.0, r["title"], size=11.6, weight="700", fill=th["title"]))
                parts.append(_text(ax + 16, cy + 11.5, r["sub"], size=9.2, fill=th["muted"]))

                vals_for_scale = [v for v in (r["p_val"], r["v1_val"], r["v2_val"]) if v is not None]
                row_max = max(vals_for_scale) if vals_for_scale else 1.0

                def _draw_micro_bar(x_col: float, val: float | None, val_str: str, fill_col: str, txt_col: str, bold: bool = False) -> None:
                    parts.append(_text(x_col, cy - 1.5, val_str, size=12.0, weight="700" if bold else "600", fill=txt_col))
                    by_bar = cy + 6.0
                    parts.append(f'<rect x="{x_col:.1f}" y="{by_bar:.1f}" width="{bar_w_max:.1f}" height="6.5" rx="3.2" fill="{th["bar_track"]}"/>')
                    if val is not None and row_max > 0:
                        w_fill = max(4.0, bar_w_max * (val / row_max))
                        parts.append(f'<rect x="{x_col:.1f}" y="{by_bar:.1f}" width="{w_fill:.1f}" height="6.5" rx="3.2" fill="{fill_col}"/>')

                _draw_micro_bar(c_p, r["p_val"], r["p_str"], th["parent"], th["parent_text"])
                if prev_ver:
                    _draw_micro_bar(c_v1, r["v1_val"], r["v1_str"], th["prev_bar"], th["prev_text"])
                _draw_micro_bar(c_v2, r["v2_val"], r["v2_str"], "url(#tc2GradH)", th["teal_text"], bold=True)
                parts.append(_pill(c_pill, cy - 12.0, 72.0, 24.0, f"{r['gain']:.2f}×", th, size=11.2))
        else:
            parts.append(_text(ax + aw / 2, ay + ah / 2, "Pending paired campaign ledger data", size=11.5, fill=th["muted"], anchor="middle"))

    # === TOP-RIGHT PANEL B: v1.2.0 Early-Exit Yield Across Modalities (or Capacity Dumbbell fallback) ===
    bx, by, bw, bh = 716, 72, 464, 286
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    if ee_data:
        csum = ee_data.get("corpus_summary") or {}
        agg7 = ee_data.get("active_7_aggregate") or {}
        tot_tr = int(csum.get("total_trajectories_analyzed", 36313))
        parts.append(_text(bx + 16, by + 24, "B. Early-exit hits & elite (i_pTM ≥ 0.80) / GPU-hr", size=13.5, weight="700", fill=th["title"]))
        parts.append(_text(bx + 16, by + 41, f"{tot_tr:,} trajectories · safe (default): 695/695 & 97/97 #1 kept", size=9.6, fill=th["muted"]))

        mod_rows = [
            ("ARP", ee_mods["arp"]["safe"]["hits_gain_pct"], ee_mods["arp"]["balanced"]["hits_gain_pct"], ee_mods["arp"]["balanced"]["elite_gain_pct"]),
            ("VHH", ee_mods["vhh"]["safe"]["hits_gain_pct"], ee_mods["vhh"]["balanced"]["hits_gain_pct"], ee_mods["vhh"]["balanced"]["elite_gain_pct"]),
            ("binder†", ee_hist["binder_non_ft"]["safe_hits_gain_pct"], ee_hist["binder_non_ft"]["balanced_hits_gain_pct"], ee_hist["binder_non_ft"]["balanced_elite_gain_pct"]),
            ("scFv", ee_mods["scfv"]["safe"]["hits_gain_pct"], ee_mods["scfv"]["balanced"]["hits_gain_pct"], ee_mods["scfv"]["balanced"]["elite_gain_pct"]),
            ("cyclic_pep", ee_mods["cyclic_peptide"]["safe"]["hits_gain_pct"], ee_mods["cyclic_peptide"]["balanced"]["hits_gain_pct"], ee_mods["cyclic_peptide"]["balanced"]["elite_gain_pct"]),
            ("peptide", ee_mods["peptide"]["safe"]["hits_gain_pct"], ee_mods["peptide"]["balanced"]["hits_gain_pct"], ee_mods["peptide"]["balanced"]["elite_gain_pct"]),
            ("Fab", ee_mods["fab"]["safe"]["hits_gain_pct"], ee_mods["fab"]["balanced"]["hits_gain_pct"], ee_mods["fab"]["balanced"]["elite_gain_pct"]),
        ]
        bx0, bx1 = bx + 86.0, bx + bw - 138.0
        by_top, by_bot = by + 56.0, by + bh - 44.0
        max_pct = 28.0

        def _xp(pct: float) -> float:
            return bx0 + (bx1 - bx0) * (max(0.0, pct) / max_pct)

        for tick in (0, 10, 20, 25):
            xx = _xp(float(tick))
            parts.append(f'<line x1="{xx:.1f}" y1="{by_top:.1f}" x2="{xx:.1f}" y2="{by_bot:.1f}" stroke="{th["axis"] if tick == 0 else th["grid"]}" stroke-width="0.9"/>')
            parts.append(_text(xx, by_bot + 13.0, f"+{tick}%", size=8.8, fill=th["muted"], anchor="middle"))

        r_step = (by_bot - by_top) / len(mod_rows)
        for idx, (mlbl, s_g, b_g, e_g) in enumerate(mod_rows):
            cy = by_top + idx * r_step + r_step * 0.5
            parts.append(_text(bx0 - 8.0, cy + 3.5, mlbl, size=10.5, weight="700", fill=th["title"], anchor="end"))
            bh_bar = 10.5
            parts.append(f'<rect x="{bx0:.1f}" y="{cy - bh_bar / 2:.1f}" width="{bx1 - bx0:.1f}" height="{bh_bar:.1f}" rx="4" fill="{th["bar_track"]}"/>')
            parts.append(f'<rect x="{bx0:.1f}" y="{cy - bh_bar / 2:.1f}" width="{max(4.0, _xp(b_g) - bx0):.1f}" height="{bh_bar:.1f}" rx="4" fill="{th["amber_bar"]}"/>')
            parts.append(f'<rect x="{bx0:.1f}" y="{cy - bh_bar / 2:.1f}" width="{max(4.0, _xp(s_g) - bx0):.1f}" height="{bh_bar:.1f}" rx="4" fill="{th["emerald_bar"]}"/>')
            # Diamond marker where elite >=0.80 gain exceeds accepted gain
            if e_g > b_g + 0.3:
                xe = _xp(e_g)
                parts.append(f'<polygon points="{xe:.1f},{cy - 5.2:.1f} {xe + 4.8:.1f},{cy:.1f} {xe:.1f},{cy + 5.2:.1f} {xe - 4.8:.1f},{cy:.1f}" fill="{th["title"]}" stroke="{th["panel"]}" stroke-width="1"/>')
            lbl = f"+{s_g:.1f} / +{b_g:.1f}%"
            if e_g > b_g + 0.3:
                lbl += f" (◆+{e_g:.1f})"
            parts.append(_text(bx1 + 6.0, cy + 3.4, lbl, size=9.0 if e_g > b_g + 0.3 else 9.6, weight="700", fill=th["text"]))

        s_agg = float((agg7.get("safe") or {}).get("hits_gain_pct", 9.24))
        b_agg = float((agg7.get("balanced") or {}).get("hits_gain_pct", 13.92))
        e_agg = float((agg7.get("balanced") or {}).get("elite_gain_pct", 13.84))
        parts.append(
            _text(
                bx + bw / 2.0,
                by + bh - 11.0,
                f"Active-7 avg: +{s_agg:.1f}% safe (283/283 elite) · +{b_agg:.1f}% bal (+{e_agg:.1f}% elite, 282/283) · ◆ elite",
                size=8.9,
                weight="600",
                fill=th["muted"],
                anchor="middle",
            )
        )
    else:
        parts.append(_text(bx + 16, by + 24, "B. Longest tested unchunked design step", size=13.8, weight="700", fill=th["title"]))
        parts.append(_text(bx + 16, by + 41, f"Total residues (target + binder) · gain vs. {UPSTREAM_PARENT_VERSION} · *highest tested", size=9.8, fill=th["muted"]))

        # Order from smallest VRAM class to largest (L40 -> A100 -> H100 -> RTX PRO 6000)
        cap_rows: list[dict[str, Any]] = []
        for sku in sorted(skus, key=lambda s: (int(round(_sku_info(s, latest_by_sku.get(s))["ceiling_gib"] / 8.0) * 8), -_sku_info(s)["order"])):
            p_cap = (parent_by_sku.get(sku, {}).get("tiers", {}).get("capacity") or {})
            v1_cap = (prev_by_sku.get(sku, {}).get("tiers", {}).get("capacity") or {})
            v2_cap = (latest_by_sku.get(sku, {}).get("tiers", {}).get("capacity") or {})
            p_max = p_cap.get("max_unchunked_tested_ok")
            v1_max = v1_cap.get("max_unchunked_tested_ok")
            v2_max = v2_cap.get("max_unchunked_tested_ok")
            if isinstance(p_max, int) and isinstance(v2_max, int):
                rungs_v2 = v2_cap.get("rungs") or []
                highest_rung = max((int(r["total_len"]) for r in rungs_v2 if "total_len" in r), default=v2_max)
                v2_is_ceiling = (v2_max == highest_rung and not any(int(r.get("total_len", 0)) > v2_max for r in rungs_v2))
                meta = _sku_info(sku, latest_by_sku.get(sku))
                cap_rows.append({
                    "sku": sku,
                    "label": meta["short"],
                    "vram": meta["vram_gb"] or f"{meta['ceiling_gib']:.0f} GiB",
                    "p_max": p_max,
                    "v1_max": v1_max if isinstance(v1_max, int) else None,
                    "v2_max": v2_max,
                    "is_ceiling": v2_is_ceiling,
                })

        if cap_rows:
            tx0, tx1 = bx + 116, bx + bw - 82
            ty_top, ty_bot = by + 62, by + bh - 50
            max_axis_n = max(1320, max(r["v2_max"] for r in cap_rows) + 40)

            def _xt(n_val: int) -> float:
                return tx0 + (tx1 - tx0) * (n_val / float(max_axis_n))

            for tick in (0, 617, 896, 1280):
                if tick <= max_axis_n:
                    xx = _xt(tick)
                    parts.append(f'<line x1="{xx:.1f}" y1="{ty_top}" x2="{xx:.1f}" y2="{ty_bot}" stroke="{th["grid"]}" stroke-width="0.9"/>')
                    parts.append(_text(xx, ty_bot + 14, f"{tick:,}", size=9.2, fill=th["muted"], anchor="middle"))

            v2_jumps = [f"{r['label'].split()[0]} {r['v2_max']:,}" for r in cap_rows if r["v1_max"] is not None and r["v2_max"] > r["v1_max"]]
            axis_note = (
                f"Total complex length (residues) · {latest} gains: " + ", ".join(v2_jumps)
                if v2_jumps
                else "Total complex length (residues)"
            )
            parts.append(_text((tx0 + tx1) / 2.0, by + bh - 12, axis_note, size=9.5, weight="500", fill=th["muted"], anchor="middle"))

            r_step = (ty_bot - ty_top) / len(cap_rows)
            for idx, r in enumerate(cap_rows):
                cy = ty_top + idx * r_step + r_step * 0.5
                parts.append(f'<line x1="{tx0:.1f}" y1="{cy:.1f}" x2="{tx1:.1f}" y2="{cy:.1f}" stroke="{th["grid"]}" stroke-width="1.0"/>')
                parts.append(_text(tx0 - 10, cy - 2.0, r["label"], size=11.0, weight="700", fill=th["title"], anchor="end"))
                parts.append(_text(tx0 - 10, cy + 11.0, r["vram"], size=9.2, fill=th["muted"], anchor="end"))

                xp = _xt(r["p_max"])
                xv2 = _xt(r["v2_max"])
                xv1 = _xt(r["v1_max"]) if r["v1_max"] is not None else None

                if xv1 is not None and r["v1_max"] > r["p_max"]:
                    parts.append(f'<line x1="{xp:.1f}" y1="{cy:.1f}" x2="{xv1:.1f}" y2="{cy:.1f}" stroke="{th["prev"]}" stroke-width="2.6" stroke-dasharray="4,3"/>')
                if xv1 is not None and r["v2_max"] > r["v1_max"]:
                    parts.append(f'<line x1="{xv1:.1f}" y1="{cy:.1f}" x2="{xv2:.1f}" y2="{cy:.1f}" stroke="{th["teal_1"]}" stroke-width="3.2"/>')
                elif xv1 is None and r["v2_max"] > r["p_max"]:
                    parts.append(f'<line x1="{xp:.1f}" y1="{cy:.1f}" x2="{xv2:.1f}" y2="{cy:.1f}" stroke="{th["teal_1"]}" stroke-width="3.2"/>')

                parts.append(f'<circle cx="{xp:.1f}" cy="{cy:.1f}" r="4.0" fill="{th["parent"]}"/>')
                if xv1 is not None:
                    if r["v1_max"] == r["v2_max"]:
                        parts.append(f'<rect x="{xv1 - 6.0:.1f}" y="{cy - 6.0:.1f}" width="12.0" height="12.0" rx="1.8" fill="{th["panel"]}" stroke="{th["prev"]}" stroke-width="2.0"/>')
                        parts.append(f'<circle cx="{xv2:.1f}" cy="{cy:.1f}" r="3.8" fill="{th["teal_1"]}"/>')
                    else:
                        parts.append(f'<rect x="{xv1 - 4.2:.1f}" y="{cy - 4.2:.1f}" width="8.4" height="8.4" rx="1.4" fill="{th["panel"]}" stroke="{th["prev"]}" stroke-width="2.0"/>')
                        parts.append(f'<circle cx="{xv2:.1f}" cy="{cy:.1f}" r="4.8" fill="{th["teal_1"]}" stroke="{th["panel"]}" stroke-width="1.2"/>')
                else:
                    parts.append(f'<circle cx="{xv2:.1f}" cy="{cy:.1f}" r="4.8" fill="{th["teal_1"]}" stroke="{th["panel"]}" stroke-width="1.2"/>')

                parts.append(_text(xp, cy + 16.5, f"{r['p_max']:,}", size=8.8, weight="600", fill=th["parent_text"], anchor="middle"))
                v2_lbl = _fmt_n_label(r["v2_max"], r["v2_max"] if r["is_ceiling"] else None)
                if xv1 is not None and r["v1_max"] != r["v2_max"] and r["v1_max"] != r["p_max"]:
                    parts.append(_text(xv1, cy - 9.5, f"{r['v1_max']:,}", size=8.8, weight="600", fill=th["prev_text"], anchor="middle"))
                    parts.append(_text(xv2, cy + 16.5, v2_lbl, size=9.6, weight="700", fill=th["teal_text"], anchor="middle"))
                else:
                    parts.append(_text(xv2, cy - 10.0, v2_lbl, size=9.6, weight="700", fill=th["teal_text"], anchor="middle"))

                pct_gain = (r["v2_max"] - r["p_max"]) / float(r["p_max"]) * 100.0
                pill_lbl = f"+{pct_gain:.0f}%" if pct_gain >= 0 else f"{pct_gain:.0f}%"
                parts.append(_pill(bx + bw - 70, cy - 11.5, 56.0, 23.0, pill_lbl, th, size=10.5))
        else:
            parts.append(_text(bx + bw / 2, by + bh / 2, "Pending Tier 3 capacity ledger data", size=11.5, fill=th["muted"], anchor="middle"))

    # === BOTTOM FULL-WIDTH PANEL C: Memory & Step Speed Small Multiples ===
    cx_p, cy_p, cw_p, ch_p = 20, 372, 1160, 344
    parts.append(f'<rect x="{cx_p}" y="{cy_p}" width="{cw_p}" height="{ch_p}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    ver_cmp = f"{UPSTREAM_PARENT_VERSION} vs. {prev_ver} vs. {display_ver}" if prev_ver else f"{UPSTREAM_PARENT_VERSION} vs. {display_ver}"
    parts.append(_text(cx_p + 16, cy_p + 23, f"C. Memory and step speed as complex size grows ({ver_cmp} · unchunked up to 1,280 aa)", size=13.5, weight="700", fill=th["title"]))
    parts.append(_text(cx_p + cw_p - 16, cy_p + 23, f"Shaded = tested rungs beyond {UPSTREAM_PARENT_VERSION} OOM", size=10.0, fill=th["muted"], anchor="end"))

    # Pick 3 showcase cards: L40 (48 GB), A100 (80 GB unlocked 1280), RTX PRO 6000 (96 GB fastest)
    def _has_cap(s: str) -> bool:
        return bool((latest_by_sku.get(s, {}).get("tiers", {}).get("capacity") or {}).get("rungs"))

    card_skus: list[str] = []
    for pat in ("l40", "a100", "rtx_pro_6000"):
        match = next((s for s in skus if pat in s.lower() and _has_cap(s) and s not in card_skus), None)
        if match:
            card_skus.append(match)
    for s in skus:
        if len(card_skus) >= 3:
            break
        if _has_cap(s) and s not in card_skus:
            card_skus.append(s)

    if card_skus:
        n_cards = len(card_skus)
        card_gap = 16.0
        card_w = (cw_p - 32.0 - card_gap * (n_cards - 1)) / n_cards
        card_y = cy_p + 36.0
        card_h = ch_p - 48.0

        for ci, csku in enumerate(card_skus):
            kx = cx_p + 16.0 + ci * (card_w + card_gap)
            parts.append(f'<rect x="{kx:.1f}" y="{card_y:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="8" fill="{th["subpanel"]}" stroke="{th["border"]}"/>')
            meta = _sku_info(csku, latest_by_sku.get(csku))

            p_rungs = {int(r["total_len"]): r for r in (parent_by_sku.get(csku, {}).get("tiers", {}).get("capacity") or {}).get("rungs", []) if "total_len" in r}
            v1_rungs = {int(r["total_len"]): r for r in (prev_by_sku.get(csku, {}).get("tiers", {}).get("capacity") or {}).get("rungs", []) if "total_len" in r}
            v2_rungs = {int(r["total_len"]): r for r in (latest_by_sku.get(csku, {}).get("tiers", {}).get("capacity") or {}).get("rungs", []) if "total_len" in r}

            # Focus on N >= 457 when >= 4 rungs exist above 400 (matches FreeBindCraft clarity); else all rungs
            all_raw_ns = sorted(set(p_rungs) | set(v1_rungs) | set(v2_rungs))
            big_ns = [n for n in all_raw_ns if n >= 457]
            plot_ns = big_ns if len(big_ns) >= 4 else all_raw_ns

            v2_ok_ns = [n for n in plot_ns if (v2_rungs.get(n) or {}).get("status") == "ok"]
            p_ok_ns = [n for n in plot_ns if (p_rungs.get(n) or {}).get("status") == "ok"]
            v2_last_n = max(v2_ok_ns) if v2_ok_ns else None
            p_last_n = max(p_ok_ns) if p_ok_ns else None

            parts.append(_text(kx + 12, card_y + 19, f"{meta['short']} · {meta['vram_gb']}", size=12.4, weight="700", fill=th["title"]))

            # Craft crisp data-driven subtitle for each card
            if v2_last_n is not None:
                v2_last = v2_rungs[v2_last_n]
                lg = _finite_pos(v2_last.get("jax_peak_vram_gib"))
                lms = _finite_pos(v2_last.get("warm_grad_ms"))
                p_oom_n = min((n for n, r in p_rungs.items() if r.get("status") in ("device_oom", "host_oom")), default=None)
                v1_max_ok = (prev_by_sku.get(csku, {}).get("tiers", {}).get("capacity") or {}).get("max_unchunked_tested_ok")
                prior_max_all = max(
                    (
                        (data.get(v, {}).get(csku, {}).get("tiers", {}).get("capacity") or {}).get("max_unchunked_tested_ok") or 0
                        for v in versions
                        if v != latest
                    ),
                    default=0,
                )
                p_last_ms = _finite_pos((p_rungs.get(p_last_n) or {}).get("warm_grad_ms")) if p_last_n else None
                parts_sub: list[str] = [f"{v2_last_n:,} aa:"]
                if lg:
                    parts_sub.append(f"{lg:.1f} GiB")
                if lms:
                    parts_sub.append(f"· {lms / 1000.0:.1f} s/step")
                note_paren = ""
                if lms and p_last_ms and p_last_n and v2_last_n > p_last_n and lms < p_last_ms:
                    note_paren = f"(faster than {UPSTREAM_PARENT_VERSION} @ {p_last_n})"
                elif isinstance(v1_max_ok, int) and v2_last_n > v1_max_ok:
                    verb = "new" if v2_last_n > prior_max_all else "restored"
                    note_paren = f"({verb} in {latest}; {UPSTREAM_PARENT_VERSION} OOM @ {p_oom_n})" if p_oom_n else f"({verb} in {latest})"
                elif p_oom_n:
                    note_paren = f"({UPSTREAM_PARENT_VERSION} OOM @ {p_oom_n:,})"
                sub_line = " ".join(parts_sub) + (f" {note_paren}" if note_paren else "")
                parts.append(_text(kx + 12, card_y + 34, sub_line, size=9.4, weight="700", fill=th["teal_text"]))

            gx0, gx1 = kx + 40.0, kx + card_w - 16.0
            min_n, max_n = (plot_ns[0], plot_ns[-1]) if plot_ns else (457, 1280)

            def _xn(n_val: int) -> float:
                if max_n <= min_n:
                    return (gx0 + gx1) / 2.0
                return gx0 + (gx1 - gx0) * ((n_val - min_n) / float(max_n - min_n))

            # Top Fail/Guard status strip
            strip_y = card_y + 42.0
            strip_h = 19.0
            parts.append(f'<rect x="{gx0:.1f}" y="{strip_y:.1f}" width="{gx1 - gx0:.1f}" height="{strip_h:.1f}" rx="4" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-opacity="0.4"/>')
            parts.append(_text(gx0 + 5, strip_y + 13.0, "Fail:", size=8.4, weight="700", fill=th["oom_text"]))

            fail_tags: list[tuple[float, str, str]] = []
            for ver_lbl, short_v, rmap, tcol in (
                (UPSTREAM_PARENT_VERSION, "BC2", p_rungs, th["oom_text"]),
                (latest, latest, v2_rungs, th["teal_text"]),
                (prev_ver, prev_ver or "", v1_rungs, th["prev_text"]),
            ):
                if not ver_lbl:
                    continue
                for n in plot_ns:
                    st = (rmap.get(n) or {}).get("status")
                    if st in ("device_oom", "host_oom"):
                        fail_tags.append((_xn(n), f"✕{short_v} OOM", tcol))
                    elif st == "error":
                        fail_tags.append((_xn(n), f"✕{short_v} err", tcol))
                    elif st == "guard_refusal":
                        fail_tags.append((_xn(n), f"{short_v} grd", tcol))

            # Place fail tags cleanly inside strip (with mild horizontal nudge if near neighbor)
            seen_pos: list[tuple[float, float]] = []
            for fx, flbl, fcol in fail_tags:
                est_w = len(flbl) * 4.6 + 4.0
                cx_t = min(gx1 - est_w / 2.0 - 2.0, max(gx0 + 28.0 + est_w / 2.0, fx))
                if any(not (cx_t + est_w / 2.0 < px0 or cx_t - est_w / 2.0 > px1) for px0, px1 in seen_pos):
                    # Try nudging left cleanly before skipping
                    cand_left = min((px0 for px0, px1 in seen_pos if not (cx_t + est_w / 2.0 < px0 or cx_t - est_w / 2.0 > px1))) - est_w / 2.0 - 3.0
                    if cand_left - est_w / 2.0 >= gx0 + 28.0 and not any(not (cand_left + est_w / 2.0 < px0 or cand_left - est_w / 2.0 > px1) for px0, px1 in seen_pos):
                        cx_t = cand_left
                    else:
                        continue
                seen_pos.append((cx_t - est_w / 2.0, cx_t + est_w / 2.0))
                parts.append(_text(cx_t, strip_y + 13.0, flbl, size=7.9, weight="700", fill=fcol, anchor="middle"))

            # Determine unlocked shading range strictly over tested v2 passing rungs >= parent first OOM
            p_fail_ns = [n for n, r in p_rungs.items() if r.get("status") in ("device_oom", "host_oom", "guard_refusal")]
            p_fail_min = min(p_fail_ns) if p_fail_ns else None
            unlocked_ns = [n for n in v2_ok_ns if p_fail_min is not None and n >= p_fail_min]
            has_warm_ms = any(_finite_pos((rm.get(n) or {}).get("warm_grad_ms")) for rm in (p_rungs, v1_rungs, v2_rungs) for n in plot_ns)

            def _shade_band(yt: float, yb: float) -> None:
                if not unlocked_ns:
                    return
                idx0 = plot_ns.index(unlocked_ns[0])
                idx1 = plot_ns.index(unlocked_ns[-1])
                sx0 = (_xn(plot_ns[idx0 - 1]) + _xn(unlocked_ns[0])) / 2.0 if idx0 > 0 else (_xn(unlocked_ns[0]) - 10.0)
                sx1 = (_xn(unlocked_ns[-1]) + _xn(plot_ns[idx1 + 1])) / 2.0 if idx1 < len(plot_ns) - 1 else (gx1 + 4.0)
                sx0 = max(gx0, sx0)
                sx1 = min(gx1 + 4.0, sx1)
                parts.append(f'<rect x="{sx0:.1f}" y="{yt:.1f}" width="{max(6.0, sx1 - sx0):.1f}" height="{yb - yt:.1f}" rx="3" fill="{th["unlock_fill"]}" opacity="0.34"/>')

            def _draw_mini_series(
                metric_key: str,
                scale_div: float,
                unit_suffix: str,
                yt: float,
                yb: float,
                y_title: str,
            ) -> None:
                parts.append(_text(gx0, yt - 5.0, y_title, size=9.0, weight="600", fill=th["muted"]))
                _shade_band(yt, yb)

                all_vals: list[float] = []
                for rm in (p_rungs, v1_rungs, v2_rungs):
                    for n in plot_ns:
                        if (rm.get(n) or {}).get("status") == "ok":
                            vv = _finite_pos((rm.get(n) or {}).get(metric_key))
                            if vv is not None:
                                all_vals.append(vv / scale_div)
                if not all_vals:
                    return
                raw_max = max(all_vals)
                if raw_max <= 20:
                    step_y = 5.0
                elif raw_max <= 35:
                    step_y = 10.0
                elif raw_max <= 60:
                    step_y = 15.0
                else:
                    step_y = 20.0
                y_max = math.ceil((raw_max * 1.15) / step_y) * step_y

                def _ym(v: float) -> float:
                    return yb - (yb - yt) * (v / max(1.0, y_max))

                yv = 0.0
                while yv <= y_max + 1e-6:
                    yy = _ym(yv)
                    parts.append(f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="{th["axis"] if yv == 0 else th["grid"]}" stroke-width="0.8"/>')
                    parts.append(_text(gx0 - 5, yy + 3.0, f"{yv:.0f}", size=8.6, fill=th["muted"], anchor="end"))
                    yv += step_y

                series_specs = [
                    ("parent", p_rungs, th["parent"], ' stroke-dasharray="4,3"', 1.7),
                ]
                if prev_ver and v1_rungs:
                    series_specs.append(("prev", v1_rungs, th["prev"], ' stroke-dasharray="3,2.5"', 1.7))
                series_specs.append(("latest", v2_rungs, th["teal_1"], "", 2.3))

                end_pts: dict[str, tuple[float, float, float]] = {}
                for tag, rm, col, dash, sw in series_specs:
                    pts: list[tuple[float, float, float]] = []
                    for n in plot_ns:
                        if (rm.get(n) or {}).get("status") == "ok":
                            vv = _finite_pos((rm.get(n) or {}).get(metric_key))
                            if vv is not None:
                                val = vv / scale_div
                                pts.append((_xn(n), _ym(val), val))
                    if len(pts) >= 2:
                        d_str = " ".join(f"{'M' if i == 0 else 'L'} {px_i:.1f} {py_i:.1f}" for i, (px_i, py_i, _) in enumerate(pts))
                        parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')
                    for px_i, py_i, _ in pts:
                        if tag == "prev":
                            parts.append(f'<rect x="{px_i - 3.2:.1f}" y="{py_i - 3.2:.1f}" width="6.4" height="6.4" fill="{th["subpanel"]}" stroke="{col}" stroke-width="1.6"/>')
                        elif tag == "latest":
                            parts.append(f'<circle cx="{px_i:.1f}" cy="{py_i:.1f}" r="3.6" fill="{col}" stroke="{th["subpanel"]}" stroke-width="1.0"/>')
                        else:
                            parts.append(f'<circle cx="{px_i:.1f}" cy="{py_i:.1f}" r="2.8" fill="{col}"/>')
                    if pts:
                        end_pts[tag] = pts[-1]

                # Direct callouts at latest endpoint and upstream highest endpoint (if separated cleanly)
                if "latest" in end_pts:
                    lx_e, ly_e, lv_e = end_pts["latest"]
                    lx_txt = min(gx1 - 2.0, lx_e)
                    anch = "end" if lx_e > gx1 - 24.0 else "middle"
                    prev_above = (
                        "prev" in end_pts
                        and abs(end_pts["prev"][0] - lx_e) < 12.0
                        and (ly_e - end_pts["prev"][1]) > 5.0
                    )
                    if prev_above and (ly_e + 12.5) <= (yb - 2.0):
                        ly_txt = ly_e + 12.0
                    else:
                        ly_txt = max(yt + 9.0, ly_e - 6.5)
                    parts.append(_text(lx_txt, ly_txt, f"{lv_e:.1f}{unit_suffix}", size=8.6, weight="700", fill=th["teal_text"], anchor=anch))
                if "parent" in end_pts:
                    px_e, py_e, pv_e = end_pts["parent"]
                    # Avoid colliding with latest label
                    near_latest = "latest" in end_pts and abs(end_pts["latest"][0] - px_e) < 34.0 and abs(end_pts["latest"][1] - py_e) < 16.0
                    if not near_latest:
                        py_txt = max(yt + 9.0, py_e - 6.0)
                        parts.append(_text(px_e, py_txt, f"{pv_e:.1f}{unit_suffix}", size=8.2, weight="600", fill=th["parent_text"], anchor="middle"))

            if has_warm_ms:
                _draw_mini_series("jax_peak_vram_gib", 1.0, "G", card_y + 79.0, card_y + 162.0, "Peak JAX memory (GiB)")
                _draw_mini_series("warm_grad_ms", 1000.0, "s", card_y + 188.0, card_y + 266.0, "Warm design step (s)")
                tick_y = card_y + 281.0
            else:
                _draw_mini_series("jax_peak_vram_gib", 1.0, "G", card_y + 84.0, card_y + 260.0, "Peak JAX memory (GiB)")
                tick_y = card_y + 278.0

            # Shared x-axis residue ticks
            for n in plot_ns:
                is_hi = (n == v2_last_n) or (n in unlocked_ns)
                parts.append(
                    _text(
                        _xn(n),
                        tick_y,
                        f"{n:,}" if n >= 1000 else str(n),
                        size=8.4,
                        weight="700" if n == v2_last_n else ("600" if is_hi else "400"),
                        fill=th["title"] if n == v2_last_n else th["muted"],
                        anchor="middle",
                    )
                )

    # Footnotes
    if ee_data:
        parts.append(
            _text(
                24,
                H - 24,
                "* Stacked early-exit projections combine paired RTX PRO 6000 lossless kernel benchmarks with frozen v1 replay (5,747 full-trace + 30,566 boundary-checked trajectories).",
                size=9.2,
                fill=th["muted"],
            )
        )
        parts.append(
            _text(
                24,
                H - 9,
                "† binder row shows the 17,524-trajectory historical non-FT cross-check (0 elite losses; 1,040-traj full-trace binder is +2.5% / +5.3%); 1,280 aa is the highest unchunked step tested.",
                size=9.2,
                fill=th["muted"],
            )
        )
        vhh_aria_x = ((vhh_v2_hr / vhh_p_hr) * vhh_b_mult) if (vhh_p_hr and vhh_v2_hr) else 4.08
        aria_lbl = (
            f"TurboCraft2 {display_ver} vs upstream BindCraft2: up to {vhh_aria_x:.2f}x projected VHH throughput, "
            "early-exit accepted and elite i_pTM >= 0.80 gains across 7 modalities, and unchunked memory/step scaling to 1,280 aa"
        )
    else:
        vhh_p_wall = _finite_pos(vhh_p.get("process_wall_s")) if vhh_p.get("ok") else None
        vhh_wall_note = (
            f" (2-traj wall {vhh_p_wall / 60.0:.1f} → {vhh_v2_wall / 60.0:.1f} min, {vhh_p_wall / vhh_v2_wall:.2f}×)"
            if (vhh_p_wall and vhh_v2_wall)
            else ""
        )
        parts.append(
            _text(
                24,
                H - 24,
                "* 1,280 aa is the highest rung tested; measured as one forced-unchunked design step (subbatch_size=None, model_1_multimer_v3, JAX allocator peak).",
                size=9.4,
                fill=th["muted"],
            )
        )
        parts.append(
            _text(
                24,
                H - 9,
                f"† PD-L1 + VHH comes from the paired supplemental antibody ledger on RTX PRO 6000{vhh_wall_note}; raw JSON provenance in benchmarks/ledger/.",
                size=9.4,
                fill=th["muted"],
            )
        )
        aria_lbl = f"TurboCraft2 {display_ver} vs upstream BindCraft2: campaign speedups, largest tested complexes, and memory/step scaling across NVIDIA GPUs"

    return _svg_wrap(
        W,
        H,
        aria_lbl,
        "\n".join(parts),
        th,
    )


def render_cold_warm_pareto_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 2: 2D (Wall / First-Traj Speedup x, Later-Traj Speedup y) directed-arrow progress map."""
    th = THEMES[theme]
    W, H = 1140, 456
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    latest_by_sku = data.get(latest, {})

    vram_info = _il2r_vram_summary(parent_by_sku, latest_by_sku, skus)
    il2r_sub = (
        f"-{vram_info[0]:.0f}% to -{vram_info[1]:.0f}% peak GPU memory ({vram_info[2]:.0f} → {vram_info[3]:.0f} GiB)"
        if vram_info
        else "457 aa receptor complex · 140 rounds"
    )
    scenarios = [
        ("pdl1_varlen", "PD-L1 Varlen ([60–100 aa], 4 trajs)", "4-traj end-to-end wall vs. warm throughput", "process_wall_s", "4-Traj Wall Speedup (vs. b972681)"),
        ("pdl1_fixed", "PD-L1 Fixed (179 aa, sc=10)", "First trajectory (empty cache) vs. later trajs", "ttfd_s", "First-Traj Speedup (vs. b972681)"),
        ("il2r_medium", "IL-2R Receptor (457 aa, 2 trajs)", il2r_sub, "ttfd_s", "First-Traj Speedup (vs. b972681)"),
    ]

    parts: list[str] = []
    ver_chain = " → ".join(versions) if versions else f"{UPSTREAM_PARENT_VERSION} → ..."
    parts.append(_text(24, 34, "First-Launch vs. Later-Trajectory Speedup Across Releases", size=18, weight="700", fill=th["title"]))
    marker_legend = [f"● {UPSTREAM_PARENT_VERSION}"]
    if "v1.0.0" in versions:
        marker_legend.append("◆ v1.0.0")
    if "v1.0.1" in versions:
        marker_legend.append("□ v1.0.1")
    if "v1.0.2" in versions and latest != "v1.0.2":
        marker_legend.append("△ v1.0.2")
    if "v1.0.3" in versions and latest != "v1.0.3":
        marker_legend.append("▽ v1.0.3")
    if latest != UPSTREAM_PARENT_VERSION:
        marker_legend.append(f"● {latest}")
    parts.append(_text(24, 52, f"Markers follow {ver_chain} ({', '.join(marker_legend)}); arrows break on missing versions", size=11.2, fill=th["muted"]))

    pw, ph = 352, 336
    for s_idx, (scen_key, scen_title, scen_sub, cold_metric, x_axis_lbl) in enumerate(scenarios):
        px = 20 + s_idx * (pw + 22)
        py = 68
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
        parts.append(_text(px + 14, py + 23, scen_title, size=12.5, weight="700", fill=th["title"]))
        parts.append(_text(px + 14, py + 38, scen_sub, size=9.9, fill=th["teal_text"] if scen_key == "il2r_medium" and vram_info else th["muted"]))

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

        max_tick = max(x_max, y_max)
        tick_step = 0.5 if max_tick <= 3.5 else 1.0
        ticks: list[float] = []
        tk = 0.5
        while tk <= max_tick + 1e-6:
            ticks.append(tk)
            tk += tick_step
        for tick in ticks:
            if x_min <= tick <= x_max:
                parts.append(_text(_sx(tick), gy_bot + 15, f"{tick:.1f}×", size=9.5, fill=th["muted"], anchor="middle"))
            if y_min <= tick <= y_max:
                parts.append(_text(gx0 - 6, _sy(tick) + 3.5, f"{tick:.1f}×", size=9.5, fill=th["muted"], anchor="end"))
        parts.append(_text((gx0 + gx1) / 2, gy_bot + 32, x_axis_lbl, size=9.6, fill=th["muted"], anchor="middle"))
        if s_idx == 0:
            parts.append(_text(px + 10, (gy_top + gy_bot) / 2, "Warm", size=9.8, weight="600", fill=th["muted"]))

        end_labels: list[tuple[float, float, str, str]] = []
        for sku, pts in pts_by_sku.items():
            col = _sku_info(sku)["color"]
            short_sku = _sku_info(sku)["short"].replace(" PCIe", "").replace(" PRO ", " ")
            for i in range(len(pts) - 1):
                vi1, _, x1v, y1v = pts[i]
                vi2, _, x2v, y2v = pts[i + 1]
                if vi2 == vi1 + 1:
                    parts.append(f'<line x1="{_sx(x1v):.1f}" y1="{_sy(y1v):.1f}" x2="{_sx(x2v):.1f}" y2="{_sy(y2v):.1f}" stroke="{col}" stroke-width="2" marker-end="url(#arrowHead)"/>')
            for idx_p, (vi, ver, xv, yv) in enumerate(pts):
                px_dot, py_dot = _sx(xv), _sy(yv)
                if idx_p == len(pts) - 1 and ver == latest:
                    parts.append(f'<circle cx="{px_dot:.1f}" cy="{py_dot:.1f}" r="4.8" fill="{col}" stroke="{th["panel"]}" stroke-width="1.3"/>')
                elif ver == "v1.0.3":
                    pts_t = f"{px_dot:.1f},{py_dot + 4.2:.1f} {px_dot + 3.9:.1f},{py_dot - 3.2:.1f} {px_dot - 3.9:.1f},{py_dot - 3.2:.1f}"
                    parts.append(f'<polygon points="{pts_t}" fill="{th["panel"]}" stroke="{col}" stroke-width="1.7"/>')
                elif ver == "v1.0.2":
                    pts_t = f"{px_dot:.1f},{py_dot - 4.2:.1f} {px_dot + 3.9:.1f},{py_dot + 3.2:.1f} {px_dot - 3.9:.1f},{py_dot + 3.2:.1f}"
                    parts.append(f'<polygon points="{pts_t}" fill="{th["panel"]}" stroke="{col}" stroke-width="1.7"/>')
                elif ver == "v1.0.1":
                    parts.append(f'<rect x="{px_dot - 3.4:.1f}" y="{py_dot - 3.4:.1f}" width="6.8" height="6.8" fill="{th["panel"]}" stroke="{col}" stroke-width="1.8"/>')
                elif ver == "v1.0.0":
                    pts_d = f"{px_dot:.1f},{py_dot - 4.0:.1f} {px_dot + 4.0:.1f},{py_dot:.1f} {px_dot:.1f},{py_dot + 4.0:.1f} {px_dot - 4.0:.1f},{py_dot:.1f}"
                    parts.append(f'<polygon points="{pts_d}" fill="{col}" stroke="{th["panel"]}" stroke-width="1.0"/>')
                else:
                    parts.append(f'<circle cx="{px_dot:.1f}" cy="{py_dot:.1f}" r="3.2" fill="{col}" stroke="{th["panel"]}" stroke-width="1.0"/>')
                if idx_p == len(pts) - 1 and ver != UPSTREAM_PARENT_VERSION:
                    end_labels.append((py_dot, px_dot, short_sku, col))

        # Clean vertical de-collision pass on endpoint labels
        all_end_dots = [(py_dot, px_dot) for py_dot, px_dot, _, _ in end_labels]
        end_labels.sort(key=lambda t: t[0])
        min_dy = 13.5
        adjusted: list[tuple[float, float, str, str]] = []
        for py_dot, px_dot, lbl, col in end_labels:
            lbl_w = len(lbl) * 5.6
            lx_pos = min(gx1 - lbl_w - 2.0, px_dot + 7.5)
            ly = max(gy_top + 11.0, min(gy_bot - 6.0, py_dot + 3.0))
            hits_other_dot = any(
                (abs(oy - py_dot) > 1e-3 or abs(ox - px_dot) > 1e-3)
                and (lx_pos - 5.0) <= ox <= (lx_pos + lbl_w + 4.0)
                and abs(oy - (ly - 3.0)) < 9.0
                for oy, ox in all_end_dots
            )
            if hits_other_dot:
                ly = max(gy_top + 11.0, py_dot - 8.5)
            for prev_y, prev_x, _, _ in adjusted:
                if abs(prev_x - px_dot) < 62.0 and (ly - prev_y) < min_dy:
                    ly = prev_y + min_dy
            adjusted.append((ly, px_dot, lbl, col))
        for ly, px_dot, lbl, col in adjusted:
            lbl_w = len(lbl) * 5.6
            if px_dot + 7.5 + lbl_w <= gx1 + 6.0:
                parts.append(_text(px_dot + 7.5, ly, lbl, size=8.8, weight="700", fill=col))
            else:
                parts.append(_text(px_dot - 8.0, ly, lbl, size=8.8, weight="700", fill=col, anchor="end"))

    # Surface AMBER cross-host canary footnote with exact log-ratio band & observed max GPU drift
    amber_skus: list[str] = []
    gpu_drifts: list[float] = []
    gpu_green_cnt = 0
    gpu_total_cnt = 0
    for s in skus:
        cg = (latest_by_sku.get(s) or {}).get("canary_gate") or {}
        if cg.get("status") == "amber":
            amber_skus.append(_sku_info(s)["short"])
        for comp in (cg.get("components") or {}).values():
            if comp.get("kind") == "gpu":
                gpu_total_cnt += 1
                if comp.get("status") == "green":
                    gpu_green_cnt += 1
                rat = _finite_pos(comp.get("ratio"))
                if rat:
                    gpu_drifts.append(abs(rat - 1.0) * 100.0)

    lx = 24
    for sku in skus:
        meta = _sku_info(sku)
        parts.append(f'<circle cx="{lx + 5}" cy="{H - 30}" r="4.5" fill="{meta["color"]}"/>')
        parts.append(_text(lx + 14, H - 26, f"{meta['label']} ({meta['sub']})", size=10.4, weight="600", fill=th["text"]))
        lx += 268
    if amber_skus:
        gpu_note = (
            f"; {gpu_green_cnt}/{gpu_total_cnt} GPU probes GREEN (≤{max(gpu_drifts):.1f}% drift)"
            if gpu_total_cnt and gpu_drifts
            else ""
        )
        parts.append(
            _text(
                24,
                H - 9,
                f"Note: {', '.join(amber_skus)} v1.0.0→{latest} spans fresh hosts within the AMBER Split-Canary band (|ln ratio| ≤ 0.08 GPU / ≤ 0.15 compile{gpu_note}).",
                size=9.3,
                fill=th["muted"],
            )
        )

    return _svg_wrap(W, H, "First-launch vs later-trajectory speedup trajectory across versions and GPUs", "\n".join(parts), th)


def render_cold_breakdown_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 3: Reconciled external wall-clock breakdown (cold 3t + apples-to-apples cached 1t)."""
    th = THEMES[theme]
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(data)
    ref_sku = next((s for s in skus if "rtx_pro_6000" in s.lower()), skus[0] if skus else "")

    cold_rows: list[dict[str, Any]] = []
    cached_rows: list[dict[str, Any]] = []
    base_wall: float | None = None
    base_ttfd: float | None = None
    base_cached_wall: float | None = None
    base_cached_ttfd: float | None = None
    base_t1_post: float | None = None
    latest_t1_post: float | None = None

    def _extract_1traj_row(label: str, ver: str, sub: dict[str, Any], kind: str, warmup_s: float | None = None) -> dict[str, Any] | None:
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
            "warmup_s": warmup_s,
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
            "warmup_s": None,
        })
        if ver == UPSTREAM_PARENT_VERSION:
            rb = camp.get("prewarmed_after_design") or {}
            row_rb = _extract_1traj_row(f"{ver} (warm cache, 1t)", ver, rb, "cached_base")
            if row_rb is not None:
                base_cached_wall = row_rb["wall"]
                base_cached_ttfd = row_rb["ttfd"]
                cached_rows.append(row_rb)
        wu = camp.get("explicit_warmup") or {}
        wu_wall = _finite_pos(wu.get("warmup_wall_s"))
        aw = wu.get("after_warmup_1traj") or {}
        wu_lbl = f"{ver} (after warmup, 1t)"
        row_aw = _extract_1traj_row(wu_lbl, ver, aw, "warmup", warmup_s=wu_wall)
        if row_aw is not None:
            cached_rows.append(row_aw)

    W = 1140
    row_step = 48
    divider_h = 34 if (cold_rows and cached_rows) else 0
    total_rows = len(cold_rows) + len(cached_rows)
    H = max(320, 108 + total_rows * row_step + divider_h + 38)

    parts: list[str] = []
    sku_lbl = _sku_info(ref_sku)["short"] if ref_sku else "Reference GPU"
    parts.append(_text(24, 34, f"Launch-to-Exit Wall-Clock Breakdown ({sku_lbl}, PD-L1 Fixed)", size=17.0, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Mutually exclusive foreground intervals reconciled to total process wall time (cold 3t and cached 1t launches)", size=11.3, fill=th["muted"]))

    seg_colors = [
        ("launch", "Launch / Init", "#64748b"),
        ("t1_des", "T1 Design (compile + steps)", "#0d9488"),
        ("t1_post", "T1 Post-Design (MPNN + Val + wait)", "#f59e0b"),
        ("warm_rest", "Later Cycles (T2..TN)", "#0284c7"),
        ("teardown", "Teardown / I/O", "#94a3b8"),
    ]
    lx = 24
    for _, lbl, col in seg_colors:
        parts.append(f'<rect x="{lx}" y="64" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(_text(lx + 16, 73.5, lbl, size=10.0, fill=th["text"]))
        lx += 216

    all_rows = cold_rows + cached_rows
    if all_rows:
        max_w = max(r["wall"] for r in all_rows) * 1.05
        if max_w > 0:
            x0, x1 = 202, W - 284
            pill_x, pill_w = W - 216, 196
            cur_y = 98

            def _draw_row(r: dict[str, Any], ry: float) -> None:
                parts.append(_text(x0 - 10, ry + 16.5, r["label"], size=11.0, weight="700", fill=th["title"], anchor="end"))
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
                parts.append(_text(cur_x + 8, ry + 16.5, f"{r['wall']:.1f}s", size=11.3, weight="700", fill=th["title"]))

                if r["kind"] == "cold" and r["ver"] == UPSTREAM_PARENT_VERSION:
                    parts.append(_text(pill_x + pill_w / 2, ry + 16.5, "Baseline (cold)", size=10.3, weight="600", fill=th["muted"], anchor="middle"))
                elif r["kind"] == "cached_base":
                    parts.append(_text(pill_x + pill_w / 2, ry + 16.5, "Baseline (cached)", size=10.3, weight="600", fill=th["muted"], anchor="middle"))
                elif r["kind"] == "warmup" and r["ttfd"]:
                    bits: list[str] = []
                    if base_cached_wall:
                        bits.append(f"{base_cached_wall / r['wall']:.2f}× wall")
                    if base_cached_ttfd:
                        bits.append(f"{base_cached_ttfd / r['ttfd']:.2f}× 1st-traj")
                    if bits:
                        parts.append(_pill(pill_x, ry + 2, pill_w, 22, " · ".join(bits), th, size=10.2))
                    if r.get("warmup_s"):
                        parts.append(_text(pill_x + pill_w / 2, ry + 34.5, f"vs. cached (excl. {r['warmup_s']:.1f}s warmup)", size=8.4, fill=th["muted"], anchor="middle"))
                elif r["kind"] == "cold" and base_wall:
                    w_sp = base_wall / r["wall"]
                    if base_ttfd and r["ttfd"] and (base_ttfd / r["ttfd"]) >= 1.5:
                        lbl = f"{w_sp:.2f}× wall · {base_ttfd / r['ttfd']:.2f}× 1st-traj"
                    else:
                        lbl = f"{w_sp:.2f}× wall"
                    parts.append(_pill(pill_x, ry + 2, pill_w, 22, lbl, th, size=10.4))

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
                f"T1 foreground post-design interval (ProteinMPNN + validation + inter-trajectory remainder) dropped {base_t1_post / latest_t1_post:.1f}× ({base_t1_post:.0f}s → {latest_t1_post:.0f}s) from {UPSTREAM_PARENT_VERSION} to {latest}.",
                size=9.8,
                fill=th["muted"],
            )
        )

    return _svg_wrap(W, H, "Measured external wall-clock cold start and warm-cache breakdown with speedup badges", "\n".join(parts), th)


def render_cuda_scaling_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 4: Tier 1 Warm Design Step, Warm Candidate Refold, and First-Use Validation Compile speedups."""
    th = THEMES[theme]
    W, H = 1260, 440
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    latest_by_sku = data.get(latest, {})

    parts: list[str] = []
    parts.append(_text(24, 34, f"Per-Step AlphaFold 2 & First-Use Compile Speedups ({latest} vs. {UPSTREAM_PARENT_VERSION})", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Isolated subprocess timings across Small (179 aa), Medium (457 aa), and Large (617 aa) complexes on CUDA 13", size=11.4, fill=th["muted"]))

    panels = [
        ("grad", "warm_median_ms", "A. One Warm Design Step", "model_1_multimer_v3 · 1 recycle · speedup vs. b972681"),
        ("val", "warm_median_ms", "B. One Warm Candidate Refold", "model_4_multimer_v3 · 3 recycles · speedup vs. b972681"),
        ("val", "net_compile_s", "C. First-Use Validation Compile Overhead", "cold − warm estimate · model_4_multimer_v3 (3 recycles)"),
    ]
    sizes = [("small_179", "Small 179 aa"), ("medium_457", "Medium 457 aa"), ("large_617", "Large 617 aa")]

    pw, ph, gap = 394, 336, 19
    for pi, (mode, metric_key, ptitle, psub) in enumerate(panels):
        px = 20 + pi * (pw + gap)
        py = 68
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
        parts.append(_text(px + 14, py + 23, ptitle, size=12.8, weight="700", fill=th["title"]))
        parts.append(_text(px + 14, py + 38, psub, size=9.6, fill=th["teal_text"] if metric_key == "net_compile_s" else th["muted"]))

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
            parts.append(_text(gx_center, gy_bot + 16, slbl, size=10.0, weight="600", fill=th["title"], anchor="middle"))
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

    return _svg_wrap(W, H, "Per-step AlphaFold 2 design step, candidate refold, and first-use validation compile speedups across NVIDIA GPUs", "\n".join(parts), th)


def render_capacity_svg(data: dict[str, dict[str, Any]], theme: str = "light") -> str:
    """Docs Chart 5: Tier 3 Forced-Unchunked Memory & OOM Frontier across all tested NVIDIA GPUs (2x2 or 1xN)."""
    th = THEMES[theme]
    versions = _sorted_versions(data)
    latest = versions[-1] if versions else UPSTREAM_PARENT_VERSION
    prev_ver = versions[-2] if (len(versions) >= 3 and versions[-2] != UPSTREAM_PARENT_VERSION) else None
    skus = _sorted_skus(data)
    parent_by_sku = data.get(UPSTREAM_PARENT_VERSION, {})
    prev_by_sku = data.get(prev_ver, {}) if prev_ver else {}
    latest_by_sku = data.get(latest, {})

    def _has_both_cap(s: str) -> bool:
        return bool((parent_by_sku.get(s, {}).get("tiers", {}).get("capacity") or {}).get("rungs")) and bool(
            (latest_by_sku.get(s, {}).get("tiers", {}).get("capacity") or {}).get("rungs")
        )

    selected_skus = [s for s in skus if _has_both_cap(s)]
    W = 1160
    cols = 2 if len(selected_skus) >= 2 else 1
    rows_n = max(1, math.ceil(len(selected_skus) / float(cols)))
    ph = 296 if rows_n >= 2 else 332
    H = 74 + rows_n * ph + (rows_n - 1) * 16 + 24

    parts: list[str] = []
    parts.append(_text(24, 34, f"Unchunked Memory Scaling & Tested Size Frontier ({latest} vs. {UPSTREAM_PARENT_VERSION})", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Forced unchunked single design step (subbatch_size=None, model_1_multimer_v3) · JAX allocator peak (GiB)", size=11.3, fill=th["muted"]))

    if prev_ver:
        parts.append(f'<rect x="706" y="22" width="11" height="11" rx="2.5" fill="{th["parent"]}"/>')
        parts.append(_text(723, 31.5, UPSTREAM_PARENT_VERSION, size=11.0, weight="600", fill=th["parent_text"]))
        parts.append(f'<rect x="798" y="22" width="11" height="11" rx="2" fill="none" stroke="{th["prev"]}" stroke-width="2.0"/>')
        parts.append(_text(815, 31.5, prev_ver, size=11.0, weight="600", fill=th["prev_text"]))
        parts.append(f'<circle cx="876" cy="27.5" r="5.2" fill="{th["teal_1"]}"/>')
        parts.append(_text(888, 31.5, latest, size=11.0, weight="700", fill=th["teal_text"]))
        parts.append(f'<rect x="952" y="22" width="11" height="11" rx="2.5" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-width="1"/>')
        parts.append(_text(969, 31.5, "OOM / error / guard", size=10.8, weight="600", fill=th["oom_text"]))
    else:
        parts.append(f'<rect x="816" y="22" width="11" height="11" rx="2.5" fill="{th["parent"]}"/>')
        parts.append(_text(833, 31.5, UPSTREAM_PARENT_VERSION, size=11.0, weight="600", fill=th["parent_text"]))
        parts.append(f'<circle cx="914" cy="27.5" r="5.2" fill="{th["teal_1"]}"/>')
        parts.append(_text(926, 31.5, latest, size=11.0, weight="700", fill=th["teal_text"]))
        parts.append(f'<rect x="990" y="22" width="11" height="11" rx="2.5" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-width="1"/>')
        parts.append(_text(1007, 31.5, "OOM / guard", size=10.8, weight="600", fill=th["oom_text"]))

    if not selected_skus:
        parts.append(_text(W / 2, H / 2, "Pending paired Tier 3 capacity ladder data", size=12, fill=th["muted"], anchor="middle"))
        return _svg_wrap(W, H, "Unchunked memory scaling and OOM frontier", "\n".join(parts), th)

    pw = (W - 40.0 - 18.0 * (cols - 1)) / cols
    letters = "ABCDEFGH"
    for idx_p, cap_sku in enumerate(selected_skus):
        col_i = idx_p % cols
        row_i = idx_p // cols
        cx = 20.0 + col_i * (pw + 18.0)
        py = 68.0 + row_i * (ph + 16.0)
        cap_meta = _sku_info(cap_sku, latest_by_sku.get(cap_sku) or parent_by_sku.get(cap_sku))
        ceiling_gib = float(cap_meta["ceiling_gib"])

        p_cap = (parent_by_sku.get(cap_sku, {}).get("tiers", {}).get("capacity") or {})
        v1_cap = (prev_by_sku.get(cap_sku, {}).get("tiers", {}).get("capacity") or {})
        l_cap = (latest_by_sku.get(cap_sku, {}).get("tiers", {}).get("capacity") or {})

        p_max = p_cap.get("max_unchunked_tested_ok")
        v1_max = v1_cap.get("max_unchunked_tested_ok")
        l_max = l_cap.get("max_unchunked_tested_ok")

        title_sfx = f" · {p_max}→{l_max:,} aa" if (isinstance(p_max, int) and isinstance(l_max, int)) else ""
        parts.append(f'<rect x="{cx:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
        parts.append(_text(cx + 16, py + 23, f"{letters[idx_p]}. {cap_meta['short']} ({cap_meta['vram_gb']}{title_sfx})", size=13.0, weight="700", fill=th["title"]))
        if isinstance(v1_max, int) and isinstance(l_max, int) and l_max > v1_max:
            parts.append(_pill(cx + pw - 118, py + 7.5, 104, 21, f"+{l_max - v1_max} aa vs {prev_ver}", th, size=9.5))

        p_rungs = {int(r["total_len"]): r for r in p_cap.get("rungs", []) if "total_len" in r}
        v1_rungs = {int(r["total_len"]): r for r in v1_cap.get("rungs", []) if "total_len" in r}
        l_rungs = {int(r["total_len"]): r for r in l_cap.get("rungs", []) if "total_len" in r}
        all_ns = sorted(set(p_rungs) | set(v1_rungs) | set(l_rungs))

        fx0, fx1 = cx + 46.0, cx + pw - 18.0
        oom_band_h = 22.0
        fy_top = py + 58.0 + oom_band_h
        fy_bot = py + ph - 40.0

        parts.append(f'<rect x="{fx0:.1f}" y="{py + 33:.1f}" width="{fx1 - fx0:.1f}" height="{oom_band_h:.1f}" rx="4" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-opacity="0.45"/>')
        parts.append(_text(fx0 + 6, py + 47.5, "Fail / Guard:", size=8.4, weight="700", fill=th["oom_text"]))

        jax_vals = [
            _finite_pos(r.get("jax_peak_vram_gib")) or 0.0
            for r in list(p_rungs.values()) + list(v1_rungs.values()) + list(l_rungs.values())
            if r.get("status") == "ok"
        ]
        max_v = max([ceiling_gib * 1.06] + jax_vals)
        y_cap_max = math.ceil(max_v / 10.0) * 10.0

        def _xc(n: int) -> float:
            if len(all_ns) <= 1:
                return (fx0 + fx1) / 2.0
            return fx0 + (fx1 - fx0) * ((n - all_ns[0]) / float(max(1, all_ns[-1] - all_ns[0])))

        def _yc(g: float) -> float:
            return fy_bot - (fy_bot - fy_top) * (g / max(1.0, y_cap_max))

        # Shade only discrete passing rungs strictly above upstream's first OOM
        parent_fail_ns = [n for n, r in p_rungs.items() if r.get("status") in ("device_oom", "host_oom", "guard_refusal")]
        parent_fail_min = min(parent_fail_ns) if parent_fail_ns else None
        unlocked_ns = [n for n in all_ns if parent_fail_min is not None and n >= parent_fail_min and (l_rungs.get(n) or {}).get("status") == "ok"]
        if unlocked_ns:
            u0 = all_ns.index(unlocked_ns[0])
            u1 = all_ns.index(unlocked_ns[-1])
            ux0 = max(fx0, (_xc(all_ns[u0 - 1]) + _xc(unlocked_ns[0])) / 2.0 if u0 > 0 else (_xc(unlocked_ns[0]) - 16.0))
            ux1 = min(fx1 + 6.0, (_xc(unlocked_ns[-1]) + _xc(all_ns[u1 + 1])) / 2.0 if u1 < len(all_ns) - 1 else (fx1 + 6.0))
            parts.append(f'<rect x="{ux0:.1f}" y="{fy_top:.1f}" width="{max(10.0, ux1 - ux0):.1f}" height="{fy_bot - fy_top:.1f}" rx="4" fill="{th["unlock_fill"]}" opacity="0.38"/>')
            ulbl = f"Tested > {UPSTREAM_PARENT_VERSION} OOM ({unlocked_ns[0]}–{unlocked_ns[-1]})" if len(unlocked_ns) > 1 else f"Tested > {UPSTREAM_PARENT_VERSION} OOM ({unlocked_ns[0]})"
            lbl_cx = min(fx1 - len(ulbl) * 2.4, max(fx0 + len(ulbl) * 2.4, (ux0 + ux1) / 2.0))
            parts.append(_text(lbl_cx, _yc(ceiling_gib) + 13.5, ulbl, size=8.4, weight="700", fill=th["teal_text"], anchor="middle"))

        y_ceil = _yc(ceiling_gib)
        parts.append(f'<line x1="{fx0:.1f}" y1="{y_ceil:.1f}" x2="{fx1:.1f}" y2="{y_ceil:.1f}" stroke="{th["oom_stroke"]}" stroke-width="1.2" stroke-dasharray="4,3"/>')
        parts.append(_text(fx1 - 4, y_ceil - 4.0, f"{cap_meta['short']} ({ceiling_gib:.1f} GiB usable)", size=8.8, weight="600", fill=th["oom_text"], anchor="end"))

        step_g = 20 if y_cap_max > 60 else 10
        for gi in range(0, int(y_cap_max) + 1, step_g):
            yy = _yc(float(gi))
            parts.append(f'<line x1="{fx0:.1f}" y1="{yy:.1f}" x2="{fx1:.1f}" y2="{yy:.1f}" stroke="{th["grid"]}" stroke-width="0.8"/>')
            parts.append(_text(fx0 - 6, yy + 3.2, f"{gi}", size=9.0, fill=th["muted"], anchor="end"))
        parts.append(_text(cx + 10, (fy_top + fy_bot) / 2.0, "GiB", size=9.4, weight="600", fill=th["muted"]))

        for n in all_ns:
            parts.append(_text(_xc(n), fy_bot + 13.5, str(n), size=8.6, fill=th["muted"], anchor="middle"))
        parts.append(_text((fx0 + fx1) / 2.0, fy_bot + 28.5, "Complex Length (residues, forced unchunked)", size=9.3, fill=th["muted"], anchor="middle"))

        # Status tags inside Fail / Guard band (compact + horizontal nudge so every state shows cleanly)
        placed_band: list[tuple[float, float]] = []
        for arm_lbl, short_arm, rmap, tcol in (
            (UPSTREAM_PARENT_VERSION, "BC2", p_rungs, th["oom_text"]),
            (latest, latest, l_rungs, th["teal_text"]),
            (prev_ver, prev_ver or "", v1_rungs, th["prev_text"]),
        ):
            if not arm_lbl:
                continue
            for n in all_ns:
                st = (rmap.get(n) or {}).get("status")
                if st in ("device_oom", "host_oom"):
                    tag = f"✕{short_arm} OOM@{n}"
                elif st == "error":
                    tag = f"✕{short_arm} err@{n}"
                elif st == "guard_refusal":
                    tag = f"{short_arm} grd@{n}"
                else:
                    continue
                tw = len(tag) * 4.5 + 5.0
                ox = min(fx1 - tw / 2.0 - 2.0, max(fx0 + 58.0 + tw / 2.0, _xc(n)))
                if any(not (ox + tw / 2.0 < px0 or ox - tw / 2.0 > px1) for px0, px1 in placed_band):
                    cand_left = min((px0 for px0, px1 in placed_band if not (ox + tw / 2.0 < px0 or ox - tw / 2.0 > px1))) - tw / 2.0 - 4.0
                    if cand_left - tw / 2.0 >= fx0 + 58.0 and not any(not (cand_left + tw / 2.0 < px0 or cand_left - tw / 2.0 > px1) for px0, px1 in placed_band):
                        ox = cand_left
                    else:
                        continue
                placed_band.append((ox - tw / 2.0, ox + tw / 2.0))
                parts.append(_text(ox, py + 47.5, tag, size=7.9, weight="700", fill=tcol, anchor="middle"))

        # Plot curves: b972681, prev_ver, latest
        arm_specs_cap: list[tuple[str, dict[int, dict[str, Any]], str, str]] = [
            ("parent", p_rungs, th["parent"], ' stroke-dasharray="5,3"'),
        ]
        if prev_ver and v1_rungs:
            arm_specs_cap.append(("prev", v1_rungs, th["prev"], ' stroke-dasharray="3,2.5"'))
        arm_specs_cap.append(("latest", l_rungs, th["teal_1"], ""))

        for arm_tag, rmap, col, dash_attr in arm_specs_cap:
            ok_pts: list[tuple[float, float, float]] = []
            for n in all_ns:
                r = rmap.get(n)
                if r and r.get("status") == "ok":
                    gv = _finite_pos(r.get("jax_peak_vram_gib"))
                    if gv is not None:
                        ok_pts.append((_xc(n), _yc(gv), gv))
            if len(ok_pts) >= 2:
                d_str = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y, _) in enumerate(ok_pts))
                parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="{2.4 if arm_tag == "latest" else 1.8}"{dash_attr}/>')
            for x, y, _ in ok_pts:
                if arm_tag == "prev":
                    parts.append(f'<rect x="{x - 3.3:.1f}" y="{y - 3.3:.1f}" width="6.6" height="6.6" fill="{th["panel"]}" stroke="{col}" stroke-width="1.6"/>')
                elif arm_tag == "latest":
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{col}" stroke="{th["panel"]}" stroke-width="1.1"/>')
                else:
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="{col}" stroke="{th["panel"]}" stroke-width="1.0"/>')
            if arm_tag == "latest" and ok_pts:
                ex, ey, ev = ok_pts[-1]
                if ey - 10.0 <= _yc(ceiling_gib) + 8.0:
                    parts.append(_text(ex - 9.0, ey + 4.0, f"{ev:.1f}G", size=8.6, weight="700", fill=th["teal_text"], anchor="end"))
                else:
                    parts.append(_text(min(fx1 - 2.0, ex), ey - 7.5, f"{ev:.1f}G", size=8.6, weight="700", fill=th["teal_text"], anchor="end" if ex > fx1 - 24 else "middle"))

    parts.append(_text(24, H - 8, f"JAX allocator peak shown above; {latest} cuda_async cuts real NVML peak VRAM by 20%–51% vs. v1.0.2 BFC (see Section 5 table).", size=9.2, fill=th["muted"]))
    return _svg_wrap(W, H, "Forced-unchunked memory scaling and tested size frontier across NVIDIA GPUs", "\n".join(parts), th)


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

    fcamp = (fast_rec.get("tiers", {}).get("campaign") or {})
    fcap = (fast_rec.get("tiers", {}).get("capacity") or {})
    max_n = fcap.get("max_unchunked_tested_ok")
    max_rung = next((r for r in reversed(fcap.get("rungs", [])) if r.get("status") == "ok"), {})
    max_gib = _finite_pos(max_rung.get("jax_peak_vram_gib"))

    cards: list[tuple[str, str, str]] = []
    pf = fcamp.get("pdl1_fixed") or {}
    if pf.get("ok") and _finite_pos(pf.get("warm_throughput_traj_hr")):
        cards.append(("PD-L1 Fixed (179 aa)", f"{pf['warm_throughput_traj_hr']:.1f} traj/hr", f"1st traj {pf.get('ttfd_s', 0):.0f}s · Warm {pf.get('t_warm_s', 0):.0f}s"))
    pv = fcamp.get("pdl1_varlen") or {}
    if pv.get("ok") and _finite_pos(pv.get("warm_throughput_traj_hr")):
        cards.append(("PD-L1 Varlen [60–100]", f"{pv['warm_throughput_traj_hr']:.1f} traj/hr", f"4t wall {pv.get('process_wall_s', 0):.0f}s · 1st traj {pv.get('ttfd_s', 0):.0f}s"))
    im = fcamp.get("il2r_medium") or {}
    if im.get("ok") and _finite_pos(im.get("warm_throughput_traj_hr")):
        cards.append(("IL-2R Medium (457 aa)", f"{im['warm_throughput_traj_hr']:.1f} traj/hr", f"1st traj {im.get('ttfd_s', 0):.0f}s · Warm {im.get('t_warm_s', 0):.0f}s"))
    if max_n:
        cards.append(("Longest Tested Step", f"≤ {max_n:,} aa", f"{max_gib:.1f} GiB JAX / 128 GiB" if max_gib else "Metal NAX unchunked"))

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
    W, H = 1140, 412
    cases_map = ab_data.get("cases") or {}
    sku = str(ab_data.get("hardware_sku") or "rtx_pro_6000_server_96gb_600w")
    sku_lbl = _sku_info(sku)["short"]

    # Realized complex totals: PD-L1 (115) + [127, 129] = 242/244; PD-L1 (115) + [223, 227] = 338/342; IL-2R (387) + [127, 129] = 514/516
    ordered_specs = [
        ("pdl1_vhh", "PD-L1 + VHH", "242/244 aa · nanobody"),
        ("pdl1_scfv", "PD-L1 + scFv", "338/342 aa · 2-chain H+L"),
        ("il2r_vhh", "IL-2R + VHH", "514/516 aa · receptor+VHH"),
    ]
    cand_vers = sorted(
        {
            vk
            for entry in cases_map.values()
            if isinstance(entry, dict)
            for vk, vv in entry.items()
            if vk not in (UPSTREAM_PARENT_VERSION, "label") and isinstance(vv, dict) and vv.get("ok")
        },
        key=_version_sort_key,
    )
    ab_ver = cand_vers[-1] if cand_vers else "v1.0.1"
    rows: list[dict[str, Any]] = []
    for key, title, sub in ordered_specs:
        entry = cases_map.get(key) or {}
        b = entry.get(UPSTREAM_PARENT_VERSION) or {}
        v = entry.get(ab_ver) or {}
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
    parts.append(_text(24, 34, f"Antibody (VHH & scFv) Paired Benchmarks ({ab_ver} vs. {UPSTREAM_PARENT_VERSION})", size=18, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, f"{sku_lbl} · 1:1 design_hash paired 140-round campaigns (2 trajs, 4 refolds/traj, target-bound + binder-alone validation)", size=11.1, fill=th["muted"]))

    parts.append(f'<rect x="836" y="22" width="12" height="12" rx="2.5" fill="{th["parent"]}"/>')
    parts.append(_text(854, 32, f"Upstream ({UPSTREAM_PARENT_VERSION})", size=11.2, weight="500", fill=th["text"]))
    parts.append('<rect x="984" y="22" width="12" height="12" rx="2.5" fill="url(#tc2GradH)"/>')
    parts.append(_text(1002, 32, f"TurboCraft2 ({ab_ver})", size=11.2, weight="600", fill=th["title"]))

    # Panel A: 2-Traj Wall & 2nd-Traj Warm Throughput
    px, py, pw, ph = 20, 68, 572, 308
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(px + 16, py + 24, "A. End-to-End Wall Speedup & 2nd-Traj Throughput", size=13.5, weight="700", fill=th["title"]))
    parts.append(_text(px + 16, py + 40, "Bars: 2nd-trajectory rate (traj/hr ↑) · Badges: 2-traj wall speedup & 2nd-traj rate ratio", size=10.0, fill=th["muted"]))

    if rows:
        max_hr = max(max(r["b_hr"], r["v_hr"]) for r in rows)
        axis_max = max(20.0, math.ceil((max_hr * 1.38) / 20.0) * 20.0)
        x0, x1 = px + 140, px + pw - 134
        y_top, y_bot = py + 58, py + ph - 42
        n_ticks = 4
        for i in range(n_ticks + 1):
            val = axis_max * i / float(n_ticks)
            gx = x0 + (x1 - x0) * (val / axis_max)
            parts.append(f'<line x1="{gx:.1f}" y1="{y_top}" x2="{gx:.1f}" y2="{y_bot}" stroke="{th["axis"] if i == 0 else th["grid"]}" stroke-width="0.9"/>')
            parts.append(_text(gx, y_bot + 15, f"{val:.0f}", size=9.6, fill=th["muted"], anchor="middle"))
        parts.append(_text((x0 + x1) / 2, y_bot + 30, "2nd-Trajectory Rate (traj/hr, higher is better)", size=9.6, fill=th["muted"], anchor="middle"))

        row_h = (y_bot - y_top) / len(rows)
        for idx, r in enumerate(rows):
            cy = y_top + idx * row_h + row_h * 0.5
            parts.append(_text(x0 - 10, cy - 4, r["title"], size=11.3, weight="700", fill=th["title"], anchor="end"))
            parts.append(_text(x0 - 10, cy + 10, r["sub"], size=9.0, fill=th["muted"], anchor="end"))
            bw_b = (x1 - x0) * (r["b_hr"] / axis_max)
            bw_v = (x1 - x0) * (r["v_hr"] / axis_max)
            parts.append(f'<rect x="{x0:.1f}" y="{cy - 17:.1f}" width="{bw_b:.1f}" height="14" rx="3" fill="{th["parent"]}"/>')
            parts.append(_text(x0 + bw_b + 5, cy - 6.5, f"{r['b_hr']:.1f}/hr · {r['b_wall']/60:.1f}m", size=9.2, fill=th["parent_text"]))
            parts.append(f'<rect x="{x0:.1f}" y="{cy + 1:.1f}" width="{bw_v:.1f}" height="17" rx="3.5" fill="url(#tc2GradH)"/>')
            parts.append(_text(x0 + bw_v + 5, cy + 13.5, f"{r['v_hr']:.1f}/hr · {r['v_wall']/60:.1f}m", size=9.6, weight="700", fill=th["teal_text"]))
            pill_x = px + pw - 122
            w_sp = r["b_wall"] / r["v_wall"]
            hr_sp = r["v_hr"] / r["b_hr"]
            parts.append(_pill(pill_x, cy - 17, 110, 21, f"{w_sp:.2f}× wall", th, size=10.6))
            parts.append(_text(pill_x + 55, cy + 16.5, f"{hr_sp:.2f}× 2nd-traj rate", size=8.7, weight="700", fill=th["teal_text"], anchor="middle"))

    # Panel B: Peak GPU Memory & Post-Design Interval
    bx, by, bw, bh = 610, 68, 510, 308
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(bx + 16, by + 24, "B. Peak GPU Memory & First Post-Design Interval", size=13.5, weight="700", fill=th["title"]))
    parts.append(_text(bx + 16, by + 40, "Sampled process peak (GiB) · T1 end-of-design → T2 start interval", size=10.0, fill=th["muted"]))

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
            parts.append(_text(gc, fy_bot + 27.5, f"-{drop:.0f}% peak memory", size=9.4, weight="700", fill=th["teal_text"], anchor="middle"))
            if r["b_t1p"] and r["v_t1p"]:
                parts.append(_text(gc, fy_bot + 40.0, f"T1 post: {r['b_t1p']:.0f}→{r['v_t1p']:.0f}s ({r['b_t1p']/r['v_t1p']:.1f}×)", size=8.5, fill=th["muted"], anchor="middle"))

    t1p_ratios = [r["b_t1p"] / r["v_t1p"] for r in rows if r.get("b_t1p") and r.get("v_t1p")]
    t1p_rng = f"{min(t1p_ratios):.1f}×–{max(t1p_ratios):.1f}×" if len(t1p_ratios) >= 2 else (f"{t1p_ratios[0]:.1f}×" if t1p_ratios else "substantially")
    parts.append(_text(24, H - 12, f"Three 1:1 paired antibody campaigns on {sku_lbl} (CUDA 13); time from end of first design stage to second trajectory fell {t1p_rng}.", size=9.7, fill=th["muted"]))
    return _svg_wrap(W, H, "Antibody VHH and scFv paired campaign speedups and real peak GPU memory reductions", "\n".join(parts), th)


def render_consumer_gpu_svg(cons_data: dict[str, Any], theme: str = "light") -> str:
    """Supplemental 2-panel Physical Consumer 16 GB & 24 GB GPU comparison (v1.0.2 vs v1.0.3)."""
    th = THEMES[theme]
    W, H = 1140, 488
    gpus = cons_data.get("gpus") or {}
    g16 = gpus.get("16gb") or {}
    g24 = gpus.get("24gb") or {}

    parts: list[str] = []
    parts.append(_text(24, 34, "Consumer 16 GB & 24 GB NVIDIA GPUs: Unchunked Speedups & Cold OOM→PASS Unlocks", size=17.5, weight="700", fill=th["title"]))
    parts.append(_text(24, 52, "Matched same-GPU v1.0.2 (BFC) vs. v1.0.3 (cuda_async + recalibrated tiers + BG compile) on physical RTX 5080 16 GB & RTX 4090 24 GB", size=11.0, fill=th["muted"]))

    # Top-right compact legend
    parts.append(f'<rect x="874" y="21" width="11" height="11" rx="2.5" fill="{th["prev"]}"/>')
    parts.append(_text(891, 30.5, "v1.0.2", size=11.0, weight="600", fill=th["prev_text"]))
    parts.append(f'<rect x="944" y="21" width="11" height="11" rx="2.5" fill="{th["teal_1"]}"/>')
    parts.append(_text(961, 30.5, "v1.0.3", size=11.0, weight="700", fill=th["teal_text"]))
    parts.append(f'<rect x="1014" y="21" width="11" height="11" rx="2.5" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-width="1"/>')
    parts.append(_text(1031, 30.5, "v1.0.2 OOM", size=10.6, weight="600", fill=th["oom_text"]))

    # Panel A (Left): Unchunked Step Speed & OOM->PASS Capacity Rungs
    ax, ay, aw, ah = 20, 68, 542, 386
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(ax + 16, ay + 24, "A. Step Latency & OOM→PASS Capacity Ladder (auto subbatch)", size=13.0, weight="700", fill=th["title"]))
    parts.append(_text(ax + 16, ay + 40, "Warm step time (s) & NVML peak VRAM · lower is faster", size=10.0, fill=th["muted"]))

    ladder_specs = [
        ("16gb", "457", "grad", "5080 16G · 457 aa grad"),
        ("16gb", "480", "val", "5080 16G · 480 aa val"),
        ("16gb", "512", "grad", "5080 16G · 512 aa grad"),
        ("16gb", "512", "val", "5080 16G · 512 aa val"),
        ("24gb", "544", "grad", "4090 24G · 544 aa grad"),
        ("24gb", "608", "grad", "4090 24G · 608 aa grad"),
        ("24gb", "640", "grad", "4090 24G · 640 aa grad"),
        ("24gb", "608", "val", "4090 24G · 608 aa val"),
    ]
    l_rows: list[dict[str, Any]] = []
    for slot, lkey, mode, label in ladder_specs:
        g = g16 if slot == "16gb" else g24
        entry = (g.get("ladder") or {}).get(lkey) or {}
        r2 = (entry.get("v1.0.2") or {}).get(mode) or {}
        r3 = (entry.get("v1.0.3") or {}).get(mode) or {}
        if not r3.get("ok"):
            continue
        l_rows.append({
            "slot": slot,
            "label": label,
            "v2_ok": bool(r2.get("ok")),
            "v2_oom": bool(r2.get("oom") or r2.get("status") == "oom"),
            "v2_s": (_finite_pos(r2.get("warm_median_ms")) or 0.0) / 1000.0,
            "v3_s": (_finite_pos(r3.get("warm_median_ms")) or 0.0) / 1000.0,
            "v2_vram": _finite_pos(r2.get("nvml_peak_vram_gib")) or 0.0,
            "v3_vram": _finite_pos(r3.get("nvml_peak_vram_gib")) or 0.0,
            "v3_plan": str(r3.get("subbatch_plan") or "full"),
        })

    if l_rows:
        row_y0 = ay + 54
        row_h = (ah - 64) / len(l_rows)
        bar_x0 = ax + 160
        bar_max_w = 196.0
        max_s = max(max(r["v2_s"] if r["v2_ok"] else 0.0, r["v3_s"]) for r in l_rows) * 1.12
        for idx, r in enumerate(l_rows):
            ry = row_y0 + idx * row_h
            if idx == 4:
                parts.append(f'<line x1="{ax + 14}" y1="{ry - 2.5:.1f}" x2="{ax + aw - 14}" y2="{ry - 2.5:.1f}" stroke="{th["axis"]}" stroke-dasharray="4,3" stroke-width="0.9"/>')
            elif idx > 0:
                parts.append(f'<line x1="{ax + 14}" y1="{ry - 2.5:.1f}" x2="{ax + aw - 14}" y2="{ry - 2.5:.1f}" stroke="{th["border"]}" stroke-width="0.6"/>')
            parts.append(_text(ax + 14, ry + 15.0, r["label"], size=10.3, weight="600", fill=th["title"]))
            if r["v2_vram"] > 0 and r["v3_vram"] > 0:
                dv = r["v3_vram"] - r["v2_vram"]
                vtxt = f"{r['v2_vram']:.1f}→{r['v3_vram']:.1f}G ({dv:+.1f}G)"
                parts.append(_text(ax + 14, ry + 28.5, vtxt, size=8.8, fill=th["teal_text"] if dv < 0 else th["muted"]))
            # v1.0.2 top bar (or OOM badge)
            by2 = ry + 4.5
            by3 = ry + 18.5
            bh = 10.5
            if r["v2_ok"] and r["v2_s"] > 0:
                w2 = max(4.0, (r["v2_s"] / max(0.1, max_s)) * bar_max_w)
                parts.append(f'<rect x="{bar_x0:.1f}" y="{by2:.1f}" width="{w2:.1f}" height="{bh:.1f}" rx="2.5" fill="{th["prev"]}" fill-opacity="0.72"/>')
                parts.append(_text(bar_x0 + w2 + 5.0, by2 + 8.6, f"{r['v2_s']:.2f}s", size=9.0, fill=th["prev_text"]))
            else:
                parts.append(f'<rect x="{bar_x0:.1f}" y="{by2:.1f}" width="84" height="{bh:.1f}" rx="2.5" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-width="0.9"/>')
                parts.append(_text(bar_x0 + 42.0, by2 + 8.4, "v1.0.2 OOM", size=8.3, weight="700", fill=th["oom_text"], anchor="middle"))
            # v1.0.3 bottom bar
            w3 = max(4.0, (r["v3_s"] / max(0.1, max_s)) * bar_max_w)
            parts.append(f'<rect x="{bar_x0:.1f}" y="{by3:.1f}" width="{w3:.1f}" height="{bh:.1f}" rx="2.5" fill="url(#tc2GradH)"/>')
            parts.append(_text(bar_x0 + w3 + 5.0, by3 + 8.6, f"{r['v3_s']:.2f}s ({r['v3_plan']})", size=9.1, weight="700", fill=th["teal_text"]))
            # Right-side badge pill
            px_pill = ax + aw - 92
            if r["v2_ok"] and r["v2_s"] > 0:
                sp = r["v2_s"] / r["v3_s"]
                parts.append(_pill(px_pill, ry + 7.5, 78, 22, f"{sp:.2f}×", th, size=10.5))
            else:
                parts.append(_pill(px_pill, ry + 7.5, 78, 22, "OOM→PASS", th, size=9.2))

    # Panel B (Right): Real Multi-Trajectory Campaigns (Cold Wall Time & OOM->PASS)
    bx, by, bw, bh_p = 578, 68, 542, 386
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh_p}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(bx + 16, by + 24, "B. Real Multi-Trajectory Campaigns (Cold, Empty Cache)", size=13.0, weight="700", fill=th["title"]))
    parts.append(_text(bx + 16, by + 40, "End-to-end 140-round campaign wall time (min) & peak NVML VRAM", size=10.0, fill=th["muted"]))

    camp_specs = [
        ("16gb", "pdl1_fixed", "5080 16G · PD-L1 Fixed", "3 trajs · 179 aa"),
        ("16gb", "pdl1_varlen", "5080 16G · PD-L1 Varlen", "4 trajs · [60–100 aa]"),
        ("16gb", "il2r_medium", "5080 16G · IL-2R Med", "2 trajs · 457 aa"),
        ("24gb", "pdl1_fixed", "4090 24G · PD-L1 Fixed", "3 trajs · 179 aa"),
        ("24gb", "pdl1_varlen", "4090 24G · PD-L1 Varlen", "4 trajs · [60–100 aa]"),
        ("24gb", "il2r_medium", "4090 24G · IL-2R Med", "2 trajs · 457 aa"),
        ("24gb", "hIL2R_large", "4090 24G · hIL2R Large", "2 trajs · 544 aa"),
    ]
    c_rows: list[dict[str, Any]] = []
    for slot, ckey, label, sub in camp_specs:
        g = g16 if slot == "16gb" else g24
        centry = (g.get("campaigns") or {}).get(ckey) or {}
        c2 = (centry.get("v1.0.2") or {}).get("cold") or {}
        c3 = (centry.get("v1.0.3") or {}).get("cold") or {}
        if not c3.get("ok"):
            continue
        c_rows.append({
            "slot": slot,
            "label": label,
            "sub": sub,
            "v2_ok": bool(c2.get("ok")),
            "v2_wall": _finite_pos(c2.get("process_wall_s")) or 0.0,
            "v3_wall": _finite_pos(c3.get("process_wall_s")) or 0.0,
            "v2_vram": _finite_pos(c2.get("nvml_peak_vram_gib")) or 0.0,
            "v3_vram": _finite_pos(c3.get("nvml_peak_vram_gib")) or 0.0,
            "v3_thr": _finite_pos(c3.get("warm_throughput_traj_hr")) or 0.0,
        })

    if c_rows:
        row_y0 = by + 54
        row_h = (bh_p - 64) / len(c_rows)
        bar_x0 = bx + 164
        bar_max_w = 192.0
        max_w = max(max(r["v2_wall"] if r["v2_ok"] else 0.0, r["v3_wall"]) for r in c_rows) * 1.15
        for idx, r in enumerate(c_rows):
            ry = row_y0 + idx * row_h
            if idx == 3:
                parts.append(f'<line x1="{bx + 14}" y1="{ry - 2.5:.1f}" x2="{bx + bw - 14}" y2="{ry - 2.5:.1f}" stroke="{th["axis"]}" stroke-dasharray="4,3" stroke-width="0.9"/>')
            elif idx > 0:
                parts.append(f'<line x1="{bx + 14}" y1="{ry - 2.5:.1f}" x2="{bx + bw - 14}" y2="{ry - 2.5:.1f}" stroke="{th["border"]}" stroke-width="0.6"/>')
            parts.append(_text(bx + 14, ry + 16.5, r["label"], size=10.3, weight="600", fill=th["title"]))
            vram_note = f"{r['v3_vram']:.1f}G NVML"
            if r["v2_vram"] > 0 and r["v3_vram"] > 0 and (r["v3_vram"] - r["v2_vram"]) <= -0.3:
                vram_note = f"{r['v2_vram']:.1f}→{r['v3_vram']:.1f}G NVML"
            parts.append(_text(bx + 14, ry + 30.5, f"{r['sub']} · {vram_note}", size=8.6, fill=th["muted"]))

            by2 = ry + 6.5
            by3 = ry + 22.0
            bh_b = 11.5
            if r["v2_ok"] and r["v2_wall"] > 0:
                w2 = max(4.0, (r["v2_wall"] / max(1.0, max_w)) * bar_max_w)
                parts.append(f'<rect x="{bar_x0:.1f}" y="{by2:.1f}" width="{w2:.1f}" height="{bh_b:.1f}" rx="2.5" fill="{th["prev"]}" fill-opacity="0.72"/>')
                parts.append(_text(bar_x0 + w2 + 5.0, by2 + 9.2, f"{r['v2_wall']/60.0:.1f} min", size=9.1, fill=th["prev_text"]))
            else:
                parts.append(f'<rect x="{bar_x0:.1f}" y="{by2:.1f}" width="92" height="{bh_b:.1f}" rx="2.5" fill="{th["oom_bg"]}" stroke="{th["oom_stroke"]}" stroke-width="0.9"/>')
                parts.append(_text(bar_x0 + 46.0, by2 + 9.0, "v1.0.2 OOM", size=8.5, weight="700", fill=th["oom_text"], anchor="middle"))

            w3 = max(4.0, (r["v3_wall"] / max(1.0, max_w)) * bar_max_w)
            parts.append(f'<rect x="{bar_x0:.1f}" y="{by3:.1f}" width="{w3:.1f}" height="{bh_b:.1f}" rx="2.5" fill="url(#tc2GradH)"/>')
            parts.append(_text(bar_x0 + w3 + 5.0, by3 + 9.2, f"{r['v3_wall']/60.0:.1f} min", size=9.2, weight="700", fill=th["teal_text"]))

            px_pill = bx + bw - 92
            if r["v2_ok"] and r["v2_wall"] > 0:
                sp = r["v2_wall"] / r["v3_wall"]
                parts.append(_pill(px_pill, ry + 10.5, 78, 22, f"{sp:.2f}×", th, size=10.5))
            else:
                parts.append(_pill(px_pill, ry + 10.5, 78, 22, "OOM→PASS", th, size=9.2))

    parts.append(_text(24, H - 12, "Same-GPU matched runs on physical RTX 5080 (15.9 GiB) and RTX 4090 (24.0 GiB), CUDA 13; 10/10 passing pairs verified identical design hashes.", size=9.6, fill=th["muted"]))
    return _svg_wrap(W, H, "Consumer 16 GB and 24 GB NVIDIA GPU step speedups, OOM to PASS unlocks, and campaign wall times", "\n".join(parts), th)


def render_early_exit_funnel_svg(ee_data: dict[str, Any], theme: str = "light") -> str:
    """Render Early-Exit Compute Funnel & Fixed-Budget Campaign Odds SVG."""
    th = THEMES[theme]
    W, H = 1160, 392
    parts: list[str] = []

    funnel = ee_data.get("funnel_active_7") or {}
    agg = ee_data.get("active_7_aggregate") or {}
    fb = ee_data.get("fixed_budget_simulation") or {}
    csum = ee_data.get("corpus_summary") or {}
    buckets = funnel.get("buckets") or {}

    base_h = float(funnel.get("total_gpu_hours", 127.854))
    acc_h = float((buckets.get("accepted") or {}).get("gpu_hours", 22.9175))
    mpnn_final_h = float((buckets.get("fail_mpnn_refold") or {}).get("gpu_hours", 28.9087)) + float(
        (buckets.get("fail_final") or {}).get("gpu_hours", 22.3585)
    )
    mid_h = (
        float((buckets.get("fail_anneal") or {}).get("gpu_hours", 19.7078))
        + float((buckets.get("fail_mutate") or {}).get("gpu_hours", 16.9694))
        + float((buckets.get("fail_harden") or {}).get("gpu_hours", 14.046))
    )
    stock_early_h = float((buckets.get("fail_screen") or {}).get("gpu_hours", 2.2411)) + float(
        (buckets.get("fail_refine") or {}).get("gpu_hours", 0.7051)
    )
    unsucc_pct = float(funnel.get("unsuccessful_gpu_hours", 104.9365)) / max(1e-6, base_h) * 100.0
    stock_early_pct = float(funnel.get("stock_early_stop_pct", 2.3043))

    safe = agg.get("safe") or {}
    bal = agg.get("balanced") or {}
    safe_h = float(safe.get("gpu_hours", 117.0403))
    bal_h = float(bal.get("gpu_hours", 111.91))
    safe_reclaimed = max(0.0, base_h - safe_h)
    bal_reclaimed = max(0.0, base_h - bal_h)
    bal_acc_h = acc_h * (float(bal.get("winners_kept", 693)) / max(1.0, float(agg.get("winners", 695))))

    parts.append(_text(24, 32, "Where GPU Hours Go — and What Early Exit Reclaims", size=19.0, weight="700", fill=th["title"]))
    parts.append(
        _text(
            24,
            51,
            f"{int(funnel.get('total_trajectories', 5523)):,} full-trace trajectories across 7 active modalities "
            f"({int(agg.get('campaigns', 114))} campaigns, {int(csum.get('full_trace_productive_targets', 19))} productive targets) · "
            f"{base_h:.2f} GPU-hrs baseline",
            size=11.0,
            fill=th["muted"],
        )
    )

    # === Left Panel A: Compute Funnel Stacked Bars ===
    ax, ay, aw, ah = 20, 66, 668, 290
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(ax + 16, ay + 24, "A. Compute breakdown before & after early exit (GPU-hours)", size=13.2, weight="700", fill=th["title"]))
    parts.append(
        _text(
            ax + 16,
            ay + 41,
            f"{unsucc_pct:.1f}% of baseline GPU time ends in failure; stock screen+refine stops only {stock_early_pct:.1f}%",
            size=9.8,
            fill=th["muted"],
        )
    )

    bx0 = ax + 114.0
    bar_w = 418.0
    bx1 = bx0 + bar_w

    def _xh(hours: float) -> float:
        return bx0 + bar_w * (max(0.0, min(hours, base_h)) / max(1e-6, base_h))

    # Vertical guide at accepted boundary & 100% baseline
    x_acc = _xh(acc_h)
    parts.append(f'<line x1="{x_acc:.1f}" y1="{ay + 56}" x2="{x_acc:.1f}" y2="{ay + 224}" stroke="{th["teal_0"]}" stroke-width="1.1" stroke-dasharray="3,3" opacity="0.7"/>')
    parts.append(f'<line x1="{bx1:.1f}" y1="{ay + 56}" x2="{bx1:.1f}" y2="{ay + 224}" stroke="{th["axis"]}" stroke-width="1.0" stroke-dasharray="3,3"/>')

    bar_h = 36.0
    row_ys = [ay + 66.0, ay + 124.0, ay + 182.0]

    # Row 1: off (stock)
    y0 = row_ys[0]
    parts.append(_text(bx0 - 10.0, y0 + 15.0, "off (stock)", size=11.0, weight="700", fill=th["parent_text"], anchor="end"))
    parts.append(_text(bx0 - 10.0, y0 + 28.5, "baseline", size=9.0, fill=th["muted"], anchor="end"))
    segs_off = [
        (acc_h, "url(#tc2GradH)", f"{acc_h / base_h * 100:.1f}%", "#ffffff"),
        (mpnn_final_h, th["stage_mpnn"], f"MPNN/Final {mpnn_final_h / base_h * 100:.1f}%", "#ffffff"),
        (mid_h, th["stage_mid"], f"Anneal/Harden/Mut {mid_h / base_h * 100:.1f}%", "#ffffff"),
        (stock_early_h, th["stage_early"], "", th["text"]),
    ]
    cur_x = bx0
    for seg_i, (sh, sfill, slbl, stxt) in enumerate(segs_off):
        sw = bar_w * (sh / base_h)
        rx = 5.0 if seg_i in (0, len(segs_off) - 1) else 0.0
        parts.append(f'<rect x="{cur_x:.1f}" y="{y0:.1f}" width="{max(1.5, sw):.1f}" height="{bar_h:.1f}" rx="{rx:.1f}" fill="{sfill}"/>')
        if slbl and sw >= 42.0:
            parts.append(_text(cur_x + sw / 2.0, y0 + 22.0, slbl, size=9.3 if sw >= 100 else 8.8, weight="700", fill=stxt, anchor="middle"))
        cur_x += sw
    parts.append(_text(bx1 + 10.0, y0 + 15.5, f"{base_h:.2f} h", size=11.2, weight="700", fill=th["title"]))
    parts.append(_text(bx1 + 10.0, y0 + 29.0, f"{int(agg.get('winners', 695))} hits · {int(agg.get('elite_80', 283))} elite", size=8.9, fill=th["muted"]))

    # Row 2: safe (default)
    y1 = row_ys[1]
    parts.append(_text(bx0 - 10.0, y1 + 15.0, "safe (default)", size=11.0, weight="700", fill=th["emerald_text"], anchor="end"))
    parts.append(_text(bx0 - 10.0, y1 + 28.5, f"{float(safe.get('stopped_pct', 21.3)):.1f}% pruned", size=9.0, fill=th["muted"], anchor="end"))
    w_s_acc = bar_w * (acc_h / base_h)
    w_s_rem = bar_w * ((safe_h - acc_h) / base_h)
    w_s_rec = bar_w * (safe_reclaimed / base_h)
    parts.append(f'<rect x="{bx0:.1f}" y="{y1:.1f}" width="{w_s_acc:.1f}" height="{bar_h:.1f}" rx="5" fill="url(#tc2GradH)"/>')
    parts.append(_text(bx0 + w_s_acc / 2.0, y1 + 22.0, "100% kept", size=8.8, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(f'<rect x="{bx0 + w_s_acc:.1f}" y="{y1:.1f}" width="{w_s_rem:.1f}" height="{bar_h:.1f}" fill="{th["stage_late"]}"/>')
    parts.append(_text(bx0 + w_s_acc + w_s_rem / 2.0, y1 + 22.0, f"Unsuccessful ({safe_h - acc_h:.1f} h)", size=9.3, weight="600", fill="#ffffff", anchor="middle"))
    parts.append(f'<rect x="{bx0 + w_s_acc + w_s_rem:.1f}" y="{y1:.1f}" width="{w_s_rec:.1f}" height="{bar_h:.1f}" rx="4" fill="url(#hatchEmerald)" stroke="{th["emerald"]}" stroke-width="1.3"/>')
    cx_s_rec = bx0 + w_s_acc + w_s_rem + w_s_rec / 2.0
    parts.append(f'<rect x="{cx_s_rec - 18.0:.1f}" y="{y1 + 10.0:.1f}" width="36.0" height="16.0" rx="3.5" fill="{th["pill_bg"]}" fill-opacity="0.94"/>')
    parts.append(_text(cx_s_rec, y1 + 21.3, f"−{float(safe.get('saved_pct', 8.5)):.1f}%", size=8.5, weight="700", fill=th["emerald_text"], anchor="middle"))
    parts.append(_text(bx1 + 10.0, y1 + 15.5, f"{safe_h:.2f} h", size=11.2, weight="700", fill=th["emerald_text"]))
    parts.append(_text(bx1 + 10.0, y1 + 29.0, f"{int(safe.get('winners_kept', 695))}/695 · +{float(safe.get('hits_gain_pct', 9.2)):.1f}% /hr", size=8.9, weight="600", fill=th["emerald_text"]))

    # Row 3: balanced
    y2 = row_ys[2]
    parts.append(_text(bx0 - 10.0, y2 + 15.0, "balanced", size=11.0, weight="700", fill=th["amber_text"], anchor="end"))
    parts.append(_text(bx0 - 10.0, y2 + 28.5, f"{float(bal.get('stopped_pct', 28.3)):.1f}% pruned", size=9.0, fill=th["muted"], anchor="end"))
    w_b_acc = bar_w * (bal_acc_h / base_h)
    w_b_rem = bar_w * ((bal_h - bal_acc_h) / base_h)
    w_b_rec = bar_w * (bal_reclaimed / base_h)
    parts.append(f'<rect x="{bx0:.1f}" y="{y2:.1f}" width="{w_b_acc:.1f}" height="{bar_h:.1f}" rx="5" fill="url(#tc2GradH)"/>')
    parts.append(_text(bx0 + w_b_acc / 2.0, y2 + 22.0, "99.7% kept", size=8.8, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(f'<rect x="{bx0 + w_b_acc:.1f}" y="{y2:.1f}" width="{w_b_rem:.1f}" height="{bar_h:.1f}" fill="{th["stage_late"]}"/>')
    parts.append(_text(bx0 + w_b_acc + w_b_rem / 2.0, y2 + 22.0, f"Unsuccessful ({bal_h - bal_acc_h:.1f} h)", size=9.3, weight="600", fill="#ffffff", anchor="middle"))
    parts.append(f'<rect x="{bx0 + w_b_acc + w_b_rem:.1f}" y="{y2:.1f}" width="{w_b_rec:.1f}" height="{bar_h:.1f}" rx="4" fill="url(#hatchAmber)" stroke="{th["amber"]}" stroke-width="1.3"/>')
    cx_b_rec = bx0 + w_b_acc + w_b_rem + w_b_rec / 2.0
    parts.append(f'<rect x="{cx_b_rec - 20.5:.1f}" y="{y2 + 10.0:.1f}" width="41.0" height="16.0" rx="3.5" fill="{th["amber_bg"]}" fill-opacity="0.94"/>')
    parts.append(_text(cx_b_rec, y2 + 21.3, f"−{float(bal.get('saved_pct', 12.5)):.1f}%", size=8.6, weight="700", fill=th["amber_text"], anchor="middle"))
    parts.append(_text(bx1 + 10.0, y2 + 15.5, f"{bal_h:.2f} h", size=11.2, weight="700", fill=th["amber_text"]))
    parts.append(_text(bx1 + 10.0, y2 + 29.0, f"{int(bal.get('winners_kept', 693))}/695 · +{float(bal.get('hits_gain_pct', 13.9)):.1f}% /hr", size=8.9, weight="600", fill=th["amber_text"]))

    # Panel A legend strip
    ly = ay + ah - 32.0
    legend_items = [
        (ax + 16, th["teal_1"], "", "Accepted (17.9%)"),
        (ax + 128, th["stage_mpnn"], "", "MPNN / Final (40.1%)"),
        (ax + 264, th["stage_mid"], "", "Anneal / Harden / Mut (39.7%)"),
        (ax + 442, th["stage_early"], "", "Stock stop (2.3%)"),
        (ax + 556, "url(#hatchEmerald)", th["emerald"], "Reclaimed"),
    ]
    for lx, lfill, lstroke, llbl in legend_items:
        st_attr = f' stroke="{lstroke}" stroke-width="1.0"' if lstroke else ""
        parts.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="10" height="10" rx="2" fill="{lfill}"{st_attr}/>')
        parts.append(_text(lx + 14.0, ly + 8.5, llbl, size=8.9, fill=th["muted"]))

    parts.append(
        _text(
            ax + 16,
            ay + ah - 10.0,
            "Reclaimed GPU hours reinvest directly into fresh trajectories, lifting accepted & elite hits/GPU-hr without lowering thresholds.",
            size=9.1,
            fill=th["muted"],
        )
    )

    # === Right Panel B: Fixed-Budget Campaign Odds & Rate Cards ===
    bx, by, bw, bh = 702, 66, 438, 290
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(bx + 16, by + 24, "B. Fixed-budget campaign odds & elite throughput", size=13.2, weight="700", fill=th["title"]))
    parts.append(
        _text(
            bx + 16,
            by + 41,
            f"{int(fb.get('draws', 2000)):,} paired draws · {int(fb.get('avg_baseline_attempts', 20))} baseline attempts/campaign",
            size=9.8,
            fill=th["muted"],
        )
    )

    fb_off = fb.get("off") or {}
    fb_safe = fb.get("safe") or {}
    fb_bal = fb.get("balanced") or {}

    odds_groups = [
        (
            "P(≥ 1 accepted design)",
            float(fb_off.get("p_ge_1_accepted_pct", 68.3)),
            float(fb_safe.get("p_ge_1_accepted_pct", 70.5)),
            float(fb_bal.get("p_ge_1_accepted_pct", 71.4)),
        ),
        (
            "P(≥ 1 elite i_pTM ≥ 0.80)",
            float(fb_off.get("p_ge_1_elite_80_pct", 38.4)),
            float(fb_safe.get("p_ge_1_elite_80_pct", 39.6)),
            float(fb_bal.get("p_ge_1_elite_80_pct", 40.4)),
        ),
    ]

    ox0 = bx + 78.0
    ox1 = bx + bw - 94.0
    ow = ox1 - ox0
    gy_starts = [by + 64.0, by + 140.0]

    for g_idx, (gtitle, v_off, v_safe, v_bal) in enumerate(odds_groups):
        gy = gy_starts[g_idx]
        parts.append(_text(bx + 16, gy, gtitle, size=10.6, weight="700", fill=th["title"]))
        bars = [
            ("off", v_off, th["parent"], th["parent_text"], ""),
            ("safe", v_safe, th["emerald_bar"], th["emerald_text"], f" (+{v_safe - v_off:.1f} pp)"),
            ("balanced", v_bal, th["amber_bar"], th["amber_text"], f" (+{v_bal - v_off:.1f} pp)"),
        ]
        for b_idx, (blbl, bval, bfill, btcol, delta_s) in enumerate(bars):
            by_row = gy + 9.0 + b_idx * 17.5
            parts.append(_text(ox0 - 8.0, by_row + 9.5, blbl, size=9.2, weight="600" if b_idx > 0 else "400", fill=btcol, anchor="end"))
            parts.append(f'<rect x="{ox0:.1f}" y="{by_row:.1f}" width="{ow:.1f}" height="11.5" rx="3.5" fill="{th["bar_track"]}"/>')
            w_val = max(4.0, ow * (bval / 85.0))
            parts.append(f'<rect x="{ox0:.1f}" y="{by_row:.1f}" width="{w_val:.1f}" height="11.5" rx="3.5" fill="{bfill}"/>')
            parts.append(_text(ox1 + 6.0, by_row + 9.5, f"{bval:.1f}%{delta_s}", size=9.1, weight="700" if b_idx > 0 else "600", fill=btcol))

    # Bottom 3 summary tiles inside Panel B
    tile_y = by + 216.0
    tile_h = 62.0
    tile_gap = 10.0
    tile_w = (bw - 32.0 - 2 * tile_gap) / 3.0
    tiles = [
        (
            "off (baseline)",
            th["border"],
            th["parent_text"],
            f"{float(agg.get('hits_per_gpu_hr', 5.44)):.2f} hits/hr",
            f"{float(agg.get('elite_per_gpu_hr', 2.21)):.2f} elite/hr",
            "695 hits · 283 elite",
        ),
        (
            "safe (default)",
            th["emerald"],
            th["emerald_text"],
            f"{float(safe.get('hits_per_gpu_hr', 5.94)):.2f}/hr (+{float(safe.get('hits_gain_pct', 9.2)):.1f}%)",
            f"{float(safe.get('elite_per_gpu_hr', 2.42)):.2f} elite (+{float(safe.get('elite_gain_pct', 9.2)):.1f}%)",
            "695/695 · 283/283",
        ),
        (
            "balanced",
            th["amber"],
            th["amber_text"],
            f"{float(bal.get('hits_per_gpu_hr', 6.19)):.2f}/hr (+{float(bal.get('hits_gain_pct', 13.9)):.1f}%)",
            f"{float(bal.get('elite_per_gpu_hr', 2.52)):.2f} elite (+{float(bal.get('elite_gain_pct', 13.8)):.1f}%)",
            "693/695 · 282/283",
        ),
    ]
    for ti, (ttitle, tstroke, ttcol, l1, l2, l3) in enumerate(tiles):
        tx = bx + 16.0 + ti * (tile_w + tile_gap)
        parts.append(f'<rect x="{tx:.1f}" y="{tile_y:.1f}" width="{tile_w:.1f}" height="{tile_h:.1f}" rx="7" fill="{th["subpanel"]}" stroke="{tstroke}" stroke-width="1.2"/>')
        parts.append(_text(tx + 9.0, tile_y + 15.0, ttitle, size=9.2, weight="700", fill=ttcol))
        parts.append(_text(tx + 9.0, tile_y + 30.0, l1, size=9.3, weight="700", fill=th["title"]))
        parts.append(_text(tx + 9.0, tile_y + 43.0, l2, size=8.8, weight="600", fill=ttcol))
        parts.append(_text(tx + 9.0, tile_y + 55.0, l3, size=8.1, fill=th["muted"]))

    parts.append(
        _text(
            24,
            H - 12,
            f"Frozen v1 replay across {int(funnel.get('total_trajectories', 5523)):,} active-7 trajectories; rank-1 best i_pDAE design retained in "
            f"{int(csum.get('rank1_kept_safe', 97))}/{int(csum.get('rank1_campaigns_active', 97))} productive campaigns in both safe and balanced modes.",
            size=9.3,
            fill=th["muted"],
        )
    )
    return _svg_wrap(
        W,
        H,
        "TurboCraft2 early-exit compute funnel showing 82.1% baseline unsuccessful GPU hours, reclaimed safe and balanced compute, and fixed-budget campaign odds",
        "\n".join(parts),
        th,
        include_hatch=True,
    )


def render_early_exit_gates_svg(ee_data: dict[str, Any], theme: str = "light") -> str:
    """Render Frozen v1 Modality Gate Map & Early-to-Final Spearman Correlation SVG."""
    th = THEMES[theme]
    W, H = 1160, 418
    parts: list[str] = []

    mods = ee_data.get("by_modality") or {}
    parts.append(_text(24, 32, "Frozen v1 Early-Exit Gate Map & Early-to-Final Quality Signal", size=19.0, weight="700", fill=th["title"]))
    parts.append(
        _text(
            24,
            51,
            "Modality-specific raw AF2 i_pTM checkpoints across the 140-round design trajectory · auto-bypassed for large_binder, multistate, or custom filters",
            size=11.0,
            fill=th["muted"],
        )
    )

    # Legend top-right
    parts.append(f'<rect x="920" y="21" width="11" height="11" rx="2.5" fill="{th["emerald_bar"]}"/>')
    parts.append(_text(936, 30, "safe (default)", size=10.6, weight="700", fill=th["emerald_text"]))
    parts.append(f'<rect x="1032" y="21" width="11" height="11" rx="2.5" fill="{th["amber_bar"]}"/>')
    parts.append(_text(1048, 30, "balanced", size=10.6, weight="700", fill=th["amber_text"]))

    # === Left Panel A: Stage Timeline & Modality Threshold Pins ===
    ax, ay, aw, ah = 20, 66, 686, 314
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(ax + 16, ay + 24, "A. Stage timeline & exact raw AF2 i_pTM gate thresholds", size=13.2, weight="700", fill=th["title"]))
    parts.append(_text(ax + 16, ay + 40, "Trajectories below threshold stop immediately; remaining stages (Anneal → MPNN) are skipped", size=9.6, fill=th["muted"]))

    pols = ee_data.get("frozen_v1_policies") or {}
    fs_pol = pols.get("fixed_scaffolds") or {}
    pep_pol = pols.get("peptides") or {}
    bnd_pol = pols.get("binder") or {}

    def _fmt_thr(val: float) -> str:
        return f"{float(val):.2f}"

    vhh_s_m35 = fs_pol["safe"]["screen_checkpoints"][0][1]
    vhh_b_m35 = fs_pol["balanced"]["screen_checkpoints"][0][1]
    vhh_s_g = fs_pol["safe"]["refine_max_sr_threshold"]
    vhh_b_g = fs_pol["balanced"]["refine_max_sr_threshold"]
    pep_s_m35 = pep_pol["safe"]["screen_checkpoints"][0][1]
    pep_b_m40 = pep_pol["balanced"]["screen_checkpoints"][0][1]
    pep_s_g = pep_pol["safe"]["refine_max_sr_threshold"]
    pep_b_g = pep_pol["balanced"]["refine_max_sr_threshold"]
    bnd_s_s = bnd_pol["safe"]["screen_gate_threshold"]
    bnd_s_ps = bnd_pol["safe"]["screen_gate_max_plddt"]
    bnd_s_g = bnd_pol["safe"]["refine_max_sr_threshold"]
    bnd_s_pr = bnd_pol["safe"]["refine_max_sr_max_plddt"]
    bnd_b_s = bnd_pol["balanced"]["screen_gate_threshold"]
    bnd_b_g = bnd_pol["balanced"]["refine_max_sr_threshold"]

    tx0 = ax + 148.0
    stages = [
        ("Screen (50r)", 190.0, th["teal_0"]),
        ("Refine (25/75r)", 92.0, th["teal_1"]),
        ("Anneal (45r)", 62.0, th["stage_mid"]),
        ("Harden", 50.0, th["stage_mid"]),
        ("Mutate", 54.0, th["stage_late"]),
        ("MPNN+Refold", 72.0, th["stage_mpnn"]),
    ]
    sy_hdr = ay + 52.0
    cur_x = tx0
    stage_edges: dict[str, tuple[float, float]] = {}
    for slbl, sw, scol in stages:
        parts.append(f'<rect x="{cur_x:.1f}" y="{sy_hdr:.1f}" width="{sw - 2.0:.1f}" height="21.0" rx="4" fill="{scol}"/>')
        parts.append(_text(cur_x + (sw - 2.0) / 2.0, sy_hdr + 13.8, slbl, size=8.5, weight="700", fill="#ffffff", anchor="middle"))
        stage_edges[slbl] = (cur_x, cur_x + sw)
        cur_x += sw
    tx1 = cur_x

    # Checkpoint x-positions
    x_m35 = tx0 + 62.0
    x_m40 = tx0 + 124.0
    x_s = tx0 + 189.0
    x_g = tx0 + 281.0
    track_top = sy_hdr + 36.0
    track_bot = ay + ah - 32.0

    # Shaded "saved tail" region (Anneal -> MPNN+Refold)
    parts.append(
        f'<rect x="{x_g + 1.0:.1f}" y="{track_top - 4.0:.1f}" width="{tx1 - x_g - 3.0:.1f}" height="{track_bot - track_top + 6.0:.1f}" '
        f'rx="5" fill="{th["unlock_fill"]}" opacity="0.22"/>'
    )

    for cx_pin, clbl in ((x_m35, "M35"), (x_m40, "M40"), (x_s, "S"), (x_g, "G")):
        parts.append(f'<line x1="{cx_pin:.1f}" y1="{sy_hdr + 22.0:.1f}" x2="{cx_pin:.1f}" y2="{track_bot:.1f}" stroke="{th["axis"]}" stroke-width="1.0" stroke-dasharray="3,3"/>')
        parts.append(_text(cx_pin, sy_hdr + 33.0, clbl, size=8.9, weight="700", fill=th["title"], anchor="middle"))

    def _draw_gate_badge(cx: float, cy: float, safe_v: str | None, bal_v: str | None) -> None:
        max_len = max(len(safe_v or ""), len(bal_v or ""))
        bw_b = max(46.0, max_len * 5.6 + 12.0)
        bh_b = 15.5
        if safe_v:
            parts.append(f'<rect x="{cx - bw_b / 2:.1f}" y="{cy - bh_b - 2.0:.1f}" width="{bw_b:.1f}" height="{bh_b:.1f}" rx="3.5" fill="{th["pill_bg"]}" stroke="{th["emerald"]}" stroke-width="1.0"/>')
            parts.append(_text(cx, cy - 6.0, safe_v, size=8.3 if max_len > 6 else 8.6, weight="700", fill=th["emerald_text"], anchor="middle"))
        if bal_v:
            parts.append(f'<rect x="{cx - bw_b / 2:.1f}" y="{cy + 2.0:.1f}" width="{bw_b:.1f}" height="{bh_b:.1f}" rx="3.5" fill="{th["amber_bg"]}" stroke="{th["amber"]}" stroke-width="1.0"/>')
            parts.append(_text(cx, cy + 13.0, bal_v, size=8.3 if max_len > 6 else 8.6, weight="700", fill=th["amber_text"], anchor="middle"))
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.0" fill="{th["title"]}"/>')

    bnd_s_str = f"{_fmt_thr(bnd_s_s)} (Ps<{bnd_s_ps:.1f})"
    bnd_g_str = f"{_fmt_thr(bnd_s_g)} (Pr<{bnd_s_pr:.1f})"
    tracks = [
        {
            "title": "Fixed scaffolds",
            "sub": "VHH · ARP · scFv · Fab",
            "gates": [
                (x_m35, _fmt_thr(vhh_s_m35), _fmt_thr(vhh_b_m35)),
                (x_g, _fmt_thr(vhh_s_g), _fmt_thr(vhh_b_g)),
            ],
            "note": "+3.4% to +23.7% hits/hr",
            "bypass": False,
        },
        {
            "title": "Peptides",
            "sub": "peptide · cyclic_pep",
            "gates": [
                (x_m35, _fmt_thr(pep_s_m35), None),
                (x_m40, None, _fmt_thr(pep_b_m40)),
                (x_g, _fmt_thr(pep_s_g), _fmt_thr(pep_b_g)),
            ],
            "note": "+6.9% to +10.7% hits/hr",
            "bypass": False,
        },
        {
            "title": "De novo binder",
            "sub": "binder (36–199 aa)",
            "gates": [
                (x_s, bnd_s_str, _fmt_thr(bnd_b_s)),
                (x_g, bnd_g_str, _fmt_thr(bnd_b_g)),
            ],
            "pre_note": "no intra-screen gate",
            "note": "+4.5% to +12.6%† hits/hr",
            "bypass": False,
        },
        {
            "title": "Auto-bypass",
            "sub": "large_binder · multistate",
            "gates": [],
            "note": "0% pruned — protects delayed-rise trajectories & custom filters",
            "bypass": True,
        },
    ]

    row_h = (track_bot - track_top) / len(tracks)
    for ti, tr in enumerate(tracks):
        cy = track_top + ti * row_h + row_h * 0.5
        if ti > 0:
            parts.append(f'<line x1="{ax + 14}" y1="{track_top + ti * row_h:.1f}" x2="{ax + aw - 14}" y2="{track_top + ti * row_h:.1f}" stroke="{th["grid"]}" stroke-width="0.8"/>')
        parts.append(_text(tx0 - 12.0, cy - 2.0, tr["title"], size=10.6, weight="700", fill=th["title"], anchor="end"))
        parts.append(_text(tx0 - 12.0, cy + 11.5, tr["sub"], size=8.8, fill=th["muted"], anchor="end"))

        if tr["bypass"]:
            parts.append(f'<rect x="{tx0 + 4.0:.1f}" y="{cy - 12.0:.1f}" width="{tx1 - tx0 - 8.0:.1f}" height="24.0" rx="6" fill="{th["subpanel"]}" stroke="{th["axis"]}" stroke-dasharray="4,3"/>')
            parts.append(_text((tx0 + tx1) / 2.0, cy + 3.5, tr["note"], size=9.2, weight="600", fill=th["muted"], anchor="middle"))
        else:
            parts.append(f'<line x1="{tx0:.1f}" y1="{cy:.1f}" x2="{x_g:.1f}" y2="{cy:.1f}" stroke="{th["axis"]}" stroke-width="2.0"/>')
            parts.append(f'<line x1="{x_g:.1f}" y1="{cy:.1f}" x2="{tx1 - 2.0:.1f}" y2="{cy:.1f}" stroke="{th["axis"]}" stroke-width="1.3" stroke-dasharray="3,3" opacity="0.55"/>')
            if tr.get("pre_note"):
                pre_cx = (tx0 + x_s - 44.0) / 2.0
                parts.append(f'<rect x="{pre_cx - 54.0:.1f}" y="{cy - 9.5:.1f}" width="108.0" height="19.0" rx="4" fill="{th["subpanel"]}" stroke="{th["border"]}" stroke-width="0.9"/>')
                parts.append(_text(pre_cx, cy + 3.2, tr["pre_note"], size=8.2, weight="600", fill=th["muted"], anchor="middle"))
            for gx_p, sv, bv in tr["gates"]:
                _draw_gate_badge(gx_p, cy, sv, bv)
            # Clean pill inside saved tail so line never strikes through text
            tail_left = x_g + 44.0
            tail_cx = (tail_left + tx1 - 2.0) / 2.0
            tail_w = min(186.0, tx1 - tail_left - 4.0)
            parts.append(f'<rect x="{tail_cx - tail_w / 2.0:.1f}" y="{cy - 11.0:.1f}" width="{tail_w:.1f}" height="22.0" rx="5" fill="{th["subpanel"]}" stroke="{th["teal_1"]}" stroke-opacity="0.55" stroke-width="1.0"/>')
            parts.append(_text(tail_cx, cy + 3.4, tr["note"], size=8.6, weight="700", fill=th["teal_text"], anchor="middle"))

    parts.append(
        _text(
            ax + 16,
            ay + ah - 11.0,
            "Top green badge = safe (default) minimum i_pTM · Bottom amber badge = balanced minimum i_pTM · Shaded right = skipped tail compute",
            size=8.9,
            fill=th["muted"],
        )
    )

    # === Right Panel B: Early-to-Final Spearman Quality Signal ===
    bx, by, bw, bh = 720, 66, 420, 314
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{th["panel"]}" stroke="{th["border"]}"/>')
    parts.append(_text(bx + 16, by + 24, "B. Early G i_pTM predicts final accepted i_pTM", size=13.2, weight="700", fill=th["title"]))
    parts.append(_text(bx + 16, by + 40, "Spearman ρ(G, final i_pTM) across 695 winners · all nominal p < 0.002", size=9.6, fill=th["muted"]))

    corr_rows = [
        ("peptide", "peptide"),
        ("binder", "binder"),
        ("VHH", "vhh"),
        ("scFv", "scfv"),
        ("Fab", "fab"),
        ("cyclic_pep", "cyclic_peptide"),
        ("ARP", "arp"),
    ]

    cx0 = bx + 84.0
    cx1 = bx + bw - 160.0
    c_top = by + 64.0
    c_bot = by + bh - 46.0
    max_rho = 0.60

    def _xr(rho: float) -> float:
        return cx0 + (cx1 - cx0) * (max(0.0, min(rho, max_rho)) / max_rho)

    parts.append(_text(cx0, by + 56.0, "Spearman ρ", size=8.8, weight="700", fill=th["muted"]))
    parts.append(_text(bx + bw - 14.0, by + 56.0, "Median G (≥0.80 / <0.75)", size=8.8, weight="700", fill=th["muted"], anchor="end"))

    for tick in (0.0, 0.2, 0.4, 0.6):
        xx = _xr(tick)
        parts.append(f'<line x1="{xx:.1f}" y1="{c_top:.1f}" x2="{xx:.1f}" y2="{c_bot:.1f}" stroke="{th["axis"] if tick == 0 else th["grid"]}" stroke-width="0.9"/>')
        parts.append(_text(xx, c_bot + 13.0, f"{tick:.1f}", size=8.6, fill=th["muted"], anchor="middle"))

    c_step = (c_bot - c_top) / len(corr_rows)
    for idx, (mlbl, mkey) in enumerate(corr_rows):
        corr = (mods.get(mkey) or {}).get("correlation") or {}
        rho = float(corr.get("spearman_g_rho", 0.0))
        med_hi = float(corr.get("median_g_elite_80", 0.0))
        med_lo = float(corr.get("median_g_lt_75", 0.0))
        cy = c_top + idx * c_step + c_step * 0.5

        parts.append(_text(cx0 - 8.0, cy + 3.5, mlbl, size=10.2, weight="700", fill=th["title"], anchor="end"))
        parts.append(f'<rect x="{cx0:.1f}" y="{cy - 5.0:.1f}" width="{cx1 - cx0:.1f}" height="10.0" rx="4" fill="{th["bar_track"]}"/>')
        w_rho = max(4.0, _xr(rho) - cx0)
        parts.append(f'<rect x="{cx0:.1f}" y="{cy - 5.0:.1f}" width="{w_rho:.1f}" height="10.0" rx="4" fill="url(#tc2GradH)"/>')
        parts.append(_text(cx1 + 8.0, cy + 3.4, f"+{rho:.2f}", size=9.2, weight="700", fill=th["teal_text"]))
        parts.append(_text(bx + bw - 14.0, cy + 3.4, f"{med_hi:.2f} vs {med_lo:.2f}", size=9.2, weight="600", fill=th["text"], anchor="end"))

    parts.append(
        _text(
            bx + bw / 2.0,
            by + bh - 11.0,
            "Elite (≥ 0.80) winners show +0.03 to +0.06 higher median early G across all 7 modalities.",
            size=8.9,
            weight="600",
            fill=th["muted"],
            anchor="middle",
        )
    )

    parts.append(
        _text(
            24,
            H - 12,
            "M35/M40 = intra-screen running max (steps 35/40 of 50); S = screen boundary; G = max(S, R) at refine; Ps/Pr = binder pLDDT. † 17,524-traj historical non-FT binder.",
            size=9.2,
            fill=th["muted"],
        )
    )
    return _svg_wrap(
        W,
        H,
        "TurboCraft2 frozen v1 early-exit gate map across modalities and Spearman correlation between early G i_pTM and final accepted i_pTM",
        "\n".join(parts),
        th,
    )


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
        "| GPU SKU | IL-2R Warm (`traj/hr`) | PD-L1 First Traj (`s`) | PD-L1 Varlen 4t Wall (`s`) | IL-2R Peak GPU Mem (`GiB`) | Longest Tested Step (`aa`) |",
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
    cons_path = Path(ledger_dir) / "supplemental" / "consumer_16gb_24gb_v103.json"
    cons_data = json.loads(cons_path.read_text(encoding="utf-8")) if cons_path.is_file() else None
    ee_path = Path(ledger_dir) / "supplemental" / "early_exit_v1.json"
    ee_data = json.loads(ee_path.read_text(encoding="utf-8")) if ee_path.is_file() else None
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for theme in ("light", "dark"):
        files = {
            f"turbocraft2_hero_{theme}.svg": render_hero_svg(cuda_data, theme, ab_data=ab_data, ee_data=ee_data),
            f"turbocraft2_cold_warm_pareto_{theme}.svg": render_cold_warm_pareto_svg(cuda_data, theme),
            f"turbocraft2_cold_breakdown_{theme}.svg": render_cold_breakdown_svg(cuda_data, theme),
            f"turbocraft2_cuda_scaling_{theme}.svg": render_cuda_scaling_svg(cuda_data, theme),
            f"turbocraft2_capacity_{theme}.svg": render_capacity_svg(cuda_data, theme),
        }
        if metal_data:
            files[f"turbocraft2_apple_silicon_{theme}.svg"] = render_apple_silicon_svg(metal_data, theme)
        if ab_data:
            files[f"turbocraft2_antibody_{theme}.svg"] = render_antibody_svg(ab_data, theme)
        if cons_data:
            files[f"turbocraft2_consumer_gpus_{theme}.svg"] = render_consumer_gpu_svg(cons_data, theme)
        if ee_data:
            files[f"turbocraft2_early_exit_funnel_{theme}.svg"] = render_early_exit_funnel_svg(ee_data, theme)
            files[f"turbocraft2_early_exit_gates_{theme}.svg"] = render_early_exit_gates_svg(ee_data, theme)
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
