#!/usr/bin/env python3
"""
Rebuild all 10 thesis figures (Figures 5.1–5.10) in a unified, publication-grade
vector aesthetic matching Leonard Engmann's M.Sc. thesis (HPI / Univ. of Potsdam, 2026).

Design system:
  - Typography: Linux Libertine O serif (matching the LaTeX body font) + STIX math.
  - Palette: Colorblind-safe editorial palette unified across all 10 figures:
      * Primary Blue      (#2A78D6): OLMoE / primary / lexical / redundant
      * Burnt Vermilion   (#EB6834): Qwen / contrast / complementary / Layer 15 / diff sense
      * Emerald Teal      (#1BAF7A): DeepSeek / tertiary category / punctuation
      * Accent Violet     (#6B4C9A): Effect size (Cohen's d in Fig. 5.3b)
      * Warm Neutrals     (#242422, #52514E, #5F5F5B, #8A8A86, #B4B4AE)
  - Outputs: Vector PDF (Type 42 embedded fonts), SVG (editable text), and 300 DPI PNG
    written to `<repo>/figures/`.

Usage:
    python scripts/build_thesis_figures.py                # build all figures
    python scripts/build_thesis_figures.py --figs 5.1 5.2 # build specific figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

# =============================================================================
# Paths & Unified Design System
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

PALETTE = {
    "blue": "#2A78D6",
    "blue_dark": "#1B5299",
    "blue_fill": "#D7E4F6",
    "blue_wash": "#EDF3FC",
    "orange": "#EB6834",
    "orange_dark": "#B84419",
    "orange_fill": "#FADCD0",
    "teal": "#1BAF7A",
    "teal_dark": "#117A54",
    "teal_fill": "#D1F0E4",
    "violet": "#6B4C9A",
    "violet_fill": "#E4DBF1",
    "ink": "#222220",
    "spine": "#52514E",
    "grey_dark": "#5F5F5B",
    "grey_mid": "#8A8A86",
    "grey_light": "#B0AEA7",
    "grid": "#E7E6E1",
    "band_grey": "#ECEBE6",
    "pill_bg": "#F2F6FC",
    "pill_edge": "#C9DCF4",
    "pill_grey_bg": "#F4F3EF",
    "pill_grey_edge": "#D8D6CE",
}


def apply_thesis_style() -> None:
    """Configure Matplotlib with the unified thesis typography and clean spines."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "text.color": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 9.8,
        "axes.titlepad": 7.0,
        "axes.labelsize": 9.0,
        "axes.labelpad": 4.5,
        "xtick.color": PALETTE["spine"],
        "ytick.color": PALETTE["spine"],
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 7.8,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.1,
        "legend.labelspacing": 0.35,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.55,
        "lines.linewidth": 1.7,
        "lines.markersize": 4.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean subtle gridlines and consistent spine styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def set_panel_title(ax: plt.Axes, label: str, text: str) -> None:
    """Render a consistent left-aligned panel title '(a) Subtitle'."""
    ax.set_title(f"({label}) {text}", loc="left", fontsize=9.6, color=PALETTE["ink"], pad=7.5)


def hollow_marker(color: str, marker: str = "o", size: float = 5.0, mew: float = 1.45) -> dict:
    """Standard hollow white-centered marker styling used across line plots."""
    return dict(
        marker=marker,
        markersize=size,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=mew,
    )


def save_figure(fig: plt.Figure, stem: str, formats: Iterable[str] = ("pdf", "png", "svg")) -> list[Path]:
    """Export figure in PDF, 300 DPI PNG, and SVG to FIGURES_DIR."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in formats:
        out = FIGURES_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        written.append(out)
    plt.close(fig)
    return written


def paired_d_ci(d: float, n: int = 200, alpha: float = 0.05) -> tuple[float, float]:
    """Exact noncentral-t 95% confidence interval for paired Cohen's d (Thesis Appendix A)."""
    df = n - 1
    t_obs = d * np.sqrt(n)
    nc_lo = brentq(lambda nc: stats.nct.cdf(t_obs, df, nc) - (1.0 - alpha / 2.0), t_obs - 5.0, t_obs + 5.0)
    nc_hi = brentq(lambda nc: stats.nct.cdf(t_obs, df, nc) - (alpha / 2.0), t_obs - 5.0, t_obs + 5.0)
    return float(nc_lo / np.sqrt(n)), float(nc_hi / np.sqrt(n))


# =============================================================================
# Figure 5.1 — RQ1 Cross-Phenomenon Lexicality (BLiMP, 424 tokens, L0/7/8/15)
# =============================================================================

def build_fig_5_1() -> list[Path]:
    # Exact values from Thesis Table 5.1 & BLiMP 424-token cross-phenomenon analysis
    layers = np.array([0, 7, 8, 15])
    lexicality = np.array([0.8260, 0.8835, 0.8874, 0.8591])
    cross_jsd = np.array([0.4337, 0.3413, 0.3450, 0.3115])
    within_jsd = np.array([0.3582, 0.3015, 0.3062, 0.2676])

    content_jsd = np.array([0.4400, 0.3374, 0.3414, 0.3144])
    function_jsd = np.array([0.3873, 0.3847, 0.3856, 0.2913])
    punct_jsd = np.array([0.2331, 0.2688, 0.2801, 0.2033])

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.25), gridspec_kw={"wspace": 0.30})

    # --- Panel (a): Lexicality score ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    ax.axhspan(0.80, 1.00, color=PALETTE["blue_wash"], alpha=0.9, zorder=1)
    ax.axhline(1.0, color=PALETTE["grey_mid"], linestyle="--", linewidth=0.85, zorder=2)
    ax.plot(layers, lexicality, color=PALETTE["blue"], zorder=4, **hollow_marker(PALETTE["blue"], "o", 5.2))

    # Non-overlapping labels: stagger L7 left and L8 right
    offsets = [
        (0, 8, "0.83", "normal"),
        (-11, 8, "0.88", "normal"),
        (11, 8, "0.89", "bold"),
        (0, 8, "0.86", "normal"),
    ]
    for x, y, (dx, dy, txt, weight) in zip(layers, lexicality, offsets):
        ax.annotate(
            txt,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight=weight,
            color=PALETTE["blue_dark"],
            zorder=5,
        )

    ax.text(15.2, 1.022, "fully lexical", ha="right", va="bottom", fontsize=7.6, style="italic", color=PALETTE["grey_dark"])
    ax.text(7.5, 0.755, "lexical regime (> 0.8)", ha="center", va="top", fontsize=7.5, style="italic", color=PALETTE["blue_dark"], alpha=0.85)

    ax.set_xlim(-1.3, 16.3)
    ax.set_ylim(0.0, 1.10)
    ax.set_xticks(layers)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Lexicality score")
    set_panel_title(ax, "a", "Routing is lexical at every depth")

    # --- Panel (b): Cross-context vs within-context JSD ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    ax.fill_between(layers, within_jsd, cross_jsd, color=PALETTE["blue_fill"], alpha=0.75, label="contextual component", zorder=2)
    ax.plot(layers, cross_jsd, color=PALETTE["blue"], label="cross-context JSD", zorder=4, **hollow_marker(PALETTE["blue"], "o", 5.0))
    ax.plot(layers, within_jsd, color=PALETTE["orange"], label="within-context JSD", zorder=4, **hollow_marker(PALETTE["orange"], "s", 4.7))

    # Clean direct callouts well clear of both lines
    ax.text(3.7, 0.420, "cross-context", ha="center", va="bottom", fontsize=7.6, color=PALETTE["blue_dark"])
    ax.text(3.3, 0.292, "within-context", ha="center", va="top", fontsize=7.6, color=PALETTE["orange_dark"])

    ax.set_xlim(-1.3, 16.3)
    ax.set_ylim(0.0, 0.55)
    ax.set_xticks(layers)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Mean Jensen–Shannon divergence")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    set_panel_title(ax, "b", "The contextual gap narrows with depth")

    # --- Panel (c): Cross-context JSD by token class ---
    ax = axes[2]
    style_axes(ax, grid_axis="y")
    ax.plot(layers, content_jsd, color=PALETTE["blue"], label="Content words", zorder=4, **hollow_marker(PALETTE["blue"], "o", 5.0))
    ax.plot(layers, function_jsd, color=PALETTE["orange"], label="Function words", zorder=4, **hollow_marker(PALETTE["orange"], "s", 4.7))
    ax.plot(layers, punct_jsd, color=PALETTE["teal"], label="Punctuation", zorder=4, **hollow_marker(PALETTE["teal"], "^", 5.2))

    ax.set_xlim(-1.3, 16.3)
    ax.set_ylim(0.0, 0.55)
    ax.set_xticks(layers)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Cross-context JSD")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    set_panel_title(ax, "c", "Function words are most context-sensitive")

    return save_figure(fig, "fig5_1_rq1_lexicality")


# =============================================================================
# Figure 5.2 — RQ1 Syntactic Structure (482 BLiMP Minimal Pairs vs WikiText-2)
# =============================================================================

def build_fig_5_2() -> list[Path]:
    layers = np.array([0, 7, 8, 15])
    wt_mean = np.array([0.5707, 0.4614, 0.4477, 0.4571])
    wt_ci = np.array([0.0190, 0.0168, 0.0138, 0.0181])
    mp_mean = np.array([0.1431, 0.1333, 0.1329, 0.1276])
    mp_ci = np.array([0.0125, 0.0115, 0.0117, 0.0111])

    phenomena = [
        ("NPI licensing", np.array([0.2090, 0.2654, 0.2682, 0.2147]), PALETTE["blue"], "-", "o", 1.85),
        ("Island effects", np.array([0.2233, 0.1685, 0.1755, 0.1722]), PALETTE["orange"], "-", "s", 1.85),
        ("Binding", np.array([0.1705, 0.1114, 0.0815, 0.0983]), PALETTE["grey_dark"], "--", "D", 1.25),
        ("Det.–noun agr.", np.array([0.0637, 0.0781, 0.0783, 0.0813]), PALETTE["grey_mid"], "-.", "^", 1.25),
        ("Anaphor agr.", np.array([0.0345, 0.0578, 0.0556, 0.0472]), PALETTE["grey_light"], ":", "v", 1.25),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.65), gridspec_kw={"wspace": 0.28})

    # --- Panel (a): Structure vs naturalistic context ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    ax.fill_between(layers, 0.0, mp_mean, color=PALETTE["blue_wash"], alpha=0.85, zorder=1)
    ax.fill_between(layers, wt_mean - wt_ci, wt_mean + wt_ci, color=PALETTE["orange_fill"], alpha=0.75, zorder=2)
    ax.fill_between(layers, mp_mean - mp_ci, mp_mean + mp_ci, color=PALETTE["blue_fill"], alpha=0.85, zorder=2)

    ax.plot(layers, wt_mean, color=PALETTE["orange"], label="Different natural contexts (WikiText-2)", zorder=4, **hollow_marker(PALETTE["orange"], "s", 4.8))
    ax.plot(layers, mp_mean, color=PALETTE["blue"], label="Same words, different structure (minimal pairs)", zorder=4, **hollow_marker(PALETTE["blue"], "o", 5.0))

    ax.annotate("0.46", xy=(15, wt_mean[-1]), xytext=(0, 9), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.0, color=PALETTE["orange_dark"], fontweight="bold")
    ax.annotate("0.13", xy=(15, mp_mean[-1]), xytext=(0, 9), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.0, color=PALETTE["blue_dark"], fontweight="bold")

    ax.text(
        7.5, 0.048,
        "Minimal pairs share 7.0–7.3 of 8 active experts",
        ha="center", va="center", fontsize=7.6, color=PALETTE["blue_dark"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["pill_bg"], edgecolor=PALETTE["pill_edge"], linewidth=0.8),
        zorder=5,
    )

    ax.set_xlim(-1.2, 16.4)
    ax.set_ylim(0.0, 0.67)
    ax.set_xticks(layers)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Mean routing JSD")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    set_panel_title(ax, "a", "Structure barely moves routing")

    # --- Panel (b): Per-phenomenon structural JSD ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    nonlocal_handles, local_handles = [], []
    for name, vals, col, ls, mk, lw in phenomena:
        line, = ax.plot(
            layers, vals, color=col, linestyle=ls, linewidth=lw, label=name, zorder=4 if ls == "-" else 3,
            **hollow_marker(col, mk, 4.9 if ls == "-" else 4.3, mew=1.4 if ls == "-" else 1.15),
        )
        if ls == "-":
            nonlocal_handles.append(line)
        else:
            local_handles.append(line)

    # Place two clean non-overlapping mini-legends in the headroom above y=0.275
    leg_nl = ax.legend(
        handles=nonlocal_handles,
        title="Non-local",
        title_fontsize=7.6,
        loc="upper left",
        bbox_to_anchor=(0.01, 1.01),
        alignment="left",
        handlelength=1.5,
    )
    leg_nl.get_title().set_color(PALETTE["ink"])
    leg_nl.get_title().set_fontweight("bold")
    ax.add_artist(leg_nl)

    leg_loc = ax.legend(
        handles=local_handles,
        title="Local agreement",
        title_fontsize=7.6,
        loc="upper right",
        bbox_to_anchor=(1.01, 1.01),
        ncol=2,
        alignment="left",
        handlelength=1.45,
        columnspacing=0.65,
        handletextpad=0.4,
    )
    leg_loc.get_title().set_color(PALETTE["grey_dark"])
    leg_loc.get_title().set_fontweight("bold")

    ax.set_xlim(-1.2, 16.4)
    ax.set_ylim(0.0, 0.355)
    ax.set_xticks(layers)
    ax.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Mean JSD (grammatical vs. ungrammatical)")
    set_panel_title(ax, "b", "Non-local dependencies drive the change")

    return save_figure(fig, "fig5_2_rq1_syntactic_structure")


# =============================================================================
# Figure 5.3 — RQ1 Word-in-Context Sense Routing (n = 5,684 pairs, 16 layers)
# =============================================================================

def build_fig_5_3() -> list[Path]:
    data = json.loads((RESULTS_DIR / "rq1_lexical_vs_contextual" / "rq1_sense_summary.json").read_text())
    layers = np.arange(16)
    same = np.array([data["per_layer"][str(L)]["mean_jsd_same"] for L in layers])
    diff = np.array([data["per_layer"][str(L)]["mean_jsd_diff"] for L in layers])
    cohens_d = np.array([data["per_layer"][str(L)]["cohens_d"] for L in layers])
    n_same = np.array([data["per_layer"][str(L)]["n_same"] for L in layers])
    n_diff = np.array([data["per_layer"][str(L)]["n_diff"] for L in layers])

    # Analytic 95% CI on two-sample Cohen's d
    se_d = np.sqrt((n_same + n_diff) / (n_same * n_diff) + (cohens_d ** 2) / (2.0 * (n_same + n_diff)))
    ci_d = 1.96 * se_d

    # Mean across the 3 unambiguous control tokens ('the', 'of', ',')
    ctrl_tokens = list(data["controls"].keys())
    ctrl_mean = np.array([
        np.mean([data["controls"][tok][str(L)]["mean_jsd"] for tok in ctrl_tokens])
        for L in layers
    ])

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.65), gridspec_kw={"wspace": 0.26})

    # --- Panel (a): Same vs different sense JSD ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    ax.fill_between(layers, same, diff, color=PALETTE["blue_fill"], alpha=0.65, label="sense effect", zorder=1)
    ax.plot(layers, diff, color=PALETTE["orange"], label="different sense", zorder=4, **hollow_marker(PALETTE["orange"], "o", 4.5))
    ax.plot(layers, same, color=PALETTE["blue"], label="same sense", zorder=4, **hollow_marker(PALETTE["blue"], "s", 4.2))
    ax.plot(layers, ctrl_mean, color=PALETTE["grey_dark"], linestyle="--", linewidth=1.25, label="unambiguous controls", zorder=3)

    ax.set_xlim(-0.7, 15.7)
    ax.set_ylim(0.30, 0.745)
    ax.set_xticks(layers)
    ax.set_yticks([0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Mean routing JSD (same word, two contexts)")
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.01))
    set_panel_title(ax, "a", "Different senses route more differently")

    # --- Panel (b): Cohen's d across depth ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    ax.axhline(0.2, color=PALETTE["grey_light"], linestyle=":", linewidth=1.0, zorder=1)
    ax.axhline(0.5, color=PALETTE["grey_light"], linestyle=":", linewidth=1.0, zorder=1)
    ax.text(15.4, 0.208, "small", ha="right", va="bottom", fontsize=7.5, style="italic", color=PALETTE["grey_mid"])
    ax.text(15.4, 0.508, "medium", ha="right", va="bottom", fontsize=7.5, style="italic", color=PALETTE["grey_mid"])

    ax.fill_between(layers, cohens_d - ci_d, cohens_d + ci_d, color=PALETTE["violet_fill"], alpha=0.80, zorder=2)
    ax.plot(layers, cohens_d, color=PALETTE["violet"], zorder=4, **hollow_marker(PALETTE["violet"], "o", 4.5))

    peak_idx = int(np.argmax(cohens_d))
    ax.annotate(
        f"{cohens_d[peak_idx]:.2f}",
        xy=(layers[peak_idx], cohens_d[peak_idx] + ci_d[peak_idx]),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["violet"],
        zorder=5,
    )

    ax.text(
        7.5, 0.068,
        "16 / 16 layers significant\n(Bonferroni, $n = 5{,}684$ WiC pairs; band = 95% CI)",
        ha="center", va="center", fontsize=7.5, color=PALETTE["grey_dark"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PALETTE["pill_grey_bg"], edgecolor=PALETTE["pill_grey_edge"], linewidth=0.8),
        zorder=5,
    )

    ax.set_xlim(-0.7, 15.7)
    ax.set_ylim(0.0, 0.63)
    ax.set_xticks(layers)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Effect size (Cohen's $d$)")
    set_panel_title(ax, "b", "Consistent, significant at every depth")

    return save_figure(fig, "fig5_3_rq1_word_sense")


# =============================================================================
# Data loaders for RQ2 & RQ2-A (Figures 5.4–5.6)
# =============================================================================

RQ2_METRICS = [
    ("utilization_rate", "Utilization rate", "o"),
    ("activation_norm", "Activation norm", "s"),
    ("mean_routing_weight_when_active", "Mean routing wt.", "^"),
    ("activation_std", "Activation std", "D"),
]


def _load_rq2_observational_cells() -> dict[str, dict[int, dict[str, dict]]]:
    """Load all 60 observational metric cells (3 models × 5 layers × 4 metrics)."""
    rq2_dir = RESULTS_DIR / "rq2_metric_validity"
    out: dict[str, dict[int, dict[str, dict]]] = {"OLMoE": {}, "Qwen": {}, "DeepSeek": {}}

    for L in [0, 4, 7, 11, 15]:
        obj = json.loads((rq2_dir / "olmoe" / f"layer_{L:02d}_results.json").read_text())
        out["OLMoE"][L] = {}
        for key, _, _ in RQ2_METRICS:
            st = obj["metric_results"][key]["statistics"]
            d, p, n = st["cohens_d"], st["paired_t_pval"], st["num_completed"]
            lo, hi = paired_d_ci(d, n)
            out["OLMoE"][L][key] = {"d": d, "lo": lo, "hi": hi, "p_t": p, "n": n}

    q_obj = json.loads((rq2_dir / "qwen" / "per_token_ablation_results.json").read_text())
    for L in [0, 6, 12, 18, 23]:
        out["Qwen"][L] = {}
        for key, _, _ in RQ2_METRICS:
            st = q_obj[str(L)][key]
            d, p, n = st["cohens_d"], st["t_pval"], st["n"]
            lo, hi = paired_d_ci(d, n)
            out["Qwen"][L][key] = {"d": d, "lo": lo, "hi": hi, "p_t": p, "n": n}

    for L in [1, 7, 13, 20, 26]:
        obj = json.loads((rq2_dir / "deepseek" / f"layer_{L:02d}_results.json").read_text())
        out["DeepSeek"][L] = {}
        for key, _, _ in RQ2_METRICS:
            st = obj["metric_results"][key]["statistics"]
            d, p, n = st["cohens_d"], st["paired_t_pval"], st["num_completed"]
            lo, hi = paired_d_ci(d, n)
            out["DeepSeek"][L][key] = {"d": d, "lo": lo, "hi": hi, "p_t": p, "n": n}

    return out


# =============================================================================
# Figure 5.4 — RQ2 Forest Plot (All 60 Metric-Layer Cells Across 3 Models)
# =============================================================================

def build_fig_5_4() -> list[Path]:
    cells = _load_rq2_observational_cells()

    model_specs = [
        ("OLMoE", "OLMoE-1B-7B", [0, 4, 7, 11, 15], PALETTE["blue"], [12, 13, 14, 15, 16]),
        ("Qwen", "Qwen1.5-MoE", [0, 6, 12, 18, 23], PALETTE["orange"], [6, 7, 8, 9, 10]),
        ("DeepSeek", "DeepSeek-V2-Lite", [1, 7, 13, 20, 26], PALETTE["teal"], [0, 1, 2, 3, 4]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(10.4, 6.6), sharey=True, gridspec_kw={"wspace": 0.14})

    yticks, yticklabels = [], []
    for _, _, layers, _, ys in model_specs:
        for L, y in zip(layers, ys):
            yticks.append(y)
            yticklabels.append(f"L{L}")

    for col_idx, (metric_key, metric_title, marker_shape) in enumerate(RQ2_METRICS):
        ax = axes[col_idx]
        style_axes(ax, grid_axis="x")
        ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.45, alpha=0.7, zorder=0)

        # Shaded |d| < 0.1 null zone and d = 0 line
        ax.axvspan(-0.1, 0.1, color=PALETTE["band_grey"], alpha=0.85, zorder=1)
        ax.axvline(0.0, color=PALETTE["grey_mid"], linewidth=0.95, zorder=2)

        # Subtle dividers between model blocks
        ax.axhline(5.0, color=PALETTE["grey_light"], linewidth=0.75, linestyle="-", alpha=0.75, zorder=1)
        ax.axhline(11.0, color=PALETTE["grey_light"], linewidth=0.75, linestyle="-", alpha=0.75, zorder=1)

        for model_key, _, layers, color, ys in model_specs:
            for L, y in zip(layers, ys):
                c = cells[model_key][L][metric_key]
                d, lo, hi = c["d"], c["lo"], c["hi"]
                excludes_zero = (lo > 0.0) or (hi < 0.0)

                ax.plot([lo, hi], [y, y], color=color, linewidth=1.35, alpha=0.88, solid_capstyle="round", zorder=3)
                ax.plot(
                    d, y,
                    marker=marker_shape,
                    markersize=5.4 if excludes_zero else 4.9,
                    markerfacecolor=color if excludes_zero else "white",
                    markeredgecolor=color,
                    markeredgewidth=1.35,
                    zorder=4,
                )

        ax.set_title(metric_title, fontsize=9.6, fontweight="bold", color=PALETTE["ink"], pad=8)
        ax.set_xlim(-0.42, 0.46)
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_xlabel("Cohen's $d$ (95% CI)", fontsize=8.6)
        if col_idx > 0:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(yticks)
    axes[0].set_yticklabels(yticklabels, fontsize=8.2)
    axes[0].set_ylim(-0.85, 16.85)

    # Model block labels cleanly placed to the left of L-ticks
    for _, display_name, _, color, ys in model_specs:
        y_mid = 0.5 * (min(ys) + max(ys))
        axes[0].text(
            -0.61, y_mid, display_name,
            ha="right", va="center", fontsize=8.8, fontweight="bold", color=color,
            clip_on=False,
        )

    # Clean unified legend: row 1 = 3 models, row 2 = 3 statistical keys (column-major fill in mpl)
    legend_handles = [
        mlines.Line2D([], [], color=PALETTE["blue"], lw=2.2, label="OLMoE-1B-7B"),
        mlines.Line2D([], [], color=PALETTE["grey_dark"], marker="o", linestyle="None", markersize=5.2,
                      markerfacecolor=PALETTE["grey_dark"], label="95% CI excludes 0 (uncorrected; 0/60 Bonferroni sig.)"),
        mlines.Line2D([], [], color=PALETTE["orange"], lw=2.2, label="Qwen1.5-MoE-A2.7B"),
        mlines.Line2D([], [], color=PALETTE["grey_dark"], marker="o", linestyle="None", markersize=5.0,
                      markerfacecolor="white", markeredgewidth=1.3, label="95% CI includes 0"),
        mlines.Line2D([], [], color=PALETTE["teal"], lw=2.2, label="DeepSeek-V2-Lite"),
        mpatches.Patch(facecolor=PALETTE["band_grey"], edgecolor="none", label=r"$|d| < 0.1$"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.055),
        ncol=3,
        frameon=True,
        facecolor=PALETTE["pill_grey_bg"],
        edgecolor=PALETTE["pill_grey_edge"],
        framealpha=1.0,
        fontsize=8.0,
        columnspacing=1.5,
        handletextpad=0.55,
    )

    return save_figure(fig, "fig5_4_rq2_forest_plot")


# =============================================================================
# Figure 5.5 — RQ2 Per-Token Routing Weight Control Across Relative Depth
# =============================================================================

def build_fig_5_5() -> list[Path]:
    rq2_dir = RESULTS_DIR / "rq2_metric_validity"

    # Full observational metric range across all 60 cells
    obs_cells = _load_rq2_observational_cells()
    obs_ds = [
        obs_cells[m][L][k]["d"]
        for m in obs_cells
        for L in obs_cells[m]
        for k in obs_cells[m][L]
    ]
    obs_min, obs_max = min(obs_ds), max(obs_ds)

    # OLMoE routing-weight control (Thesis Table A.4, n = 200 per layer)
    olmoe_layers = [0, 4, 7, 11, 15]
    olmoe_x = np.array([L / 15.0 for L in olmoe_layers])
    olmoe_d = np.array([-0.114, 0.095, 0.085, 0.164, 0.231])
    olmoe_ci = np.array([paired_d_ci(d, 200) for d in olmoe_d])

    # Qwen routing-weight control (JSON)
    q_rw = json.loads((rq2_dir / "qwen" / "routing_weight_control.json").read_text())
    qwen_layers = [0, 6, 12, 18, 23]
    qwen_x = np.array([L / 23.0 for L in qwen_layers])
    qwen_d = np.array([q_rw[str(L)]["cohens_d"] for L in qwen_layers])
    qwen_ci = np.array([paired_d_ci(q_rw[str(L)]["cohens_d"], q_rw[str(L)]["n"]) for L in qwen_layers])

    # DeepSeek routing-weight control (JSON)
    ds_rw = json.loads((rq2_dir / "deepseek" / "routing_weight_control_all_layers_deepseek.json").read_text())
    ds_layers = [1, 7, 13, 20, 26]
    ds_x = np.array([L / 26.0 for L in ds_layers])
    ds_d = np.array([ds_rw[str(L)]["cohens_d"] for L in ds_layers])
    ds_ci = np.array([paired_d_ci(ds_rw[str(L)]["cohens_d"], ds_rw[str(L)]["n"]) for L in ds_layers])

    fig, ax = plt.subplots(figsize=(7.2, 4.75))
    style_axes(ax, grid_axis="y")

    # Observational metric full range band
    ax.axhspan(obs_min, obs_max, color=PALETTE["band_grey"], alpha=0.9, label="Observational metrics range (60 cells)", zorder=1)
    ax.axhline(0.0, color=PALETTE["grey_mid"], linestyle="--", linewidth=0.9, zorder=2)

    # Shaded 95% CIs
    ax.fill_between(olmoe_x, olmoe_ci[:, 0], olmoe_ci[:, 1], color=PALETTE["blue"], alpha=0.13, linewidth=0, zorder=2)
    ax.fill_between(qwen_x, qwen_ci[:, 0], qwen_ci[:, 1], color=PALETTE["orange"], alpha=0.12, linewidth=0, zorder=2)
    ax.fill_between(ds_x, ds_ci[:, 0], ds_ci[:, 1], color=PALETTE["teal"], alpha=0.12, linewidth=0, zorder=2)

    # Lines & hollow markers
    ax.plot(olmoe_x, olmoe_d, color=PALETTE["blue"], linestyle="-", linewidth=1.9, label="OLMoE-1B-7B", zorder=5,
            **hollow_marker(PALETTE["blue"], "o", 5.5, mew=1.55))
    ax.plot(qwen_x, qwen_d, color=PALETTE["orange"], linestyle="--", linewidth=1.7, label="Qwen1.5-MoE-A2.7B", zorder=4,
            **hollow_marker(PALETTE["orange"], "s", 5.0, mew=1.45))
    ax.plot(ds_x, ds_d, color=PALETTE["teal"], linestyle=":", linewidth=1.7, label="DeepSeek-V2-Lite", zorder=4,
            **hollow_marker(PALETTE["teal"], "^", 5.5, mew=1.45))

    # Highlight sole Bonferroni-significant point: OLMoE Layer 15
    ax.plot(olmoe_x[-1], olmoe_d[-1], marker="o", markersize=6.4,
            markerfacecolor=PALETTE["blue"], markeredgecolor="white", markeredgewidth=1.0, zorder=6)
    ax.plot(olmoe_x[-1], olmoe_d[-1], marker="o", markersize=9.2,
            markerfacecolor="none", markeredgecolor=PALETTE["blue"], markeredgewidth=1.1, zorder=6)
    ax.annotate(
        "OLMoE L15: $d = +0.231$\n($p = 0.0013$, Bonferroni sig.)",
        xy=(olmoe_x[-1], olmoe_d[-1]),
        xytext=(0.76, 0.425),
        ha="center", va="center",
        fontsize=8.0, color=PALETTE["blue_dark"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["pill_bg"], edgecolor=PALETTE["pill_edge"], linewidth=0.8),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=1.0, connectionstyle="arc3,rad=-0.16", shrinkA=4, shrinkB=7),
        zorder=7,
    )

    ax.set_xlim(-0.055, 1.065)
    ax.set_ylim(-0.33, 0.53)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Relative layer depth", labelpad=5.5)
    ax.set_ylabel("Effect size (Cohen's $d$)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 1.00), frameon=True,
              facecolor="white", edgecolor=PALETTE["pill_grey_edge"], framealpha=0.95)
    ax.set_title("Per-token routing weight ablation across relative depth", loc="left", fontsize=9.8, color=PALETTE["ink"], pad=8)

    # Clean aligned layer-index table cleanly BELOW the x-axis label (zero collision!)
    trans = ax.get_xaxis_transform()  # x in data coords, y in axes fraction
    row_specs = [
        ("OLMoE:", olmoe_x, olmoe_layers, PALETTE["blue_dark"], -0.185),
        ("Qwen:", qwen_x, qwen_layers, PALETTE["orange_dark"], -0.240),
        ("DeepSeek:", ds_x, ds_layers, PALETTE["teal_dark"], -0.295),
    ]
    for label, xs, ls, col, y_ax in row_specs:
        ax.text(-0.065, y_ax, label, transform=trans, ha="right", va="center",
                fontsize=7.8, fontweight="bold", color=col, clip_on=False)
        for xv, lv in zip(xs, ls):
            ax.text(xv, y_ax, f"L{lv}", transform=trans, ha="center", va="center",
                    fontsize=7.6, color=PALETTE["grey_dark"], clip_on=False)

    return save_figure(fig, "fig5_5_rq2_routing_weight_control")


# =============================================================================
# Figure 5.6 — RQ2-A Hidden-State Redistribution Across Relative Depth
# =============================================================================

def _bootstrap_median_and_spearman(
    rws: np.ndarray, gaps: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> tuple[float, float, float, float, float, float]:
    """Fast vectorized percentile bootstrap 95% CIs for median gap norm and Spearman rho."""
    rng = np.random.default_rng(seed)
    n = len(gaps)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_gaps = gaps[idx]
    boot_rws = rws[idx]

    med_obs = float(np.median(gaps))
    boot_meds = np.median(boot_gaps, axis=1)
    med_lo, med_hi = np.percentile(boot_meds, [2.5, 97.5])

    rho_obs = float(stats.spearmanr(rws, gaps)[0])
    # Rank each bootstrap sample along axis=1
    r_x = stats.rankdata(boot_rws, axis=1)
    r_y = stats.rankdata(boot_gaps, axis=1)
    r_x -= r_x.mean(axis=1, keepdims=True)
    r_y -= r_y.mean(axis=1, keepdims=True)
    denom = np.sqrt((r_x ** 2).sum(axis=1) * (r_y ** 2).sum(axis=1))
    boot_rhos = (r_x * r_y).sum(axis=1) / denom
    rho_lo, rho_hi = np.percentile(boot_rhos, [2.5, 97.5])

    return med_obs, float(med_lo), float(med_hi), rho_obs, float(rho_lo), float(rho_hi)


def build_fig_5_6() -> list[Path]:
    rq2a_dir = RESULTS_DIR / "rq2a_redistribution"

    olmoe_layers = [0, 4, 7, 11, 15]
    qwen_layers = [0, 6, 12, 18, 23]

    def collect(model_dir: Path, layers: list[int], total_max: int, pattern: str) -> dict[str, np.ndarray]:
        xs, med, mlo, mhi, rho, rlo, rhi = [], [], [], [], [], [], []
        for i, L in enumerate(layers):
            obj = json.loads((model_dir / pattern.format(L=L)).read_text())
            exps = list(obj["experts"].values())
            rws = np.array([e["mean_routing_weight"] for e in exps], dtype=float)
            gaps = np.array([e["mean_gap_norm"] for e in exps], dtype=float)
            m, ml, mh, r, rl, rh = _bootstrap_median_and_spearman(rws, gaps, n_boot=5000, seed=42 + i)
            xs.append(L / total_max)
            med.append(m); mlo.append(ml); mhi.append(mh)
            rho.append(r); rlo.append(rl); rhi.append(rh)
        return {
            "x": np.array(xs),
            "med": np.array(med), "med_lo": np.array(mlo), "med_hi": np.array(mhi),
            "rho": np.array(rho), "rho_lo": np.array(rlo), "rho_hi": np.array(rhi),
        }

    ol = collect(rq2a_dir / "olmoe", olmoe_layers, 15, "redistribution_v2_layer{L}_wikitext.json")
    qw = collect(rq2a_dir / "qwen", qwen_layers, 23, "redistribution_layer{L}_full.json")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), gridspec_kw={"wspace": 0.28})

    # --- Panel (a): Median output gap norm ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    ax.fill_between(ol["x"], ol["med_lo"], ol["med_hi"], color=PALETTE["blue_fill"], alpha=0.75, zorder=2)
    ax.fill_between(qw["x"], qw["med_lo"], qw["med_hi"], color=PALETTE["orange_fill"], alpha=0.65, zorder=2)
    ax.plot(ol["x"], ol["med"], color=PALETTE["blue"], linestyle="-", linewidth=1.8, label="OLMoE-1B-7B", zorder=4,
            **hollow_marker(PALETTE["blue"], "o", 5.0))
    ax.plot(qw["x"], qw["med"], color=PALETTE["orange"], linestyle="--", linewidth=1.7, label="Qwen1.5-MoE-A2.7B", zorder=4,
            **hollow_marker(PALETTE["orange"], "s", 4.7))

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.02, 0.50)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("Relative layer depth")
    ax.set_ylabel("Median output gap norm")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99))
    set_panel_title(ax, "a", "Expert contribution magnitude")

    # --- Panel (b): Spearman rho (routing weight -> gap norm) ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    ax.fill_between(ol["x"], ol["rho_lo"], ol["rho_hi"], color=PALETTE["blue_fill"], alpha=0.70, zorder=2)
    ax.fill_between(qw["x"], qw["rho_lo"], qw["rho_hi"], color=PALETTE["orange_fill"], alpha=0.55, zorder=2)
    ax.plot(ol["x"], ol["rho"], color=PALETTE["blue"], linestyle="-", linewidth=1.8, label="OLMoE-1B-7B", zorder=4,
            **hollow_marker(PALETTE["blue"], "o", 5.0))
    ax.plot(qw["x"], qw["rho"], color=PALETTE["orange"], linestyle="--", linewidth=1.7, label="Qwen1.5-MoE-A2.7B", zorder=4,
            **hollow_marker(PALETTE["orange"], "s", 4.7))

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Relative layer depth")
    ax.set_ylabel(r"Spearman $\rho$ (routing weight $\rightarrow$ gap norm)")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02))
    set_panel_title(ax, "b", r"Routing weight $\rightarrow$ gap norm correlation")

    return save_figure(fig, "fig5_6_rq2a_redistribution")


# =============================================================================
# Figure 5.7 — RQ2-B Pairwise Expert Interaction Across All 16 OLMoE Layers
# =============================================================================

def build_fig_5_7() -> list[Path]:
    raw = json.loads((RESULTS_DIR / "rq2b_pairwise_interaction" / "rq2b_all.json").read_text())["layers"]
    layers = np.arange(16)

    def _frac(pair_label: str, cls: str) -> np.ndarray:
        vals = []
        for L in layers:
            prs = [p for p in raw[str(L)]["pair_results"] if not p.get("skipped") and p["pair_label"] == pair_label]
            vals.append(np.mean([p["classification"] == cls for p in prs]) if prs else np.nan)
        return np.array(vals, dtype=float)

    def _mean_i(pair_label: str) -> np.ndarray:
        vals = []
        for L in layers:
            prs = [p for p in raw[str(L)]["pair_results"] if not p.get("skipped") and p["pair_label"] == pair_label]
            vals.append(np.mean([p["mean_interaction"] for p in prs]) if prs else np.nan)
        return np.array(vals, dtype=float)

    hi_comp = _frac("high", "complementary")
    hi_red = _frac("high", "redundant")
    lo_comp = _frac("low", "complementary")

    hi_i = _mean_i("high")
    lo_i = _mean_i("low")

    sig_counts = []
    for L in layers:
        prs = [p for p in raw[str(L)]["pair_results"] if not p.get("skipped") and p["pair_label"] == "high"]
        sig_counts.append((sum(bool(p.get("significant_bonf", False)) for p in prs), len(prs)))

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.85), gridspec_kw={"wspace": 0.27})

    # --- Panel (a): Interaction type vs depth ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    ax.plot(layers, hi_comp, color=PALETTE["orange"], linestyle="-", linewidth=1.8,
            label="High-coact. (complementary)", zorder=4, **hollow_marker(PALETTE["orange"], "o", 4.6))
    ax.plot(layers, hi_red, color=PALETTE["blue"], linestyle="-", linewidth=1.8,
            label="High-coact. (redundant)", zorder=4, **hollow_marker(PALETTE["blue"], "s", 4.3))
    ax.plot(layers, lo_comp, color=PALETTE["grey_mid"], linestyle="--", linewidth=1.4,
            label="Low-coact. control (complementary)", zorder=3, **hollow_marker(PALETTE["grey_mid"], "D", 4.1, mew=1.2))

    ax.set_xlim(-0.7, 15.7)
    ax.set_ylim(-0.04, 1.07)
    ax.set_xticks(layers)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel("Fraction of pairs")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 1.01), frameon=True,
              facecolor="white", edgecolor=PALETTE["pill_grey_edge"], framealpha=0.92)
    set_panel_title(ax, "a", "Interaction type vs. depth")

    # --- Panel (b): Mean interaction I(A, B) vs depth ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    ax.axhline(0.0, color=PALETTE["grey_mid"], linestyle="--", linewidth=0.9, zorder=2)
    h_hi, = ax.plot(layers, hi_i, color=PALETTE["orange"], linestyle="-", linewidth=1.8,
                    label="High-coact. pairs", zorder=4, **hollow_marker(PALETTE["orange"], "o", 4.6))
    h_lo, = ax.plot(layers, lo_i, color=PALETTE["grey_mid"], linestyle="--", linewidth=1.4,
                    label="Low-coact. control", zorder=3, **hollow_marker(PALETTE["grey_mid"], "D", 4.1, mew=1.2))

    # Highlight Layer 15 (the sole layer with Bonferroni-significant pairs: 3/15)
    ax.plot(15, hi_i[15], marker="o", markersize=6.0,
            markerfacecolor=PALETTE["orange"], markeredgecolor="white", markeredgewidth=0.9, zorder=6)
    ax.plot(15, hi_i[15], marker="o", markersize=8.8,
            markerfacecolor="none", markeredgecolor=PALETTE["orange"], markeredgewidth=1.05, zorder=6)

    # Smart non-overlapping per-layer Bonferroni-sig / tested labels (clear of zero line & curves)
    label_offsets = {
        0: (-1, 16, "bottom"),
        1: (0, -11, "top"),
        2: (5, 8, "bottom"),
        3: (0, -11, "top"),
        4: (0, -11, "top"),
        5: (0, 8, "bottom"),
        6: (0, -11, "top"),
        7: (0, 8, "bottom"),
        8: (0, -11, "top"),
        9: (0, 8, "bottom"),
        10: (0, -18, "top"),
        11: (0, 8, "bottom"),
        12: (2, 8, "bottom"),
        13: (0, -11, "top"),
        14: (-9, 6, "bottom"),
        15: (-4, 9, "bottom"),
    }
    for L in layers:
        nsig, ntot = sig_counts[L]
        dx, dy, va = label_offsets[int(L)]
        is_sig = nsig > 0
        txt = f"{nsig}/{ntot} sig." if is_sig else f"{nsig}/{ntot}"
        ax.annotate(
            txt,
            xy=(L, hi_i[L]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="right" if L in (14, 15) else "center",
            va=va,
            fontsize=7.6 if is_sig else 6.4,
            fontweight="bold" if is_sig else "normal",
            color=PALETTE["orange_dark"] if is_sig else PALETTE["grey_dark"],
            zorder=7,
        )

    ax.set_xlim(-0.75, 15.85)
    ax.set_ylim(-0.0040, 0.0124)
    ax.set_xticks(layers)
    ax.set_yticks([-0.002, 0.000, 0.002, 0.004, 0.006, 0.008, 0.010])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel(r"Mean interaction $I(A, B)$ [nats]")
    ax.legend(handles=[h_hi, h_lo], loc="upper left", bbox_to_anchor=(0.01, 1.01), frameon=True,
              facecolor="white", edgecolor=PALETTE["pill_grey_edge"], framealpha=0.92,
              title="Labels: Bonferroni-sig. / tested high pairs", title_fontsize=7.2)
    set_panel_title(ax, "b", r"Mean interaction $I(A, B)$ vs. depth")

    return save_figure(fig, "fig5_7_rq2b_pairwise_interaction")


# =============================================================================
# Figure 5.8 — RQ2-C Progressive Ablation Stress Test (OLMoE)
# =============================================================================

def build_fig_5_8() -> list[Path]:
    df = pd.read_csv(RESULTS_DIR / "rq2c_progressive_ablation" / "progressive_ablation_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.85), gridspec_kw={"wspace": 0.27})

    # --- Panel (a): Mean cumulative delta-loss vs k across layers ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    ax.axhline(0.1, color=PALETTE["grey_mid"], linestyle="--", linewidth=0.95, zorder=2)
    # Placed cleanly in open whitespace between L15 and the 0.1-nat threshold (zero collision!)
    ax.text(7.02, 0.112, "failure threshold (0.1 nats)", ha="right", va="bottom",
            fontsize=7.6, style="italic", color=PALETTE["grey_dark"], zorder=5)

    early_layers = [0, 1, 7, 8, 9]
    early_colors = ["#A9CBEF", "#82B2E8", "#5A98DE", "#2A78D6", "#184F96"]
    for L, col in zip(early_layers, early_colors):
        sub = df[df["layer"] == L].sort_values("n_removed")
        k = sub["n_removed"].to_numpy()
        mean = sub["delta_loss_mean"].to_numpy()
        ci = 1.96 * sub["delta_loss_std"].to_numpy() / np.sqrt(sub["n_samples"].to_numpy())
        ax.fill_between(k, mean - ci, mean + ci, color=col, alpha=0.14, linewidth=0, zorder=2)
        ax.plot(k, mean, color=col, linewidth=1.35, label=f"Layer {L}", zorder=3,
                **hollow_marker(col, "o", 4.1, mew=1.2))

    # Layer 15 highlighted in burnt orange
    sub15 = df[df["layer"] == 15].sort_values("n_removed")
    k15 = sub15["n_removed"].to_numpy()
    m15 = sub15["delta_loss_mean"].to_numpy()
    ci15 = 1.96 * sub15["delta_loss_std"].to_numpy() / np.sqrt(sub15["n_samples"].to_numpy())
    ax.fill_between(k15, m15 - ci15, m15 + ci15, color=PALETTE["orange_fill"], alpha=0.72, linewidth=0, zorder=2)
    ax.plot(k15, m15, color=PALETTE["orange"], linewidth=2.0, label="Layer 15", zorder=5,
            **hollow_marker(PALETTE["orange"], "o", 5.0, mew=1.55))

    ax.text(7.16, m15[-1], "L15", ha="left", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["orange_dark"])

    ax.set_xlim(0.72, 7.68)
    ax.set_ylim(-0.02, 0.55)
    ax.set_xticks(range(1, 8))
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel(r"Experts removed, $k$ (of 8 active, highest routing weight first)")
    ax.set_ylabel(r"Mean cumulative $\Delta\mathcal{L}$ (nats)")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.01, 1.00), title="OLMoE layer",
                    title_fontsize=7.6, frameon=True, facecolor="white",
                    edgecolor=PALETTE["pill_grey_edge"], framealpha=0.92)
    leg.get_title().set_fontweight("bold")
    set_panel_title(ax, "a", "Only Layer 15 breaches the threshold")

    # --- Panel (b): Heavy tail at Layer 15 ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    p95 = sub15["delta_loss_p95"].to_numpy()
    med = sub15["delta_loss_median"].to_numpy()

    ax.fill_between(k15, med, p95, color=PALETTE["blue_wash"], alpha=0.90, zorder=1)
    h_p95, = ax.plot(k15, p95, color=PALETTE["orange"], linewidth=1.75, label="P95 (tail)", zorder=4,
                     **hollow_marker(PALETTE["orange"], "^", 5.0, mew=1.45))
    h_mean = ax.errorbar(
        k15, m15, yerr=ci15, color=PALETTE["orange"], linewidth=1.65,
        elinewidth=1.1, capsize=2.6, capthick=1.0, label="Mean (±95% CI)", zorder=5,
        **hollow_marker(PALETTE["orange"], "o", 4.8, mew=1.45),
    )
    h_med, = ax.plot(k15, med, color=PALETTE["blue"], linewidth=1.75, label="Median", zorder=5,
                     **hollow_marker(PALETTE["blue"], "s", 4.5, mew=1.4))

    # Right-side endpoint annotations with generous right margin (zero axis collision!)
    ax.text(7.16, p95[-1], f"{p95[-1]:.2f}", ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["orange_dark"])
    ax.text(7.16, m15[-1], f"{m15[-1]:.2f}", ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["orange_dark"])
    ax.text(7.16, med[-1], f"{med[-1]:.2f}", ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["blue_dark"])

    ax.text(
        4.35, 0.98,
        "median stays ≈ 0:\nmost tokens unaffected",
        ha="center", va="center", fontsize=7.8, style="italic", color=PALETTE["blue_dark"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=PALETTE["pill_edge"], alpha=0.88, linewidth=0.75),
        zorder=6,
    )

    ax.set_xlim(0.72, 7.82)
    ax.set_ylim(-0.12, 2.86)
    ax.set_xticks(range(1, 8))
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_xlabel(r"Experts removed, $k$")
    ax.set_ylabel(r"Cumulative $\Delta\mathcal{L}$ at Layer 15 (nats)")
    ax.legend(handles=[h_p95, h_mean, h_med], loc="upper left", bbox_to_anchor=(0.01, 1.00), frameon=True,
              facecolor="white", edgecolor=PALETTE["pill_grey_edge"], framealpha=0.92)
    set_panel_title(ax, "b", "The Layer 15 cost is a heavy tail")

    return save_figure(fig, "fig5_8_rq2c_progressive_ablation")


# =============================================================================
# Figure 5.9 — RQ3 Expert–Category Association Across All 16 OLMoE Layers
# =============================================================================

def build_fig_5_9() -> list[Path]:
    df = pd.read_csv(RESULTS_DIR / "rq3_linguistic_specialization" / "rq3_association_summary.csv")
    layers = df["layer"].to_numpy()
    v = df["cramers_v"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.6, 3.55))
    style_axes(ax, grid_axis="y")

    # Mid-network plateau highlight (Layers 7–10)
    ax.axvspan(6.65, 10.35, color=PALETTE["blue_wash"], alpha=0.95, zorder=1)
    ax.text(8.5, 0.055, "mid-network plateau", ha="center", va="center",
            fontsize=8.0, style="italic", color=PALETTE["blue_dark"], alpha=0.85, zorder=2)

    ax.plot(layers, v, color=PALETTE["blue"], linewidth=1.85, zorder=4,
            **hollow_marker(PALETTE["blue"], "o", 5.0, mew=1.5))

    # Highlight peak at Layer 10
    peak_idx = int(np.argmax(v))
    ax.plot(layers[peak_idx], v[peak_idx], marker="o", markersize=5.8,
            markerfacecolor=PALETTE["blue"], markeredgecolor="white", markeredgewidth=0.9, zorder=5)

    ax.annotate(f"{v[0]:.2f}", xy=(0, v[0]), xytext=(0, 8), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.2, color=PALETTE["blue_dark"])
    ax.annotate(f"{v[peak_idx]:.2f}", xy=(layers[peak_idx], v[peak_idx]), xytext=(0, 8), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["blue_dark"])
    ax.annotate("peak at Layer 10", xy=(layers[peak_idx], v[peak_idx]), xytext=(0, 21), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.8, style="italic", color=PALETTE["grey_dark"])
    ax.annotate(f"{v[-1]:.2f}", xy=(15, v[-1]), xytext=(0, 8), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.2, color=PALETTE["blue_dark"])

    ax.set_xlim(-0.7, 15.7)
    ax.set_ylim(0.0, 0.53)
    ax.set_xticks(layers)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("OLMoE layer (depth)")
    ax.set_ylabel(r"Cramér's $V$ (expert $\times$ category)")
    ax.set_title("Expert–category routing association across depth", loc="left", fontsize=9.8, color=PALETTE["ink"], pad=8)

    return save_figure(fig, "fig5_9_rq3_cramers_v")


# =============================================================================
# Figure 5.10 — RQ3 Matched Routing-vs.-Function Grid (16 Layers × 6 Categories)
# =============================================================================

def build_fig_5_10() -> list[Path]:
    data = json.loads((RESULTS_DIR / "rq3_linguistic_specialization" / "ablation_grid_all.json").read_text())
    categories = ["punctuation", "function_word", "named_entity", "numeric", "syntactic_head", "content_word"]
    cat_labels = ["Punctuation", "Function\nword", "Named\nentity", "Numeric", "Syntactic\nhead", "Content\nword"]
    layers = list(range(16))

    base_rate = 8.0 / 64.0  # top_k / num_experts = 1/8
    enrich = np.full((16, 6), np.nan)
    effect = np.full((16, 6), np.nan)
    nom_sig = np.zeros((16, 6), dtype=bool)
    bonf_sig = np.zeros((16, 6), dtype=bool)

    cat_to_j = {c: j for j, c in enumerate(categories)}
    for cell in data["cells"]:
        i = int(cell["layer"])
        j = cat_to_j[cell["preferred_category"]]
        enrich[i, j] = cell["preferred_rate"] / base_rate
        effect[i, j] = cell["signed_effect"]
        nom_sig[i, j] = cell["mannwhitney_p_raw"] < 0.05
        bonf_sig[i, j] = bool(cell.get("significant_bonf", False))

    n_nom = int(nom_sig.sum())
    n_bonf = int(bonf_sig.sum())

    # Harmonized sequential blue & diverging blue-white-vermilion colormaps
    cmap_blue = LinearSegmentedColormap.from_list(
        "thesis_blues", ["#F3F7FC", "#BDD7F5", "#5B9BE3", "#1F5EA8", "#0C2F63"]
    )
    cmap_div = LinearSegmentedColormap.from_list(
        "thesis_div", ["#154B91", "#6EA3DF", "#F9F8F5", "#F09572", "#BE3915"]
    )

    fig = plt.figure(figsize=(11.0, 7.25))
    # Generous center gutter (0.28) keeps cb1's label well clear of ax2's y-axis label
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.044, 0.28, 1.0, 0.044], wspace=0.06)
    ax1 = fig.add_subplot(gs[0, 0])
    cax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 3])
    cax2 = fig.add_subplot(gs[0, 4])

    # Pure vector cell grids via pcolormesh (zero embedded raster images in PDF/SVG!)
    x_edges = np.arange(7)
    y_edges = np.arange(17)

    # --- Panel (a): Routing specialization ---
    im1 = ax1.pcolormesh(
        x_edges, y_edges, enrich, cmap=cmap_blue, vmin=2.5, vmax=8.2,
        edgecolors="white", linewidth=0.95, shading="flat",
    )
    for i in range(16):
        for j in range(6):
            val = enrich[i, j]
            txt_col = "white" if val >= 5.55 else PALETTE["ink"]
            ax1.text(j + 0.5, i + 0.5, f"{val:.1f}", ha="center", va="center", fontsize=7.8, color=txt_col)

    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.outline.set_edgecolor(PALETTE["spine"])
    cb1.outline.set_linewidth(0.6)
    cb1.ax.tick_params(labelsize=7.8, length=2.8, width=0.65)
    cb1.set_label(r"Top expert activation rate $\div$ uniform ($k/N = 1/8$)", fontsize=8.3, labelpad=7)

    # --- Panel (b): Causal ablation effect ---
    im2 = ax2.pcolormesh(
        x_edges, y_edges, effect, cmap=cmap_div, vmin=-0.138, vmax=0.138,
        edgecolors="white", linewidth=0.95, shading="flat",
    )
    for i in range(16):
        for j in range(6):
            val = effect[i, j]
            txt_col = "white" if abs(val) >= 0.082 else PALETTE["ink"]
            lbl = "0.000" if abs(val) < 0.0005 else f"{val:+.3f}"
            ax2.text(j + 0.5, i + 0.5, lbl, ha="center", va="center", fontsize=7.4, color=txt_col)
            if nom_sig[i, j]:
                # Crisp vector downward triangle tucked cleanly in upper-right corner of cell
                ax2.plot(
                    j + 0.865, i + 0.215,
                    marker="v", markersize=3.5,
                    markerfacecolor=txt_col, markeredgecolor="none",
                    zorder=5,
                )

    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.outline.set_edgecolor(PALETTE["spine"])
    cb2.outline.set_linewidth(0.6)
    cb2.ax.tick_params(labelsize=7.8, length=2.8, width=0.65)
    cb2.set_ticks([-0.10, -0.05, 0.00, 0.05, 0.10])
    cb2.set_label(r"$\Delta\mathcal{L}_{\mathrm{pref}} - \Delta\mathcal{L}_{\mathrm{ctrl}}$ (nats)", fontsize=8.3, labelpad=7)

    # Shared formatting for both pure-vector heatmap axes
    for ax, label, title in [
        (ax1, "a", "Routing specialization"),
        (ax2, "b", "Causal ablation effect"),
    ]:
        ax.set_xlim(0, 6)
        ax.set_ylim(16, 0)  # Layer 0 at top, Layer 15 at bottom
        ax.set_xticks(np.arange(6) + 0.5)
        ax.set_xticklabels(cat_labels, fontsize=8.0)
        ax.set_yticks(np.arange(16) + 0.5)
        ax.set_yticklabels([str(L) for L in layers], fontsize=8.0)
        ax.tick_params(which="major", length=0, pad=4)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(PALETTE["grey_light"])
            sp.set_linewidth(0.75)
        ax.set_xlabel("Linguistic category", fontsize=8.8, labelpad=6)
        ax.set_ylabel("OLMoE layer (depth)", fontsize=8.8, labelpad=5)
        set_panel_title(ax, label, title)

    # Summary strip cleanly centered below both panels with native STIX triangle symbol
    fig.text(
        0.50, -0.015,
        f"{n_bonf} / 96 cells significant (Bonferroni, $m = 96$)   ·   "
        f"$\\blacktriangledown$ {n_nom} cells at nominal $p < 0.05$ ($\\approx 5$ expected by chance; none survives)",
        ha="center", va="top", fontsize=8.1, color=PALETTE["grey_dark"],
        bbox=dict(boxstyle="round,pad=0.42", facecolor=PALETTE["pill_grey_bg"], edgecolor=PALETTE["pill_grey_edge"], linewidth=0.8),
    )

    return save_figure(fig, "fig5_10_rq3_matched_grid")


# =============================================================================
# CLI Entrypoint
# =============================================================================

BUILDERS = {
    "5.1": build_fig_5_1,
    "5.2": build_fig_5_2,
    "5.3": build_fig_5_3,
    "5.4": build_fig_5_4,
    "5.5": build_fig_5_5,
    "5.6": build_fig_5_6,
    "5.7": build_fig_5_7,
    "5.8": build_fig_5_8,
    "5.9": build_fig_5_9,
    "5.10": build_fig_5_10,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild thesis figures 5.1–5.10.")
    parser.add_argument("--figs", nargs="*", default=None, help="Figure IDs to build (e.g. 5.1 5.2). Default: all.")
    args = parser.parse_args()

    apply_thesis_style()
    targets = args.figs if args.figs else list(BUILDERS.keys())
    for fig_id in targets:
        if fig_id not in BUILDERS:
            raise SystemExit(f"Unknown figure id: {fig_id!r}. Available: {list(BUILDERS.keys())}")
        paths = BUILDERS[fig_id]()
        print(f"[Fig {fig_id}] wrote: " + ", ".join(str(p.relative_to(REPO_ROOT)) for p in paths))


if __name__ == "__main__":
    main()
