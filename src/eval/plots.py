"""
Publication-Quality Visualization Suite (300 DPI) for SynthID-Watermark-Lab.

Generates 4 evaluation figures (300 DPI):
1. fig1_roc_and_tradeoff.png : Log-FPR ROC curves + Quality-Detectability (PPL vs TPR@1%FPR)
2. fig2_generalization.png   : Cross-model & Token-length scaling curves
3. fig3_robustness.png       : Attack resilience (Deletion, Substitution, Copy-Paste, LLM Paraphrase)
4. fig4_ablation.png         : Ablation studies (Depth m, Width N, n-gram H, Context Masking)
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


COLORS = {
    "Unwatermarked": "#6c757d",
    "KGW (delta=2.0)": "#d62728",
    "SynthID (Mean)": "#1f77b4",
    "SynthID (Weighted)": "#2ca02c",
    "SynthID (Bayesian)": "#9467bd",
}


def plot_roc_and_tradeoff(in_domain_results: Dict, output_path: str) -> None:
    """Figure 1: ROC Curves (left) + Perplexity vs Detectability Trade-off (right)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    # Panel A: ROC Curves
    ax = axes[0]
    for method, res in in_domain_results["detectors"].items():
        fpr = np.array(res["fpr"])
        tpr = np.array(res["tpr"])
        auroc = res["auroc"]
        tpr1 = res["tpr_at_1fpr"]
        color = COLORS.get(method, None)
        ax.plot(
            fpr, tpr, linewidth=2.2, color=color,
            label=f"{method} (AUC={auroc:.3f}, TPR@1%={tpr1:.2f})"
        )
    ax.plot([0, 1], [0, 1], "--", color="#adb5bd", linewidth=1.2, label="Random Guess")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("(a) In-Domain Detection ROC Curves")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Quality (PPL) vs Detectability (TPR@1%FPR) bar/scatter comparison
    ax2 = axes[1]
    quality = in_domain_results["quality"]
    methods = list(quality.keys())
    ppls = [quality[m]["mean_ppl"] for m in methods]
    dist2 = [quality[m]["distinct_2"] for m in methods]

    x = np.arange(len(methods))
    width = 0.36
    bars1 = ax2.bar(x - width / 2, ppls, width, label="Oracle Perplexity (↓ better)", color="#4c78a8", alpha=0.9)
    ax2.set_ylabel("Oracle Perplexity (PPL ↓)", color="#4c78a8")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=15, ha="right")
    ax2.set_title("(b) Text Quality Preservation (PPL & Distinct-2)")

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    bars2 = ax2_twin.bar(x + width / 2, dist2, width, label="Distinct-2 Diversity (↑ better)", color="#f58518", alpha=0.85)
    ax2_twin.set_ylabel("Distinct-2 Lexical Diversity (↑)", color="#f58518")
    ax2_twin.set_ylim(0, 1.05)

    for b in bars1:
        h = b.get_height()
        if np.isfinite(h):
            ax2.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=8.5, color="#2b4c7e")
    for b in bars2:
        h = b.get_height()
        ax2_twin.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                          ha="center", va="bottom", fontsize=8.5, color="#b85d00")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_generalization(gen_results: Dict, output_path: str) -> None:
    """Figure 2: Length Scaling (left) + Cross-Model & Cross-Domain Generalization (right)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    # Panel A: Token Length Scaling
    ax = axes[0]
    lengths = gen_results["length_scaling"]["lengths"]
    for method, vals in gen_results["length_scaling"]["auroc"].items():
        ax.plot(lengths, vals, marker="o", linewidth=2.2, color=COLORS.get(method), label=method)
    ax.set_xlabel("Generated Text Length (Tokens)")
    ax.set_ylabel("Detection AUROC")
    ax.set_title("(a) Detection Scaling with Sequence Length")
    ax.set_ylim(0.45, 1.03)
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Cross-Model & Cross-Domain Grouped Bars
    ax2 = axes[1]
    categories = list(gen_results["cross_eval"].keys())
    synth_w = [gen_results["cross_eval"][c]["SynthID (Weighted)"]["auroc"] for c in categories]
    synth_m = [gen_results["cross_eval"][c]["SynthID (Mean)"]["auroc"] for c in categories]
    kgw = [gen_results["cross_eval"][c]["KGW (delta=2.0)"]["auroc"] for c in categories]

    x = np.arange(len(categories))
    w = 0.25
    ax2.bar(x - w, kgw, w, label="KGW (delta=2.0)", color=COLORS["KGW (delta=2.0)"], alpha=0.88)
    ax2.bar(x, synth_m, w, label="SynthID (Mean)", color=COLORS["SynthID (Mean)"], alpha=0.88)
    ax2.bar(x + w, synth_w, w, label="SynthID (Weighted)", color=COLORS["SynthID (Weighted)"], alpha=0.88)

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, rotation=18, ha="right")
    ax2.set_ylabel("Detection AUROC")
    ax2.set_ylim(0.45, 1.05)
    ax2.set_title("(b) Cross-Model & Cross-Domain Generalization")
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_robustness(rob_results: Dict, output_path: str) -> None:
    """Figure 3: Robustness against Deletion, Substitution, Copy-Paste, and LLM Paraphrasing."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)

    # Panel A: Deletion & Substitution Curves
    ax = axes[0]
    ratios = rob_results["deletion"]["ratios"]
    for method, vals in rob_results["deletion"]["auroc"].items():
        ax.plot(ratios, vals, marker="o", linewidth=2.0, color=COLORS.get(method), label=f"{method} (Del)")
    ax.set_xlabel("Perturbation Ratio")
    ax.set_ylabel("Detection AUROC")
    ax.set_title("(a) Random Word Deletion")
    ax.set_ylim(0.45, 1.03)
    ax.legend(loc="lower left", fontsize=8.5)

    ax2 = axes[1]
    ratios_s = rob_results["substitution"]["ratios"]
    for method, vals in rob_results["substitution"]["auroc"].items():
        ax2.plot(ratios_s, vals, marker="s", linewidth=2.0, color=COLORS.get(method), label=f"{method} (Sub)")
    ax2.set_xlabel("Word Substitution Ratio")
    ax2.set_ylabel("Detection AUROC")
    ax2.set_title("(b) Random Word Substitution")
    ax2.set_ylim(0.45, 1.03)
    ax2.legend(loc="lower left", fontsize=8.5)

    # Panel C: Copy-Paste & LLM Paraphrase Bar Comparison
    ax3 = axes[2]
    scenarios = list(rob_results["semantic_attacks"].keys())
    methods = list(rob_results["semantic_attacks"][scenarios[0]].keys())
    x = np.arange(len(scenarios))
    w = 0.8 / max(1, len(methods))
    for i, m in enumerate(methods):
        vals = [rob_results["semantic_attacks"][s][m]["auroc"] for s in scenarios]
        ax3.bar(x + (i - (len(methods) - 1) / 2) * w, vals, w, label=m, color=COLORS.get(m), alpha=0.88)
    ax3.set_xticks(x)
    ax3.set_xticklabels(scenarios, rotation=15, ha="right")
    ax3.set_ylabel("Detection AUROC")
    ax3.set_ylim(0.45, 1.05)
    ax3.set_title("(c) Copy-Paste & LLM Paraphrase Attacks")
    ax3.legend(loc="lower left", fontsize=8.2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(ablation_results: Dict, output_path: str) -> None:
    """Figure 4: Ablation Grid (Depth m, Width N, n-gram H, Per-layer g-value decay)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=300)

    # (a) Tournament depth m
    ax = axes[0, 0]
    depths = ablation_results["depth_m"]["values"]
    auroc_w = ablation_results["depth_m"]["weighted_auroc"]
    tpr1_w = ablation_results["depth_m"]["weighted_tpr1"]
    ax.plot(depths, auroc_w, marker="o", linewidth=2.2, color="#2ca02c", label="AUROC (Weighted)")
    ax.plot(depths, tpr1_w, marker="^", linewidth=2.2, color="#1f77b4", linestyle="--", label="TPR@1%FPR (Weighted)")
    ax.set_xlabel("Tournament Depth (m layers)")
    ax.set_ylabel("Detection Metric")
    ax.set_title("(a) Ablation: Number of Tournament Layers (m)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right")

    # (b) Tournament width N (Non-distortionary N=2 vs Distortionary N=3,4)
    ax = axes[0, 1]
    widths = [str(n) for n in ablation_results["num_leaves"]["values"]]
    aucs = ablation_results["num_leaves"]["auroc"]
    ppls = ablation_results["num_leaves"]["ppl"]
    x = np.arange(len(widths))
    ax.bar(x - 0.18, aucs, 0.35, color="#2ca02c", label="AUROC (↑)")
    ax.set_ylabel("AUROC", color="#2ca02c")
    ax.set_ylim(0.5, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={w}\n({'Unbiased' if w == '2' else 'Biased'})" for w in widths])
    ax.set_title("(b) Ablation: Competitors per Match (N)")

    ax_t = ax.twinx()
    ax_t.spines["top"].set_visible(False)
    ax_t.bar(x + 0.18, ppls, 0.35, color="#d62728", alpha=0.8, label="Oracle PPL (↓)")
    ax_t.set_ylabel("Oracle Perplexity (↓)", color="#d62728")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_t.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left")

    # (c) Context n-gram length H
    ax = axes[1, 0]
    ngrams = [str(h) for h in ablation_results["ngram_len"]["values"]]
    clean_auc = ablation_results["ngram_len"]["clean_auroc"]
    sub_auc = ablation_results["ngram_len"]["sub20_auroc"]
    x = np.arange(len(ngrams))
    ax.bar(x - 0.18, clean_auc, 0.35, color="#1f77b4", label="Clean AUROC")
    ax.bar(x + 0.18, sub_auc, 0.35, color="#ff7f0e", label="20% Substitution AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels([f"n-gram={h}" for h in ngrams])
    ax.set_ylabel("Detection AUROC")
    ax.set_ylim(0.45, 1.05)
    ax.set_title("(c) Ablation: Context n-gram Window Length")
    ax.legend(loc="lower right")

    # (d) Empirical Per-Layer Mean g-value Decay (validates why Weighted Mean & Bayesian outperform Mean!)
    ax = axes[1, 1]
    wm_layer_means = ablation_results["per_layer_g_means"]["watermarked"]
    unwm_layer_means = ablation_results["per_layer_g_means"]["unwatermarked"]
    layers = np.arange(1, len(wm_layer_means) + 1)
    ax.plot(layers, wm_layer_means, marker="o", markersize=4, linewidth=2.0, color="#2ca02c", label="Watermarked E[g_l]")
    ax.plot(layers, unwm_layer_means, marker="x", markersize=4, linewidth=1.6, color="#6c757d", linestyle="--", label="Unwatermarked E[g_l]")
    ax.axhline(0.5, color="#adb5bd", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Tournament Layer Index (l)")
    ax.set_ylabel("Empirical Mean g-value")
    ax.set_title("(d) Layer-wise Signal Decay (Why Weighting Helps)")
    ax.legend(loc="upper right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
