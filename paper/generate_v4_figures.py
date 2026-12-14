"""Generate publication-grade vector PDF figures for W-EMG v4 directly from verified JSON outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.titlesize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _geomean(p: dict[str, float]) -> float:
    return math.exp((math.log(p["wikitext2"]) + math.log(p["code_python"]) + math.log(p["math_gsm8k"])) / 3.0)


def build_fig1_tomography(olmoe: dict, granite: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    panels = [
        ("OLMoE-1B-7B (Untied $W_E \\neq W_U$)", olmoe["tomography_4way"]),
        ("Granite-3.1-3B (Tied $W_E = W_U$)", granite["tomography_4way"]),
    ]
    method_order = ["wemg_rmsnorm", "gain_only", "raw_we", "expertlens_wu", "random_ctrl"]
    labels = ["W-EMG\n(RMSNorm)", "Gain-Only\n($\\gamma W_E$)", "Raw\n$W_E$", "ExpertLens\n($W_U$)", "Random\nControl"]
    colors = ["#1b7837", "#5aae61", "#4393c3", "#d6604d", "#878787"]

    for ax, (title, tomo) in zip(axes, panels):
        means = [tomo["methods"][m]["mean"] for m in method_order]
        lo = [tomo["methods"][m]["mean"] - tomo["methods"][m]["ci95"][0] for m in method_order]
        hi = [tomo["methods"][m]["ci95"][1] - tomo["methods"][m]["mean"] for m in method_order]
        x = np.arange(len(method_order))
        bars = ax.bar(x, means, yerr=[lo, hi], capsize=3.5, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.92)
        unif = tomo["uniform_baseline_top_k_rate"]
        ax.axhline(unif, color="#333333", linestyle="--", linewidth=1.0, label=f"Uniform Top-$K$ ({unif:.3f})")

        for b, val, hi_e in zip(bars, means, hi):
            ax.text(b.get_x() + b.get_width() / 2.0, val + hi_e + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

        p_map = tomo["paired_wilcoxon_vs_wemg"]
        if "olmoe" in title.lower():
            note = (
                f"vs Raw $W_E$: $p={p_map['raw_we']['two_sided_p']:.2e}$\n"
                f"vs Gain-Only: $p={p_map['gain_only']['two_sided_p']:.2e}$\n"
                f"vs ExpertLens $W_U$: $p={p_map['expertlens_wu']['two_sided_p']:.2e}$"
            )
        else:
            note = (
                f"vs Raw $W_E$ / $W_U$: $p={p_map['raw_we']['two_sided_p']:.3f}$ (n.s.)\n"
                f"vs Gain-Only: $p={p_map['gain_only']['two_sided_p']:.3f}$ (n.s.)\n"
                f"vs Random: $p={p_map['random_ctrl']['two_sided_p']:.2e}$"
            )
        ax.text(
            0.97, 0.96, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.6, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc")
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 0.72)
        ax.set_title(title, pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.legend(loc="lower left", frameon=True, facecolor="white")

    axes[0].set_ylabel("Router Top-8 Hit Rate ($n=128$ Experts)")
    fig.suptitle("4-Way Zero-Inference Router Tomography: Untied vs. Tied Embedding Boundary", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_tomography_4way.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig2_regime_inversion(olmoe: dict, granite: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
    models = [
        ("OLMoE-1B-7B (norm_topk_prob=False)", olmoe),
        ("Granite-3.1-3B (norm_topk_prob=True)", granite),
    ]
    curves_spec = [
        ("wemg_self_prior_mask", "W-EMG Self-Prior Mask (Ours)", "#1b7837", "o", "-", 2.3),
        ("wemg_self_prior_reap_mask", "W-EMG Self-Prior REAP", "#66c2a5", "s", "--", 1.8),
        ("reap_wikitext_cal_mask", "REAP-WT2 (External Cal.)", "#2b83ba", "^", "-.", 1.9),
        ("aimer_corrected_mask", "AIMER (2026, Weight-Only)", "#d7191c", "D", "-", 1.9),
        ("frobenius_mask", "Frobenius Norm (Weight-Only)", "#7570b3", "v", ":", 1.8),
        ("wemg_analytic_sfe_mask", "Analytic-SFE (0-Fwd, Ours)", "#e66101", "P", "--", 1.7),
    ]

    for row, (mtitle, data) in enumerate(models):
        b = data["v4_benchmark"]
        xs = [0.0] + [100.0 * s for s in b["sparsity_pcts"]]
        base = b["baseline_ppl"]
        base_gm = _geomean(base)
        base_code = base["code_python"]

        for col, (metric_title, is_gm) in enumerate([("Cross-Domain GeoMean PPL", True), ("OOD Python Code PPL (MBPP)", False)]):
            ax = axes[row, col]
            # Shaded 10-seed random +/- 1 SD
            r_means = [base_gm if is_gm else base_code]
            r_stds = [0.0]
            for idx in range(len(b["sparsity_pcts"])):
                ps = b["methods"]["random_10seeds_mask"][idx]["per_seed"]
                if is_gm:
                    vals = [math.exp((math.log(ps["wikitext2"][i]) + math.log(ps["code_python"][i]) + math.log(ps["math_gsm8k"][i])) / 3.0) for i in range(10)]
                else:
                    vals = ps["code_python"]
                r_means.append(float(np.mean(vals)))
                r_stds.append(float(np.std(vals)))
            rm = np.array(r_means)
            rs = np.array(r_stds)
            ax.plot(xs, rm, color="#636363", linestyle="--", linewidth=1.4, label="Random (10 seeds Mean $\\pm$1 SD)" if (row == 0 and col == 0) else None)
            lo_band = np.maximum(rm - rs, 0.8 * (base_gm if is_gm else base_code))
            ax.fill_between(xs, lo_band, rm + rs, color="#bdbdbd", alpha=0.28)

            for mkey, mlabel, col_hex, mk, ls, lw in curves_spec:
                ys = [base_gm if is_gm else base_code]
                for idx in range(len(b["sparsity_pcts"])):
                    ppl_d = b["methods"][mkey][idx]["ppl"]
                    ys.append(_geomean(ppl_d) if is_gm else ppl_d["code_python"])
                ax.plot(xs, ys, color=col_hex, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2, label=mlabel if (row == 0 and col == 0) else None)

            ax.set_yscale("log")
            ax.grid(True, which="both", linestyle=":", alpha=0.4)
            ax.set_xticks(xs)
            ax.set_xticklabels(["0%", "12.5%", "25.0%", "37.5%"])
            if row == 0:
                ax.set_title(metric_title, pad=7)
            if col == 0:
                ax.set_ylabel(f"{mtitle}\nPerplexity (log scale)")
            if row == 1:
                ax.set_xlabel("Expert Sparsity Pruned per Layer")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=True, facecolor="white")
    fig.suptitle("Regime Inversion, REAP OOD Blind-Spot, and Zero-External-Data Self-Prior Mask Surgery", y=0.99)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(FIG_DIR / "fig2_regime_inversion_and_self_prior.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig3_ablation_and_ratio(olmoe: dict, granite: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: Self-Prior Mask vs Self-Prior REAP improvement % across all 6 cells
    cells = []
    pct_gains = []
    bar_cols = []
    for m_label, data, c in [("OLMoE", olmoe, "#2b83ba"), ("Granite", granite, "#1b7837")]:
        b = data["v4_benchmark"]
        for idx, sp in enumerate(b["sparsity_pcts"]):
            gm_reap = _geomean(b["methods"]["wemg_self_prior_reap_mask"][idx]["ppl"])
            gm_mask = _geomean(b["methods"]["wemg_self_prior_mask"][idx]["ppl"])
            gain = 100.0 * (gm_reap - gm_mask) / gm_reap
            cells.append(f"{m_label}\n{sp*100:.1f}%")
            pct_gains.append(gain)
            bar_cols.append(c)

    x = np.arange(len(cells))
    bars = ax1.bar(x, pct_gains, color=bar_cols, edgecolor="#222222", linewidth=0.7, alpha=0.9)
    ax1.axhline(0.0, color="#222222", linewidth=0.8)
    for b_bar, val in zip(bars, pct_gains):
        lbl = f"-{val:.1f}%" if val >= 0.0 else f"+{-val:.2f}%"
        if val >= 0.0:
            ax1.text(b_bar.get_x() + b_bar.get_width() / 2.0, val + 0.55, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        else:
            ax1.text(b_bar.get_x() + b_bar.get_width() / 2.0, val - 0.55, lbl, ha="center", va="top", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cells)
    ax1.set_ylim(min(-3.5, min(pct_gains) - 2.5), max(pct_gains) + 4.5)
    ax1.set_ylabel("GeoMean PPL Reduction vs. Marginal REAP (%)")
    ax1.set_title("(A) Mask-Aware vs. Matched REAP on Identical 1,024 Hidden States/Layer")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Domain-normalized PPL/Baseline at 37.5% sparsity
    domains = ["wikitext2", "code_python", "math_gsm8k"]
    dom_labels = ["OLMoE WT2", "OLMoE Code", "OLMoE Math", "Granite WT2", "Granite Code", "Granite Math"]
    comp_methods = [
        ("wemg_self_prior_mask", "Self-Prior Mask", "#1b7837"),
        ("wemg_self_prior_reap_mask", "Self-Prior REAP", "#66c2a5"),
        ("reap_wikitext_cal_mask", "REAP-WT2 (cal)", "#2b83ba"),
        ("aimer_corrected_mask", "AIMER (2026)", "#d7191c"),
        ("frobenius_mask", "Frobenius", "#7570b3"),
    ]
    x2 = np.arange(len(dom_labels))
    w = 0.155
    for i, (mkey, mlabel, chex) in enumerate(comp_methods):
        ratios = []
        for data in (olmoe, granite):
            b = data["v4_benchmark"]
            base = b["baseline_ppl"]
            p375 = b["methods"][mkey][2]["ppl"]
            for d in domains:
                ratios.append(p375[d] / base[d])
        ax2.bar(x2 + (i - 2) * w, ratios, width=w, color=chex, label=mlabel, edgecolor="#222222", linewidth=0.4)

    ax2.set_yscale("log")
    ax2.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dom_labels, rotation=18, ha="right")
    ax2.set_ylabel("Degradation Ratio ($\\mathrm{PPL}_{37.5\\%} / \\mathrm{PPL}_0$, log)")
    ax2.set_title("(B) Domain Degradation Profile at 37.5% Sparsity")
    ax2.grid(axis="y", which="both", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_mask_vs_reap_ablation_and_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig4_loo_paradox(olmoe: dict, granite: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    specs = [
        ("OLMoE-1B-7B (Layers 1, 8, 14)", olmoe["loo_loss_audit"]),
        ("Granite-3.1-3B (Layers 1, 16, 30)", granite["loo_loss_audit"]),
    ]
    metrics = [
        ("self_prior_reap", "Self-Prior REAP", "#1b7837"),
        ("analytic_sfe", "Analytic-SFE", "#e66101"),
        ("frobenius", "Frobenius", "#7570b3"),
        ("aimer_prune_inv", "-AIMER", "#d7191c"),
    ]
    for ax, (title, loo) in zip(axes, specs):
        rows = loo["per_layer"]
        ov = loo["overall"]
        groups = [f"Layer {r['layer']}" for r in rows] + ["Mean\nWithin-Layer", "Pooled\n(Cross-Layer)"]
        gx = np.arange(len(groups))
        w = 0.18
        for i, (sk, slabel, chex) in enumerate(metrics):
            vals = [r[f"spearman_{sk}"] for r in rows] + [
                ov[f"mean_within_layer_spearman_{sk}"],
                ov[f"pooled_spearman_{sk}"],
            ]
            ax.bar(gx + (i - 1.5) * w, vals, width=w, color=chex, label=slabel if ax is axes[0] else None, edgecolor="#222222", linewidth=0.45)
        ax.axhline(0.0, color="#222222", linewidth=0.8)
        ax.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9)
        ax.set_xticks(gx)
        ax.set_xticklabels(groups)
        ax.set_ylim(-0.32, 0.50)
        ax.set_title(title, pad=7)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    axes[0].set_ylabel("Spearman $\\rho$ vs. Single-Expert LOO $\\Delta$NLL")
    axes[0].legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.6)
    fig.suptitle("Single-Expert LOO $\\Delta$NLL Audit: Exposing Cross-Layer Simpson's Paradox", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_loo_simpsons_paradox.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig5_dense_diagnostics(v3: dict) -> None:
    models_v3 = v3["models"]
    dense_keys = ["qwen2.5", "smollm2", "pythia"]
    dense_names = ["Qwen2.5-1.5B\n(SwiGLU)", "SmolLM2-1.7B\n(SwiGLU)", "Pythia-1B\n(GELU+Bias)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    x = np.arange(len(dense_keys))
    w = 0.32
    late_r = [models_v3[k]["phase3_causal_late"]["mean_vocab_pearson_r"] for k in dense_keys]
    late_lo = [late_r[i] - models_v3[k]["phase3_causal_late"]["mean_vocab_pearson_r_ci95"][0] for i, k in enumerate(dense_keys)]
    late_hi = [models_v3[k]["phase3_causal_late"]["mean_vocab_pearson_r_ci95"][1] - late_r[i] for i, k in enumerate(dense_keys)]

    early_r = [models_v3[k]["phase3_causal_early"]["mean_vocab_pearson_r"] for k in dense_keys]
    early_lo = [early_r[i] - models_v3[k]["phase3_causal_early"]["mean_vocab_pearson_r_ci95"][0] for i, k in enumerate(dense_keys)]
    early_hi = [models_v3[k]["phase3_causal_early"]["mean_vocab_pearson_r_ci95"][1] - early_r[i] for i, k in enumerate(dense_keys)]

    b1 = ax1.bar(x - w / 2, late_r, width=w, yerr=[late_lo, late_hi], capsize=3.5, color="#1b7837", edgecolor="#222222", linewidth=0.6, label="Late-Half Layers")
    b2 = ax1.bar(x + w / 2, early_r, width=w, yerr=[early_lo, early_hi], capsize=3.5, color="#fdae61", edgecolor="#222222", linewidth=0.6, label="Early-Third Layers")
    for b_bar, val, hi_e in list(zip(b1, late_r, late_hi)) + list(zip(b2, early_r, early_hi)):
        ax1.text(b_bar.get_x() + b_bar.get_width() / 2.0, val + hi_e + 0.035, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(dense_names)
    ax1.set_ylim(0.0, 1.32)
    ax1.set_ylabel("Full-Vocabulary Causal Clamping $r$")
    ax1.set_title("(A) Depth Duality Across Dense Architectures")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white")

    # Panel B: Structural sinks vs non-sink or live CV & flat kurtosis summary
    sink_cvs = [models_v3[k]["structural_sinks"]["top_examples"][0]["live_cv"] for k in dense_keys]
    sink_kurts = [models_v3[k]["structural_sinks"]["top_examples"][0]["out_kurtosis"] for k in dense_keys]
    sink_cnts = [models_v3[k]["structural_sinks"]["live_sink_count"] for k in dense_keys]

    b_cv = ax2.bar(x - w / 2, sink_cvs, width=w, color="#7b3294", edgecolor="#222222", linewidth=0.6, label="Top Sink Live CV")
    b_ku = ax2.bar(x + w / 2, sink_kurts, width=w, color="#c2a5cf", edgecolor="#222222", linewidth=0.6, label="Static Output Kurtosis $\\kappa^{\\mathrm{out}}$")
    for b_bar, val in zip(b_cv, sink_cvs):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2.0, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b_bar, val, cnt in zip(b_ku, sink_kurts, sink_cnts):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2.0, val + 0.12, f"{val:.2f}\n($n={cnt}$)", ha="center", va="bottom", fontsize=7.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(dense_names)
    ax2.set_ylim(0.0, 5.1)
    ax2.set_ylabel("Live Coefficient of Variation / Kurtosis")
    ax2.set_title("(B) Structural Sinks: High Live CV vs. Low Static Kurtosis")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_dense_diagnostics_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    olmoe = json.loads((RESULTS / "v4_olmoe.json").read_text(encoding="utf-8"))
    granite = json.loads((RESULTS / "v4_granite.json").read_text(encoding="utf-8"))
    v3 = json.loads((RESULTS / "wemg_v3_summary.json").read_text(encoding="utf-8"))

    build_fig1_tomography(olmoe, granite)
    build_fig2_regime_inversion(olmoe, granite)
    build_fig3_ablation_and_ratio(olmoe, granite)
    build_fig4_loo_paradox(olmoe, granite)
    build_fig5_dense_diagnostics(v3)

    for pdf in sorted(FIG_DIR.glob("fig*_*.pdf")):
        print(f"Generated {pdf.name}: {pdf.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
