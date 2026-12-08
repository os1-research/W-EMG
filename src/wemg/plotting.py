"""Publication-quality 6-figure generator for W-EMG empirical results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_results(results_dir: Path) -> dict[str, dict]:
    out = {}
    for key in ["qwen2.5", "smollm2", "pythia", "olmoe"]:
        p = results_dir / f"{key}.json"
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out


def plot_all(results_dir: Path, fig_dir: Path, pdf_dir: Path | None = None) -> list[Path]:
    data = _load_results(results_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if pdf_dir is not None:
        pdf_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    def _save_fig(fig: plt.Figure, stem: str, pad_inches: float = 0.08) -> Path:
        p_png = fig_dir / f"{stem}.png"
        fig.savefig(p_png, bbox_inches="tight", pad_inches=pad_inches)
        if pdf_dir is not None:
            fig.savefig(pdf_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=pad_inches)
        plt.close(fig)
        return p_png
    generated: list[Path] = []
    dense_keys = [k for k in ["qwen2.5", "smollm2", "pythia"] if k in data]
    labels_map = {
        "qwen2.5": "Qwen2.5-1.5B\n(SwiGLU)",
        "smollm2": "SmolLM2-1.7B\n(Llama SwiGLU)",
        "pythia": "Pythia-1B\n(GELU+Bias)",
    }

    # ------------------------------------------------------------------
    # Fig 1: Zero-Inference Scan Speed & Reverse-Clamp Live Wake-Up Proof
    # ------------------------------------------------------------------
    if dense_keys:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
        x = np.arange(len(dense_keys))

        ax = axes[0]
        scan_secs = [data[k]["phase1_static"]["scan_seconds"] for k in dense_keys]
        tot_neurons = [data[k]["phase1_static"]["total_neurons"] / 1000.0 for k in dense_keys]
        bars = ax.bar(x, scan_secs, width=0.52, color=["#2563eb", "#0891b2", "#7c3aed"])
        for b, sec, nk in zip(bars, scan_secs, tot_neurons):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.3,
                f"{sec:.1f}s\n({nk:.0f}k neurons)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xticks(x, [labels_map[k] for k in dense_keys])
        ax.set_ylabel("Scan Wall Time on T4 GPU (seconds)")
        ax.set_title("Phase 1: Zero-Inference Full-Model Ohmmeter Scan\n(0 Forward Passes)")
        ax.set_ylim(0, max(scan_secs) * 1.28)

        ax = axes[1]
        w = 0.2
        dorm_std = [data[k]["phase2_reverse_clamp"]["wakeup_summary"]["dormant_median_act_std"] for k in dense_keys]
        dorm_rand = [data[k]["phase2_reverse_clamp"]["wakeup_summary"]["dormant_median_act_random"] for k in dense_keys]
        dorm_wake = [data[k]["phase2_reverse_clamp"]["wakeup_summary"]["dormant_median_act_wakeup"] for k in dense_keys]
        dead_wake = [data[k]["phase2_reverse_clamp"]["wakeup_summary"]["dead_median_act_wakeup"] for k in dense_keys]

        ax.bar(x - 1.5 * w, dorm_std, width=w, label="Dormant on Std English", color="#94a3b8")
        ax.bar(x - 0.5 * w, dorm_rand, width=w, label="Dormant on Random Tokens", color="#cbd5e1")
        b3 = ax.bar(x + 0.5 * w, dorm_wake, width=w, label="Dormant on W-EMG Trigger", color="#16a34a")
        b4 = ax.bar(x + 1.5 * w, dead_wake, width=w, label="Dead / Lowest-Cap Candidate on Trigger", color="#dc2626")

        top_y = max(max(dorm_wake), max(dead_wake), 0.5)
        for b, val in zip(b3, dorm_wake):
            ax.text(b.get_x() + b.get_width() / 2, val + top_y * 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#15803d")
        for b, val in zip(b4, dead_wake):
            ax.text(b.get_x() + b.get_width() / 2, val + top_y * 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#b91c1c")

        ax.set_xticks(x, [labels_map[k] for k in dense_keys])
        ax.set_ylabel("Median Live Peak Firing Amplitude")
        ax.set_title("Phase 2: Live Forward-Pass Wake-Up Test\n(Dormant Specialists vs Dead / Lowest-Cap Pool)")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.set_ylim(0, top_y * 1.32)

        fig.tight_layout(pad=1.2)
        generated.append(_save_fig(fig, "fig1_static_and_wakeup"))

        # ------------------------------------------------------------------
        # Fig 2: Causal Output Clamping Verification
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        ax = axes[0]
        w = 0.24
        prom = [data[k]["phase3_causal"]["late_summary"]["mean_promoted_shift"] for k in dense_keys]
        rand = [data[k]["phase3_causal"]["late_summary"]["mean_random_shift"] for k in dense_keys]
        supp = [data[k]["phase3_causal"]["late_summary"]["mean_suppressed_shift"] for k in dense_keys]

        ax.axhline(0.0, color="#475569", linewidth=0.9, linestyle="--")
        b_p = ax.bar(x - w, prom, width=w, label="W-EMG Top-8 Promoted", color="#16a34a")
        ax.bar(x, rand, width=w, label="Random Tokens Control", color="#94a3b8")
        b_s = ax.bar(x + w, supp, width=w, label="W-EMG Top-8 Suppressed", color="#dc2626")
        for b, v in zip(b_p, prom):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:+.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#15803d")
        for b, v in zip(b_s, supp):
            ax.text(b.get_x() + b.get_width() / 2, v - 0.06, f"{v:+.2f}", ha="center", va="top", fontsize=8, fontweight="bold", color="#b91c1c")

        ax.set_xticks(x, [labels_map[k] for k in dense_keys])
        ax.set_ylabel("Live Causal Logit Shift (Δlogit)")
        ax.set_title("Phase 3a: Causal Neuron Clamping Output Shift\n(Late-Half High-Kurtosis Neurons)")
        ax.legend(fontsize=8, frameon=False)
        ax.set_ylim(min(min(supp) - 0.7, -0.5), max(max(prom) + 0.6, 0.8))

        ax = axes[1]
        r_late = [data[k]["phase3_causal"]["late_summary"]["mean_vocab_pearson_r"] for k in dense_keys]
        r_late_ci = [data[k]["phase3_causal"]["late_summary"].get("mean_vocab_pearson_r_ci95", [r, r]) for k, r in zip(dense_keys, r_late)]
        r_early = [data[k]["phase3_causal"]["early_summary"]["mean_vocab_pearson_r"] for k in dense_keys]
        r_early_ci = [data[k]["phase3_causal"]["early_summary"].get("mean_vocab_pearson_r_ci95", [r, r]) for k, r in zip(dense_keys, r_early)]
        late_yerr = [
            [max(0.0, r - ci[0]) for r, ci in zip(r_late, r_late_ci)],
            [max(0.0, ci[1] - r) for r, ci in zip(r_late, r_late_ci)],
        ]
        early_yerr = [
            [max(0.0, r - ci[0]) for r, ci in zip(r_early, r_early_ci)],
            [max(0.0, ci[1] - r) for r, ci in zip(r_early, r_early_ci)],
        ]
        w2 = 0.32
        b_l = ax.bar(x - w2 / 2, r_late, width=w2, yerr=late_yerr, capsize=3.5, error_kw={"elinewidth": 1.2, "ecolor": "#1e3a8a"}, label="Late-Half Layers (95% CI)", color="#2563eb")
        b_e = ax.bar(x + w2 / 2, r_early, width=w2, yerr=early_yerr, capsize=3.5, error_kw={"elinewidth": 1.2, "ecolor": "#1d4ed8"}, label="Early-Third Layers (95% CI)", color="#93c5fd")
        for b, v, ci in zip(b_l, r_late, r_late_ci):
            ax.text(b.get_x() + b.get_width() / 2, max(v, ci[1]) + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        for b, v, ci in zip(b_e, r_early, r_early_ci):
            ax.text(b.get_x() + b.get_width() / 2, max(v, ci[1], 0) + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x, [labels_map[k] for k in dense_keys])
        ax.set_ylabel("Vocab-Wide Pearson r (Static vs Live Δlogits)")
        ax.set_title("Full-Vocabulary Agreement (V = 49k–152k)\nLate Direct Readout vs Early Residual Scaffolding")
        ax.set_ylim(0, min(1.25, max(ci[1] for ci in r_late_ci) + 0.25))
        ax.legend(fontsize=8.2, frameon=False, loc="upper center", ncol=2)

        fig.tight_layout(pad=1.2)
        generated.append(_save_fig(fig, "fig2_causal_verification"))

        # ------------------------------------------------------------------
        # Fig 3: Late-Half Surgical Pruning vs L2 Magnitude, Early-Half & Random
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(1, len(dense_keys), figsize=(5.1 * len(dense_keys), 4.9))
        if len(dense_keys) == 1:
            axes = [axes]
        for ax, k in zip(axes, dense_keys):
            pr = data[k]["phase3_pruning"]
            c = pr["curves"]
            sp = [0.0] + [pt["sparsity"] * 100 for pt in c["wemg_late_two_gate"]]
            base_ppl = pr["baseline_ppl"]

            if "wemg_late_sphere_sink_safe" in c:
                ax.plot(sp, [base_ppl] + [pt["ppl"] for pt in c["wemg_late_sphere_sink_safe"]], marker="o", linewidth=2.4, color="#16a34a", label="W-EMG Late Sphere-Safe")
            ax.plot(sp, [base_ppl] + [pt["ppl"] for pt in c["wemg_late_two_gate"]], marker="D", linewidth=1.9, color="#0891b2", label="W-EMG Late Two-Gate")
            if "mag_late_down_l2" in c:
                ax.plot(sp, [base_ppl] + [pt["ppl"] for pt in c["mag_late_down_l2"]], marker="P", linewidth=1.9, linestyle="-.", color="#7c3aed", label="Zero-Data L2 Output Mag.")
            rand_y = [base_ppl] + [pt["ppl"] for pt in c["random_late_mean"]]
            rand_err = [0.0] + [pt.get("ppl_std", 0.0) for pt in c["random_late_mean"]]
            ax.errorbar(sp, rand_y, yerr=rand_err, marker="s", linewidth=1.8, linestyle="--", capsize=3, color="#64748b", label=f"Random Late ({pr.get('random_seeds', 3)} seeds ±1σ)")
            ax.plot(sp, [base_ppl] + [pt["ppl"] for pt in c["wemg_early_scaffolding"]], marker="v", linewidth=1.9, linestyle="-.", color="#ea580c", label="Early-Half Scaffolding")
            ax.plot(sp, [base_ppl] + [pt["ppl"] for pt in c["inverse_late_control"]], marker="^", linewidth=1.7, linestyle=":", color="#dc2626", label="Inverse Late Control")

            ax.set_title(labels_map[k].replace("\n", " "))
            ax.set_xlabel("Half-Block Neurons Pruned (%)")
            ax.set_ylabel("WikiText-2 Perplexity (log, lower = better)")
            ax.set_yscale("log")
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(fontsize=7.0, frameon=False, loc="upper left")

        fig.tight_layout(pad=1.2)
        generated.append(_save_fig(fig, "fig3_surgical_pruning"))

        # ------------------------------------------------------------------
        # Fig 5: SwiGLU Contextual AND-Gate vs GELU+Bias Clinical Death
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
        ax = axes[0]
        death_rates = [data[k]["phase2_reverse_clamp"]["and_gate_analysis"]["true_clinical_death_rate"] * 100 for k in dense_keys]
        unlock_rates = [data[k]["phase2_reverse_clamp"]["and_gate_analysis"]["contextual_and_unlock_rate"] * 100 for k in dense_keys]
        w = 0.34
        bd = ax.bar(x - w / 2, death_rates, width=w, label="True Clinical Death Rate (E2E Fail)", color="#dc2626")
        bu = ax.bar(x + w / 2, unlock_rates, width=w, label="Contextual AND-Gate Unlock Rate", color="#16a34a")
        for b, v in zip(bd, death_rates):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b91c1c")
        for b, v in zip(bu, unlock_rates):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#15803d")
        ax.set_xticks(x, [labels_map[k] for k in dense_keys])
        ax.set_ylabel("Share of Unigram-Silent Pool (%)")
        ax.set_title("True Clinical Death vs Contextual Unlock Rate\n(Smooth-Surrogate E2E Reverse-Clamp)")
        ax.set_ylim(0, 118)
        ax.legend(fontsize=8.3, frameon=False, loc="upper left")

        ax = axes[1]
        w2 = 0.2
        med_std = [data[k]["phase2_reverse_clamp"]["and_gate_analysis"]["unigram_silent_median_act_std"] for k in dense_keys]
        med_single = [data[k]["phase2_reverse_clamp"]["and_gate_analysis"]["unigram_silent_median_single_max"] for k in dense_keys]
        med_ctx = [data[k]["phase2_reverse_clamp"]["and_gate_analysis"]["unigram_silent_median_context_4tok"] for k in dense_keys]
        med_cont = [data[k]["phase2_reverse_clamp"]["and_gate_analysis"]["unigram_silent_median_continuous_clamp"] for k in dense_keys]

        ax.bar(x - 1.5 * w2, med_std, width=w2, label="Std English Probe", color="#94a3b8")
        b_sg = ax.bar(x - 0.5 * w2, med_single, width=w2, label="Single Token (Pos-Matched)", color="#60a5fa")
        b_cx = ax.bar(x + 0.5 * w2, med_ctx, width=w2, label="4-Token Cooperative Context", color="#2563eb")
        b_ct = ax.bar(x + 1.5 * w2, med_cont, width=w2, label="Continuous Reverse-Clamp", color="#16a34a")
        ax.set_yscale("symlog", linthresh=0.15)
        for b, v in zip(b_sg, med_single):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color="#1e40af")
        for b, v in zip(b_cx, med_ctx):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")
        for b, v in zip(b_ct, med_cont):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02 if v < 0.2 else v * 1.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#15803d")
        ax.set_xticks(x, [labels_map[k] for k in dense_keys])
        ax.set_ylabel("Median Peak Firing Amplitude (symlog)")
        ax.set_title("Multi-Token Cooperative Synergy on Unigram-Silent Neurons\n(Position-Matched Single vs 4-Token Context vs Continuous)")
        ax.set_ylim(0, max(max(med_cont), 10.0) * 5.0)
        ax.legend(fontsize=7.8, frameon=False, loc="upper right")

        fig.tight_layout(pad=1.2)
        generated.append(_save_fig(fig, "fig5_swiglu_and_gate_vs_gelu_death", pad_inches=0.12))

    # ------------------------------------------------------------------
    # Fig 4 & Fig 6: OLMoE-1B-7B-0924 (1,024 Experts) Atlas, Routing & Safe Grafting
    # ------------------------------------------------------------------
    if "olmoe" in data:
        ol = data["olmoe"]
        rk = np.array(ol["moe_matrices"]["router_kurtosis"], dtype=np.float32)
        vr = np.array(ol["moe_matrices"]["vocab_topk_rate"], dtype=np.float32)
        ee = np.array(ol["moe_matrices"]["expert_energy"], dtype=np.float32)

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]})
        ax = axes[0]
        im = ax.imshow(np.log1p(np.maximum(rk, 0.0)), aspect="auto", cmap="viridis")
        ax.set_xlabel("Expert Index (0–63 per layer)")
        ax.set_ylabel("Transformer Layer (0–15)")
        ax.set_title("OLMoE-1B-7B-0924: Zero-Inference Router Specialization Atlas\nlog(1 + Vocabulary Kurtosis) across 1,024 Experts")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("log(1 + Router Kurtosis)")

        ax = axes[1]
        rt = ol["phase3_moe_routing"]
        cats = [
            "Specialist\n(W-EMG\nTrigger)",
            "Specialist\n(Random\nTokens)",
            "Uniform\nBaseline\n(8/64)",
            "Dormant\n(Std\nEnglish)",
            "Dormant\n(W-EMG\nTrigger)",
        ]
        vals = [
            rt["mean_specialist_hit_trigger"] * 100,
            rt["mean_specialist_hit_random"] * 100,
            rt["uniform_baseline_top8_rate"] * 100,
            rt["mean_dormant_hit_english"] * 100,
            rt["mean_dormant_hit_trigger"] * 100,
        ]
        cols = ["#16a34a", "#94a3b8", "#cbd5e1", "#f59e0b", "#2563eb"]
        bars = ax.bar(np.arange(len(cats)), vals, color=cols, width=0.56)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(np.arange(len(cats)), cats, fontsize=8)
        ax.set_ylabel("Live Top-8 Router Selection Rate (%)")
        ax.set_title("Live Forward-Pass MoE Routing Verification\n(OLMoE-1B-7B-0924)")
        ax.set_ylim(0, max(vals) * 1.22 + 5)

        fig.tight_layout(pad=1.2)
        generated.append(_save_fig(fig, "fig4_olmoe_expert_atlas"))

        if "phase3_moe_grafting" in ol:
            gr = ol["phase3_moe_grafting"]
            gc_curves = gr["curves"]
            rpc = gr.get("router_pruned_curves", {})
            ncols = 3 if rpc else 2
            fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 5.1))

            ax = axes[0]
            xs = [0] + gr["expert_counts"]
            bp = gr["baseline_ppl"]
            ax.plot(xs, [bp] + [pt["ppl"] for pt in gc_curves["wemg_dark_purple_rooms"]], marker="o", linewidth=2.4, color="#16a34a", label="W-EMG Safe Rooms (L3–L15)")
            if "aimer_2026_all_layers" in gc_curves:
                ax.plot(xs, [bp] + [pt["ppl"] for pt in gc_curves["aimer_2026_all_layers"]], marker="D", linewidth=1.8, linestyle="-.", color="#7c3aed", label="AIMER (2026, All L0–L15)")
            if "frobenius_only_3_15" in gc_curves:
                ax.plot(xs, [bp] + [pt["ppl"] for pt in gc_curves["frobenius_only_3_15"]], marker="P", linewidth=1.7, linestyle=":", color="#0891b2", label="Frobenius Energy Only (L3–L15)")
            ry = [bp] + [pt["ppl"] for pt in gc_curves["random_layers_3_15"]]
            rerr = [0.0] + [pt.get("ppl_std", 0.0) for pt in gc_curves["random_layers_3_15"]]
            n_seeds = gr.get("random_seeds", 3)
            ax.errorbar(xs, ry, yerr=rerr, marker="s", linewidth=1.8, linestyle="--", capsize=3, color="#64748b", label=f"Random (L3–L15, {n_seeds} seeds ±1σ)")
            ax.plot(xs, [bp] + [pt["ppl"] for pt in gc_curves["wemg_high_impact_3_15"]], marker="^", linewidth=1.8, linestyle=":", color="#dc2626", label="High-Impact (L3–L15)")
            ax.plot(xs, [bp] + [pt["ppl"] for pt in gc_curves["wemg_layer0_2_specialists"]], marker="v", linewidth=1.8, linestyle="-.", color="#ea580c", label="Early Specialists (L0–L2)")
            ax.set_xlabel("Wiped Experts (out of 1,024)")
            ax.set_ylabel("WikiText-2 Perplexity (lower = safer)")
            ax.set_title("Pre-Graft Expert Zeroing (Modular Safe-Room Readiness)\nW-EMG vs AIMER (2026) & Controls")
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(fontsize=7.4, frameon=False, loc="upper left")

            if rpc:
                ax = axes[1]
                ax.plot(xs, [bp] + [pt["ppl"] for pt in rpc["wemg_dark_purple_rooms"]], marker="o", linewidth=2.4, color="#16a34a", label="W-EMG Safe Rooms (L3–L15)")
                ax.plot(xs, [bp] + [pt["ppl"] for pt in rpc["aimer_2026_all_layers"]], marker="D", linewidth=1.9, linestyle="-.", color="#7c3aed", label="AIMER (2026, All L0–L15)")
                ax.plot(xs, [bp] + [pt["ppl"] for pt in rpc["aimer_2026_layers_3_15"]], marker="d", linewidth=1.7, linestyle=":", color="#a855f7", label="AIMER (2026, L3–L15)")
                ax.plot(xs, [bp] + [pt["ppl"] for pt in rpc["frobenius_only_3_15"]], marker="P", linewidth=1.8, linestyle=":", color="#0891b2", label="Frobenius Only (L3–L15)")
                ry2 = [bp] + [pt["ppl"] for pt in rpc["random_layers_3_15"]]
                rerr2 = [0.0] + [pt.get("ppl_std", 0.0) for pt in rpc["random_layers_3_15"]]
                ax.errorbar(xs, ry2, yerr=rerr2, marker="s", linewidth=1.8, linestyle="--", capsize=3, color="#64748b", label=f"Random (L3–L15, {n_seeds} seeds ±1σ)")
                ax.set_xlabel("Router-Masked Experts (out of 1,024)")
                ax.set_ylabel("WikiText-2 Perplexity (lower = better)")
                ax.set_title("True Router-Masked Expert Pruning\n(Zero-Data W-EMG vs AIMER 2026)")
                ax.grid(alpha=0.25, linestyle="--")
                ax.legend(fontsize=7.4, frameon=False, loc="upper left")

            ax = axes[-1]
            vr_sub = (vr[3:] * 100.0).ravel()
            rk_sub = rk[3:].ravel()
            ee_sub = ee[3:].ravel()
            sc = ax.scatter(vr_sub, rk_sub, c=ee_sub, cmap="plasma", s=18, alpha=0.72, edgecolors="none")
            cbar2 = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar2.set_label("Expert Frobenius Energy")

            top16 = gr["top_16_safe_grafting_rooms"]
            tx = [r["vocab_top8_rate"] * 100.0 for r in top16]
            ty = [r["router_kurtosis"] for r in top16]
            ax.scatter(tx, ty, marker="*", s=135, color="#16a34a", edgecolors="#052e16", linewidths=0.7, zorder=5, label="Top-16 Safe Grafting Rooms")
            offsets = [(14, -20), (-22, -26), (26, -14), (-38, -16)]
            for r, off in zip(top16[:4], offsets):
                ax.annotate(
                    f"L{r['layer']}E{r['expert']}",
                    (r["vocab_top8_rate"] * 100.0, r["router_kurtosis"]),
                    textcoords="offset points",
                    xytext=off,
                    fontsize=7.5,
                    fontweight="bold",
                    color="#14532d",
                    arrowprops={"arrowstyle": "-", "color": "#15803d", "lw": 0.7},
                )
            ax.set_ylim(min(rk_sub.min(), -0.65) - 0.15, rk_sub.max() + 0.35)

            ax.set_xlabel("Zero-Inference Vocab Top-8 Routing Rate (%)")
            ax.set_ylabel("Router Vocabulary Kurtosis")
            ax.set_title("OLMoE Layers 3–15 Expert Space (832 Experts)\nHighlighting Top-16 Safe Grafting Rooms")
            ax.legend(fontsize=8.2, frameon=False, loc="upper right")

            fig.tight_layout(pad=1.2)
            generated.append(_save_fig(fig, "fig6_olmoe_safe_grafting_ablation"))

    return generated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--pdf-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = plot_all(args.results_dir, args.fig_dir, pdf_dir=args.pdf_dir)
    for p in paths:
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
