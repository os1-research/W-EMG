"""Generate purely ASCII LaTeX tables for W-EMG v4 directly from verified JSON results."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_TEX = ROOT / "paper" / "tables_generated.tex"


def _geomean(p: dict[str, float]) -> float:
    return math.exp((math.log(p["wikitext2"]) + math.log(p["code_python"]) + math.log(p["math_gsm8k"])) / 3.0)


def _fmt_sci(p: float) -> str:
    if p >= 1e-2:
        return f"{p:.3f}"
    exp = int(math.floor(math.log10(max(p, 1e-300))))
    mant = p / (10.0**exp)
    return f"{mant:.2f}\\times 10^{{{exp}}}"


def build_table_tomography(olmoe: dict, granite: dict) -> str:
    lines = [
        r"\newcommand{\wemgTableTomography}{%",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{4-Way Zero-Inference Router Tomography across all layers ($n=128$ unselected experts per model, Top-8 routing, 12-token probes). $p$-values report paired two-sided Wilcoxon signed-rank tests against \texttt{W-EMG RMSNorm}. On untied \texttt{OLMoE} ($W_E \neq W_U$), norm-conditioned \texttt{W-EMG} outperforms raw embeddings and \texttt{ExpertLens} $W_U$; on tied \texttt{Granite} ($W_E = W_U$), normalization conditioning shows no statistically significant difference from raw embeddings ($p=0.235$ float-rate; $p=0.256$ tie-preserving integer counts; table reports the archived float-rate field).}",
        r"\label{tab:tomography}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Model ($W_E$ / $W_U$ Coupling) & Method & Mean Top-8 Hit & 95\% Bootstrap CI & Median & Paired $p$ vs.\ \texttt{W-EMG} \\",
        r"\midrule",
    ]
    rows_meta = [
        ("wemg_rmsnorm", r"\textbf{\texttt{W-EMG RMSNorm}}"),
        ("gain_only", r"Gain-Only ($\gamma_l W_E$)"),
        ("raw_we", r"Raw Embeddings ($W_E$)"),
        ("expertlens_wu", r"\texttt{ExpertLens} ($W_U$)"),
        ("random_ctrl", r"Random Vocabulary Control"),
    ]
    model_specs = [
        (r"\texttt{OLMoE-1B-7B} (Untied)", olmoe["tomography_4way"]),
        (r"\texttt{Granite-3.1-3B} (Tied)", granite["tomography_4way"]),
    ]
    for m_idx, (m_label, t) in enumerate(model_specs):
        for r_idx, (k, nice_name) in enumerate(rows_meta):
            st = t["methods"][k]
            ci = st["ci95"]
            mean_s = f"{st['mean']:.4f}"
            if k == "wemg_rmsnorm" and m_idx == 0:
                mean_s = rf"\textbf{{{mean_s}}}"
            if k == "wemg_rmsnorm":
                p_str = "---"
            else:
                p_val = t["paired_wilcoxon_vs_wemg"][k]["two_sided_p"]
                p_str = f"${_fmt_sci(p_val)}$"
            prefix = rf"\multirow{{5}}{{*}}{{{m_label}}}" if r_idx == 0 else ""
            lines.append(
                f"{prefix} & {nice_name} & {mean_s} & $[{ci[0]:.4f}, {ci[1]:.4f}]$ & {st['median']:.4f} & {p_str} \\\\"
            )
        if m_idx == 0:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}%",
            "}",
        ]
    )
    return "\n".join(lines)


def build_table_main_pruning(olmoe: dict, granite: dict) -> str:
    lines = [
        r"\newcommand{\wemgTableMainPruning}{%",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Multi-domain perplexity ($\downarrow$) across \texttt{WikiText-2} ($16,352$ tok), OOD Python Code (\texttt{MBPP}, $8,176$ tok), OOD Math (\texttt{GSM8K}, $8,176$ tok), and their Cross-Domain Geometric Mean (\texttt{GeoMean}). Uniform per-layer quotas with native router masking. Best \emph{zero-external-data} GeoMean across all $12$ evaluated methods per sparsity is in \textbf{bold}; overall best GeoMean across all $12$ methods (including external-data \texttt{REAP-WT2}) is \underline{underlined} (at $12.5\%$ \texttt{OLMoE}, omitted zero-forward \texttt{Own-Cone-SFE} achieves the overall lowest GeoMean of $5.976$; see Appendix Table~\ref{tab:full_ablation}).}",
        r"\label{tab:main_pruning}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"& & \multicolumn{4}{c}{\texttt{OLMoE-1B-7B} ($\mathrm{norm\_topk}=\mathrm{False}$)} & \multicolumn{4}{c}{\texttt{Granite-3.1-3B} ($\mathrm{norm\_topk}=\mathrm{True}$)} \\",
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
        r"Sparsity & Method (Data Regime) & WT2 & Code & Math & GeoMean & WT2 & Code & Math & GeoMean \\",
        r"\midrule",
    ]
    bo = olmoe["v4_benchmark"]
    bg = granite["v4_benchmark"]
    o_base = bo["baseline_ppl"]
    g_base = bg["baseline_ppl"]
    lines.append(
        rf"0\% & Unpruned Baseline & {o_base['wikitext2']:.3f} & {o_base['code_python']:.3f} & {o_base['math_gsm8k']:.3f} & {_geomean(o_base):.3f} & {g_base['wikitext2']:.3f} & {g_base['code_python']:.3f} & {g_base['math_gsm8k']:.3f} & {_geomean(g_base):.3f} \\"
    )
    lines.append(r"\midrule")

    method_list = [
        ("reap_wikitext_cal_mask", r"\texttt{REAP-WT2} (Ext.\ Cal.)", False),
        ("aimer_corrected_mask", r"\texttt{AIMER (2026)} (0-Fwd)", True),
        ("frobenius_mask", r"Frobenius Norm (0-Fwd)", True),
        ("wemg_analytic_sfe_mask", r"\texttt{Analytic-SFE} (0-Fwd, Ours)", True),
        ("wemg_vocab_cone_mask", r"\texttt{Vocab-Cone} (0-Fwd, Ours)", True),
        ("random_10seeds_mask", r"Random (10 seeds Mean)", True),
        ("wemg_self_prior_reap_mask", r"\texttt{Self-Prior REAP} (1k, 0-Ext, Ours)", True),
        ("wemg_self_prior_mask", r"\textbf{\texttt{Self-Prior Mask}} (1k, 0-Ext, Ours)", True),
    ]

    for sp_idx, sp in enumerate(bo["sparsity_pcts"]):
        # Compute best zero-ext and best overall GeoMean across ALL 12 evaluated methods
        o_gms_all = {k: _geomean(bo["methods"][k][sp_idx]["ppl"]) for k in bo["methods"]}
        g_gms_all = {k: _geomean(bg["methods"][k][sp_idx]["ppl"]) for k in bg["methods"]}
        o_best_all = min(o_gms_all.values())
        g_best_all = min(g_gms_all.values())
        o_best_zext = min(v for k, v in o_gms_all.items() if k != "reap_wikitext_cal_mask")
        g_best_zext = min(v for k, v in g_gms_all.items() if k != "reap_wikitext_cal_mask")

        sp_lbl = f"{sp*100:.1f}\\%"
        for r_idx, (mkey, mname, is_zext) in enumerate(method_list):
            po = bo["methods"][mkey][sp_idx]["ppl"]
            pg = bg["methods"][mkey][sp_idx]["ppl"]
            gmo, gmg = o_gms_all[mkey], g_gms_all[mkey]

            def _fmt_gm(val: float, best_z: float, best_a: float, zext: bool) -> str:
                s = f"{val:.3f}"
                if zext and abs(val - best_z) < 1e-6:
                    s = rf"\textbf{{{s}}}"
                if abs(val - best_a) < 1e-6:
                    s = rf"\underline{{{s}}}"
                return s

            pref = rf"\multirow{{8}}{{*}}{{{sp_lbl}}}" if r_idx == 0 else ""
            lines.append(
                f"{pref} & {mname} & "
                f"{po['wikitext2']:.3f} & {po['code_python']:.3f} & {po['math_gsm8k']:.3f} & {_fmt_gm(gmo, o_best_zext, o_best_all, is_zext)} & "
                f"{pg['wikitext2']:.3f} & {pg['code_python']:.3f} & {pg['math_gsm8k']:.3f} & {_fmt_gm(gmg, g_best_zext, g_best_all, is_zext)} \\\\"
            )
        if sp_idx < len(bo["sparsity_pcts"]) - 1:
            lines.append(r"\midrule")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}%",
            "}",
        ]
    )
    return "\n".join(lines)


def build_table_loo(olmoe: dict, granite: dict) -> str:
    sp_within = granite["loo_loss_audit"]["overall"]["mean_within_layer_spearman_self_prior_reap"]
    an_within = granite["loo_loss_audit"]["overall"]["mean_within_layer_spearman_analytic_sfe"]
    an_pool = granite["loo_loss_audit"]["overall"]["pooled_spearman_analytic_sfe"]
    lines = [
        r"\newcommand{\wemgTableLooAudit}{%",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Single-expert Leave-One-Out (LOO) $\Delta\mathrm{{NLL}}$ correlation audit ($2,044$ \texttt{{WikiText-2}} tokens across early, middle, and late layers). Pooling across layers creates Simpson's-paradox inflation (e.g.\ \texttt{{Granite}} \texttt{{Analytic-SFE}} ${an_pool:+.3f}$ pooled vs.\ ${an_within:+.3f}$ within-layer) because layer mean $\Delta\mathrm{{NLL}}$ increases $20\times$ from Layer 1 ($+0.00028$) to Layer 30 ($+0.00550$). \texttt{{Self-Prior REAP}} retains positive within-layer correlation across all three \texttt{{Granite}} depths ($\bar{{\rho}}={sp_within:+.3f}$).}}",
        r"\label{tab:loo}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Model & Criterion & Early $\rho$ & Mid $\rho$ & Late $\rho$ & Mean Within-Layer $\bar{\rho}$ & Pooled $\rho_{\mathrm{pool}}$ \\",
        r"\midrule",
    ]
    criteria = [
        ("self_prior_reap", r"\texttt{Self-Prior REAP}"),
        ("analytic_sfe", r"\texttt{Analytic-SFE}"),
        ("own_cone_sfe", r"\texttt{Own-Cone-SFE}"),
        ("cone_vocab_embed", r"\texttt{Vocab-Embed Gram}"),
        ("frobenius", r"Frobenius Norm"),
        ("aimer_prune_inv", r"\texttt{-AIMER (2026)}"),
    ]
    for m_idx, (m_label, data) in enumerate([(r"\texttt{OLMoE} (L1/8/14)", olmoe), (r"\texttt{Granite} (L1/16/30)", granite)]):
        loo = data["loo_loss_audit"]
        rows = loo["per_layer"]
        ov = loo["overall"]
        for r_idx, (sk, sname) in enumerate(criteria):
            prefix = rf"\multirow{{6}}{{*}}{{{m_label}}}" if r_idx == 0 else ""
            vals = [rows[j][f"spearman_{sk}"] for j in range(3)]
            mw = ov[f"mean_within_layer_spearman_{sk}"]
            pl = ov[f"pooled_spearman_{sk}"]
            lines.append(
                f"{prefix} & {sname} & {vals[0]:+.3f} & {vals[1]:+.3f} & {vals[2]:+.3f} & {mw:+.3f} & {pl:+.3f} \\\\"
            )
        if m_idx == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}%", "}"])
    return "\n".join(lines)


def build_table_dense(v3: dict) -> str:
    m = v3["models"]
    lines = [
        r"\newcommand{\wemgTableDenseSummary}{%",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dense weight-space diagnostics summary across three dense architectures (\texttt{Qwen2.5-1.5B}, \texttt{SmolLM2-1.7B}, \texttt{Pythia-1B}). Static scans cover $578{,}560$ neurons ($250{,}880 + 196{,}608 + 131{,}072$). Among $72$ selected low-energy candidates ($24$ per model, including lowest-$60$ per-layer fallback draws in layers where zero units met the $<15\%$ layer-median screen---layers $\{7, 14, 21\}$ on \texttt{Qwen2.5} and $\{1, 6, 12, 18\}$ on \texttt{SmolLM2}, vs.\ $0$ fallback layers on \texttt{Pythia}), $70/72$ reached the activation threshold on at least one of two paired optimization trajectories (continuous soft embedding or Straight-Through \texttt{PEZ}, evaluated via their maximum) and $0/72$ met the joint clinical-death rule. Discrete token wake-up evaluates $20$ candidates per model; archived \texttt{v3} JSONs store one-sided Wilcoxon summaries ($H_1$: wake-up $>$ baseline; doubling yields symmetric $2p_{\mathrm{one}}$ for the observed direction), alongside late-vs-early depth duality ($r=0.860$--$0.988$ vs.\ $0.191$--$0.318$) and zero static sink detection prior to runtime micro-pass ($N_{\mathrm{sink}}^{\mathrm{static}}=0$).}",
        r"\label{tab:dense}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model (Norm / Act.) & Neurons & Scan (s) & Sinks (Static / Live) & Joint Death / Opt.\ Unlock & Wakeup Ratio ($p_{\mathrm{one}}$) & Late $r$ [95\% CI] & Early $r$ \\",
        r"\midrule",
    ]
    specs = [
        ("qwen2.5", r"\texttt{Qwen2.5-1.5B} (\texttt{SwiGLU})"),
        ("smollm2", r"\texttt{SmolLM2-1.7B} (\texttt{SwiGLU})"),
        ("pythia", r"\texttt{Pythia-1B} (\texttt{GELU+Bias})"),
    ]
    for k, label in specs:
        d = m[k]
        sk = d["structural_sinks"]
        ag = d["phase2_and_gate"]
        wk = d["phase2_wakeup"]
        lt = d["phase3_causal_late"]
        er = d["phase3_causal_early"]
        ci = lt["mean_vocab_pearson_r_ci95"]
        lines.append(
            f"{label} & {d['total_neurons']:,} & {d['phase1_scan_seconds']:.2f} & "
            f"{sk['static_sink_count']} / {sk['live_sink_count']} & "
            f"{ag['true_clinical_death_rate']*100:.1f}\\% / {ag['contextual_and_unlock_rate']*100:.1f}\\% & "
            f"{wk['dormant_median_wakeup_ratio']:.2f}$\\times$ (${_fmt_sci(wk['wilcoxon_p_wakeup_vs_std'])}$) & "
            f"{lt['mean_vocab_pearson_r']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] & {er['mean_vocab_pearson_r']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}%", "}"])
    return "\n".join(lines)


def build_table_appendix_ablation(olmoe: dict, granite: dict, granite_iso: dict) -> str:
    lines = [
        r"\newcommand{\wemgTableFullAblation}{%",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Complete Appendix Comparison: All 12 evaluated MoE pruning configurations across \texttt{OLMoE-1B-7B} and \texttt{Granite-3.1-3B}, plus \texttt{Granite} isotropic-sphere closed-form Schur absorption negative ablation (bottom; higher PPL vs.\ unabsorbed \texttt{Cone-Mask} at every sparsity).}",
        r"\label{tab:full_ablation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & \texttt{OLMoE} 12.5\% & \texttt{OLMoE} 25\% & \texttt{OLMoE} 37.5\% & \texttt{Gran.} 12.5\% & \texttt{Gran.} 25\% & \texttt{Gran.} 37.5\% \\",
        r"\midrule",
    ]
    bo = olmoe["v4_benchmark"]["methods"]
    bg = granite["v4_benchmark"]["methods"]
    all_specs = [
        ("reap_wikitext_cal_mask", r"\texttt{REAP-WT2} (Ext.\ Cal.)"),
        ("aimer_corrected_mask", r"\texttt{AIMER (2026)} (0-Fwd)"),
        ("frobenius_mask", r"Frobenius Norm (0-Fwd)"),
        ("wemg_analytic_sfe_mask", r"\texttt{Analytic-SFE} (0-Fwd)"),
        ("wemg_uncond_sfe_mask", r"\texttt{Uncond-SFE} (0-Fwd)"),
        ("wemg_uncond_gram_mask", r"\texttt{Uncond-Gram} (0-Fwd)"),
        ("wemg_own_cone_sfe_mask", r"\texttt{Own-Cone-SFE} (0-Fwd)"),
        ("wemg_vocab_cone_mask", r"\texttt{Vocab-Cone} (0-Fwd)"),
        ("random_10seeds_mask", r"Random (10-seed Mean)"),
        ("wemg_self_prior_reap_mask", r"\texttt{Self-Prior REAP} (1k, 0-Ext)"),
        ("wemg_self_prior_reap_full_mask", r"\texttt{Self-Prior REAP} (4k, 0-Ext)"),
        ("wemg_self_prior_mask", r"\textbf{\texttt{Self-Prior Mask}} (1k, 0-Ext)"),
    ]
    for mk, label in all_specs:
        og = [_geomean(bo[mk][i]["ppl"]) for i in range(3)]
        gg = [_geomean(bg[mk][i]["ppl"]) for i in range(3)]
        lines.append(
            f"{label} & {og[0]:.3f} & {og[1]:.3f} & {og[2]:.3f} & {gg[0]:.3f} & {gg[1]:.3f} & {gg[2]:.3f} \\\\"
        )

    # Negative ablation from Run 1 Granite (iso_sphere Cone-Mask vs Cone-Mask + Schur)
    bi = granite_iso["v4_benchmark"]["methods"]
    lines.append(r"\midrule")
    for mk, label in [
        ("cone_mask", r"\texttt{Granite Iso-Cone Mask} (Neg.)"),
        ("cone_mask_schur", r"\texttt{Granite Iso-Cone+Schur} (Neg.)"),
    ]:
        gg = [_geomean(bi[mk][i]["ppl"]) for i in range(3)]
        lines.append(f"{label} & --- & --- & --- & {gg[0]:.3f} & {gg[1]:.3f} & {gg[2]:.3f} \\\\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}%", "}"])
    return "\n".join(lines)


def main() -> None:
    olmoe = json.loads((RESULTS / "v4_olmoe.json").read_text(encoding="utf-8"))
    granite = json.loads((RESULTS / "v4_granite.json").read_text(encoding="utf-8"))
    granite_iso = json.loads((RESULTS / "v4_granite_run1_iso.json").read_text(encoding="utf-8"))
    v3 = json.loads((RESULTS / "wemg_v3_summary.json").read_text(encoding="utf-8"))

    blocks = [
        "% Auto-generated by paper/build_tables.py -- DO NOT EDIT BY HAND",
        build_table_tomography(olmoe, granite),
        "",
        build_table_main_pruning(olmoe, granite),
        "",
        build_table_loo(olmoe, granite),
        "",
        build_table_dense(v3),
        "",
        build_table_appendix_ablation(olmoe, granite, granite_iso),
        "",
    ]
    text = "\n".join(blocks)
    non_ascii = [c for c in text if ord(c) >= 128]
    assert not non_ascii, f"Non-ASCII detected: {non_ascii[:10]}"
    OUT_TEX.write_text(text, encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(text):,} bytes, strictly ASCII).")


if __name__ == "__main__":
    main()
