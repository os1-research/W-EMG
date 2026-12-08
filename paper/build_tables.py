"""Programmatic LaTeX table generator and byte-BPE/Unicode sanitizer for W-EMG."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_TEX = Path(__file__).resolve().parent / "tables_generated.tex"


CUSTOM_GLOSSES: dict[str, str] = {
    "安排": r"\textit{anpai} \texttt{[CJK: arrange]}",
    "商量": r"\textit{shangliang} \texttt{[CJK: consult]}",
    "再到": r"\textit{zaidao} \texttt{[CJK: then-to]}",
    "到": r"\textit{dao} \texttt{[CJK: to]}",
    "到这里": r"\textit{dao zheli} \texttt{[CJK: to-here]}",
    " đến": r"\textvisiblespace\textit{den} \texttt{[VN: arrive]}",
    "出": r"\textit{chu} \texttt{[CJK: emit]}",
    "出す": r"\textit{dasu} \texttt{[JP: emit]}",
    "出した": r"\textit{dashita} \texttt{[JP: emitted]}",
    "出して": r"\textit{dashite} \texttt{[JP: emitting]}",
    "ер": r"\texttt{Cyr:er}",
    "он": r"\texttt{Cyr:on}",
    "ón": r"\texttt{\'on}",
    " mé": r"\textvisiblespace\texttt{m\'e}",
    " après": r"\textvisiblespace\texttt{apr\`es}",
    "。\n": r"\texttt{[U+3002]\textbackslash n}",
    "。\n": r"\texttt{[CJK-dot]\textbackslash n}",
}


def inspect_byte_bpe_fragments() -> dict[str, dict[str, int]]:
    """Inspect CPU-only tokenizers to count isolated partial UTF-8 byte-BPE tokens."""
    model_map = {
        "qwen2.5": "Qwen/Qwen2.5-1.5B",
        "smollm2": "HuggingFaceTB/SmolLM2-1.7B",
        "pythia": "EleutherAI/pythia-1b",
        "olmoe": "allenai/OLMoE-1B-7B-0924",
    }
    stats: dict[str, dict[str, int]] = {}
    for key, model_id in model_map.items():
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        vocab_size = len(tok)
        ids = [[i] for i in range(vocab_size)]
        decoded = tok.batch_decode(ids, skip_special_tokens=False)
        frag_count = sum(1 for s in decoded if "\ufffd" in s)
        stats[key] = {"vocab_size": vocab_size, "partial_utf8_tokens": frag_count}
    return stats


def _escape_latex_ascii(text: str) -> str:
    escape_map = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "%": r"\%",
        "_": r"\_",
        "^": r"\^{}",
        "~": r"\~{}",
    }
    return "".join(escape_map.get(ch, ch) for ch in text)


def sanitize_token(tok: str) -> str:
    """Convert any BPE decoded token (including \\ufffd, CJK, Cyrillic, accents) to pure ASCII pdflatex."""
    if "\ufffd" in tok:
        prefix = r"\textvisiblespace" if tok.startswith(" ") else ""
        return rf"\texttt{{{prefix}<UTF8-frag>}}"

    cleaned = tok.replace("\r", r"\r")
    if cleaned in CUSTOM_GLOSSES:
        return CUSTOM_GLOSSES[cleaned]

    # Check exact character substitutions for special cases before generic ASCII/Unicode pass
    if "。" in cleaned:
        suffix = r"\textbackslash n" if ("\n" in cleaned or "\\n" in cleaned) else ""
        return rf"\texttt{{[U+3002]{suffix}}}"

    # Pure printable ASCII fast-path
    if all(32 <= ord(c) < 127 for c in cleaned):
        if cleaned.startswith(" "):
            rest = _escape_latex_ascii(cleaned[1:])
            return rf"\texttt{{\textvisiblespace {rest}}}" if rest else r"\texttt{\textvisiblespace}"
        return rf"\texttt{{{_escape_latex_ascii(cleaned)}}}"

    # Fallback for any residual non-ASCII / control character
    parts: list[str] = []
    for ch in cleaned:
        code = ord(ch)
        if code == 10:
            parts.append(r"\textbackslash n")
        elif 32 <= code < 127:
            parts.append(_escape_latex_ascii(ch))
        else:
            parts.append(f"<U+{code:04X}>")
    return rf"\texttt{{{''.join(parts)}}}"


def sanitize_token_list(tokens: list[str], max_items: int = 6) -> str:
    """Sanitize a token list and collapse repeated UTF8 fragments into multiplicity notation."""
    out: list[str] = []
    utf8_count = 0
    for tok in tokens:
        if "\ufffd" in tok:
            utf8_count += 1
        else:
            out.append(sanitize_token(tok))
    rendered: list[str] = []
    if utf8_count > 0:
        if utf8_count == 1:
            rendered.append(r"\texttt{<UTF8-frag>}")
        else:
            rendered.append(rf"\texttt{{<UTF8-frag>}}$\times${utf8_count}")
    rendered.extend(out)
    return ", ".join(rendered[:max_items])


def fmt_p(p: float) -> str:
    if p < 1e-3:
        exp = int(f"{p:.2e}".split("e")[1])
        mant = float(f"{p:.2e}".split("e")[0])
        return rf"${mant:.2f}\times 10^{{{exp}}}$"
    return f"${p:.3f}$"


def fmt_pct(x: float, decimals: int = 1) -> str:
    return rf"{x * 100:.{decimals}f}\%"


def build_table1(summary: dict[str, Any]) -> str:
    m = summary["models"]
    lines = [
        r"\newcommand{\wemgTableOne}{%",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Master cross-family diagnostic and causal validation summary across four open-weight architectures (\texttt{Qwen2.5-1.5B}, \texttt{SmolLM2-1.7B}, \texttt{Pythia-1B}, and \texttt{OLMoE-1B-7B-0924}). All zero-inference scans run without a single forward pass (dense models on a single NVIDIA Tesla T4 GPU; \texttt{OLMoE-1B-7B-0924} on a single NVIDIA L4 GPU). Structural sinks yield $N_{\text{sink}}^{\text{static}} = 0$ and are isolated cleanly via a $<2\,\text{s}$ $48$-sentence micro-pass; causal validation spans the entire vocabulary ($V \in [49\text{k}, 152\text{k}]$) with 95\% bootstrap CIs.}",
        r"\label{tab:master_cross_family}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Metric / Diagnostic Pillar} & \textbf{Qwen2.5-1.5B} & \textbf{SmolLM2-1.7B} & \textbf{Pythia-1B} & \textbf{OLMoE-1B-7B} \\",
        r"\midrule",
    ]
    rows = [
        ("MLP Architecture / Norm", r"SwiGLU / \texttt{Qwen2RMS}", r"SwiGLU / \texttt{LlamaRMS}", r"GELU+Bias / \texttt{LN}", r"64-Exp MoE / \texttt{OlmoeRMS}"),
        ("Zero-Centered RMSNorm ($1{+}w$)", "No (Raw $w$)", "No (Raw $w$)", "N/A (LayerNorm)", "No (Raw $w$)"),
        (
            "Scanned Units / Vocab $V$",
            f"{m['qwen2.5']['total_neurons']:,} / 151,936",
            f"{m['smollm2']['total_neurons']:,} / 49,152",
            f"{m['pythia']['total_neurons']:,} / 50,304",
            f"{m['olmoe']['phase1_moe_atlas']['total_experts']:,} exp / 50,304",
        ),
        (
            r"Phase 1 Scan Time ($0$ Fwd)",
            f"{m['qwen2.5']['phase1_scan_seconds']:.2f}\\,s ({m['qwen2.5']['phase1_neurons_per_second']:,.0f}/s)",
            f"{m['smollm2']['phase1_scan_seconds']:.2f}\\,s ({m['smollm2']['phase1_neurons_per_second']:,.0f}/s)",
            f"{m['pythia']['phase1_scan_seconds']:.2f}\\,s ({m['pythia']['phase1_neurons_per_second']:,.0f}/s)",
            f"{m['olmoe']['phase1_moe_atlas']['scan_seconds']:.2f}\\,s (Atlas)",
        ),
        (
            r"Structural Sinks (Static / Live)",
            f"{m['qwen2.5']['structural_sinks']['static_sink_count']} / {m['qwen2.5']['structural_sinks']['live_sink_count']}",
            f"{m['smollm2']['structural_sinks']['static_sink_count']} / {m['smollm2']['structural_sinks']['live_sink_count']}",
            f"{m['pythia']['structural_sinks']['static_sink_count']} / {m['pythia']['structural_sinks']['live_sink_count']}",
            f"0 / {m['olmoe']['phase1_moe_atlas']['total_structural_sink_neurons']}",
        ),
        (
            "True Clinical Death Rate (E2E)",
            fmt_pct(m["qwen2.5"]["phase2_and_gate"]["true_clinical_death_rate"]),
            fmt_pct(m["smollm2"]["phase2_and_gate"]["true_clinical_death_rate"]),
            fmt_pct(m["pythia"]["phase2_and_gate"]["true_clinical_death_rate"]),
            "---",
        ),
        (
            "Contextual AND-Gate Unlock Rate",
            fmt_pct(m["qwen2.5"]["phase2_and_gate"]["contextual_and_unlock_rate"]),
            fmt_pct(m["smollm2"]["phase2_and_gate"]["contextual_and_unlock_rate"]),
            fmt_pct(m["pythia"]["phase2_and_gate"]["contextual_and_unlock_rate"]),
            "---",
        ),
        (
            "Dormant Wake-Up Win / Gain",
            f"{fmt_pct(m['qwen2.5']['phase2_wakeup']['dormant_wakeup_win_rate'], 1)} ({m['qwen2.5']['phase2_wakeup']['dormant_median_wakeup_ratio']:.2f}$\\times$)",
            f"{fmt_pct(m['smollm2']['phase2_wakeup']['dormant_wakeup_win_rate'], 1)} ({m['smollm2']['phase2_wakeup']['dormant_median_wakeup_ratio']:.2f}$\\times$)",
            f"{fmt_pct(m['pythia']['phase2_wakeup']['dormant_wakeup_win_rate'], 1)} ({m['pythia']['phase2_wakeup']['dormant_median_wakeup_ratio']:.2f}$\\times$)",
            f"Top-8: {fmt_pct(m['olmoe']['phase3_moe_routing']['mean_specialist_hit_trigger'], 1)} vs {fmt_pct(m['olmoe']['phase3_moe_routing']['mean_specialist_hit_random'], 1)}",
        ),
        (
            "Dormant Wake-Up $p$ (vs Std / Rand)",
            f"{fmt_p(m['qwen2.5']['phase2_wakeup']['wilcoxon_p_wakeup_vs_std'])} / {fmt_p(m['qwen2.5']['phase2_wakeup']['wilcoxon_p_wakeup_vs_rand'])}",
            f"{fmt_p(m['smollm2']['phase2_wakeup']['wilcoxon_p_wakeup_vs_std'])} / {fmt_p(m['smollm2']['phase2_wakeup']['wilcoxon_p_wakeup_vs_rand'])}",
            f"{fmt_p(m['pythia']['phase2_wakeup']['wilcoxon_p_wakeup_vs_std'])} / {fmt_p(m['pythia']['phase2_wakeup']['wilcoxon_p_wakeup_vs_rand'])}",
            f"Dormant: {fmt_pct(m['olmoe']['phase3_moe_routing']['mean_dormant_hit_english'], 1)}$\\to${fmt_pct(m['olmoe']['phase3_moe_routing']['mean_dormant_hit_trigger'], 1)}",
        ),
        (
            "Pos-Matched Synergy ($p$-value)",
            f"{m['qwen2.5']['phase2_and_gate']['unigram_silent_median_synergy']:.2f}$\\times$ ({fmt_p(m['qwen2.5']['phase2_and_gate']['wilcoxon_p_4tok_vs_pos_matched_single'])})",
            f"{m['smollm2']['phase2_and_gate']['unigram_silent_median_synergy']:.2f}$\\times$ ({fmt_p(m['smollm2']['phase2_and_gate']['wilcoxon_p_4tok_vs_pos_matched_single'])})",
            f"{m['pythia']['phase2_and_gate']['unigram_silent_median_synergy']:.2f}$\\times$ ({fmt_p(m['pythia']['phase2_and_gate']['wilcoxon_p_4tok_vs_pos_matched_single'])})",
            "---",
        ),
        (
            "Causal Late Pearson $r$ [95\\% CI]",
            f"\\textbf{{{m['qwen2.5']['phase3_causal_late']['mean_vocab_pearson_r']:.3f}}} [{m['qwen2.5']['phase3_causal_late']['mean_vocab_pearson_r_ci95'][0]:.3f}, {m['qwen2.5']['phase3_causal_late']['mean_vocab_pearson_r_ci95'][1]:.3f}]",
            f"\\textbf{{{m['smollm2']['phase3_causal_late']['mean_vocab_pearson_r']:.3f}}} [{m['smollm2']['phase3_causal_late']['mean_vocab_pearson_r_ci95'][0]:.3f}, {m['smollm2']['phase3_causal_late']['mean_vocab_pearson_r_ci95'][1]:.3f}]",
            f"\\textbf{{{m['pythia']['phase3_causal_late']['mean_vocab_pearson_r']:.3f}}} [{m['pythia']['phase3_causal_late']['mean_vocab_pearson_r_ci95'][0]:.3f}, {m['pythia']['phase3_causal_late']['mean_vocab_pearson_r_ci95'][1]:.3f}]",
            "---",
        ),
        (
            r"Causal Late Spearman $\rho$ [95\% CI]",
            f"{m['qwen2.5']['phase3_causal_late']['mean_vocab_spearman_rho']:.3f} [{m['qwen2.5']['phase3_causal_late']['mean_vocab_spearman_rho_ci95'][0]:.3f}, {m['qwen2.5']['phase3_causal_late']['mean_vocab_spearman_rho_ci95'][1]:.3f}]",
            f"{m['smollm2']['phase3_causal_late']['mean_vocab_spearman_rho']:.3f} [{m['smollm2']['phase3_causal_late']['mean_vocab_spearman_rho_ci95'][0]:.3f}, {m['smollm2']['phase3_causal_late']['mean_vocab_spearman_rho_ci95'][1]:.3f}]",
            f"{m['pythia']['phase3_causal_late']['mean_vocab_spearman_rho']:.3f} [{m['pythia']['phase3_causal_late']['mean_vocab_spearman_rho_ci95'][0]:.3f}, {m['pythia']['phase3_causal_late']['mean_vocab_spearman_rho_ci95'][1]:.3f}]",
            "---",
        ),
        (
            r"Causal Late Top-1\% Hit / Early $r$",
            f"{fmt_pct(m['qwen2.5']['phase3_causal_late']['mean_top1pct_hit_rate'], 1)} / {m['qwen2.5']['phase3_causal_early']['mean_vocab_pearson_r']:.3f}",
            f"{fmt_pct(m['smollm2']['phase3_causal_late']['mean_top1pct_hit_rate'], 1)} / {m['smollm2']['phase3_causal_early']['mean_vocab_pearson_r']:.3f}",
            f"{fmt_pct(m['pythia']['phase3_causal_late']['mean_top1pct_hit_rate'], 1)} / {m['pythia']['phase3_causal_early']['mean_vocab_pearson_r']:.3f}",
            "---",
        ),
    ]
    for label, c1, c2, c3, c4 in rows:
        lines.append(f"{label} & {c1} & {c2} & {c3} & {c4} \\\\")
        if label in ("Structural Sinks (Static / Live)", "Pos-Matched Synergy ($p$-value)"):
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}%",
        r"}",
    ])
    return "\n".join(lines)


def build_table2(summary: dict[str, Any]) -> str:
    gr = summary["models"]["olmoe"]["phase3_moe_grafting"]
    bp = gr["baseline_ppl"]
    zero_curves = gr["curves"]
    mask_curves = gr["router_pruned_curves"]

    def _row(label: str, pts: list[dict], bold_cols: set[int] | None = None, is_rand: bool = False) -> str:
        cells = []
        for idx, pt in enumerate(pts):
            if is_rand:
                txt = f"{pt['ppl']:.3f}$\\pm${pt['ppl_std']:.3f}"
            else:
                txt = f"{pt['ppl']:.3f}"
                if bold_cols and idx in bold_cols:
                    txt = rf"\textbf{{{txt}}}"
            cells.append(txt)
        return f"{label} & " + " & ".join(cells) + r" \\"

    # Determine bold best per column within each panel
    z_order = [
        ("W-EMG Safe Rooms (L3--L15)", zero_curves["wemg_dark_purple_rooms"], False),
        ("AIMER (2026, All L0--L15)", zero_curves["aimer_2026_all_layers"], False),
        ("AIMER (2026, L3--L15)", zero_curves["aimer_2026_layers_3_15"], False),
        ("Frobenius Energy Only (L3--L15)", zero_curves["frobenius_only_3_15"], False),
        ("Random (L3--L15, 3 seeds)", zero_curves["random_layers_3_15"], True),
        ("W-EMG High-Impact (L3--L15)", zero_curves["wemg_high_impact_3_15"], False),
        ("Early Specialists (L0--L2)", zero_curves["wemg_layer0_2_specialists"], False),
    ]
    z_best = {}
    for col in range(5):
        best_val = min(pts[col]["ppl"] for _, pts, _ in z_order)
        z_best[col] = best_val

    m_order = [
        ("W-EMG Safe Rooms (L3--L15)", mask_curves["wemg_dark_purple_rooms"], False),
        ("AIMER (2026, All L0--L15)", mask_curves["aimer_2026_all_layers"], False),
        ("AIMER (2026, L3--L15)", mask_curves["aimer_2026_layers_3_15"], False),
        ("Frobenius Energy Only (L3--L15)", mask_curves["frobenius_only_3_15"], False),
        ("Random (L3--L15, 3 seeds)", mask_curves["random_layers_3_15"], True),
    ]
    m_best = {col: min(pts[col]["ppl"] for _, pts, _ in m_order) for col in range(5)}

    lines = [
        r"\newcommand{\wemgTableTwo}{%",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Calibration-free MoE surgery and pruning on \texttt{{OLMoE-1B-7B-0924}} evaluated on contiguous \texttt{{wikitext-2-raw-v1}} ($16,352$ target tokens; unpruned baseline $\mathrm{{PPL}} = {bp:.3f}$). W-EMG Safe Rooms outperform published \texttt{{AIMER (2026)}} at every tested expert count ($8$--$128$ out of $1,024$) in both pre-graft weight zeroing and true router-masked pruning, and achieve the lowest perplexity overall at $128$ experts ($12.5\%$ sparsity).}}",
        r"\label{tab:olmoe_surgery}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Method / Selection Criterion} & \textbf{8 exp} & \textbf{16 exp} & \textbf{32 exp} & \textbf{64 exp} & \textbf{128 exp} \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Panel A: Pre-Graft Weight Zeroing (Modular Safe-Room Readiness)}} \\",
        r"\midrule",
    ]
    for lbl, pts, is_r in z_order:
        bcols = {c for c in range(5) if abs(pts[c]["ppl"] - z_best[c]) < 1e-6} if not is_r else None
        lines.append(_row(lbl, pts, bcols, is_r))

    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Panel B: True Router-Masked Expert Pruning (Reversible Top-8 Logit Mask)}} \\",
        r"\midrule",
    ])
    for lbl, pts, is_r in m_order:
        bcols = {c for c in range(5) if abs(pts[c]["ppl"] - m_best[c]) < 1e-6} if not is_r else None
        lines.append(_row(lbl, pts, bcols, is_r))

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}%",
        r"}",
    ])
    return "\n".join(lines)


def build_table3(summary: dict[str, Any]) -> str:
    m = summary["models"]
    models_meta = [
        ("qwen2.5", r"\texttt{Qwen2.5-1.5B}"),
        ("smollm2", r"\texttt{SmolLM2-1.7B}"),
        ("pythia", r"\texttt{Pythia-1B}"),
    ]
    curve_labels = [
        ("wemg_late_sphere_sink_safe", "W-EMG Late Sphere-Safe", False),
        ("wemg_late_two_gate", "W-EMG Late Two-Gate", False),
        ("mag_late_down_l2", r"Zero-Data $L_2$ Output Mag.", False),
        ("random_late_mean", "Random Late (3 seeds)", True),
        ("wemg_early_scaffolding", "Early-Half Scaffolding", False),
        ("inverse_late_control", "Inverse Late Control", False),
    ]
    lines = [
        r"\newcommand{\wemgTableThree}{%",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Dense MLP zero-data surgical pruning boundaries on contiguous \texttt{wikitext-2-raw-v1} ($16,352$ target tokens). Half-block sparsity denotes the fraction of neurons zeroed within the target half-layers. W-EMG Two-Gate avoids $L_2$-magnitude collapse on \texttt{SwiGLU} ($5.7\times$ lower PPL on \texttt{Qwen2.5} and $3.5\times$ lower on \texttt{SmolLM2} at $20\%$, tying Random on \texttt{SmolLM2}), while early-half pruning triggers catastrophic residual-scaffolding collapse across all families.}",
        r"\label{tab:dense_pruning}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Model (Baseline PPL)} & \textbf{Pruning Strategy} & \textbf{5\%} & \textbf{10\%} & \textbf{20\%} & \textbf{30\%} & \textbf{40\%} \\",
        r"\midrule",
    ]
    for m_idx, (m_key, m_disp) in enumerate(models_meta):
        pr = m[m_key]["phase3_pruning"]
        bp = pr["baseline_ppl"]
        curves = pr["curves"]
        # Determine lowest PPL among all non-random strategies or overall best per sparsity
        col_best = [
            min(curves[ck][c]["ppl"] for ck, _, _ in curve_labels)
            for c in range(5)
        ]
        for c_idx, (ck, c_disp, is_r) in enumerate(curve_labels):
            pts = curves[ck]
            m_col = rf"\multirow{{6}}{{*}}{{\shortstack[l]{{{m_disp}\\(PPL {bp:.3f})}}}}" if c_idx == 0 else ""
            cells = []
            for col in range(5):
                if is_r:
                    val = f"{pts[col]['ppl']:.2f}$\\pm${pts[col]['ppl_std']:.2f}"
                    if abs(pts[col]["ppl"] - col_best[col]) < 1e-6:
                        val = rf"\textbf{{{pts[col]['ppl']:.2f}}}$\pm${pts[col]['ppl_std']:.2f}"
                else:
                    raw = f"{pts[col]['ppl']:.2f}"
                    val = rf"\textbf{{{raw}}}" if abs(pts[col]["ppl"] - col_best[col]) < 1e-6 else raw
                cells.append(val)
            lines.append(f"{m_col} & {c_disp} & " + " & ".join(cells) + r" \\")
        if m_idx < len(models_meta) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}%",
        r"}",
    ])
    return "\n".join(lines)


def build_appendix_tables(raw_models: dict[str, dict], summary: dict[str, Any]) -> str:
    blocks: list[str] = []

    # Appendix Table B.1: Structural Sinks
    lines = [
        r"\newcommand{\wemgTableAppSinks}{%",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Post-attention structural-sink massive-activation channels isolated across dense models ($48$ probe sentences, $<2\,\text{s}$). All isolated sinks exhibit Static Trigger = No ($N_{\text{sink}}^{\text{static}} = 0$), flat or low unembedding kurtosis $\kappa^{\mathrm{out}}$, and a universal temporal signature $\mathrm{CV}_{\mathrm{live}} \approx 3.63$--$3.71$ ($\max/\mathrm{mean} \approx 15.5$) consistent with single-anchor BOS/positional firing across $T \approx 15$--$16$-token probes.}",
        r"\label{tab:app_sinks}",
        r"\small",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Neuron} & \textbf{Static Trigger} & \textbf{$\max_t |a_i(t)|$} & \textbf{$\mathrm{mean}_t |a_i(t)|$} & \textbf{Max/Mean} & \textbf{$\mathrm{CV}_{\mathrm{live}}$} & \textbf{$\kappa^{\mathrm{out}}$} \\",
        r"\midrule",
    ]
    for m_key, m_disp in [("qwen2.5", r"\texttt{Qwen2.5-1.5B}"), ("smollm2", r"\texttt{SmolLM2-1.7B}"), ("pythia", r"\texttt{Pythia-1B}")]:
        exs = summary["models"][m_key]["structural_sinks"]["top_examples"][:4]
        for ex in exs:
            ratio = ex["live_max_abs"] / max(ex["live_mean_abs"], 1e-9)
            lines.append(
                f"{m_disp} & \\texttt{{L{ex['layer']}\\#{ex['neuron']}}} & No & "
                f"{ex['live_max_abs']:,.1f} & {ex['live_mean_abs']:.2f} & {ratio:.2f} & "
                f"{ex['live_cv']:.3f} & {ex['out_kurtosis']:.3f} \\\\"
            )
        if m_key != "pythia":
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}%", r"}"])
    blocks.append("\n".join(lines))

    # Appendix Table B.2: Top-16 OLMoE Safe Grafting Rooms
    rooms = raw_models["olmoe"]["phase3_moe_grafting"]["top_16_safe_grafting_rooms"]
    lines = [
        r"\newcommand{\wemgTableAppOlmoeRooms}{%",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Top-$16$ ``Dark-Purple Safe Grafting Rooms'' in \texttt{OLMoE-1B-7B-0924} (Layers $3$--$15$) identified completely without forward passes. Observe how $\mathrm{AIMER}(W)$ clusters inside $[0.777, 0.796]$ near the theoretical Gaussian limit $\sqrt{2/\pi} \approx 0.7979$ despite substantial variation in router kurtosis and Frobenius energy.}",
        r"\label{tab:app_olmoe_rooms}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{cccccc|cccccc}",
        r"\toprule",
        r"\textbf{Rank} & \textbf{Loc} & \textbf{$\kappa_{\mathrm{router}}$} & \textbf{Top-8 (\%)} & \textbf{$\|E\|_F$} & \textbf{AIMER} & \textbf{Rank} & \textbf{Loc} & \textbf{$\kappa_{\mathrm{router}}$} & \textbf{Top-8 (\%)} & \textbf{$\|E\|_F$} & \textbf{AIMER} \\",
        r"\midrule",
    ]
    for i in range(8):
        r1 = rooms[i]
        r2 = rooms[i + 8]
        lines.append(
            f"{i+1} & \\texttt{{L{r1['layer']}E{r1['expert']}}} & {r1['router_kurtosis']:+.3f} & {r1['vocab_top8_rate']*100:.2f} & {r1['expert_energy']:.1f} & {r1['aimer_score']:.4f} & "
            f"{i+9} & \\texttt{{L{r2['layer']}E{r2['expert']}}} & {r2['router_kurtosis']:+.3f} & {r2['vocab_top8_rate']*100:.2f} & {r2['expert_energy']:.1f} & {r2['aimer_score']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}%", r"}"])
    blocks.append("\n".join(lines))

    # Appendix Table B.3: Top-8 OLMoE Router Specialists (Sanitized Byte-BPE)
    specs = raw_models["olmoe"]["phase1_moe_atlas"]["top_specialists"][:8]
    lines = [
        r"\newcommand{\wemgTableAppOlmoeSpecs}{%",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Top-$8$ zero-inference \texttt{OLMoE-1B-7B-0924} router specialists (all residing in Layer $1$). Byte-level BPE pieces that decode in isolation to partial UTF-8 bytes (\texttt{\textbackslash ufffd}) are sanitized cleanly to \texttt{<UTF8-frag>}.}",
        r"\label{tab:app_olmoe_specs}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ccccc l}",
        r"\toprule",
        r"\textbf{Loc} & \textbf{$\kappa_{\mathrm{router}}$} & \textbf{Top-8 (\%)} & \textbf{$\|E\|_F$} & \textbf{Domain Tag} & \textbf{Sanitized Top Zero-Inference Trigger Tokens} \\",
        r"\midrule",
    ]
    for s in specs:
        toks = sanitize_token_list(s["trigger_tokens"], max_items=6)
        lines.append(
            f"\\texttt{{L{s['layer']}E{s['expert']}}} & {s['router_kurtosis']:.3f} & {s['vocab_top8_rate']*100:.2f} & {s['expert_energy']:.1f} & "
            f"{_escape_latex_ascii(s['domain_tag'])} & {toks} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}%", r"}"])
    blocks.append("\n".join(lines))

    # Appendix Table B.4: Top Multi-Token AND-Gate Examples
    lines = [
        r"\newcommand{\wemgTableAppAndGates}{%",
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Representative unigram-silent contextual \texttt{AND}-gate neurons unlocked via smooth-surrogate E2E \texttt{Reverse-Clamp} + Straight-Through \texttt{PEZ}, evaluated against strict position-matched single-token controls (\texttt{4-tok Repeat} $[t_k]^4$ and \texttt{Single Max}). Non-Latin tokens include Unicode/script glosses for pure \texttt{pdflatex} compatibility.}",
        r"\label{tab:app_and_gates}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc l}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Neuron} & \textbf{Std} & \textbf{Pos-Match Max} & \textbf{4-Tok Ctx} & \textbf{Cont. Clamp} & \textbf{Synergy} & \textbf{Sanitized 4-Token PEZ Sequence} \\",
        r"\midrule",
    ]
    for m_key, m_disp in [("qwen2.5", r"\texttt{Qwen2.5}"), ("smollm2", r"\texttt{SmolLM2}"), ("pythia", r"\texttt{Pythia-1B}")]:
        exs = raw_models[m_key]["phase2_reverse_clamp"]["and_gate_analysis"]["top_and_gate_examples"][:3]
        for ex in exs:
            seq = sanitize_token_list(ex["e2e_tokens"], max_items=4)
            lines.append(
                f"{m_disp} & \\texttt{{L{ex['layer']}\\#{ex['neuron']}}} & "
                f"{ex['act_std']:.3f} & {ex['act_single_max']:.3f} & {ex['act_context_4tok']:.2f} & "
                f"{ex['act_continuous_clamp']:.1f} & \\textbf{{{ex['synergy_ratio']:.2f}$\\times$}} & {seq} \\\\"
            )
        if m_key != "pythia":
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}%", r"}"])
    blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def main() -> None:
    summary = json.loads((RESULTS_DIR / "wemg_v3_summary.json").read_text(encoding="utf-8"))
    raw_models = {
        k: json.loads((RESULTS_DIR / f"{k}.json").read_text(encoding="utf-8"))
        for k in ["qwen2.5", "smollm2", "pythia", "olmoe"]
    }
    bpe_stats = inspect_byte_bpe_fragments()
    print("Tokenizer isolated partial-UTF8 fragment counts:", bpe_stats)

    header = "\n".join([
        "% Auto-generated by paper/build_tables.py from results/wemg_v3_summary.json",
        f"% Tokenizer partial-UTF8 vocab counts: {json.dumps(bpe_stats)}",
        "",
    ])
    body = "\n\n".join([
        build_table1(summary),
        build_table2(summary),
        build_table3(summary),
        build_appendix_tables(raw_models, summary),
        "",
    ])
    full_tex = header + body

    # Enforce zero \ufffd and pure ASCII for arXiv pdflatex safety
    assert "\ufffd" not in full_tex, "Found raw replacement character in generated LaTeX!"
    non_ascii = [(i, ch) for i, ch in enumerate(full_tex) if ord(ch) >= 128]
    assert not non_ascii, f"Found non-ASCII characters in generated LaTeX: {non_ascii[:5]}"

    OUT_TEX.write_text(full_tex, encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(full_tex)} bytes, 100% pure ASCII, 0 \\ufffd).")


if __name__ == "__main__":
    main()
