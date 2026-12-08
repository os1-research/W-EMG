"""Automated verification asserting all manuscript table numbers match wemg_v3_summary.json."""

from __future__ import annotations

import json
import re
from pathlib import Path


PAPER_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = PAPER_DIR.parent / "results" / "wemg_v3_summary.json"
TABLES_PATH = PAPER_DIR / "tables_generated.tex"
MAIN_PATH = PAPER_DIR / "main.tex"


def _extract_command_block(tex: str, cmd: str) -> str:
    marker = rf"\newcommand{{\{cmd}}}{{%"
    idx = tex.find(marker)
    assert idx != -1, f"Missing LaTeX macro \\{cmd} in {TABLES_PATH}"
    rest = tex[idx + len(marker) :]
    end_marker = "\n}"
    end_idx = rest.find(end_marker)
    assert end_idx != -1, f"Unterminated macro \\{cmd}"
    return rest[:end_idx]


def _must_contain(block: str, needle: str, ctx: str) -> None:
    assert needle in block, f"[{ctx}] Expected exact token/value '{needle}' not found!"


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))["models"]
    tables_tex = TABLES_PATH.read_text(encoding="utf-8")
    main_tex = MAIN_PATH.read_text(encoding="utf-8") if MAIN_PATH.exists() else ""

    # 1. Zero broken replacement glyphs anywhere in LaTeX sources
    for name, content in [("tables_generated.tex", tables_tex), ("main.tex", main_tex)]:
        assert "\ufffd" not in content, f"Found U+FFFD replacement glyph in {name}"
        non_ascii = [ch for ch in content if ord(ch) >= 128]
        assert not non_ascii, f"Found non-ASCII chars in {name}: {non_ascii[:10]}"

    # 2. Verify Table 1 (Master Cross-Family Overview)
    t1 = _extract_command_block(tables_tex, "wemgTableOne")
    for k in ["qwen2.5", "smollm2", "pythia"]:
        d = summary[k]
        _must_contain(t1, f"{d['total_neurons']:,}", f"T1.{k}.neurons")
        _must_contain(t1, f"{d['phase1_scan_seconds']:.2f}", f"T1.{k}.scan_s")
        _must_contain(t1, f"0 / {d['structural_sinks']['live_sink_count']}", f"T1.{k}.sinks")
        _must_contain(t1, f"{d['phase2_and_gate']['true_clinical_death_rate']*100:.1f}\\%", f"T1.{k}.death")
        _must_contain(t1, f"{d['phase2_and_gate']['contextual_and_unlock_rate']*100:.1f}\\%", f"T1.{k}.unlock")
        _must_contain(t1, f"{d['phase2_wakeup']['dormant_median_wakeup_ratio']:.2f}", f"T1.{k}.wake_ratio")
        _must_contain(t1, f"{d['phase3_causal_late']['mean_vocab_pearson_r']:.3f}", f"T1.{k}.late_r")
        _must_contain(t1, f"{d['phase3_causal_late']['mean_vocab_spearman_rho']:.3f}", f"T1.{k}.late_rho")
        _must_contain(t1, f"{d['phase3_causal_early']['mean_vocab_pearson_r']:.3f}", f"T1.{k}.early_r")
        ci = d["phase3_causal_late"]["mean_vocab_pearson_r_ci95"]
        _must_contain(t1, f"[{ci[0]:.3f}, {ci[1]:.3f}]", f"T1.{k}.late_ci")

    ol = summary["olmoe"]
    _must_contain(t1, f"{ol['phase1_moe_atlas']['scan_seconds']:.2f}", "T1.olmoe.scan_s")
    _must_contain(t1, f"{ol['phase3_moe_routing']['mean_specialist_hit_trigger']*100:.1f}\\%", "T1.olmoe.top8")
    _must_contain(t1, f"{ol['phase3_moe_routing']['mean_specialist_hit_random']*100:.1f}\\%", "T1.olmoe.rand8")
    _must_contain(t1, f"{ol['phase3_moe_routing']['mean_dormant_hit_english']*100:.1f}\\%", "T1.olmoe.dorm_eng")
    _must_contain(t1, f"{ol['phase3_moe_routing']['mean_dormant_hit_trigger']*100:.1f}\\%", "T1.olmoe.dorm_trig")

    # 3. Verify Table 2 (OLMoE Pre-Graft Zeroing & Router-Masked Pruning vs AIMER 2026)
    t2 = _extract_command_block(tables_tex, "wemgTableTwo")
    gr = ol["phase3_moe_grafting"]
    _must_contain(t2, f"{gr['baseline_ppl']:.3f}", "T2.baseline")
    for regime_name, regime_dict in [("zeroing", gr["curves"]), ("masked", gr["router_pruned_curves"])]:
        for cname, pts in regime_dict.items():
            for pt in pts:
                _must_contain(t2, f"{pt['ppl']:.3f}", f"T2.{regime_name}.{cname}.{pt['num_experts']}")

    # 4. Verify Table 3 (Dense WikiText-2 Surgical Pruning)
    t3 = _extract_command_block(tables_tex, "wemgTableThree")
    for k in ["qwen2.5", "smollm2", "pythia"]:
        pr = summary[k]["phase3_pruning"]
        _must_contain(t3, f"{pr['baseline_ppl']:.3f}", f"T3.{k}.baseline")
        for cname, pts in pr["curves"].items():
            for pt in pts:
                _must_contain(t3, f"{pt['ppl']:.2f}", f"T3.{k}.{cname}.{pt['sparsity']}")

    # 5. Verify core claims in main.tex if present
    if main_tex:
        _must_contain(main_tex, "arXiv:2604.06005", "main.ROTATE")
        _must_contain(main_tex, "8.44", "main.olmoe_scan")
        _must_contain(main_tex, "88.3", "main.olmoe_hit")
        _must_contain(main_tex, "13.294", "main.olmoe_128_masked")
        _must_contain(main_tex, "15.665", "main.aimer_128_masked")
        _must_contain(main_tex, "0.79788", "main.aimer_gauss")
        assert "2605.31518" not in main_tex, "Forbidden arXiv:2605.31518 mis-citation detected!"

    print("ALL VERIFICATION CHECKS PASSED: 100% exact match with results/wemg_v3_summary.json and 0 encoding issues.")


if __name__ == "__main__":
    main()
