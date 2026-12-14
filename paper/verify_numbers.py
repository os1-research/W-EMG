"""Automated verification asserting all W-EMG v4 manuscript tables & claims match verified JSON outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PAPER_DIR.parent / "results"
TABLES_PATH = PAPER_DIR / "tables_generated.tex"
MAIN_PATH = PAPER_DIR / "main.tex"

ADDITIONAL_BIB_KEYS = [
    "marsili2026expertlens",
    "li2026crosslayer",
    "ali2026replacement",
    "fel2025rabbit",
    "gurnee2024universal",
    "openinterp2026dead",
    "gurarieh2025features",
    "thompson2024dreaming",
    "yona2025repetition",
    "gurnee2026workspace",
    "ghana2026lens",
    "sun2026spike",
    "ternovtsii2026geometric",
    "wang2025badmoe",
    "ahrac2026coupling",
]


def _geomean(p: dict[str, float]) -> float:
    return math.exp((math.log(p["wikitext2"]) + math.log(p["code_python"]) + math.log(p["math_gsm8k"])) / 3.0)


def _extract_command_block(tex: str, cmd: str) -> str:
    marker = rf"\newcommand{{\{cmd}}}{{%"
    idx = tex.find(marker)
    assert idx != -1, f"Missing LaTeX macro \\{cmd} in {TABLES_PATH}"
    rest = tex[idx + len(marker) :]
    end_idx = rest.find("\n}")
    assert end_idx != -1, f"Unterminated macro \\{cmd}"
    return rest[:end_idx]


def _must_contain(block: str, needle: str, ctx: str) -> None:
    assert needle in block, f"[{ctx}] Expected exact string '{needle}' not found!"


def main() -> None:
    olmoe = json.loads((RESULTS_DIR / "v4_olmoe.json").read_text(encoding="utf-8"))
    granite = json.loads((RESULTS_DIR / "v4_granite.json").read_text(encoding="utf-8"))
    granite_iso = json.loads((RESULTS_DIR / "v4_granite_run1_iso.json").read_text(encoding="utf-8"))
    v3 = json.loads((RESULTS_DIR / "wemg_v3_summary.json").read_text(encoding="utf-8"))["models"]

    tables_tex = TABLES_PATH.read_text(encoding="utf-8")
    main_tex = MAIN_PATH.read_text(encoding="utf-8")

    # 1. Pure ASCII and zero broken replacement glyphs
    for name, content in [("tables_generated.tex", tables_tex), ("main.tex", main_tex)]:
        assert "\ufffd" not in content, f"Found U+FFFD replacement glyph in {name}"
        non_ascii = [ch for ch in content if ord(ch) >= 128]
        assert not non_ascii, f"Found non-ASCII chars in {name}: {non_ascii[:10]}"

    # 2. Verify Table Tomography
    t_tomo = _extract_command_block(tables_tex, "wemgTableTomography")
    for m_name, d in [("olmoe", olmoe), ("granite", granite)]:
        for k, st in d["tomography_4way"]["methods"].items():
            _must_contain(t_tomo, f"{st['mean']:.4f}", f"Tomography.{m_name}.{k}.mean")
            ci = st["ci95"]
            _must_contain(t_tomo, f"[{ci[0]:.4f}, {ci[1]:.4f}]", f"Tomography.{m_name}.{k}.ci")

    # 3. Verify Table Main Pruning
    t_main = _extract_command_block(tables_tex, "wemgTableMainPruning")
    for m_name, d in [("olmoe", olmoe), ("granite", granite)]:
        b = d["v4_benchmark"]
        for sp_idx, _ in enumerate(b["sparsity_pcts"]):
            for mk in (
                "reap_wikitext_cal_mask",
                "aimer_corrected_mask",
                "frobenius_mask",
                "wemg_analytic_sfe_mask",
                "wemg_vocab_cone_mask",
                "random_10seeds_mask",
                "wemg_self_prior_reap_mask",
                "wemg_self_prior_mask",
            ):
                p = b["methods"][mk][sp_idx]["ppl"]
                _must_contain(t_main, f"{p['wikitext2']:.3f}", f"Main.{m_name}.{mk}.wt2.{sp_idx}")
                _must_contain(t_main, f"{p['code_python']:.3f}", f"Main.{m_name}.{mk}.code.{sp_idx}")
                _must_contain(t_main, f"{_geomean(p):.3f}", f"Main.{m_name}.{mk}.gm.{sp_idx}")

    # 4. Verify Table LOO Audit
    t_loo = _extract_command_block(tables_tex, "wemgTableLooAudit")
    for m_name, d in [("olmoe", olmoe), ("granite", granite)]:
        ov = d["loo_loss_audit"]["overall"]
        for sk in ("self_prior_reap", "analytic_sfe", "own_cone_sfe", "cone_vocab_embed", "frobenius", "aimer_prune_inv"):
            _must_contain(t_loo, f"{ov['mean_within_layer_spearman_' + sk]:+.3f}", f"LOO.{m_name}.{sk}.within")
            _must_contain(t_loo, f"{ov['pooled_spearman_' + sk]:+.3f}", f"LOO.{m_name}.{sk}.pooled")

    # 5. Verify Table Dense Summary
    t_dense = _extract_command_block(tables_tex, "wemgTableDenseSummary")
    for k in ("qwen2.5", "smollm2", "pythia"):
        dk = v3[k]
        _must_contain(t_dense, f"{dk['total_neurons']:,}", f"Dense.{k}.neurons")
        _must_contain(t_dense, f"{dk['phase3_causal_late']['mean_vocab_pearson_r']:.3f}", f"Dense.{k}.late_r")

    # 6. Verify Table Appendix Full Ablation (including negative Schur ablation)
    t_app = _extract_command_block(tables_tex, "wemgTableFullAblation")
    for mk in ("wemg_uncond_sfe_mask", "wemg_uncond_gram_mask", "wemg_own_cone_sfe_mask"):
        for sp_idx in range(3):
            _must_contain(t_app, f"{_geomean(olmoe['v4_benchmark']['methods'][mk][sp_idx]['ppl']):.3f}", f"App.olmoe.{mk}.{sp_idx}")
            _must_contain(t_app, f"{_geomean(granite['v4_benchmark']['methods'][mk][sp_idx]['ppl']):.3f}", f"App.granite.{mk}.{sp_idx}")
    for mk in ("cone_mask", "cone_mask_schur"):
        for sp_idx in range(3):
            _must_contain(t_app, f"{_geomean(granite_iso['v4_benchmark']['methods'][mk][sp_idx]['ppl']):.3f}", f"App.iso.{mk}.{sp_idx}")

    # 7. Verify main.tex key claims, forbidden mis-citation, and all 15 additional reviewer references
    _must_contain(main_tex, "0.5495", "main.olmoe_tomo")
    _must_contain(main_tex, "0.3906", "main.granite_tomo")
    _must_contain(main_tex, "6.895", "main.granite_sp_375_gm")
    _must_contain(main_tex, "16.816", "main.granite_sp_375_wt2")
    _must_contain(main_tex, "12.119", "main.olmoe_sp_375_gm")
    _must_contain(main_tex, "4.323", "main.olmoe_sp_375_code")
    _must_contain(main_tex, "0.79788", "main.aimer_gauss")
    assert "2605.31518" not in main_tex, "Forbidden mis-citation arXiv:2605.31518 detected!"

    for bib_key in ADDITIONAL_BIB_KEYS:
        assert bib_key in main_tex, f"Reviewer reference '{bib_key}' is missing from main.tex!"

    print("ALL VERIFICATION CHECKS PASSED: 100% match across v4_olmoe.json, v4_granite.json, v4_granite_run1_iso.json, wemg_v3_summary.json + all 15 reviewer refs cited!")


if __name__ == "__main__":
    main()
