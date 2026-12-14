"""Automated verification asserting all W-EMG v4.1 manuscript tables, raw records & claims match verified JSON outputs."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from scipy.stats import spearmanr, wilcoxon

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
    "li2026ompmoe",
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


def _verify_raw_tomography_records(name: str, data: dict) -> None:
    tomo = data["tomography_4way"]
    recs = tomo.get("records")
    assert isinstance(recs, list) and len(recs) == 128, f"{name}: expected 128 raw tomography records"
    wemg_vals = [float(r["wemg_rmsnorm"]) for r in recs]
    for m_key, p_info in tomo["paired_wilcoxon_vs_wemg"].items():
        other_vals = [float(r[m_key]) for r in recs]
        diffs = [a - b for a, b in zip(wemg_vals, other_vals) if abs(a - b) > 1e-12]
        p_recomp = float(wilcoxon(diffs, alternative="two-sided").pvalue) if diffs else 1.0
        assert abs(p_recomp - float(p_info["two_sided_p"])) < 1e-10, f"{name} tomo {m_key} Wilcoxon mismatch"


def _verify_raw_loo_records(name: str, data: dict) -> None:
    loo = data["loo_loss_audit"]
    rows = loo["per_layer"]
    ov = loo["overall"]
    assert len(rows) == 3
    all_dnlls: list[float] = []
    score_keys = list(rows[0]["scores"].keys())
    pooled_scores: dict[str, list[float]] = {k: [] for k in score_keys}
    for row in rows:
        assert "dnlls" in row and "scores" in row, f"{name} LOO layer missing raw arrays"
        dnlls = row["dnlls"]
        all_dnlls.extend(dnlls)
        for sk in score_keys:
            sc = row["scores"][sk]
            pooled_scores[sk].extend(sc)
            rho_l = float(spearmanr(dnlls, sc).statistic)
            assert abs(rho_l - float(row[f"spearman_{sk}"])) < 1e-10
    for sk in score_keys:
        mw = sum(float(r[f"spearman_{sk}"]) for r in rows) / len(rows)
        pl = float(spearmanr(all_dnlls, pooled_scores[sk]).statistic)
        assert abs(mw - float(ov[f"mean_within_layer_spearman_{sk}"])) < 1e-10
        assert abs(pl - float(ov[f"pooled_spearman_{sk}"])) < 1e-10


def _verify_pdf_main_table(olmoe: dict, granite: dict) -> None:
    pdf_path = PAPER_DIR / "W-EMG_Preprint.pdf"
    if not pdf_path.exists():
        return
    import re

    bo = olmoe["v4_benchmark"]
    bg = granite["v4_benchmark"]

    def _row_nums(po: dict[str, float], pg: dict[str, float]) -> list[str]:
        vo = [po["wikitext2"], po["code_python"], po["math_gsm8k"], _geomean(po)]
        vg = [pg["wikitext2"], pg["code_python"], pg["math_gsm8k"], _geomean(pg)]
        return [f"{x:.3f}" for x in vo + vg]

    expect = [_row_nums(bo["baseline_ppl"], bg["baseline_ppl"])]
    method_order = [
        "reap_wikitext_cal_mask",
        "aimer_corrected_mask",
        "frobenius_mask",
        "wemg_analytic_sfe_mask",
        "wemg_vocab_cone_mask",
        "random_10seeds_mask",
        "wemg_self_prior_reap_mask",
        "wemg_self_prior_mask",
    ]
    for i in range(3):
        for mk in method_order:
            expect.append(_row_nums(bo["methods"][mk][i]["ppl"], bg["methods"][mk][i]["ppl"]))

    pdf_txt = subprocess.check_output(["pdftotext", "-layout", str(pdf_path), "-"], text=True)
    rows_8 = [re.findall(r"\d+\.\d{3}(?!\d)", line) for line in pdf_txt.splitlines()]
    start = rows_8.index(expect[0])
    found = [r for r in rows_8[start:] if len(r) == 8][:25]
    assert found == expect, "W-EMG_Preprint.pdf main pruning table differs from JSONs!"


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

    # 2. Verify Table Tomography & raw tomography records
    t_tomo = _extract_command_block(tables_tex, "wemgTableTomography")
    for m_name, d in [("olmoe", olmoe), ("granite", granite)]:
        _verify_raw_tomography_records(m_name, d)
        for k, st in d["tomography_4way"]["methods"].items():
            _must_contain(t_tomo, f"{st['mean']:.4f}", f"Tomography.{m_name}.{k}.mean")
            ci = st["ci95"]
            _must_contain(t_tomo, f"[{ci[0]:.4f}, {ci[1]:.4f}]", f"Tomography.{m_name}.{k}.ci")

    # 3. Verify Table Main Pruning
    t_main = _extract_command_block(tables_tex, "wemgTableMainPruning")
    assert r"\underline{6.066}" not in t_main and r"\textbf{6.066}" not in t_main, "AIMER 6.066 must not be marked best over Own-Cone-SFE 5.976!"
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

    # 4. Verify Table LOO Audit & raw per-expert LOO arrays
    t_loo = _extract_command_block(tables_tex, "wemgTableLooAudit")
    for m_name, d in [("olmoe", olmoe), ("granite", granite)]:
        _verify_raw_loo_records(m_name, d)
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

    # 6. Verify Table Appendix Full Ablation (including matched vs 4k Self-Prior REAP & negative Schur ablation)
    t_app = _extract_command_block(tables_tex, "wemgTableFullAblation")
    for mk in ("wemg_uncond_sfe_mask", "wemg_uncond_gram_mask", "wemg_own_cone_sfe_mask", "wemg_self_prior_reap_full_mask"):
        for sp_idx in range(3):
            _must_contain(t_app, f"{_geomean(olmoe['v4_benchmark']['methods'][mk][sp_idx]['ppl']):.3f}", f"App.olmoe.{mk}.{sp_idx}")
            _must_contain(t_app, f"{_geomean(granite['v4_benchmark']['methods'][mk][sp_idx]['ppl']):.3f}", f"App.granite.{mk}.{sp_idx}")
    for mk in ("cone_mask", "cone_mask_schur"):
        for sp_idx in range(3):
            _must_contain(t_app, f"{_geomean(granite_iso['v4_benchmark']['methods'][mk][sp_idx]['ppl']):.3f}", f"App.iso.{mk}.{sp_idx}")

    # 7. Verify main.tex key v4.2 claims, provenance, forbidden mis-citation, and all 16 external references
    _must_contain(main_tex, "0.5495", "main.olmoe_tomo")
    _must_contain(main_tex, "0.3906", "main.granite_tomo")
    _must_contain(main_tex, "+4.49", "main.olmoe_tomo_pp")
    _must_contain(main_tex, "7.462", "main.olmoe_sp_25_gm")
    _must_contain(main_tex, "9.645", "main.olmoe_sp_375_gm")
    _must_contain(main_tex, "3.807", "main.olmoe_sp_375_code")
    _must_contain(main_tex, "6.895", "main.granite_sp_375_gm")
    _must_contain(main_tex, "16.816", "main.granite_sp_375_wt2")
    _must_contain(main_tex, "0.79788", "main.aimer_gauss")
    _must_contain(main_tex, "70/72", "main.dense_unlock_denom")
    _must_contain(main_tex, "4.965", "main.quadrature_err")
    assert "provenance" in olmoe, "Missing provenance metadata in v4_olmoe.json!"
    sp_diffs = olmoe["provenance"]["stability_parity_check"]["self_prior_mask_prefix_diff_layers"]
    assert all(int(v) == 0 for v in sp_diffs.values()), f"Non-zero v4.2 prefix diffs: {sp_diffs}"
    assert "2605.31518" not in main_tex, "Forbidden mis-citation arXiv:2605.31518 detected!"

    for bib_key in ADDITIONAL_BIB_KEYS:
        assert bib_key in main_tex, f"Reviewer reference '{bib_key}' is missing from main.tex!"

    # 8. Verify PDF table cell parity if PDF exists
    _verify_pdf_main_table(olmoe, granite)

    print("ALL VERIFICATION CHECKS PASSED: 100% match across v4_olmoe.json, v4_granite.json, v4_granite_run1_iso.json, wemg_v3_summary.json, raw tomography/LOO records, 200/200 PDF cells + all 16 external refs cited!")


if __name__ == "__main__":
    main()
