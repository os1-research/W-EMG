# Weight-Space Electromyography (W-EMG)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-23%20passed-brightgreen.svg)](tests/)

**Official code, experimental artifacts, and preprint (v4.3) for:**
> **Weight-Space Electromyography: Diagnostic Boundaries of Static MoE Inspection and Self-Prior Mask-Aware Expert Surgery**  
> *Hasan Hafedh Obaid* (2026)

---

## Overview

**W-EMG** provides a zero-calibration-data toolkit for **static weight-space tomography**, **contextual gate wake-up auditing**, and **calibration-free Mixture-of-Experts (MoE) pruning** across dense Transformers (`Qwen2.5-1.5B`, `SmolLM2-1.7B`, `Pythia-1B`) and sparse MoE architectures (`allenai/OLMoE-1B-7B-0924`, `ibm-granite/granite-3.1-3b-a800m-base`).

Across dual-MoE evaluations (128 unselected experts per model across all layers and multi-domain perplexity benchmarks on WikiText-2, MBPP Python Code, and GSM8K Math), W-EMG establishes:

1. **Zero-Inference Router Tomography (`RMSNorm-Calibrated`) & Architectural Boundary:**  
   Reading normalized input embeddings through router weights steers unselected experts in **untied** `OLMoE-1B-7B` at **0.5495** `[0.4876, 0.6120]` (`+4.49 pp`, `p = 1.72e-2` float / `1.61e-2` tie-preserving integer counts vs. raw `W_E` at **0.5046**; `p = 1.94e-9` vs. `ExpertLens (W_U)` at **0.2637**; `p = 1.67e-17` vs. random at **0.1178**). On **tied-embedding** `Granite-3.1-3B`, static router projection reaches **0.3906** vs. **0.4069** (`-1.63 pp`, `p = 0.235` float / `0.256` integer; `p = 2.55e-12` vs. random at **0.1732**), characterizing when untied vs. tied input spaces separate static router probes without claiming equivalence on tied weights.
2. **Self-Prior Mask-Aware Expert Surgery (Calibration-Free):**  
   By sampling `32` autonomous self-prior sequences of length `128` (`4,064` generated tokens; `4,096` positions) and ranking experts via **routing-mask-aware** greedy elimination over `1,024` hidden states per layer (`Self-Prior Mask`, honoring native `norm_topk_prob` and hit-excluded FP64 global-softmax denominator rescaling---verified on T4 GPU to `0/16` layer prefix diffs against pre-fix v4.1 across `k = 8, 16, 24`), W-EMG ranks **#1 overall across all 12 evaluated methods** at `25%` and `37.5%` sparsity on **both** `OLMoE-1B-7B` and `Granite-3.1-3B` (behind `#1` `Own-Cone-SFE` at `5.976` on `OLMoE 12.5%`), achieves the **best Python Code PPL** across all 3 `OLMoE` sparsities (`3.183`, `3.450`, `3.807`), beats external-data `REAP-WT2` in `6/6` GeoMean cells, beats `10/10` random seeds in `5/6` cells (`8/10` at `OLMoE 12.5%`), and outperforms budget-matched `Self-Prior REAP (1k)` on identical hidden states across **`12/12` individual model–domain–sparsity comparisons at `25%` and `37.5%`** (`0.62%`–`39.24%` PPL reductions, vs. `0.033%` higher GeoMean [`+0.00147` PPL] at `Granite 12.5%`; and beats `4k` full variant in `6/6` GeoMean cells).
3. **Dense Contextual Gate Wake-Up & Structural Sinks:**  
   Auditing `578,560` statically scanned neurons across `Qwen2.5-1.5B`, `SmolLM2-1.7B`, and `Pythia-1B`, among `72` selected low-energy candidates (`24` per model, including lowest-60 fallback draws in layers where zero units met the `<15%` layer-median screen: layers `{7, 14, 21}` on `Qwen2.5`, `{1, 6, 12, 18}` on `SmolLM2`, none on `Pythia`), `70/72` reach the activation threshold on at least one of two paired optimization trajectories (continuous soft embedding or Straight-Through `PEZ`, evaluated via their max) and `0/72` meet the joint clinical-death rule (`2.33x`–`32.57x` wake-up ratios across `20` dormant units per model) alongside late-vs-early depth duality (`r = 0.860`–`0.988` vs. `0.191`–`0.318`). Release `v4.3` separates soft vs. PEZ trajectory outputs (`act_soft_clamp`, `act_pez_clamp`), logs sink-safe fallback/screen flags (`met_silence_screen`, `used_layer_fallback`), fails closed on `MBPP` (`allow_humaneval_fallback=False`), supports dual-schema verification (`paper/verify_numbers.py --check-report`), and pins HF revisions + SHA-256 provenance across `v4_olmoe.json`, `v4_granite.json`, and `scripts/reproduce_v4.py` (`reproductions/` output dir).

---

## Visual Summary

| 4-Way Router Tomography | Regime Inversion & Self-Prior | Mask-Aware vs. REAP & Pareto |
| :---: | :---: | :---: |
| ![4-Way Router Tomography](results/figures/fig1_tomography_4way.png) | ![Regime Inversion & Self-Prior](results/figures/fig2_regime_inversion_and_self_prior.png) | ![Mask vs REAP & Pareto](results/figures/fig3_mask_vs_reap_ablation_and_pareto.png) |

---

## Key Quantitative Results (v4.3 Verified)

### 1. 4-Way Router Tomography (`n = 128` Unselected Experts / Model, All Layers)

| Model | Embedding | W-EMG RMSNorm `[95% CI]` | Gain-Only | Raw `W_E` | ExpertLens (`W_U`) | Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OLMoE-1B-7B` | Untied | **0.5495** `[0.4876, 0.6120]` | 0.4863 (`p=2.08e-3`) | 0.5046 (`p=1.72e-2`) | 0.2637 (`p=1.94e-9`) | 0.1178 (`p=1.67e-17`) |
| `Granite-3.1-3B` | Tied | 0.3906 `[0.3333, 0.4486]` | 0.3887 (`p=0.519`) | 0.4069 (`p=0.235`) | 0.4069 (`p=0.235`) | 0.1732 (`p=2.55e-12`) |

### 2. Multi-Domain MoE Expert Pruning (`GeoMean` of `WT2` / `Code` / `Math` Perplexity $\downarrow$)

Baselines (`0%` pruned): `OLMoE-1B-7B` = **5.226** (`WT2 10.209`, `Code 3.040`, `Math 4.600`); `Granite-3.1-3B` = **3.984** (`WT2 7.774`, `Code 2.936`, `Math 2.772`).

| Sparsity | Method | OLMoE GeoMean | OLMoE Breakdown (`WT2 / Code / Math`) | Granite GeoMean | Granite Breakdown (`WT2 / Code / Math`) |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **12.5%** | `REAP-WT2` (Ext. Cal.) | 7.500 | `10.721 / 7.586 / 5.189` | 4.623 | `8.640 / 3.852 / 2.969` |
| **12.5%** | `Own-Cone-SFE` (0-Fwd) | **5.976** | `12.910 / 3.337 / 4.952` | 5.372 | `12.158 / 3.520 / 3.624` |
| **12.5%** | `AIMER` (0-Fwd) | 6.066 | `13.972 / 3.329 / 4.799` | 4.495 | — |
| **12.5%** | `Frobenius` / `Analytic-SFE` | 6.987 / 6.417 | `17.656 / 15.899` WT2 | 4.829 / 5.140 | — |
| **12.5%** | `Random (10-seed)` | 6.293 | `13.198 / 3.539 / 5.335` | 5.331 | `11.401 / 3.684 / 3.607` |
| **12.5%** | `Self-Prior REAP (1k / 4k)` | 6.414 / 6.334 | 1k: `15.055 / 3.198 / 5.480` | **4.416** / 4.452 | 1k: `9.349 / 3.198 / 2.880` |
| **12.5%** | **`Self-Prior Mask (1k)` (Ours)** | 6.243 | `13.828` / **`3.183`** / `5.528` | 4.418 | `9.153 / 3.215 / 2.930` |
| **25.0%** | `REAP-WT2` (Ext. Cal.) | 9.385 | `12.337 / 11.347 / 5.906` | 5.827 | `11.432 / 5.209 / 3.322` |
| **25.0%** | `Own-Cone-SFE` (0-Fwd) | 7.681 | `18.469 / 3.941 / 6.226` | 9.425 | `26.726 / 5.802 / 5.399` |
| **25.0%** | `AIMER` (0-Fwd) | 7.857 | `20.047 / 4.273 / 5.663` | 17.629 | WT2 `84.300` |
| **25.0%** | `Frobenius` / `Analytic-SFE` | 13.687 / 9.998 | `41.764 / 31.385` WT2 | 6.895 / 10.783 | Frobenius WT2 `16.421` |
| **25.0%** | `Random (10-seed)` | 8.140 | `18.809 / 4.469 / 6.417` | 11.414 | WT2 `26.373` |
| **25.0%** | `Self-Prior REAP (1k / 4k)` | 8.678 / 8.734 | 1k: `23.191 / 3.610 / 7.806` | 5.443 / 5.400 | 1k: `12.714 / 3.829 / 3.314` |
| **25.0%** | **`Self-Prior Mask (1k)` (Ours)** | **7.462** | `17.734` / **`3.450`** / `6.792` | **5.146** | `11.656 / 3.695 / 3.165` |
| **37.5%** | `REAP-WT2` (Ext. Cal.) | 12.732 | `16.244 / 15.724 / 8.081` | 8.498 | `17.311 / 7.256 / 4.885` |
| **37.5%** | `Own-Cone-SFE` (0-Fwd) | 11.646 | `30.193 / 5.889 / 8.884` | 41.893 | WT2 `106.150` |
| **37.5%** | `AIMER` (0-Fwd) | 14.343 | WT2 `36.192` | 140.645 | WT2 `590.101` |
| **37.5%** | `Frobenius` / `Analytic-SFE` | 60.331 / 29.699 | `102.378 / 96.371` WT2 | 14.327 / 97.504 | `40.885 / 617.143` WT2 |
| **37.5%** | `Random (10-seed)` | 13.155 | WT2 `34.494` | 116.926 | WT2 `279.037` |
| **37.5%** | `Self-Prior REAP (1k / 4k)` | 13.739 / 13.349 | 1k: `41.772 / 4.484 / 13.846` | 7.201 / 7.267 | 1k: `18.869 / 5.024 / 3.939` |
| **37.5%** | **`Self-Prior Mask (1k)` (Ours)** | **9.645** | `28.016` / **`3.807`** / `8.413` | **6.895** | **`16.816`** / `4.993` / `3.904` |

### 3. Dense Model Diagnostics (`wemg_v3_summary.json`)

| Model | Neurons | Scan Time | Sinks | Joint Death / Opt. Unlock | Wakeup Ratio (`p_one`) | Late / Early `r` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B` | 250,880 | 173.76s | 0 / 54 | `0.0% / 91.7%` | `3.58x` (`3.54e-4`) | `0.942` `[0.931, 0.951]` / `0.310` |
| `SmolLM2-1.7B` | 196,608 | 31.74s | 0 / 13 | `0.0% / 100.0%` | `2.33x` (`1.81e-5`) | `0.860` `[0.841, 0.880]` / `0.191` |
| `Pythia-1B` | 131,072 | 21.58s | 0 / 1 | `0.0% / 100.0%` | `32.57x` (`1.91e-6`) | `0.988` `[0.979, 0.996]` / `0.318` |

---

## Repository Structure

```text
W-EMG/
├── src/wemg/
│   ├── adapters.py            # Dense & MoE architecture adapters
│   ├── cone_surgery.py        # Self-prior probing, mask-aware saliency & MoE pruning
│   ├── static_ohmmeter.py     # Zero-inference weight-space tomography & readout probes
│   ├── reverse_clamp.py       # Contextual gate wake-up optimization
│   ├── surgical_validation.py # Causal pruning & validation routines
│   ├── run_suite.py           # Benchmark suite orchestration
│   └── plotting.py            # Diagnostic plotting helpers
├── scripts/
│   └── reproduce_v4.py        # Pinned-revision reproduction entrypoint (writes to reproductions/)
├── tests/                     # 23 deterministic CPU unit, HF parity & provenance tests
├── results/
│   ├── v4_olmoe.json          # Complete v4.3 tomography, provenance, raw records, LOO & pruning (OLMoE)
│   ├── v4_granite.json        # Complete v4.3 tomography, provenance, raw records, LOO & pruning (Granite)
│   ├── v4_granite_run1_iso.json
│   ├── wemg_v3_summary.json   # Dense model diagnostics summary
│   └── figures/               # PNG figure previews for GitHub & documentation
└── paper/
    ├── main.tex               # Preprint LaTeX source
    ├── tables_generated.tex   # Auto-generated LaTeX tables from JSON results
    ├── references.bib         # 43-entry bibliography
    ├── generate_v4_figures.py
    ├── build_tables.py
    ├── verify_numbers.py      # 100% numeric + raw Wilcoxon/Spearman + PDF consistency checker
    ├── W-EMG_Preprint.pdf     # Compiled preprint PDF
    └── figures/               # Publication vector PDF figures
```

---

## Quickstart & Reproducibility

### 1. Run Unit Tests (23 passed on CPU)
```bash
PYTHONPATH=src pytest -v
```

### 2. Verify Paper Numbers, Dual-Schema Records & Standalone Reports
```bash
python3 paper/verify_numbers.py
python3 paper/verify_numbers.py --check-report reproductions/v4_olmoe.json
```

### 3. Reproduce Dual-MoE Benchmarks (`v4.3`, writes to `reproductions/`)
```bash
python3 scripts/reproduce_v4.py --models olmoe granite
```

### 4. Regenerate Publication Figures & LaTeX Tables
```bash
python3 paper/generate_v4_figures.py
python3 paper/build_tables.py
```

---

## Citation

```bibtex
@article{obaid2026wemg,
  title   = {Weight-Space Electromyography: Diagnostic Boundaries of Static MoE Inspection and Self-Prior Mask-Aware Expert Surgery},
  author  = {Obaid, Hasan Hafedh},
  year    = {2026},
  journal = {Preprint},
  url     = {https://github.com/os1-research/W-EMG}
}
```
