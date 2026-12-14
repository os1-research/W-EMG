# Weight-Space Electromyography (W-EMG)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-15%20passed-brightgreen.svg)](tests/test_cone_surgery.py)

**Official code, experimental artifacts, and preprint for:**
> **Weight-Space Electromyography: Diagnostic Boundaries of Static MoE Inspection and Self-Prior Mask-Aware Expert Surgery**  
> *Hasan Hafedh Obaid* (2026)

---

## Overview

**W-EMG** provides a unified, zero-calibration-data toolkit for **static weight-space tomography**, **contextual gate wake-up auditing**, and **calibration-free Mixture-of-Experts (MoE) pruning** across both dense Transformers (`Qwen2.5-1.5B`, `SmolLM2-1.7B`, `Pythia-1B`) and sparse MoE architectures (`allenai/OLMoE-1B-7B-0924`, `ibm-granite/granite-3.1-3b-a800m-base`).

Across dual-MoE evaluations (128 unselected experts per model across all layers and multi-domain perplexity benchmarks on WikiText-2, Code, and Math), W-EMG establishes:

1. **Zero-Inference Router Tomography (`RMSNorm-Calibrated`) & Architectural Boundary:**  
   Reading normalized input embeddings through router weights steers unselected experts in **untied** `OLMoE-1B-7B` at **0.5495** `[0.4876, 0.6120]` (`p = 1.94e-9` vs. `ExpertLens (W_U)` at **0.2637**, and `p = 1.67e-17` vs. random at **0.1178**). On **tied-embedding** `Granite-3.1-3B`, static router projection reaches **0.3906** vs. **0.4069** (`p = 0.235`, `p = 2.55e-12` vs. random at **0.1732**), characterizing when untied vs. tied input spaces separate static router probes.
2. **Self-Prior Mask-Aware Expert Surgery (Calibration-Free):**  
   By probing the model with its own synthetic self-prior sequences and ranking experts via **routing-mask-aware** pruning saliency (`Self-Prior Mask`), W-EMG outperforms zero-shot static norms (`Frobenius`, `Analytic-SFE`, `AIMER`), 10-seed random pruning, and external single-domain `REAP-WT2` across multi-domain perplexity (`WT2`, `Code`, `Math` GeoMean) at `12.5%`, `25.0%`, and `37.5%` sparsity—without external calibration corpora.
3. **Dense Contextual Gate Wake-Up vs. Dead-Neuron Myth:**  
   Auditing `578,560` neurons across `Qwen2.5-1.5B`, `SmolLM2-1.7B`, and `Pythia-1B` reveals `0.0%` clinically dead neurons under contextual wake-up (`91.7%`–`100.0%` unlock rates; `2.33x`–`32.57x` wake-up gains) alongside high late-layer static output vocabulary correlation (`r = 0.860`–`0.988`).

---

## Visual Summary

| 4-Way Router Tomography | Regime Inversion & Self-Prior | Mask-Aware vs. REAP & Pareto |
| :---: | :---: | :---: |
| ![4-Way Router Tomography](results/figures/fig1_tomography_4way.png) | ![Regime Inversion & Self-Prior](results/figures/fig2_regime_inversion_and_self_prior.png) | ![Mask vs REAP & Pareto](results/figures/fig3_mask_vs_reap_ablation_and_pareto.png) |

---

## Key Quantitative Results

### 1. 4-Way Router Tomography (`n = 128` Unselected Experts / Model, All Layers)

| Model | Embedding | W-EMG RMSNorm `[95% CI]` | Gain-Only | Raw `W_E` | ExpertLens (`W_U`) | Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OLMoE-1B-7B` | Untied | **0.5495** `[0.4876, 0.6120]` | 0.4863 (`p=2.08e-3`) | 0.5046 (`p=0.017`) | 0.2637 (`p=1.94e-9`) | 0.1178 (`p=1.67e-17`) |
| `Granite-3.1-3B` | Tied | 0.3906 `[0.3333, 0.4486]` | 0.3887 (`p=0.519`) | 0.4069 (`p=0.235`) | 0.4069 (`p=0.235`) | 0.1732 (`p=2.55e-12`) |

### 2. Multi-Domain MoE Expert Pruning (`GeoMean` of `WT2` / `Code` / `Math` Perplexity $\downarrow$)

Baselines (`0%` pruned): `OLMoE-1B-7B` = **5.226** (`WT2 10.209`, `Code 3.040`, `Math 4.600`); `Granite-3.1-3B` = **3.984** (`WT2 7.774`, `Code 2.936`, `Math 2.772`).

| Sparsity | Method | OLMoE GeoMean | OLMoE Breakdown (`WT2 / Code / Math`) | Granite GeoMean | Granite Breakdown (`WT2 / Code / Math`) |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **12.5%** | `REAP-WT2` (WT2-calibrated) | 7.633 | Code `7.894` | 4.623 | — |
| **12.5%** | `AIMER` | 6.066 | — | 4.495 | — |
| **12.5%** | `Frobenius` / `Analytic-SFE` | 6.987 / 6.826 | — | 4.829 / 5.140 | — |
| **12.5%** | `Random (10-seed)` | 6.293 | — | 5.331 | — |
| **12.5%** | `Self-Prior REAP` | 6.274 | — | 4.452 | — |
| **12.5%** | **`Self-Prior Mask` (Ours)** | 6.242 | Code `3.284` | **4.418** | `9.153 / 3.215 / 2.930` |
| **25.0%** | `REAP-WT2` (WT2-calibrated) | 9.763 | Code `11.063` | 5.827 | Code `5.209` |
| **25.0%** | `AIMER` | 7.857 | — | 17.629 | WT2 `84.300` |
| **25.0%** | `Frobenius` / `Analytic-SFE` | 13.687 / 13.707 | Frobenius WT2 `41.764` | 6.895 / 10.783 | — |
| **25.0%** | `Random (10-seed)` | 8.140 | WT2 `18.809` | 11.414 | WT2 `26.373` |
| **25.0%** | `Self-Prior REAP` | 8.907 | — | 5.400 | — |
| **25.0%** | **`Self-Prior Mask` (Ours)** | 8.382 | WT2 `21.479`, Code **`3.627`** | **5.146** | `11.656 / 3.695 / 3.165` |
| **37.5%** | `REAP-WT2` (WT2-calibrated) | 17.210 | WT2 `19.126`, Code `27.526` | 8.498 | WT2 `17.311`, Code `7.256` |
| **37.5%** | `AIMER` | 14.343 | — | 140.645 | WT2 `590.101` |
| **37.5%** | `Frobenius` / `Analytic-SFE` | 60.331 / 58.109 | Frobenius WT2 `102.378` | 14.327 / 97.504 | Frobenius WT2 `40.885` |
| **37.5%** | `Random (10-seed)` | 13.155 | WT2 `34.494` | 116.926 | WT2 `279.037` |
| **37.5%** | `Self-Prior REAP` | 14.704 | — | 7.267 | — |
| **37.5%** | **`Self-Prior Mask` (Ours)** | **12.119** | `36.687 / 4.323 / 11.223` | **6.895** | `16.816 / 4.993 / 3.904` |

### 3. Dense Model Diagnostics (`wemg_v3_summary.json`)

| Model | Neurons | Scan Time | Sinks | Dead / Unlock Rate | Wakeup Gain (`p`) | Late / Early `r` |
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
├── tests/
│   └── test_cone_surgery.py   # Unit & invariance tests (15 passed)
├── results/
│   ├── v4_olmoe.json          # Complete v4 tomography + pruning results for OLMoE-1B-7B
│   ├── v4_granite.json        # Complete v4 tomography + pruning results for Granite-3.1-3B
│   ├── v4_granite_run1_iso.json
│   ├── wemg_v3_summary.json   # Dense model diagnostics summary
│   └── figures/               # PNG figure previews for GitHub & documentation
└── paper/
    ├── main.tex               # Preprint LaTeX source
    ├── tables_generated.tex   # Auto-generated LaTeX tables from JSON results
    ├── references.bib         # 42-entry bibliography
    ├── generate_v4_figures.py
    ├── build_tables.py
    ├── verify_numbers.py      # 100% numeric consistency checker against JSON artifacts
    ├── W-EMG_Preprint.pdf     # Compiled preprint PDF
    └── figures/               # Publication vector PDF figures
```

---

## Quickstart & Reproducibility

### 1. Run Unit Tests
```bash
PYTHONPATH=src pytest -v
```
All **15** unit tests in [`tests/test_cone_surgery.py`](tests/test_cone_surgery.py) pass without GPU dependencies.

### 2. Verify All Paper Numbers Against JSON Results
```bash
python3 paper/verify_numbers.py
```

### 3. Regenerate Publication Figures & LaTeX Tables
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
