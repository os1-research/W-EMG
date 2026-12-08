# Weight-Space Electromyography (W-EMG)

*Zero-Inference Router Tomography, Contextual Gate Wake-Up, and Calibration-Free MoE Surgery*

[![Preprint PDF](https://img.shields.io/badge/Preprint-paper%2FW--EMG__Preprint.pdf-b31b1b.svg)](paper/W-EMG_Preprint.pdf)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

> **[Read the Preprint PDF (`paper/W-EMG_Preprint.pdf`)](paper/W-EMG_Preprint.pdf)**  
> **Author:** Hasan Hafedh Obaid ([`hassan.h.obaid@gmail.com`](mailto:hassan.h.obaid@gmail.com)) — Independent Researcher  
> **Licensing:** Source code under [MIT](LICENSE); manuscript and figures under CC-BY-4.0.

---

## Overview & Key Empirical Highlights

**Weight-Space Electromyography (W-EMG)** is a unified diagnostic and surgical framework that assays static parameter geometry offline, verifies silent-unit excitability via smooth strictly-positive-derivative `Reverse-Clamp` and Straight-Through `PEZ`, and evaluates calibration-free pruning across four open-weight model families (`Qwen2.5-1.5B`, `SmolLM2-1.7B`, `Pythia-1B`, and `OLMoE-1B-7B-0924`):

- **8.44 s Zero-Inference MoE Tomography (`allenai/OLMoE-1B-7B-0924`):** Maps all `1,024` experts (`16 × 64`) with **0 forward passes** via $\mathrm{Norm}_l(W_E) W_{\text{router}}^{(l)\top}$, steering live Top-8 routing at **88.3%** (vs. `7.3%` random and `12.5%` uniform baselines) and waking dormant experts (`18.4% -> 57.8%`).
- **Consistent Calibration-Free MoE Pruning Win Over `AIMER (2026)`:** Outperforms `AIMER` across every budget (`8–128` experts) on contiguous `WikiText-2` (`16,352` target tokens, baseline `PPL = 10.207`) under both pre-graft weight zeroing (`12.608` vs. `15.989` PPL) and true reversible router-masked pruning (`13.294` vs. `15.665` PPL), backed by an analytical proof showing why internal weight-concentration metrics collapse toward $\sqrt{2/\pi} \approx 0.79788$ under Gaussian weights.
- **0.0% True Clinical Neuron Death (`Qwen2.5-1.5B`, `SmolLM2-1.7B`, `Pythia-1B`):** Exact symmetric norm-sphere ceilings paired with smooth strictly-positive-derivative `Reverse-Clamp` + Straight-Through `PEZ` and strict position-matched controls establish **`0.0%` true clinical death** (`91.7%–100.0%` contextual unlock) across both `SwiGLU` and `GELU+Bias`, eliminating naive `clamp_min(0)` zero-gradient traps.
- **Causal Depth Duality & Post-Attention Sinks:** Full-vocabulary causal clamping validates late-half output poles at $r = 0.860\text{--}0.988$ (vs. $0.191\text{--}0.318$ in early scaffolding blocks), while a $<2\text{ s}$ micro-pass isolates post-attention positional/BOS massive-activation sinks ($\mathrm{CV}_{\mathrm{live}} \approx 3.64$, up to `54` channels firing at `4,928.0` with flat `0.091` unembedding kurtosis).

---

## Visual Gallery

### Zero-Inference MoE Router Specialization & Live Steering (`OLMoE-1B-7B-0924`)
![OLMoE Expert Atlas and Live Routing](results/figures/fig4_olmoe_expert_atlas.png)

### Calibration-Free MoE Surgery vs. `AIMER (2026)` (`WikiText-2`, `16,352` Tokens)
![OLMoE Safe Grafting and Router-Masked Pruning](results/figures/fig6_olmoe_safe_grafting_ablation.png)

### True Clinical Death (`0.0%`) & Position-Matched Contextual `AND`-Gate Synergy
![SwiGLU AND-Gate vs GELU Death](results/figures/fig5_swiglu_and_gate_vs_gelu_death.png)

---

## Verified Quantitative Results (`results/wemg_v3_summary.json`)

### Table 1: Cross-Family Diagnostic & Causal Validation Summary

| Metric / Diagnostic Pillar | `Qwen2.5-1.5B` | `SmolLM2-1.7B` | `Pythia-1B` | `OLMoE-1B-7B-0924` |
| :--- | :---: | :---: | :---: | :---: |
| **MLP / Normalization** | SwiGLU / `Qwen2RMS` | SwiGLU / `LlamaRMS` | GELU+Bias / `LN` | 64-Exp MoE / `OlmoeRMS` |
| **Zero-Centered `RMSNorm` (`1+w`)** | No (Raw $w$) | No (Raw $w$) | N/A (`LayerNorm`) | No (Raw $w$) |
| **Scanned Units / Vocab $V$** | 250,880 / 151,936 | 196,608 / 49,152 | 131,072 / 50,304 | 1,024 exp / 50,304 |
| **Phase 1 Scan Time (`0` Fwd)** | **173.76 s** (`1,444/s`) | **31.74 s** (`6,194/s`) | **21.58 s** (`6,074/s`) | **8.44 s** (Atlas) |
| **Structural Sinks (Static / Live)** | `0 / 54` | `0 / 13` | `0 / 1` | `0 / 0` |
| **True Clinical Death Rate (E2E)** | **0.0%** | **0.0%** | **0.0%** | — |
| **Contextual `AND`-Gate Unlock Rate** | **91.7%** | **100.0%** | **100.0%** | — |
| **Dormant Wake-Up Win / Gain** | 50.0% (`3.58×`) | 55.0% (`2.33×`) | 90.0% (`32.57×`) | Top-8: **88.3%** vs 7.3% |
| **Dormant Wake-Up $p$ (Std / Rand)** | `3.54e-4` / `9.54e-7` | `1.81e-5` / `9.54e-7` | `1.91e-6` / `1.91e-6` | Dormant: `18.4% -> 57.8%` |
| **Pos-Matched Synergy ($p$-value)** | `1.88×` (`8.34e-6`) | `1.20×` (`0.273`) | `1.53×` (`0.003`) | — |
| **Causal Late Pearson $r$ [95% CI]** | **0.942** `[0.931, 0.951]` | **0.860** `[0.841, 0.880]` | **0.988** `[0.979, 0.996]` | — |
| **Causal Late Spearman $\rho$ [95% CI]** | 0.911 `[0.893, 0.926]` | 0.793 `[0.766, 0.823]` | 0.976 `[0.956, 0.992]` | — |
| **Causal Late Top-1% Hit / Early $r$** | 100.0% / 0.310 | 99.6% / 0.191 | 100.0% / 0.318 | — |

### Table 2: Calibration-Free MoE Surgery on `OLMoE-1B-7B-0924` (`WikiText-2`, Baseline `PPL = 10.207`)

#### Panel A: Pre-Graft Weight Zeroing (Modular Safe-Room Readiness)

| Method / Selection Criterion | 8 exp | 16 exp | 32 exp | 64 exp | 128 exp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **W-EMG Safe Rooms (`L3–L15`)** | 10.274 | 10.436 | 10.766 | 11.396 | **12.608** |
| `AIMER (2026, All L0–L15)` | 10.412 | 10.634 | 10.981 | 11.849 | 15.989 |
| `AIMER (2026, L3–L15)` | 10.437 | 10.605 | 10.967 | 11.751 | 15.825 |
| Frobenius Energy Only (`L3–L15`) | **10.211** | **10.246** | **10.597** | **11.167** | 14.373 |
| Random (`L3–L15`, 3 seeds) | 10.334 ± 0.017 | 10.425 ± 0.028 | 10.722 ± 0.159 | 11.860 ± 0.568 | 13.475 ± 0.909 |
| W-EMG High-Impact (`L3–L15`) | 10.395 | 10.503 | 10.966 | 12.087 | 14.278 |
| Early Specialists (`L0–L2`) | 10.312 | 10.372 | 10.664 | 11.930 | 16.451 |

#### Panel B: True Router-Masked Expert Pruning (Reversible Top-8 Logit Mask)

| Method / Selection Criterion | 8 exp | 16 exp | 32 exp | 64 exp | 128 exp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **W-EMG Safe Rooms (`L3–L15`)** | 10.288 | 10.459 | 10.788 | **11.527** | **13.294** |
| `AIMER (2026, All L0–L15)` | 10.400 | 10.607 | 10.937 | 11.730 | 15.665 |
| `AIMER (2026, L3–L15)` | 10.437 | 10.577 | 10.932 | 11.635 | 15.624 |
| Frobenius Energy Only (`L3–L15`) | **10.230** | **10.269** | **10.701** | 11.539 | 15.650 |
| Random (`L3–L15`, 3 seeds) | 10.335 ± 0.023 | 10.437 ± 0.027 | 10.727 ± 0.145 | 11.918 ± 0.603 | 13.761 ± 0.944 |

---

## Quickstart & Reproducibility

```bash
# 1. Install package & dependencies
pip install -e ".[dev]"

# 2. Run deterministic CPU mathematical & numerical hardening tests (7/7 passing)
pytest -v tests/

# 3. Run full W-EMG diagnostic & surgical suite on any CUDA GPU (16GB+ VRAM)
python -m wemg.run_suite --models qwen2.5 smollm2 pythia olmoe --output-dir results/

# 4. Regenerate publication vector figures & verify manuscript table parity
python -m wemg.plotting --results-dir results --fig-dir results/figures
python paper/verify_numbers.py
```

---

## Citation

```bibtex
@article{obaid2026wemg,
  title   = {Weight-Space Electromyography: Zero-Inference Router Tomography, Contextual Gate Wake-Up, and Calibration-Free {MoE} Surgery},
  author  = {Obaid, Hasan Hafedh},
  journal = {Preprint},
  year    = {2026}
}
```
