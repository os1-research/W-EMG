"""Phase 1: Numerically Hardened Zero-Inference Static Weight-Space Ohmmeter & MoE Expert Atlas."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import ModelAdapter, clean_token


def compute_fp64_centered_kurtosis(x: torch.Tensor, dim: int = -1, chunk_rows: int = 32768) -> torch.Tensor:
    """Two-pass numerically exact centered excess kurtosis in FP64 with bounded chunk memory."""
    if x.ndim == 2 and x.numel() > 8_000_000:
        xt = x if (dim == 0 or dim == -2) else x.t()
        N, C = xt.shape
        sum_x = torch.zeros(C, dtype=torch.float64, device=xt.device)
        for vs in range(0, N, chunk_rows):
            ve = min(N, vs + chunk_rows)
            sum_x += xt[vs:ve].to(torch.float64).sum(dim=0)
        mu = (sum_x / float(N))[None, :]
        m2_acc = torch.zeros(C, dtype=torch.float64, device=xt.device)
        m4_acc = torch.zeros(C, dtype=torch.float64, device=xt.device)
        for vs in range(0, N, chunk_rows):
            ve = min(N, vs + chunk_rows)
            diff = xt[vs:ve].to(torch.float64) - mu
            diff2 = diff * diff
            m2_acc += diff2.sum(dim=0)
            m4_acc += (diff2 * diff2).sum(dim=0)
        m2 = m2_acc / float(N)
        m4 = m4_acc / float(N)
    else:
        xd = x.to(torch.float64)
        mu = xd.mean(dim=dim, keepdim=True)
        diff = xd - mu
        diff2 = diff * diff
        m2 = diff2.mean(dim=dim)
        m4 = (diff2 * diff2).mean(dim=dim)

    zero_mask = m2 <= 1e-24
    safe_m2 = torch.where(zero_mask, torch.ones_like(m2), m2)
    kurt = (m4 / (safe_m2 * safe_m2)) - 3.0
    return torch.where(zero_mask, torch.zeros_like(kurt), kurt)


def _excess_kurtosis(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Backward-compatible wrapper returning FP64 centered excess kurtosis."""
    return compute_fp64_centered_kurtosis(x, dim=dim)


def precompute_w_u_mean_fp64(W_U: torch.Tensor, vocab_chunk_size: int = 16384) -> torch.Tensor:
    """Compute exact unembedding mean vector bar_w_U in FP64 across vocabulary chunks."""
    V = int(W_U.shape[0])
    d = int(W_U.shape[1])
    acc = torch.zeros(d, dtype=torch.float64, device=W_U.device)
    for vs in range(0, V, vocab_chunk_size):
        ve = min(V, vs + vocab_chunk_size)
        acc += W_U[vs:ve].to(torch.float64).sum(dim=0)
    return acc / float(V)


def compute_fp64_vocab_kurtosis_and_topk(
    W_U: torch.Tensor,
    U_scaled: torch.Tensor,
    w_u_mean_fp64: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    top_k: int = 8,
    b_U: torch.Tensor | None = None,
    vocab_chunk_size: int = 32768,
    use_fp16_matmul: bool = False,
) -> dict[str, torch.Tensor]:
    """Two-pass chunked matmul -> FP64-moment excess kurtosis + top-K promoted/suppressed tokens."""
    V = int(W_U.shape[0])
    B_n = int(U_scaled.shape[1])
    dev = U_scaled.device

    if w_u_mean_fp64 is None:
        w_u_mean_fp64 = precompute_w_u_mean_fp64(W_U, vocab_chunk_size=vocab_chunk_size)
    else:
        w_u_mean_fp64 = w_u_mean_fp64.to(device=dev, dtype=torch.float64)

    U_fp32 = U_scaled.to(device=dev, dtype=torch.float32)
    if use_fp16_matmul:
        col_norms = U_fp32.norm(dim=0, keepdim=True)  # [1, B_n] fp32
        nonzero_cols = col_norms > 1e-30
        safe_norms = torch.where(nonzero_cols, col_norms, torch.ones_like(col_norms))
        eff_norms_fp32 = torch.where(nonzero_cols, col_norms, torch.zeros_like(col_norms))
        U_unit_h = (U_fp32 / safe_norms).half() * nonzero_cols.half()
        U_fp64 = (U_unit_h.float() * eff_norms_fp32).to(torch.float64)
        W_U_mm = W_U if W_U.dtype == torch.float16 else W_U.half()
    else:
        U_fp64 = U_fp32.to(torch.float64)
        W_U_mm = W_U

    # Pass 1: Zero-vocab-sweep exact FP64 mean mu = bar_w_U^T @ U (+ mean bias if present)
    mu = (w_u_mean_fp64[None, :] @ U_fp64).squeeze(0)  # [B_n] fp64
    if b_U is not None:
        mu = mu + b_U.to(device=dev, dtype=torch.float64).mean()

    m2_acc = torch.zeros(B_n, dtype=torch.float64, device=dev)
    m4_acc = torch.zeros(B_n, dtype=torch.float64, device=dev)

    best_pos_vals = None
    best_pos_ids = None
    best_neg_vals = None
    best_neg_ids = None

    for vs in range(0, V, vocab_chunk_size):
        ve = min(V, vs + vocab_chunk_size)
        if use_fp16_matmul:
            Z_c = (W_U_mm[vs:ve].to(device=dev) @ U_unit_h).float() * eff_norms_fp32
        else:
            Z_c = W_U_mm[vs:ve].to(device=dev, dtype=torch.float32) @ U_fp32  # [C_v, B_n] fp32
        if b_U is not None:
            Z_c = Z_c + b_U[vs:ve].to(device=dev, dtype=torch.float32)[:, None]

        delta_c = Z_c.to(torch.float64) - mu[None, :]
        delta_c2 = delta_c * delta_c
        m2_acc += delta_c2.sum(dim=0)
        m4_acc += (delta_c2 * delta_c2).sum(dim=0)

        if top_k > 0:
            if valid_mask is not None:
                vm_c = valid_mask[vs:ve].to(device=dev)[:, None]
                z_pos = Z_c.masked_fill(~vm_c, -1e30)
                z_neg = Z_c.masked_fill(~vm_c, 1e30)
            else:
                z_pos = Z_c
                z_neg = Z_c

            k_loc = min(top_k, ve - vs)
            pv, pi_loc = torch.topk(z_pos, k=k_loc, dim=0, largest=True)
            nv, ni_loc = torch.topk(z_neg, k=k_loc, dim=0, largest=False)
            pi = pi_loc + vs
            ni = ni_loc + vs

            if best_pos_vals is None:
                best_pos_vals, best_pos_ids = pv, pi
                best_neg_vals, best_neg_ids = nv, ni
            else:
                cat_pv = torch.cat([best_pos_vals, pv], dim=0)
                cat_pi = torch.cat([best_pos_ids, pi], dim=0)
                top_pv, sel_p = torch.topk(cat_pv, k=min(top_k, cat_pv.shape[0]), dim=0, largest=True)
                best_pos_vals = top_pv
                best_pos_ids = torch.gather(cat_pi, 0, sel_p)

                cat_nv = torch.cat([best_neg_vals, nv], dim=0)
                cat_ni = torch.cat([best_neg_ids, ni], dim=0)
                top_nv, sel_n = torch.topk(cat_nv, k=min(top_k, cat_nv.shape[0]), dim=0, largest=False)
                best_neg_vals = top_nv
                best_neg_ids = torch.gather(cat_ni, 0, sel_n)

    m2 = m2_acc / float(V)
    m4 = m4_acc / float(V)
    zero_mask = m2 <= 1e-24
    safe_m2 = torch.where(zero_mask, torch.ones_like(m2), m2)
    kurt_fp64 = (m4 / (safe_m2 * safe_m2)) - 3.0
    kurt_fp64 = torch.where(zero_mask, torch.zeros_like(kurt_fp64), kurt_fp64)
    std_fp64 = m2.clamp_min(0.0).sqrt()

    out: dict[str, torch.Tensor] = {
        "kurtosis_fp64": kurt_fp64,
        "std_fp64": std_fp64,
    }
    if top_k > 0 and best_pos_ids is not None and best_neg_ids is not None:
        out["top_prom_ids"] = best_pos_ids.t()
        out["top_supp_ids"] = best_neg_ids.t()
    return out


def detect_static_structural_sinks(
    trig_std: np.ndarray,
    trig_mean_abs: np.ndarray,
    cos_gate_ebar: np.ndarray | None = None,
    cos_up_ebar: np.ndarray | None = None,
) -> np.ndarray:
    """Section 2.2.1 Zero-Inference Static Massive-Activation / Bias-Sink Classifier."""
    cv_vocab = trig_std / (trig_mean_abs + 1e-8)
    med_mean = float(np.median(trig_mean_abs))
    is_sink = (cv_vocab < 0.35) & (trig_mean_abs > 10.0 * med_mean)
    if cos_gate_ebar is not None and cos_up_ebar is not None:
        is_sink = is_sink | ((np.abs(cos_gate_ebar) > 0.80) & (np.abs(cos_up_ebar) > 0.80))
    return is_sink.astype(bool)


def compute_swiglu_sphere_ceiling(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    gamma_l: torch.Tensor,
    hidden_size: int,
    n_angles: int = 512,
) -> torch.Tensor:
    """Exact 2D-subspace global optimum of |SiLU(h @ w_g) * (h @ w_u)| on the RMSNorm sphere."""
    wg_eff = W_gate.float() * gamma_l.float()[None, :]
    wu_eff = W_up.float() * gamma_l.float()[None, :]
    scale_d = math.sqrt(hidden_size)
    a_sph = scale_d * wg_eff.norm(dim=1)
    b_sph = scale_d * wu_eff.norm(dim=1)
    c_sph = F.cosine_similarity(wg_eff, wu_eff, dim=1).clamp(-1.0, 1.0)
    s_sph = (1.0 - c_sph.pow(2)).clamp_min(0.0).sqrt()
    theta = torch.linspace(0.0, 2.0 * math.pi, n_angles + 1, device=wg_eff.device)[:-1]
    cos_t = torch.cos(theta)[None, :]
    sin_t = torch.sin(theta)[None, :]
    g_theta = a_sph[:, None] * cos_t
    u_theta = b_sph[:, None] * (c_sph[:, None] * cos_t + s_sph[:, None] * sin_t)
    return (F.silu(g_theta) * u_theta).abs().amax(dim=1)


def compute_gelu_layernorm_ceiling(
    W_in: torch.Tensor,
    b_in: torch.Tensor,
    gamma_l: torch.Tensor,
    beta_l: torch.Tensor | None,
    hidden_size: int,
) -> torch.Tensor:
    """Exact Cauchy-Schwarz global maximum of GELU(h @ w_in + b_in)^+ on the LayerNorm sphere."""
    wi_eff = W_in.float() * gamma_l.float()[None, :]
    wi_perp = wi_eff - wi_eff.mean(dim=1, keepdim=True)
    if beta_l is not None:
        b_eff = b_in.float() + (W_in.float() @ beta_l.float())
    else:
        b_eff = b_in.float()
    z_sphere = math.sqrt(hidden_size) * wi_perp.norm(dim=1) + b_eff
    return F.gelu(z_sphere).clamp_min(0.0)


def compute_aimer_score(tensor: torch.Tensor) -> float:
    """Single-tensor weight concentration: mean(|W|) / RMS(W)."""
    mf = tensor.float()
    return float((mf.abs().mean() / (mf.pow(2).mean().sqrt() + 1e-12)).item())


def compute_aimer_concat_score(W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor) -> float:
    """Exact AIMER (Liu et al., 2026) score over concatenated [W_gate, W_up, W_down] weights."""
    w_all = torch.cat([W_gate.float().reshape(-1), W_up.float().reshape(-1), W_down.float().reshape(-1)])
    return float((w_all.abs().mean() / (w_all.pow(2).mean().sqrt() + 1e-12)).item())


def compute_expert_frobenius(W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor) -> float:
    """Exact combined expert Frobenius norm sqrt(||W_g||_F^2 + ||W_u||_F^2 + ||W_d||_F^2)."""
    sq = W_gate.float().pow(2).sum() + W_up.float().pow(2).sum() + W_down.float().pow(2).sum()
    return float(sq.sqrt().item())


def _classify_tokens(tokens: list[str]) -> str:
    """Heuristic domain tag from decoded top trigger tokens (purely descriptive)."""
    joined = " ".join(tokens)
    lower = joined.lower()
    non_ascii = sum(1 for ch in joined if ord(ch) > 127)
    digits = sum(1 for ch in joined if ch.isdigit())
    code_hits = sum(
        1
        for kw in ["def ", "return", "self", "import", "=>", "->", "==", "!=", "();", "{", "}", "const ", "var ", "null", "int ", "void"]
        if kw in lower
    )
    math_hits = sum(1 for kw in ["sum", "frac", "sqrt", "integral", "latex", "\\", "+", "=", "<", ">", "^"] if kw in lower)
    punct = sum(1 for ch in joined if ch in ".,;:!?\"'()-[]/\\")

    if non_ascii >= max(4, len(joined) // 5):
        return "Multilingual/Non-ASCII"
    if code_hits >= 2:
        return "Code/Syntax"
    if digits >= max(5, len(joined) // 6) or math_hits >= 3:
        return "Math/Numbers"
    if punct >= max(10, len(joined) // 3):
        return "Punctuation/Format"
    if sum(1 for t in tokens if t.strip().isupper() and len(t.strip()) >= 2) >= max(4, len(tokens) // 3):
        return "Acronyms/Uppercase"
    return "Lexical/Semantic"


@torch.no_grad()
def run_static_ohmmeter(
    adapter: ModelAdapter,
    device: torch.device,
    top_k: int = 8,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Scan every MLP neuron across all layers with ZERO forward passes."""
    t0 = time.perf_counter()
    L = adapter.num_layers
    I = adapter.intermediate_size
    V = adapter.vocab_size

    use_fp16_mm = device.type == "cuda"
    W_E = adapter.get_W_E(device=device, dtype=torch.float16 if use_fp16_mm else torch.float32)
    W_U = adapter.get_W_U(device=device, dtype=torch.float16 if use_fp16_mm else torch.float32)
    b_U = adapter.get_lm_head_bias(device=device, dtype=torch.float32)
    w_u_mean_fp64 = precompute_w_u_mean_fp64(W_U, vocab_chunk_size=4096)

    final_norm = adapter.get_final_norm()
    gamma_f = final_norm.weight.to(device=device, dtype=torch.float32)
    valid_mask = adapter.valid_vocab_mask.to(device=device)

    out_kurtosis = np.zeros((L, I), dtype=np.float32)
    out_std = np.zeros((L, I), dtype=np.float32)
    norm_down = np.zeros((L, I), dtype=np.float32)
    norm_down_scaled = np.zeros((L, I), dtype=np.float32)
    a_sphere_exact = np.zeros((L, I), dtype=np.float32)
    drive_sphere_exact = np.zeros((L, I), dtype=np.float32)
    trig_kurtosis = np.zeros((L, I), dtype=np.float32)
    trig_max = np.zeros((L, I), dtype=np.float32)
    trig_abs_max = np.zeros((L, I), dtype=np.float32)
    trig_mean_abs = np.zeros((L, I), dtype=np.float32)
    trig_std = np.zeros((L, I), dtype=np.float32)
    trig_cv_vocab = np.zeros((L, I), dtype=np.float32)
    trig_rms = np.zeros((L, I), dtype=np.float32)
    trig_pos_frac = np.zeros((L, I), dtype=np.float32)
    unigram_energy = np.zeros((L, I), dtype=np.float32)
    vocab_mean_energy = np.zeros((L, I), dtype=np.float32)
    vocab_rms_energy = np.zeros((L, I), dtype=np.float32)
    structural_energy = np.zeros((L, I), dtype=np.float32)
    cos_gate_up = np.zeros((L, I), dtype=np.float32)
    bias_z = np.zeros((L, I), dtype=np.float32)
    static_sink_mask = np.zeros((L, I), dtype=bool)

    top_prom_ids = np.zeros((L, I, top_k), dtype=np.int32)
    top_supp_ids = np.zeros((L, I, top_k), dtype=np.int32)
    top_trig_ids = np.zeros((L, I, top_k), dtype=np.int32)

    layer_summaries = []

    for l in range(L):
        pre_norm = adapter.get_pre_mlp_norm(l)
        gamma_l = pre_norm.weight.to(device=device, dtype=torch.float32)
        E_norm = pre_norm.apply(W_E)  # [V, d] fp16 on CUDA / fp32 on CPU
        e_bar = E_norm.float().mean(dim=0)    # [d] fp32
        weights = adapter.get_mlp_weights(l, device=device, dtype=torch.float32)

        cos_g_ebar = None
        cos_u_ebar = None
        if adapter.arch_type == "swiglu":
            W_gate = weights["W_gate"]  # [I, d]
            W_up = weights["W_up"]      # [I, d]
            W_down = weights["W_down"]  # [d, I]
            wd_f = W_down
            if final_norm.kind == "layernorm":
                wd_f = wd_f - wd_f.mean(dim=0, keepdim=True)
            wd_scaled_full = wd_f * gamma_f[:, None]
            nd = W_down.norm(dim=0)
            nd_scaled = wd_scaled_full.norm(dim=0)
            norm_down[l] = nd.cpu().numpy()
            norm_down_scaled[l] = nd_scaled.cpu().numpy()
            cos_gate_up[l] = F.cosine_similarity(W_gate, W_up, dim=1).cpu().numpy()
            cos_g_ebar = F.cosine_similarity(W_gate, e_bar[None, :], dim=1).cpu().numpy()
            cos_u_ebar = F.cosine_similarity(W_up, e_bar[None, :], dim=1).cpu().numpy()

            wg_eff = W_gate * gamma_l[None, :]
            wu_eff = W_up * gamma_l[None, :]
            structural_energy[l] = (wg_eff.norm(dim=1) * wu_eff.norm(dim=1) * nd).cpu().numpy()

            a_sphere = compute_swiglu_sphere_ceiling(W_gate, W_up, gamma_l, adapter.hidden_size, n_angles=512)
            a_sphere_exact[l] = a_sphere.cpu().numpy()
            drive_sphere_exact[l] = (a_sphere * nd_scaled).cpu().numpy()
        else:
            W_in = weights["W_in"]      # [I, d]
            b_in = weights["b_in"]      # [I]
            W_down = weights["W_out"]   # [d, I]
            wd_f = W_down
            if final_norm.kind == "layernorm":
                wd_f = wd_f - wd_f.mean(dim=0, keepdim=True)
            wd_scaled_full = wd_f * gamma_f[:, None]
            nd = W_down.norm(dim=0)
            nd_scaled = wd_scaled_full.norm(dim=0)
            norm_down[l] = nd.cpu().numpy()
            norm_down_scaled[l] = nd_scaled.cpu().numpy()
            wi_eff = W_in * gamma_l[None, :]
            wi_eff_norm = wi_eff.norm(dim=1)
            bias_z[l] = (b_in / (wi_eff_norm + 1e-8)).cpu().numpy()
            eff_cap = F.gelu(3.0 * wi_eff_norm + b_in).clamp_min(0.0)
            structural_energy[l] = (eff_cap * nd).cpu().numpy()

            beta_l = pre_norm.bias.to(device=device, dtype=torch.float32) if pre_norm.bias is not None else None
            a_sphere = compute_gelu_layernorm_ceiling(W_in, b_in, gamma_l, beta_l, adapter.hidden_size)
            a_sphere_exact[l] = a_sphere.cpu().numpy()
            drive_sphere_exact[l] = (a_sphere * nd_scaled).cpu().numpy()

        E_norm_h = E_norm.half()
        for s in range(0, I, chunk_size):
            e = min(I, s + chunk_size)

            # Pole 2: Exact Two-Pass Centered FP64 Vocab Excess Kurtosis + Top-K Tokens
            vp = compute_fp64_vocab_kurtosis_and_topk(
                W_U=W_U,
                U_scaled=wd_scaled_full[:, s:e],
                w_u_mean_fp64=w_u_mean_fp64,
                valid_mask=valid_mask,
                top_k=top_k,
                b_U=b_U,
                vocab_chunk_size=16384,
                use_fp16_matmul=use_fp16_mm,
            )
            out_kurtosis[l, s:e] = vp["kurtosis_fp64"].cpu().numpy().astype(np.float32)
            out_std[l, s:e] = vp["std_fp64"].cpu().numpy().astype(np.float32)
            top_prom_ids[l, s:e] = vp["top_prom_ids"].cpu().numpy().astype(np.int32)
            top_supp_ids[l, s:e] = vp["top_supp_ids"].cpu().numpy().astype(np.int32)

            # Pole 1: Trigger / Input sensitivity across E_norm (matmul fp16 -> moments fp64)
            if adapter.arch_type == "swiglu":
                g_pre = (E_norm_h @ W_gate[s:e].half().t()).float()
                u_pre = (E_norm_h @ W_up[s:e].half().t()).float()
                a_trig = F.silu(g_pre) * u_pre  # [V, C]
                a_amp = a_trig.abs()
            else:
                a_trig = F.gelu((E_norm_h @ W_in[s:e].half().t()).float() + b_in[s:e][None, :])
                a_amp = a_trig.clamp_min(0.0)

            tk = compute_fp64_centered_kurtosis(a_trig, dim=0)
            tmax, _ = a_trig.max(dim=0)
            tabs, _ = a_amp.max(dim=0)
            tmean = a_trig.abs().mean(dim=0)
            tstd = a_trig.std(dim=0, unbiased=False)
            trms = a_amp.pow(2).mean(dim=0).sqrt()
            pfrac = (a_trig > 0).float().mean(dim=0)

            trig_kurtosis[l, s:e] = tk.cpu().numpy().astype(np.float32)
            trig_max[l, s:e] = tmax.cpu().numpy()
            trig_abs_max[l, s:e] = tabs.cpu().numpy()
            trig_mean_abs[l, s:e] = tmean.cpu().numpy()
            trig_std[l, s:e] = tstd.cpu().numpy()
            trig_rms[l, s:e] = trms.cpu().numpy()
            trig_pos_frac[l, s:e] = pfrac.cpu().numpy()

            masked_trig = a_amp.masked_fill(~valid_mask[:, None], -1e9)
            _, tids = torch.topk(masked_trig, k=top_k, dim=0, largest=True)
            top_trig_ids[l, s:e] = tids.t().cpu().numpy().astype(np.int32)

        trig_cv_vocab[l] = trig_std[l] / (trig_mean_abs[l] + 1e-8)
        static_sink_mask[l] = detect_static_structural_sinks(
            trig_std[l], trig_mean_abs[l], cos_g_ebar, cos_u_ebar
        )

        unigram_energy[l] = trig_abs_max[l] * norm_down[l]
        vocab_mean_energy[l] = trig_mean_abs[l] * norm_down[l]
        vocab_rms_energy[l] = trig_rms[l] * norm_down[l]
        dead_cand = int(np.sum(vocab_mean_energy[l] < 0.05 * np.median(vocab_mean_energy[l])))
        layer_summaries.append(
            {
                "layer": l,
                "median_out_kurtosis": float(np.median(out_kurtosis[l])),
                "p99_out_kurtosis": float(np.percentile(out_kurtosis[l], 99)),
                "median_trig_kurtosis": float(np.median(trig_kurtosis[l])),
                "median_structural_energy": float(np.median(structural_energy[l])),
                "median_unigram_energy": float(np.median(unigram_energy[l])),
                "dead_candidate_count": dead_cand,
                "structural_sink_count": int(static_sink_mask[l].sum()),
            }
        )

    scan_seconds = time.perf_counter() - t0
    layer_med_drive = np.median(drive_sphere_exact, axis=1, keepdims=True)
    model_wide_dead_sphere_pct = float(100.0 * np.mean(drive_sphere_exact < 0.05 * layer_med_drive))
    model_wide_vocab_silent_pct = float(100.0 * np.mean(trig_abs_max < 1e-3))

    showcase = []
    energy_ok = structural_energy > np.percentile(structural_energy, 30)
    combo_score = np.where(
        energy_ok & (~static_sink_mask),
        np.log1p(np.maximum(out_kurtosis, 0.0)) * np.log1p(np.maximum(trig_kurtosis, 0.0)),
        -1.0,
    )
    thirds = [
        ("early", range(0, max(1, L // 3))),
        ("middle", range(max(1, L // 3), max(2, 2 * L // 3))),
        ("late", range(max(2, 2 * L // 3), L)),
    ]
    for zone, l_range in thirds:
        sub = combo_score[list(l_range)]
        flat_idx = np.argsort(sub.ravel())[::-1][:4]
        l_list = list(l_range)
        for fi in flat_idx:
            rl = int(fi // I)
            ni = int(fi % I)
            gl = l_list[rl]
            t_toks = [clean_token(adapter.tokenizer, int(t)) for t in top_trig_ids[gl, ni, :6]]
            p_toks = [clean_token(adapter.tokenizer, int(t)) for t in top_prom_ids[gl, ni, :6]]
            s_toks = [clean_token(adapter.tokenizer, int(t)) for t in top_supp_ids[gl, ni, :4]]
            showcase.append(
                {
                    "zone": zone,
                    "layer": gl,
                    "neuron": ni,
                    "out_kurtosis": float(out_kurtosis[gl, ni]),
                    "trig_kurtosis": float(trig_kurtosis[gl, ni]),
                    "structural_energy": float(structural_energy[gl, ni]),
                    "domain_tag": _classify_tokens(t_toks + p_toks),
                    "trigger_tokens": t_toks,
                    "promoted_tokens": p_toks,
                    "suppressed_tokens": s_toks,
                }
            )

    del W_E, W_U
    torch.cuda.empty_cache()

    return {
        "scan_seconds": float(scan_seconds),
        "num_layers": L,
        "intermediate_size": I,
        "total_neurons": L * I,
        "vocab_size": V,
        "arrays": {
            "out_kurtosis": out_kurtosis,
            "out_std": out_std,
            "norm_down": norm_down,
            "norm_down_scaled": norm_down_scaled,
            "a_sphere_exact": a_sphere_exact,
            "drive_sphere_exact": drive_sphere_exact,
            "trig_kurtosis": trig_kurtosis,
            "trig_max": trig_max,
            "trig_abs_max": trig_abs_max,
            "trig_mean_abs": trig_mean_abs,
            "trig_std": trig_std,
            "trig_cv_vocab": trig_cv_vocab,
            "trig_rms": trig_rms,
            "trig_pos_frac": trig_pos_frac,
            "unigram_energy": unigram_energy,
            "vocab_mean_energy": vocab_mean_energy,
            "vocab_rms_energy": vocab_rms_energy,
            "structural_energy": structural_energy,
            "cos_gate_up": cos_gate_up,
            "bias_z": bias_z,
            "static_sink_mask": static_sink_mask,
            "structural_sink_mask": static_sink_mask.copy(),
            "top_prom_ids": top_prom_ids,
            "top_supp_ids": top_supp_ids,
            "top_trig_ids": top_trig_ids,
        },
        "summary": {
            "scan_seconds": float(scan_seconds),
            "total_neurons": L * I,
            "neurons_per_second": float((L * I) / max(scan_seconds, 1e-6)),
            "kurtosis_precision": "fp64_two_pass_centered",
            "median_out_kurtosis": float(np.median(out_kurtosis)),
            "p95_out_kurtosis": float(np.percentile(out_kurtosis, 95)),
            "max_out_kurtosis": float(np.max(out_kurtosis)),
            "median_trig_kurtosis": float(np.median(trig_kurtosis)),
            "p95_trig_kurtosis": float(np.percentile(trig_kurtosis, 95)),
            "model_wide_dead_sphere_pct": model_wide_dead_sphere_pct,
            "model_wide_vocab_silent_pct": model_wide_vocab_silent_pct,
            "total_static_structural_sinks": int(static_sink_mask.sum()),
            "per_layer_static_sink_count": [int(static_sink_mask[l].sum()) for l in range(L)],
            "layer_summaries": layer_summaries,
            "showcase": showcase,
        },
    }


@torch.no_grad()
def run_moe_static_atlas(
    adapter: ModelAdapter,
    device: torch.device,
    top_k_tokens: int = 12,
) -> dict[str, Any]:
    """Zero-inference static scan of all MoE experts with FP64 kurtosis & static sink isolation."""
    t0 = time.perf_counter()
    L = adapter.num_layers
    E = adapter.num_experts
    I_e = adapter.intermediate_size
    K_route = adapter.top_k

    use_fp16_mm = device.type == "cuda"
    W_E = adapter.get_W_E(device=device, dtype=torch.float16 if use_fp16_mm else torch.float32)
    W_U = adapter.get_W_U(device=device, dtype=torch.float16 if use_fp16_mm else torch.float32)
    b_U = adapter.get_lm_head_bias(device=device, dtype=torch.float32)
    w_u_mean_fp64 = precompute_w_u_mean_fp64(W_U, vocab_chunk_size=4096)

    final_norm = adapter.get_final_norm()
    gamma_f = final_norm.weight.to(device=device, dtype=torch.float32)
    valid_mask = adapter.valid_vocab_mask.to(device=device)

    router_kurtosis = np.zeros((L, E), dtype=np.float32)
    router_norm = np.zeros((L, E), dtype=np.float32)
    vocab_topk_rate = np.zeros((L, E), dtype=np.float32)
    expert_energy = np.zeros((L, E), dtype=np.float32)
    aimer_score = np.zeros((L, E), dtype=np.float32)
    expert_out_kurtosis = np.zeros((L, E), dtype=np.float32)
    expert_sink_neurons = np.zeros((L, E), dtype=np.int32)
    top_router_ids = np.zeros((L, E, top_k_tokens), dtype=np.int32)
    top_effect_ids = np.zeros((L, E, 8), dtype=np.int32)
    expert_tags: list[list[str]] = []

    for l in range(L):
        pre_norm = adapter.get_pre_mlp_norm(l)
        E_norm = pre_norm.apply(W_E)  # [V, d] fp16 on CUDA -> minimal VRAM
        e_bar = E_norm.float().mean(dim=0)
        E_sub_h = E_norm[::16].half().clone()  # strided vocabulary sample (~3.1k tokens)

        W_router = adapter.get_moe_router_weight(l, device=device, dtype=torch.float16 if use_fp16_mm else torch.float32)
        router_logits = (E_norm @ W_router.t()).float()  # [V, E]
        router_norm[l] = W_router.float().norm(dim=1).cpu().numpy()
        router_kurtosis[l] = compute_fp64_centered_kurtosis(router_logits, dim=0).cpu().numpy().astype(np.float32)

        _, topk_e = torch.topk(router_logits, k=K_route, dim=1)
        counts = torch.bincount(topk_e.reshape(-1), minlength=E).float()
        vocab_topk_rate[l] = (counts / E_norm.shape[0]).cpu().numpy()
        del E_norm, W_router

        masked_r = router_logits.masked_fill(~valid_mask[:, None], -1e9)
        _, rt_ids = torch.topk(masked_r, k=top_k_tokens, dim=0, largest=True)
        top_router_ids[l] = rt_ids.t().cpu().numpy().astype(np.int32)

        tags_l = []
        for e_idx in range(E):
            toks = [clean_token(adapter.tokenizer, int(t)) for t in top_router_ids[l, e_idx, :10]]
            tags_l.append(_classify_tokens(toks))
        expert_tags.append(tags_l)
        del router_logits, masked_r, topk_e, counts, rt_ids

        layer_trig_std = np.zeros((E, I_e), dtype=np.float32)
        layer_trig_mean = np.zeros((E, I_e), dtype=np.float32)
        layer_cos_g = np.zeros((E, I_e), dtype=np.float32)
        layer_cos_u = np.zeros((E, I_e), dtype=np.float32)

        for e_idx, wg, wu, wd in adapter.iter_expert_weights(l, device=device, dtype=torch.float16):
            wg_f, wu_f, wd_f = wg.float(), wu.float(), wd.float()
            expert_energy[l, e_idx] = compute_expert_frobenius(wg_f, wu_f, wd_f)
            aimer_score[l, e_idx] = compute_aimer_concat_score(wg_f, wu_f, wd_f)

            a_sub = F.silu((E_sub_h @ wg.t()).float()) * (E_sub_h @ wu.t()).float()
            layer_trig_std[e_idx] = a_sub.std(dim=0, unbiased=False).cpu().numpy()
            layer_trig_mean[e_idx] = a_sub.abs().mean(dim=0).cpu().numpy()
            layer_cos_g[e_idx] = F.cosine_similarity(wg_f, e_bar[None, :], dim=1).cpu().numpy()
            layer_cos_u[e_idx] = F.cosine_similarity(wu_f, e_bar[None, :], dim=1).cpu().numpy()

            col_norms = wd_f.norm(dim=0)
            top_cols = torch.topk(col_norms, k=min(64, wd_f.shape[1])).indices
            wd_sub = wd_f[:, top_cols]
            if final_norm.kind == "layernorm":
                wd_sub = wd_sub - wd_sub.mean(dim=0, keepdim=True)
            wd_sub = wd_sub * gamma_f[:, None]

            vp_sub = compute_fp64_vocab_kurtosis_and_topk(
                W_U=W_U,
                U_scaled=wd_sub,
                w_u_mean_fp64=w_u_mean_fp64,
                valid_mask=valid_mask,
                top_k=0,
                b_U=b_U,
                vocab_chunk_size=16384,
                use_fp16_matmul=use_fp16_mm,
            )
            expert_out_kurtosis[l, e_idx] = float(vp_sub["kurtosis_fp64"].mean().item())

            u1, _, _ = torch.linalg.svd(wd_sub, full_matrices=False)
            eff_vec = u1[:, 0] * (wd_sub.t() @ u1[:, 0]).mean().sign()
            eff_logits = (W_U @ eff_vec.to(W_U.dtype)).float()
            if b_U is not None:
                eff_logits = eff_logits + b_U
            eff_logits = eff_logits.masked_fill(~valid_mask, -1e9)
            _, eff_ids = torch.topk(eff_logits, k=8)
            top_effect_ids[l, e_idx] = eff_ids.cpu().numpy().astype(np.int32)

        sink_l = detect_static_structural_sinks(
            layer_trig_std.ravel(),
            layer_trig_mean.ravel(),
            layer_cos_g.ravel(),
            layer_cos_u.ravel(),
        ).reshape(E, I_e)
        expert_sink_neurons[l] = sink_l.sum(axis=1).astype(np.int32)

    scan_seconds = time.perf_counter() - t0

    tag_counts: dict[str, int] = {}
    for row in expert_tags:
        for t in row:
            tag_counts[t] = tag_counts.get(t, 0) + 1

    flat_rk = router_kurtosis.ravel()
    sharp_idx = np.argsort(flat_rk)[::-1][:12]
    specialists = []
    for idx in sharp_idx:
        l, e = int(idx // E), int(idx % E)
        specialists.append(
            {
                "layer": l,
                "expert": e,
                "router_kurtosis": float(router_kurtosis[l, e]),
                "vocab_top8_rate": float(vocab_topk_rate[l, e]),
                "expert_energy": float(expert_energy[l, e]),
                "domain_tag": expert_tags[l][e],
                "trigger_tokens": [clean_token(adapter.tokenizer, int(t)) for t in top_router_ids[l, e, :8]],
                "effect_tokens": [clean_token(adapter.tokenizer, int(t)) for t in top_effect_ids[l, e, :6]],
            }
        )

    low_idx = np.argsort(vocab_topk_rate.ravel())[:10]
    dormant_experts = []
    for idx in low_idx:
        l, e = int(idx // E), int(idx % E)
        dormant_experts.append(
            {
                "layer": l,
                "expert": e,
                "vocab_top8_rate": float(vocab_topk_rate[l, e]),
                "router_kurtosis": float(router_kurtosis[l, e]),
                "expert_energy": float(expert_energy[l, e]),
                "domain_tag": expert_tags[l][e],
                "trigger_tokens": [clean_token(adapter.tokenizer, int(t)) for t in top_router_ids[l, e, :6]],
            }
        )

    del W_E, W_U
    torch.cuda.empty_cache()

    return {
        "scan_seconds": float(scan_seconds),
        "num_layers": L,
        "num_experts_per_layer": E,
        "total_experts": L * E,
        "arrays": {
            "router_kurtosis": router_kurtosis,
            "router_norm": router_norm,
            "vocab_topk_rate": vocab_topk_rate,
            "expert_energy": expert_energy,
            "aimer_score": aimer_score,
            "expert_out_kurtosis": expert_out_kurtosis,
            "expert_sink_neurons": expert_sink_neurons,
            "top_router_ids": top_router_ids,
        },
        "summary": {
            "scan_seconds": float(scan_seconds),
            "total_experts": L * E,
            "kurtosis_precision": "fp64_two_pass_centered",
            "median_router_kurtosis": float(np.median(router_kurtosis)),
            "p95_router_kurtosis": float(np.percentile(router_kurtosis, 95)),
            "max_router_kurtosis": float(np.max(router_kurtosis)),
            "min_vocab_top8_rate": float(np.min(vocab_topk_rate)),
            "max_vocab_top8_rate": float(np.max(vocab_topk_rate)),
            "total_structural_sink_neurons": int(expert_sink_neurons.sum()),
            "experts_with_structural_sinks": int((expert_sink_neurons > 0).sum()),
            "per_layer_structural_sink_count": [int(x) for x in expert_sink_neurons.sum(axis=1)],
            "domain_distribution": tag_counts,
            "top_specialists": specialists,
            "lowest_footprint_experts": dormant_experts,
        },
    }
