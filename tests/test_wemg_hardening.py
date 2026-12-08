"""Deterministic CPU unit tests for W-EMG numerical and architectural hardening."""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import kurtosis as scipy_kurtosis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wemg.adapters import detect_zero_centered_rmsnorm, effective_norm_gain
from wemg.reverse_clamp import detect_live_structural_sinks
from wemg.static_ohmmeter import (
    compute_fp64_centered_kurtosis,
    compute_fp64_vocab_kurtosis_and_topk,
    detect_static_structural_sinks,
    precompute_w_u_mean_fp64,
)
from wemg.surgical_validation import _global_half_masks, _uniform_layer_masks


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, dim: int, val: float = -0.25) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), val))
        self.variance_epsilon = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.variance_epsilon) * (1.0 + self.weight)


class LlamaRMSNorm(nn.Module):
    def __init__(self, dim: int, val: float = 0.75) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), val))
        self.variance_epsilon = 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.variance_epsilon) * self.weight


class CustomUnlabeledOffsetNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_zero_centered_rmsnorm_detection() -> None:
    qwen_norm = Qwen3_5RMSNorm(64, val=-0.25)
    llama_norm = LlamaRMSNorm(64, val=0.75)

    is_zc_q, kind_q = detect_zero_centered_rmsnorm(qwen_norm)
    is_zc_l, kind_l = detect_zero_centered_rmsnorm(llama_norm)
    assert is_zc_q is True and kind_q == "rmsnorm"
    assert is_zc_l is False and kind_l == "rmsnorm"

    gain_q = effective_norm_gain(qwen_norm)
    gain_l = effective_norm_gain(llama_norm)
    expected = torch.full((64,), 0.75, dtype=torch.float32)
    assert torch.allclose(gain_q, expected, atol=1e-6)
    assert torch.allclose(gain_l, expected, atol=1e-6)

    # Verify sanity warning triggers on unlabeled zero-mean RMSNorm weights
    suspicious = CustomUnlabeledOffsetNorm(64)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        detect_zero_centered_rmsnorm(suspicious)
        assert any(issubclass(w.category, RuntimeWarning) for w in rec)


def test_massive_activation_sink_isolation() -> None:
    rng = np.random.default_rng(7)
    V, I, N_tok = 4096, 128, 256
    sink_indices = [17, 93]

    # Static vocabulary sweep: 126 normal sparse neurons, 2 near-constant massive-activation sinks
    a_vocab = np.maximum(0.0, rng.normal(0.0, 0.4, size=(V, I))).astype(np.float32)
    for si in sink_indices:
        a_vocab[:, si] = 250.0 + rng.normal(0.0, 5.0, size=V)

    trig_std = np.std(a_vocab, axis=0)
    trig_mean_abs = np.mean(np.abs(a_vocab), axis=0)
    static_sinks = detect_static_structural_sinks(trig_std, trig_mean_abs)
    assert set(np.where(static_sinks)[0].tolist()) == set(sink_indices)

    # Live token sweep: same 2 sinks firing ~250 +/- 5 across all tokens
    a_live = np.maximum(0.0, rng.normal(0.0, 0.3, size=(N_tok, I))).astype(np.float32)
    for si in sink_indices:
        a_live[:, si] = 250.0 + rng.normal(0.0, 5.0, size=N_tok)
    live_sinks = detect_live_structural_sinks(a_live)
    assert set(np.where(live_sinks)[0].tolist()) == set(sink_indices)

    # Phase 3b exclusion guarantee: even if scores of sink neurons are artificially 0.0 (lowest), never prune them
    L = 4
    scores = rng.uniform(1.0, 10.0, size=(L, I)).astype(np.float32)
    exclude_mask = np.zeros((L, I), dtype=bool)
    for l in range(L):
        for si in sink_indices:
            scores[l, si] = 0.0
            exclude_mask[l, si] = True

    u_masks = _uniform_layer_masks(L, I, [2, 3], scores, sparsity=0.25, largest=False, exclude_mask=exclude_mask)
    g_masks = _global_half_masks(L, I, [2, 3], scores, k_total=64, largest=False, exclude_mask=exclude_mask)
    for l in [2, 3]:
        for si in sink_indices:
            assert u_masks[l][si] == 1.0, f"Uniform pruning must never remove structural sink ({l}, {si})"
            assert g_masks[l][si] == 1.0, f"Global pruning must never remove structural sink ({l}, {si})"
        assert int(np.sum(u_masks[l] == 0.0)) == 32
    assert int(np.sum(g_masks[2] == 0.0) + np.sum(g_masks[3] == 0.0)) == 64


def test_fp64_kurtosis_scale_invariance_and_large_vocab() -> None:
    rng = np.random.default_rng(2026)
    V = 250_000
    d = 16

    # 1) Tensor FP64 centered kurtosis check against scipy.stats.kurtosis
    v_gauss = rng.normal(0.0, 1.0, size=V)
    v_onehot = np.zeros(V, dtype=np.float64)
    v_onehot[42] = 1.0
    v_scaled = v_onehot * 1e-5
    v_zero = np.zeros(V, dtype=np.float64)

    batch = torch.from_numpy(np.stack([v_gauss, v_onehot, v_scaled, v_zero], axis=0))
    k_ours = compute_fp64_centered_kurtosis(batch, dim=1).numpy()

    k_sci_gauss = float(scipy_kurtosis(v_gauss, fisher=True, bias=True))
    k_sci_onehot = float(scipy_kurtosis(v_onehot, fisher=True, bias=True))

    assert abs(k_ours[0] - k_sci_gauss) < 1e-9
    assert abs(k_ours[1] - k_sci_onehot) < 1e-7
    assert abs(k_ours[2] - k_ours[1]) < 1e-9, "Failed 1e-5 scale invariance!"
    assert k_ours[3] == 0.0 and not np.isnan(k_ours).any() and not np.isinf(k_ours).any()

    # 2) Chunked two-pass matmul (W_U @ U) exactness on V = 250,000
    torch.manual_seed(2026)
    W_U = torch.randn(V, d, dtype=torch.float32)
    W_U[12345] *= 10.0  # ensure row 12345 is unambiguously the maximum projection target
    U_unit = torch.zeros(d, 3, dtype=torch.float32)
    U_unit[:, 0] = W_U[12345] / W_U[12345].norm()
    U_unit[0, 1] = 1.0
    U_unit[:, 1] *= 1e-5  # tiny-norm test (must stay scale-invariant!)
    # U_unit[:, 2] stays exact zero

    U_unit_ref = U_unit.clone()
    U_unit_ref[:, 1] *= 1e5

    w_mean = precompute_w_u_mean_fp64(W_U, vocab_chunk_size=16384)
    res = compute_fp64_vocab_kurtosis_and_topk(
        W_U=W_U,
        U_scaled=U_unit,
        w_u_mean_fp64=w_mean,
        top_k=4,
        vocab_chunk_size=16384,
    )
    res_ref = compute_fp64_vocab_kurtosis_and_topk(
        W_U=W_U,
        U_scaled=U_unit_ref,
        w_u_mean_fp64=w_mean,
        top_k=0,
        vocab_chunk_size=16384,
    )
    res_fp16 = compute_fp64_vocab_kurtosis_and_topk(
        W_U=W_U,
        U_scaled=U_unit,
        w_u_mean_fp64=precompute_w_u_mean_fp64(W_U.half(), vocab_chunk_size=16384),
        top_k=4,
        vocab_chunk_size=16384,
        use_fp16_matmul=True,
    )
    z0 = (W_U.float() @ U_unit[:, 0].float()).to(torch.float64).numpy()
    expected_k0 = float(scipy_kurtosis(z0, fisher=True, bias=True))

    assert abs(float(res["kurtosis_fp64"][0].item()) - expected_k0) < 1e-7
    assert abs(float(res["kurtosis_fp64"][1].item()) - float(res_ref["kurtosis_fp64"][1].item())) < 1e-6
    assert float(res["kurtosis_fp64"][2].item()) == 0.0
    assert int(res["top_prom_ids"][0, 0].item()) == 12345

    assert abs(float(res_fp16["kurtosis_fp64"][0].item()) - expected_k0) / max(abs(expected_k0), 1.0) < 5e-3
    assert abs(float(res_fp16["kurtosis_fp64"][1].item()) - float(res_ref["kurtosis_fp64"][1].item())) < 1e-2
    assert float(res_fp16["kurtosis_fp64"][2].item()) == 0.0
    assert int(res_fp16["top_prom_ids"][0, 0].item()) == 12345

    # 3) Large 2D chunked compute_fp64_centered_kurtosis equivalence (> 8M elements)
    big_2d = torch.randn(40_000, 250, dtype=torch.float32)
    k_big_chunked = compute_fp64_centered_kurtosis(big_2d, dim=0, chunk_rows=10_000).numpy()
    k_big_scipy = scipy_kurtosis(big_2d.numpy().astype(np.float64), axis=0, fisher=True, bias=True)
    assert np.max(np.abs(k_big_chunked - k_big_scipy)) < 1e-10
