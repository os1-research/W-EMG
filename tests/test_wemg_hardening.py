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
    # Use the matching 2D SGEMM projection `(W_U @ U_unit)[:, 0]` (Intel MKL 1D SGEMV rounds differently by ~3e-6).
    z0 = (W_U.float() @ U_unit.float())[:, 0].to(torch.float64).numpy()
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


def test_veto_hybrid_moe_selector_protects_dormant_high_kurtosis_specialists() -> None:
    from wemg.surgical_validation import compute_veto_hybrid_safe_rooms

    live_drive = np.linspace(0.3, 1.5, 16, dtype=np.float32)
    live_freq = np.linspace(0.1, 0.5, 16, dtype=np.float32)
    router_kurt = np.linspace(0.1, 0.8, 16, dtype=np.float32)
    out_kurt = np.linspace(0.1, 0.8, 16, dtype=np.float32)
    graft_score = np.linspace(0.1, 0.7, 16, dtype=np.float32)

    # Expert 5 is silent in English calibration but has extreme code-vocabulary output kurtosis
    live_drive[5] = 0.0
    live_freq[5] = 0.0
    router_kurt[5] = 0.05
    out_kurt[5] = 42.0

    linear_order = compute_veto_hybrid_safe_rooms(
        live_drive, live_freq, router_kurt, out_kurt, graft_score, veto_quantile=None
    )
    veto_order = compute_veto_hybrid_safe_rooms(
        live_drive, live_freq, router_kurt, out_kurt, graft_score, veto_quantile=0.75
    )
    assert 5 in linear_order[:4]
    assert 5 not in veto_order[:10]


def test_quantized_packed_4bit_and_fp8_model_adapter_dequantization() -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from wemg.adapters import ModelAdapter, dequantize_tensor

    torch.manual_seed(77)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    orig_down = model.model.layers[1].mlp.down_proj.weight.detach().clone()

    # Convert layer 1 gate_proj to FP8 + scale, and down_proj to packed 4-bit (numel // 2, 1) uint8
    gp = model.model.layers[1].mlp.gate_proj
    orig_gate = gp.weight.detach().clone()
    row_scale = orig_gate.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
    fp8_w = (orig_gate / row_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    gp.weight = torch.nn.Parameter(fp8_w, requires_grad=False)
    gp.weight_scale = row_scale

    dp = model.model.layers[1].mlp.down_proj
    nf4_cb = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    flat = orig_down.reshape(-1)
    blocks = flat.view(-1, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    q = ((blocks / amax).unsqueeze(-1) - nf4_cb).abs().argmin(dim=-1).to(torch.uint8).reshape(-1)
    packed = ((q[0::2] << 4) | q[1::2]).unsqueeze(-1)
    p4 = torch.nn.Parameter(packed, requires_grad=False)
    p4._packed_4bit_meta = {"shape": tuple(orig_down.shape), "absmax": amax.squeeze(-1), "block_size": 32, "codebook": nf4_cb}
    dp.weight = p4

    class _DummyTok:
        all_special_ids = [0, 1, 2]
        added_tokens_decoder = {}

    adapter = ModelAdapter("tiny-qwen2-quant", model, _DummyTok())
    assert adapter.intermediate_size == 64
    weights = adapter.get_mlp_weights(1)
    assert weights["W_gate"].shape == (64, 32) and weights["W_down"].shape == (32, 64)
    assert float((weights["W_gate"] - orig_gate).norm() / orig_gate.norm()) < 0.05
    assert float((weights["W_down"] - orig_down).norm() / orig_down.norm()) < 0.15
    assert dequantize_tensor(gp.weight, module=gp).shape == (64, 32)
