"""Deterministic CPU mathematical unit tests for W-EMG core invariants (zero LLM weights)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wemg.static_ohmmeter import (
    compute_aimer_score,
    compute_gelu_layernorm_ceiling,
    compute_swiglu_sphere_ceiling,
)
from wemg.surgical_validation import _uniform_layer_masks


def test_swiglu_sphere_ceiling_matches_projected_gradient_ascent() -> None:
    torch.manual_seed(0)
    d, I = 16, 12
    W_gate = torch.randn(I, d)
    W_up = torch.randn(I, d)
    gamma_l = 0.5 + torch.rand(d)

    analytical = compute_swiglu_sphere_ceiling(W_gate, W_up, gamma_l, hidden_size=d, n_angles=512)

    # Compare against projected gradient ascent from 8 restarts (including bisectors) on RMSNorm sphere ||x||=sqrt(d)
    target_norm = math.sqrt(d)
    wg_eff = W_gate * gamma_l[None, :]
    wu_eff = W_up * gamma_l[None, :]
    wg_u = F.normalize(wg_eff, dim=-1) * target_norm
    wu_u = F.normalize(wu_eff, dim=-1) * target_norm

    restarts = [
        F.normalize(wg_u + wu_u, dim=-1) * target_norm,
        F.normalize(wg_u - wu_u, dim=-1) * target_norm,
        F.normalize(-wg_u + wu_u, dim=-1) * target_norm,
        F.normalize(-wg_u - wu_u, dim=-1) * target_norm,
    ]
    for _ in range(4):
        restarts.append(F.normalize(torch.randn(I, d), dim=-1) * target_norm)

    best_pga = torch.zeros(I)
    for x0 in restarts:
        x = x0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.15)
        for _ in range(120):
            opt.zero_grad()
            xr = x / x.pow(2).mean(dim=-1, keepdim=True).sqrt()
            h = xr * gamma_l[None, :]
            val = (F.silu((h * W_gate).sum(dim=-1)) * (h * W_up).sum(dim=-1)).abs()
            (-val.sum()).backward()
            opt.step()
            with torch.no_grad():
                x.data.copy_(F.normalize(x.data, dim=-1) * target_norm)
        with torch.no_grad():
            xr = x / x.pow(2).mean(dim=-1, keepdim=True).sqrt()
            h = xr * gamma_l[None, :]
            val = (F.silu((h * W_gate).sum(dim=-1)) * (h * W_up).sum(dim=-1)).abs()
            best_pga = torch.maximum(best_pga, val)

    rel_err = ((analytical - best_pga).abs() / analytical.clamp_min(1e-6)).max().item()
    assert rel_err < 5e-4, f"Relative error {rel_err} exceeded 5e-4"
    # 512-angle grid spacing (dtheta = 2*pi/512) has quadratic boundary quantization ~ 2 * (dtheta/2)^2 < 1e-4 relative
    assert (analytical >= best_pga * (1.0 - 2e-4) - 1e-4).all()


def test_gelu_layernorm_ceiling_matches_constrained_pga() -> None:
    torch.manual_seed(1)
    d, I = 16, 10
    W_in = torch.randn(I, d)
    b_in = torch.randn(I) * 2.0 - 1.5
    gamma_l = 0.5 + torch.rand(d)
    beta_l = torch.randn(d) * 0.2

    analytical = compute_gelu_layernorm_ceiling(W_in, b_in, gamma_l, beta_l, hidden_size=d)

    # Constrained projected gradient ascent on {mean(x)=0, ||x||=sqrt(d)}
    target_norm = math.sqrt(d)
    x = torch.randn(I, d)
    x = x - x.mean(dim=-1, keepdim=True)
    x = (F.normalize(x, dim=-1) * target_norm).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.2)
    for _ in range(150):
        opt.zero_grad()
        xm = x - x.mean(dim=-1, keepdim=True)
        xn = xm / xm.pow(2).mean(dim=-1, keepdim=True).sqrt()
        h = xn * gamma_l[None, :] + beta_l[None, :]
        z = (h * W_in).sum(dim=-1) + b_in
        (-z.sum()).backward()
        opt.step()
        with torch.no_grad():
            xc = x.data - x.data.mean(dim=-1, keepdim=True)
            x.data.copy_(F.normalize(xc, dim=-1) * target_norm)

    with torch.no_grad():
        xm = x - x.mean(dim=-1, keepdim=True)
        xn = xm / xm.pow(2).mean(dim=-1, keepdim=True).sqrt()
        h = xn * gamma_l[None, :] + beta_l[None, :]
        pga_act = F.gelu((h * W_in).sum(dim=-1) + b_in).clamp_min(0.0)

    max_diff = (analytical - pga_act).abs().max().item()
    assert max_diff < 1e-4, f"Max diff {max_diff} exceeded 1e-4"


def test_uniform_layer_masks_exact_counts() -> None:
    L, I = 6, 32
    target_layers = [3, 4, 5]
    rng = np.random.default_rng(123)
    scores = rng.random((L, I)).astype(np.float32)

    masks = _uniform_layer_masks(L, I, target_layers, scores, sparsity=0.25, largest=False)
    for l in range(3):
        assert np.all(masks[l] == 1.0), f"Early layer {l} should be untouched"
    for l in target_layers:
        assert int(np.sum(masks[l] == 0.0)) == 8, f"Target layer {l} must have exactly 8 pruned"
        pruned_idx = np.where(masks[l] == 0.0)[0]
        kept_idx = np.where(masks[l] == 1.0)[0]
        assert scores[l, pruned_idx].max() <= scores[l, kept_idx].min()


def test_aimer_formula_gaussian_analytic() -> None:
    torch.manual_seed(99)
    mat = torch.randn(1024, 1024)
    score = compute_aimer_score(mat)
    expected = math.sqrt(2.0 / math.pi)  # ~0.797885
    assert abs(score - expected) < 5e-3, f"Expected ~{expected:.4f}, got {score:.4f}"
