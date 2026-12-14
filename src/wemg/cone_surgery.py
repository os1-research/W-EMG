"""W-EMG v4: Zero-Data Router-Cone Electromyography, Higher-Order MoE Surgery & Closed-Form Schur Absorption."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import ModelAdapter, clean_token
from .static_ohmmeter import compute_aimer_concat_score, compute_expert_frobenius, compute_fp64_centered_kurtosis


def two_sided_wilcoxon(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Strict two-sided paired Wilcoxon signed-rank p-value (exact tie/zero handling)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if len(arr_a) < 3 or len(arr_a) != len(arr_b):
        return 1.0
    diff = arr_a - arr_b
    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        return 1.0
    from scipy.stats import wilcoxon

    res = wilcoxon(nonzero, alternative="two-sided")
    return float(res.pvalue)


def bootstrap_mean_ci95(vals: list[float] | np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    if len(arr) == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


@torch.no_grad()
def build_zero_data_probes(
    adapter: ModelAdapter,
    layer_idx: int,
    mode: str = "hybrid_cone",
    n_probes: int = 2048,
    seed: int = 42,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct zero-data normalized inputs X_l [N, d] on layer l's exact RMSNorm manifold.

    Modes:
      - 'iso_sphere': pre_norm(Z) with Z ~ N(0, I_d)
      - 'router_dual': convex/dirichlet combinations of unit router rows mixed with exploration
      - 'vocab_embed': pre_norm(W_E[valid_ids]) subsampled to n_probes
      - 'hybrid_cone': 50% router_dual + 50% iso_sphere (zero vocabulary dependency)
    """
    dev = device or adapter.run_device()
    pre_norm = adapter.get_pre_mlp_norm(layer_idx)
    d = adapter.hidden_size
    gen = torch.Generator(device="cpu").manual_seed(seed + 1009 * layer_idx)

    if mode == "iso_sphere":
        z = torch.randn((n_probes, d), generator=gen, dtype=torch.float32).to(dev)
        return pre_norm.apply(z).to(dtype)

    if mode == "router_dual":
        W_R = adapter.get_moe_router_weight(layer_idx, device=dev, dtype=torch.float32)  # [E, d]
        E = W_R.shape[0]
        R_unit = F.normalize(W_R, dim=-1)
        # Random sparse Dirichlet-like cone mixtures over router rows + exploration
        weights = torch.rand((n_probes, E), generator=gen, dtype=torch.float32).pow(3.0).to(dev)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        cone_dir = weights @ R_unit
        noise = torch.randn((n_probes, d), generator=gen, dtype=torch.float32).to(dev)
        noise_unit = F.normalize(noise, dim=-1)
        mixed = 0.70 * F.normalize(cone_dir, dim=-1) + 0.30 * noise_unit
        return pre_norm.apply(mixed).to(dtype)

    if mode == "vocab_embed":
        W_E = adapter.get_W_E(device=dev, dtype=torch.float32)
        valid_ids = torch.where(adapter.valid_vocab_mask.to(dev))[0]
        perm = torch.randperm(len(valid_ids), generator=gen)[: min(n_probes, len(valid_ids))].to(dev)
        sel = valid_ids[perm]
        x = W_E[sel]
        if x.shape[0] < n_probes:
            extra = x[torch.randint(0, x.shape[0], (n_probes - x.shape[0],), generator=gen).to(dev)]
            x = torch.cat([x, extra], dim=0)
        return pre_norm.apply(x).to(dtype)

    if mode == "hybrid_cone":
        n_half = n_probes // 2
        x_dual = build_zero_data_probes(
            adapter, layer_idx, mode="router_dual", n_probes=n_half, seed=seed, device=dev, dtype=dtype
        )
        x_iso = build_zero_data_probes(
            adapter, layer_idx, mode="iso_sphere", n_probes=n_probes - n_half, seed=seed + 77, device=dev, dtype=dtype
        )
        return torch.cat([x_dual, x_iso], dim=0)

    raise ValueError(f"Unknown probe mode: {mode}")


def compute_native_router_weights(
    logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact native (topk_idx, topk_weights, dense_sparse_gates) honoring model semantics.

    When active_mask [E] is provided, pruned experts receive -1e4 prior to softmax/topk,
    matching adapters.ModelAdapter.mask_moe_experts exactly.
    """
    l_eff = logits.float()
    if active_mask is not None:
        l_eff = l_eff.masked_fill(~active_mask[None, :], -1e4)

    if norm_topk_prob:
        topk_logits, topk_idx = torch.topk(l_eff, k=top_k, dim=-1)
        topk_w = torch.softmax(topk_logits, dim=-1)
    else:
        full_probs = torch.softmax(l_eff, dim=-1)
        topk_w, topk_idx = torch.topk(full_probs, k=top_k, dim=-1)

    gates = torch.zeros_like(l_eff)
    gates.scatter_(1, topk_idx, topk_w)
    return topk_idx, topk_w, gates


@torch.no_grad()
def eval_local_moe_outputs(
    X_l: torch.Tensor,
    W_router: torch.Tensor,
    W_gate: torch.Tensor | None = None,
    W_up: torch.Tensor | None = None,
    W_down: torch.Tensor | None = None,
    top_k: int = 8,
    norm_topk_prob: bool = False,
    active_mask: torch.Tensor | None = None,
    residual_multiplier: float = 1.0,
    adapter: ModelAdapter | None = None,
    layer_idx: int | None = None,
) -> dict[str, Any]:
    """Evaluate exact local SwiGLU MoE layer routing and routed per-expert outputs Y_e [E, N, d]."""
    X_f = X_l.float()
    N, d = X_f.shape
    logits = X_f @ W_router.float().t()  # [N, E]
    topk_idx, topk_w, gates = compute_native_router_weights(
        logits, top_k=top_k, norm_topk_prob=norm_topk_prob, active_mask=active_mask
    )

    store_dev = X_l.device
    if X_l.device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(X_l.device)
        if free_b < int(1.6 * (1024**3)):
            store_dev = torch.device("cpu")

    E = W_router.shape[0]
    routed_outputs = torch.zeros((E, N, d), device=store_dev, dtype=torch.float32)
    Y_full = torch.zeros((N, d), device=X_f.device, dtype=torch.float32)

    if adapter is not None and layer_idx is not None:
        exp_iter = adapter.iter_expert_weights(layer_idx, device=X_f.device, dtype=torch.float32)
    else:
        assert W_gate is not None and W_up is not None and W_down is not None
        exp_iter = ((e, W_gate[e].float(), W_up[e].float(), W_down[e].float()) for e in range(E))

    for e, wg_e, wu_e, wd_e in exp_iter:
        if active_mask is not None and not bool(active_mask[e].item()):
            continue
        tok_idx = torch.where(gates[:, e] > 0)[0]
        if len(tok_idx) == 0:
            continue
        xs = X_f[tok_idx]
        h = F.silu(xs @ wg_e.t()) * (xs @ wu_e.t())
        out_e = (h @ wd_e.t()) * (gates[tok_idx, e, None] * residual_multiplier)
        Y_full[tok_idx] += out_e
        routed_outputs[e, tok_idx.to(store_dev)] = out_e.to(store_dev)

    return {
        "logits": logits,
        "topk_idx": topk_idx,
        "topk_w": topk_w,
        "gates": gates,
        "routed_outputs": routed_outputs,
        "Y_full": Y_full,
        "routing_freq": (gates > 0).float().mean(dim=0),
    }


def compute_functional_gram(routed_outputs: torch.Tensor) -> torch.Tensor:
    """Compute exact E x E Functional Gram Matrix G_ij = (1/N) <Y_i, Y_j>_F in FP64 (memory-safe)."""
    E, N, d = routed_outputs.shape
    flat = routed_outputs.reshape(E, N * d)
    if flat.device.type == "cuda":
        flat64 = flat.to(torch.float64)
        return (flat64 @ flat64.t()) / float(N)
    # Chunked float32->float64 accumulation on CPU to avoid huge [E, N*d] float64 allocation
    G = torch.zeros((E, E), dtype=torch.float64)
    chunk_cols = 65536
    for cs in range(0, N * d, chunk_cols):
        ce = min(N * d, cs + chunk_cols)
        sub = flat[:, cs:ce].to(torch.float64)
        G += sub @ sub.t()
    return G / float(N)


def cone_gram_greedy(G: np.ndarray, k_prune: int) -> list[int]:
    """Second-order greedy subset selection minimizing 1_P^T G_{P,P} 1_P over the Gram matrix G."""
    E = G.shape[0]
    k_prune = min(max(0, int(k_prune)), E - 1)
    pruned: list[int] = []
    remaining = set(range(E))
    # Maintain running cross-sum with already pruned set: sum_{p in P} G[e, p]
    cross_sum = np.zeros(E, dtype=np.float64)
    diag = np.diag(G).astype(np.float64)

    for _ in range(k_prune):
        best_e = -1
        best_delta = math.inf
        for e in sorted(remaining):
            delta = diag[e] + 2.0 * cross_sum[e]
            if delta < best_delta:
                best_delta = delta
                best_e = e
        pruned.append(best_e)
        remaining.remove(best_e)
        cross_sum += G[:, best_e]
    return pruned


@torch.no_grad()
def _build_candidate_pool_cache(
    X_l: torch.Tensor,
    W_router: torch.Tensor,
    W_gate: torch.Tensor | None = None,
    W_up: torch.Tensor | None = None,
    W_down: torch.Tensor | None = None,
    top_k: int = 8,
    norm_topk_prob: bool = False,
    max_k_prune: int = 24,
    adapter: ModelAdapter | None = None,
    layer_idx: int | None = None,
) -> dict[str, Any]:
    """Precompute unweighted expert outputs F_e(x_n) on candidate tokens up to top-(top_k + max_k_prune + 2)."""
    X_f = X_l.float()
    N, d = X_f.shape
    E = W_router.shape[0]
    logits = X_f @ W_router.float().t()  # [N, E]
    pool_k = min(E, top_k + max_k_prune + 2)
    _, pool_ids = torch.topk(logits, k=pool_k, dim=-1)  # [N, pool_k]

    # Store F_unweighted on CPU if GPU free VRAM < 1.6 GiB (e.g. OLMoE on 15 GiB T4) to avoid OOM
    store_dev = X_f.device
    if X_f.device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(X_f.device)
        if free_b < int(1.6 * (1024**3)):
            store_dev = torch.device("cpu")

    F_unweighted = torch.zeros((E, N, d), device=store_dev, dtype=torch.float16)
    in_pool = torch.zeros((N, E), device=X_f.device, dtype=torch.bool)
    in_pool.scatter_(1, pool_ids, True)

    if adapter is not None and layer_idx is not None:
        exp_iter = adapter.iter_expert_weights(layer_idx, device=X_f.device, dtype=torch.float32)
    else:
        assert W_gate is not None and W_up is not None and W_down is not None
        exp_iter = ((e, W_gate[e].float(), W_up[e].float(), W_down[e].float()) for e in range(E))

    for e, wg_e, wu_e, wd_e in exp_iter:
        tok_idx = torch.where(in_pool[:, e])[0]
        if len(tok_idx) == 0:
            continue
        xs = X_f[tok_idx]
        h = F.silu(xs @ wg_e.t()) * (xs @ wu_e.t())
        out_e = h @ wd_e.t()
        F_unweighted[e, tok_idx] = out_e.half().to(store_dev)

    # Exact baseline full output
    top_full, w_full, _ = compute_native_router_weights(logits, top_k=top_k, norm_topk_prob=norm_topk_prob)
    F_T = F_unweighted.permute(1, 0, 2).contiguous()  # [N, E, d] fp16
    row_idx = torch.arange(N, device=store_dev)[:, None]
    top_full_s = top_full.to(store_dev)
    gathered_full = F_T[row_idx, top_full_s].to(device=X_f.device, dtype=torch.float32)
    Y_full = (w_full.unsqueeze(-1) * gathered_full).sum(dim=1)
    return {
        "logits": logits,
        "F_T": F_T,
        "store_dev": store_dev,
        "Y_full": Y_full,
        "top_k": top_k,
        "norm_topk_prob": norm_topk_prob,
    }


def _eval_subset_outputs_from_cache(
    cache: dict[str, Any],
    active_mask: torch.Tensor,
    tok_subset: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = cache["logits"] if tok_subset is None else cache["logits"][tok_subset]
    top_idx, top_w, _ = compute_native_router_weights(
        logits,
        top_k=cache["top_k"],
        norm_topk_prob=cache["norm_topk_prob"],
        active_mask=active_mask,
    )
    if tok_subset is None:
        tok_subset = torch.arange(logits.shape[0], device=logits.device)
    s_dev = cache["store_dev"]
    gathered = cache["F_T"][tok_subset.to(s_dev)[:, None], top_idx.to(s_dev)].to(device=logits.device, dtype=torch.float32)
    return (top_w.unsqueeze(-1) * gathered).sum(dim=1)


@torch.no_grad()
def cone_mask_greedy(
    X_l: torch.Tensor,
    W_router: torch.Tensor,
    W_gate: torch.Tensor | None = None,
    W_up: torch.Tensor | None = None,
    W_down: torch.Tensor | None = None,
    top_k: int = 8,
    norm_topk_prob: bool = False,
    k_prune: int = 8,
    cache: dict[str, Any] | None = None,
    adapter: ModelAdapter | None = None,
    layer_idx: int | None = None,
) -> tuple[list[int], list[float]]:
    """Iterative exact router-masked greedy elimination minimizing ||Y_full - Y_masked(S\\{e})||_F^2."""
    E = W_router.shape[0]
    k_prune = min(max(0, int(k_prune)), E - top_k - 1)
    if cache is None:
        cache = _build_candidate_pool_cache(
            X_l,
            W_router,
            W_gate,
            W_up,
            W_down,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            max_k_prune=k_prune,
            adapter=adapter,
            layer_idx=layer_idx,
        )

    dev = X_l.device
    Y_full = cache["Y_full"]
    N = Y_full.shape[0]
    logits = cache["logits"]
    Y_full_64 = Y_full.double()
    a_norm = Y_full_64.pow(2).sum(dim=-1)  # [N]
    active = torch.ones(E, device=dev, dtype=torch.bool)
    pruned: list[int] = []
    mse_trace: list[float] = []

    for _ in range(k_prune):
        top_cur, _, _ = compute_native_router_weights(
            logits, top_k=top_k, norm_topk_prob=norm_topk_prob, active_mask=active
        )
        Y_cur = _eval_subset_outputs_from_cache(cache, active)
        sq_err_tok = (Y_full_64 - Y_cur.double()).pow(2).sum(dim=-1)  # [N]
        total_sq = float(sq_err_tok.sum().item())

        if not norm_topk_prob:
            Y_cur_64 = Y_cur.double()
            b_dot = (Y_full_64 * Y_cur_64).sum(dim=-1)
            c_norm = Y_cur_64.pow(2).sum(dim=-1)
            p_cur = torch.softmax(logits.double().masked_fill(~active[None, :], -1e4), dim=-1)

        best_e = -1
        best_sq = math.inf
        cand_list = torch.where(active)[0].tolist()
        for e in cand_list:
            hit_mask = (top_cur == e).any(dim=-1)
            if norm_topk_prob:
                if not bool(hit_mask.any().item()):
                    cand_sq = total_sq
                else:
                    hit_tok = torch.where(hit_mask)[0]
                    active[e] = False
                    Y_cand_tok = _eval_subset_outputs_from_cache(cache, active, tok_subset=hit_tok)
                    active[e] = True
                    new_tok_sq = float((Y_full_64[hit_tok] - Y_cand_tok.double()).pow(2).sum().item())
                    old_tok_sq = float(sq_err_tok[hit_tok].sum().item())
                    cand_sq = total_sq - old_tok_sq + new_tok_sq
            else:
                non_hit_mask = ~hit_mask
                if bool(non_hit_mask.any().item()):
                    alpha_nh = 1.0 / (1.0 - p_cur[non_hit_mask, e]).clamp_min(1e-12)
                    non_hit_sq = float(
                        (
                            a_norm[non_hit_mask]
                            - 2.0 * alpha_nh * b_dot[non_hit_mask]
                            + (alpha_nh * alpha_nh) * c_norm[non_hit_mask]
                        )
                        .clamp_min(0.0)
                        .sum()
                        .item()
                    )
                else:
                    non_hit_sq = 0.0
                if bool(hit_mask.any().item()):
                    hit_tok = torch.where(hit_mask)[0]
                    active[e] = False
                    Y_cand_tok = _eval_subset_outputs_from_cache(cache, active, tok_subset=hit_tok)
                    active[e] = True
                    new_hit_sq = float((Y_full_64[hit_tok] - Y_cand_tok.double()).pow(2).sum().item())
                else:
                    new_hit_sq = 0.0
                cand_sq = non_hit_sq + new_hit_sq
            if cand_sq < best_sq:
                best_sq = cand_sq
                best_e = e

        active[best_e] = False
        pruned.append(int(best_e))
        mse_trace.append(best_sq / float(N))

    return pruned, mse_trace


@torch.no_grad()
def cone_schur_absorb(
    X_l: torch.Tensor,
    W_router: torch.Tensor,
    W_gate: torch.Tensor | None = None,
    W_up: torch.Tensor | None = None,
    W_down: torch.Tensor | None = None,
    top_k: int = 8,
    norm_topk_prob: bool = False,
    pruned_experts: list[int] | None = None,
    mode: str = "router_mask",
    ridge: float = 1e-2,
    clip_bounds: tuple[float, float] = (0.5, 2.0),
    adapter: ModelAdapter | None = None,
    layer_idx: int | None = None,
) -> dict[str, Any]:
    """Zero-Data Closed-Form Functional Absorption (0 extra parameters).

    Solves for optimal per-survivor output scaling perturbations delta_S in:
      min_{delta_S} || Y_full - sum_{j in S} (1 + delta_j) Y_j^surv ||_F^2 + lambda ||delta_S||_2^2
    via the exact survivor Gram normal equations (A + lambda I) delta_S = b,
    returning bounded multipliers m_j = clip(1 + delta_j, clip_bounds[0], clip_bounds[1])
    and verified local MSE before/after absorption.
    """
    E = W_router.shape[0]
    N, d = X_l.shape
    pruned_list = list(pruned_experts or [])
    pruned_set = set(int(e) for e in pruned_list)
    survivors = [e for e in range(E) if e not in pruned_set]

    base = eval_local_moe_outputs(
        X_l,
        W_router,
        W_gate,
        W_up,
        W_down,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        active_mask=None,
        adapter=adapter,
        layer_idx=layer_idx,
    )
    Y_full = base["Y_full"].cpu() if base["routed_outputs"].device.type == "cpu" else base["Y_full"]

    if mode == "router_mask":
        active = torch.ones(E, device=X_l.device, dtype=torch.bool)
        if pruned_list:
            active[pruned_list] = False
        surv_res = eval_local_moe_outputs(
            X_l,
            W_router,
            W_gate,
            W_up,
            W_down,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            active_mask=active,
            adapter=adapter,
            layer_idx=layer_idx,
        )
        Y_surv_all = surv_res["routed_outputs"]
    elif mode == "zeroing":
        Y_surv_all = base["routed_outputs"]
    else:
        raise ValueError(f"Unknown absorption mode: {mode}")

    S_cnt = len(survivors)
    Y_surv = Y_surv_all[survivors]  # [S, N, d] on GPU or CPU
    Y_sum = Y_surv.sum(dim=0)  # [N, d]
    res_mat = Y_full - Y_sum
    mse_before = float(res_mat.pow(2).sum().item() / float(N))

    if Y_surv.device.type == "cuda":
        Y_s = Y_surv.reshape(S_cnt, N * d).to(torch.float64)
        residual = res_mat.reshape(N * d).to(torch.float64)
        A = (Y_s @ Y_s.t()) / float(N)
        b = (Y_s @ residual) / float(N)
    else:
        Y_s32 = Y_surv.reshape(S_cnt, N * d)
        res32 = res_mat.reshape(N * d)
        A = torch.zeros((S_cnt, S_cnt), dtype=torch.float64)
        b = torch.zeros(S_cnt, dtype=torch.float64)
        for cs in range(0, N * d, 65536):
            ce = min(N * d, cs + 65536)
            yc = Y_s32[:, cs:ce].to(torch.float64)
            rc = res32[cs:ce].to(torch.float64)
            A += yc @ yc.t()
            b += yc @ rc
        A /= float(N)
        b /= float(N)

    scale_diag = float(torch.diag(A).mean().item())
    lam = ridge * max(scale_diag, 1e-12)
    A_reg = A + lam * torch.eye(S_cnt, dtype=torch.float64, device=A.device)
    delta = torch.linalg.solve(A_reg, b)
    mult = (1.0 + delta).clamp(min=clip_bounds[0], max=clip_bounds[1])

    Y_absorbed = torch.einsum("s,snd->nd", mult.to(Y_surv.device, dtype=torch.float32), Y_surv)
    mse_after = float((Y_full - Y_absorbed).pow(2).sum().item() / float(N))

    if mse_after > mse_before:
        # Fallback to identity scaling if clipping violated improvement
        mult_dict = {e: 1.0 for e in survivors}
        mse_after = mse_before
    else:
        mult_dict = {int(e): float(m) for e, m in zip(survivors, mult.tolist())}

    return {
        "multipliers": mult_dict,
        "mse_before": mse_before,
        "mse_after": mse_after,
        "mse_reduction_pct": float(100.0 * (mse_before - mse_after) / max(mse_before, 1e-12)),
    }


@torch.no_grad()
def compute_analytic_sfe_score(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    pre_norm_gamma: torch.Tensor | None = None,
) -> float:
    """Tier-1 Zero-Forward Closed-Form RMSNorm-Coupled SwiGLU Expected Functional Energy.

    Under x ~ N(0, diag(gamma^2)), computes sqrt(sum_k ||W_down[:, k]||_2^2 * E[(SiLU(wg_eff,k . z) * (wu_eff,k . z))^2])
    via 64-point Gauss-Hermite quadrature (<5e-5 relative error across a_k in [0, 5]). Strictly invariant to SwiGLU column rescaling (W_u, W_d) -> (alpha W_u, W_d / alpha).
    """
    wg = W_gate.float()
    wu = W_up.float()
    wd = W_down.float()
    if pre_norm_gamma is not None:
        g = pre_norm_gamma.to(device=wg.device, dtype=torch.float32)
        wg = wg * g[None, :]
        wu = wu * g[None, :]

    a_k = wg.norm(dim=-1).double()  # [I]
    b_k = wu.norm(dim=-1).double()  # [I]
    dot = (wg * wu).sum(dim=-1).double()
    rho_k = (dot / (a_k * b_k + 1e-12)).clamp(-1.0, 1.0)

    x_gh, w_gh = np.polynomial.hermite.hermgauss(64)
    z_q = torch.tensor(np.sqrt(2.0) * x_gh, dtype=torch.float64, device=wg.device)  # [Q]
    w_q = torch.tensor(w_gh / np.sqrt(np.pi), dtype=torch.float64, device=wg.device)  # [Q]

    u = a_k[:, None] * z_q[None, :]  # [I, Q]
    silu_u = u * torch.sigmoid(u)
    s2 = silu_u.pow(2)
    e_s2 = (s2 * w_q[None, :]).sum(dim=-1)
    e_z2_s2 = (s2 * z_q.pow(2)[None, :] * w_q[None, :]).sum(dim=-1)

    m2_k = b_k.pow(2) * (rho_k.pow(2) * e_z2_s2 + (1.0 - rho_k.pow(2)) * e_s2)
    c2_k = wd.double().pow(2).sum(dim=0)
    return float(torch.sqrt((c2_k * m2_k).sum().clamp_min(0.0)).item())


@torch.no_grad()
def compute_uncond_sfe_and_gram(
    adapter: ModelAdapter,
    layer_idx: int,
    n_probes: int = 1024,
    max_k_prune: int = 24,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Tier-1 Zero-Forward Unconditioned RMSNorm-Sphere Energy & Unconditioned Functional Gram greedy order."""
    dev = device or adapter.run_device()
    X_l = build_zero_data_probes(adapter, layer_idx, mode="iso_sphere", n_probes=n_probes, seed=seed, device=dev, dtype=torch.float32)
    N, d = X_l.shape
    E = adapter.num_experts

    store_dev = dev
    if dev.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(dev)
        if free_b < int(1.6 * (1024**3)):
            store_dev = torch.device("cpu")

    F_all = torch.zeros((E, N, d), device=store_dev, dtype=torch.float32)
    sfe_mc = np.zeros(E, dtype=np.float64)
    for e, wg_e, wu_e, wd_e in adapter.iter_expert_weights(layer_idx, device=dev, dtype=torch.float32):
        h = F.silu(X_l @ wg_e.t()) * (X_l @ wu_e.t())
        out_e = h @ wd_e.t()
        sfe_mc[e] = float(torch.sqrt(out_e.pow(2).sum(dim=-1).mean()).item())
        F_all[e] = out_e.to(store_dev)

    G_uncond = compute_functional_gram(F_all).cpu().numpy()
    gram_order = cone_gram_greedy(G_uncond, k_prune=max_k_prune)
    del F_all
    return sfe_mc, gram_order


@torch.no_grad()
def compute_own_cone_sfe_scores(
    adapter: ModelAdapter,
    layer_idx: int,
    n_probes: int = 256,
    alpha: float = 0.35,
    seed: int = 42,
    device: torch.device | None = None,
) -> np.ndarray:
    """Tier-1 Zero-Forward Router-Aligned Own-Cone Functional Energy (equal probe budget inside each expert's cone)."""
    dev = device or adapter.run_device()
    pre_norm = adapter.get_pre_mlp_norm(layer_idx)
    W_R = adapter.get_moe_router_weight(layer_idx, device=dev, dtype=torch.float32)
    E, d = W_R.shape
    gen = torch.Generator(device="cpu").manual_seed(seed + 131 * layer_idx)
    Z = torch.randn((n_probes, d), generator=gen, dtype=torch.float32).to(dev)
    beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))

    scores = np.zeros(E, dtype=np.float64)
    for e, wg_e, wu_e, wd_e in adapter.iter_expert_weights(layer_idx, device=dev, dtype=torch.float32):
        r_e = W_R[e] / (W_R[e].norm() + 1e-12)
        proj = (Z @ r_e)[:, None] * r_e[None, :]
        z_perp = F.normalize(Z - proj, dim=-1)
        v = alpha * r_e[None, :] + beta * z_perp
        X_e = pre_norm.apply(v)
        h = F.silu(X_e @ wg_e.t()) * (X_e @ wu_e.t())
        out_e = h @ wd_e.t()
        scores[e] = float(torch.sqrt(out_e.pow(2).sum(dim=-1).mean()).item())
    return scores


@torch.no_grad()
def generate_self_prior_batches(
    adapter: ModelAdapter,
    device: torch.device,
    num_seqs: int = 16,
    seq_len: int = 256,
    batch_size: int = 4,
    temperature: float = 1.0,
    top_p: float = 0.95,
    seed: int = 42,
) -> tuple[list[dict[str, torch.Tensor]], int, list[str]]:
    """Tier-2 Zero-External-Data Self-Prior Sampling directly from the model's own autoregressive prior P_theta."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = device if device.type != "meta" else adapter.run_device()
    start_id = adapter.tokenizer.bos_token_id
    if start_id is None:
        start_id = adapter.tokenizer.eos_token_id
    pad_id = adapter.tokenizer.pad_token_id if adapter.tokenizer.pad_token_id is not None else adapter.tokenizer.eos_token_id

    eval_bs = 2
    seqs: list[torch.Tensor] = []
    remaining = num_seqs
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        start = torch.full((cur_bs, 1), int(start_id), dtype=torch.long, device=dev)
        gen_ids = adapter.model.generate(
            input_ids=start,
            max_new_tokens=seq_len - 1,
            min_new_tokens=seq_len - 1,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            use_cache=True,
            pad_token_id=int(pad_id) if pad_id is not None else 0,
        )
        for i in range(cur_bs):
            seqs.append(gen_ids[i].detach())
        remaining -= cur_bs

    all_t = torch.stack(seqs, dim=0)  # [num_seqs, T]
    batches: list[dict[str, torch.Tensor]] = []
    for i in range(0, len(seqs), eval_bs):
        chunk = all_t[i : i + eval_bs].to(dev)
        batches.append({"input_ids": chunk, "attention_mask": torch.ones_like(chunk)})

    previews: list[str] = []
    for i in range(min(3, len(seqs))):
        txt = adapter.tokenizer.decode(seqs[i][:64].tolist(), skip_special_tokens=False)
        previews.append(txt[:160])

    total_tokens = int(all_t.shape[0] * (all_t.shape[1] - 1))
    return batches, total_tokens, previews


@torch.no_grad()
def _streaming_reap_layer(
    h_l: torch.Tensor,
    W_R: torch.Tensor,
    adapter: ModelAdapter,
    layer_idx: int,
) -> np.ndarray:
    """Memory-light streaming computation of sum_t g_e(h_t) * ||f_e(h_t)||_2 for one layer."""
    h_f = h_l.float()
    logits = h_f @ W_R.float().t()
    _, _, gates = compute_native_router_weights(
        logits, top_k=adapter.top_k, norm_topk_prob=adapter.norm_topk_prob
    )
    E = W_R.shape[0]
    saliency = np.zeros(E, dtype=np.float64)
    for e, wg_e, wu_e, wd_e in adapter.iter_expert_weights(layer_idx, device=h_f.device, dtype=torch.float32):
        tok_idx = torch.where(gates[:, e] > 0)[0]
        if len(tok_idx) == 0:
            continue
        xs = h_f[tok_idx]
        act = F.silu(xs @ wg_e.t()) * (xs @ wu_e.t())
        out_norm = (act @ wd_e.t()).norm(dim=-1) * gates[tok_idx, e]
        saliency[e] = float(out_norm.sum().item())
    return saliency


@torch.no_grad()
def compute_reap_scores(
    adapter: ModelAdapter,
    cal_batches: list[dict[str, torch.Tensor]],
) -> np.ndarray:
    """Compute REAP (calibration-dependent mean_t g_e(x_t) * ||f_e(x_t)||_2) on calibration corpus."""
    L, E = adapter.num_layers, adapter.num_experts
    dev = adapter.run_device()
    saliency_sum = np.zeros((L, E), dtype=np.float64)
    token_count = 0

    inputs_per_layer: dict[int, list[torch.Tensor]] = {l: [] for l in range(L)}
    handles = []

    def make_router_hook(l_idx: int):
        def pre_hook(_mod, args):
            inputs_per_layer[l_idx].append(args[0].detach().cpu())
        return pre_hook

    for l in range(L):
        handles.append(adapter._get_moe_router(l).register_forward_pre_hook(make_router_hook(l)))

    try:
        for batch in cal_batches:
            mask = batch["attention_mask"].bool().reshape(-1).cpu()
            token_count += int(mask.sum().item())
            _ = adapter.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
            for l in range(L):
                h_l = inputs_per_layer[l].pop(0).reshape(-1, adapter.hidden_size)[mask].to(dev)
                W_R = adapter.get_moe_router_weight(l, device=dev, dtype=torch.float32)
                saliency_sum[l] += _streaming_reap_layer(h_l, W_R, adapter, l)
    finally:
        for h in handles:
            h.remove()

    return (saliency_sum / max(1, token_count)).astype(np.float64)


@torch.no_grad()
def compute_self_prior_reap_and_mask_orders(
    adapter: ModelAdapter,
    self_prior_batches: list[dict[str, torch.Tensor]],
    max_k_layer: int,
    max_hidden_samples: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Tier-2 Zero-External-Data Self-Prior REAP (matched 1024 & full) and Self-Prior Mask-Greedy orders."""
    L, E = adapter.num_layers, adapter.num_experts
    dev = adapter.run_device()
    hidden_cpu: dict[int, list[torch.Tensor]] = {l: [] for l in range(L)}
    handles = []

    def make_router_hook(l_idx: int):
        def pre_hook(_mod, args):
            hidden_cpu[l_idx].append(args[0].detach().to(device="cpu", dtype=torch.float16))
        return pre_hook

    for l in range(L):
        handles.append(adapter._get_moe_router(l).register_forward_pre_hook(make_router_hook(l)))

    try:
        for batch in self_prior_batches:
            _ = adapter.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    finally:
        for h in handles:
            h.remove()

    reap_sp_matched = np.zeros((L, E), dtype=np.float64)
    reap_sp_full = np.zeros((L, E), dtype=np.float64)
    mask_orders: list[list[int]] = []
    rng = np.random.default_rng(seed)
    total_positions = 0
    used_samples = 0

    for l in range(L):
        h_all = torch.cat([t.reshape(-1, adapter.hidden_size) for t in hidden_cpu[l]], dim=0)
        hidden_cpu[l].clear()
        N_tok = h_all.shape[0]
        total_positions = int(N_tok)
        W_R = adapter.get_moe_router_weight(l, device=dev, dtype=torch.float32)

        # Deterministic subsample h_sub shared identically by Self-Prior Mask and Self-Prior REAP (matched budget)
        if N_tok > max_hidden_samples:
            sub_idx = torch.tensor(np.sort(rng.choice(N_tok, size=max_hidden_samples, replace=False)), dtype=torch.long)
            h_sub = h_all[sub_idx].to(device=dev, dtype=torch.float32)
        else:
            h_sub = h_all.to(device=dev, dtype=torch.float32)
        used_samples = int(h_sub.shape[0])

        reap_sp_matched[l] = _streaming_reap_layer(h_sub, W_R, adapter, l) / float(max(1, h_sub.shape[0]))

        # Full-trajectory Self-Prior REAP across all N_tok positions in chunks
        sal_l = np.zeros(E, dtype=np.float64)
        for st in range(0, N_tok, 1024):
            en = min(N_tok, st + 1024)
            sal_l += _streaming_reap_layer(h_all[st:en].to(dev), W_R, adapter, l)
        reap_sp_full[l] = sal_l / float(max(1, N_tok))

        ord_l, _ = cone_mask_greedy(
            h_sub,
            W_R,
            top_k=adapter.top_k,
            norm_topk_prob=adapter.norm_topk_prob,
            k_prune=max_k_layer,
            adapter=adapter,
            layer_idx=l,
        )
        mask_orders.append(ord_l)
        del h_all, h_sub
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "self_prior_reap_scores": reap_sp_matched,
        "self_prior_reap_orders": [np.argsort(reap_sp_matched[l]).tolist() for l in range(L)],
        "self_prior_reap_full_scores": reap_sp_full,
        "self_prior_reap_full_orders": [np.argsort(reap_sp_full[l]).tolist() for l in range(L)],
        "self_prior_mask_orders": mask_orders,
        "max_hidden_samples": used_samples,
        "total_hidden_positions": total_positions,
    }


@torch.no_grad()
def run_4way_router_tomography(
    adapter: ModelAdapter,
    device: torch.device,
    experts_per_layer: int = 8,
    prompt_len: int = 12,
) -> dict[str, Any]:
    """Compare ExpertLens (W_U), Raw W_E, Gain-Only (gamma * W_E), and W-EMG (RMSNorm(W_E)) across ALL layers."""
    L, E = adapter.num_layers, adapter.num_experts
    K = adapter.top_k
    run_dev = adapter.run_device()

    W_E = adapter.get_W_E(device=run_dev, dtype=torch.float32)
    W_U = adapter.get_W_U(device=run_dev, dtype=torch.float32)
    valid_mask = adapter.valid_vocab_mask.to(run_dev)
    valid_ids = torch.where(valid_mask)[0].cpu().numpy()

    bos_id = adapter.tokenizer.bos_token_id
    bos_prefix = [int(bos_id)] if bos_id is not None else []
    start_t = 1 if bos_prefix else 0

    rng = np.random.default_rng(202601)
    n_pick = min(E, max(2, experts_per_layer))
    if L >= 24:
        n_pick = min(E, 4)  # 4 * 32 = 128 unselected experts on 32-layer models; 8 * 16 = 128 on 16-layer

    methods = ["wemg_rmsnorm", "gain_only", "raw_we", "expertlens_wu", "random_ctrl"]
    records: list[dict[str, Any]] = []
    per_layer_stats: list[dict[str, Any]] = []

    for l in range(L):
        pre_norm = adapter.get_pre_mlp_norm(l)
        gamma_l = pre_norm.weight.to(run_dev, dtype=torch.float32)
        W_R = adapter.get_moe_router_weight(l, device=run_dev, dtype=torch.float32)

        E_norm = pre_norm.apply(W_E)
        E_gain = W_E * gamma_l[None, :]

        scores_map = {
            "wemg_rmsnorm": (E_norm @ W_R.t()).masked_fill(~valid_mask[:, None], -1e9),
            "gain_only": (E_gain @ W_R.t()).masked_fill(~valid_mask[:, None], -1e9),
            "raw_we": (W_E @ W_R.t()).masked_fill(~valid_mask[:, None], -1e9),
            "expertlens_wu": (W_U @ W_R.t()).masked_fill(~valid_mask[:, None], -1e9),
        }

        chosen_experts = sorted(rng.choice(E, size=n_pick, replace=False).tolist())
        seqs = []
        meta = []
        for e in chosen_experts:
            for m_name in methods:
                if m_name == "random_ctrl":
                    tids = rng.choice(valid_ids, size=prompt_len, replace=False).tolist()
                else:
                    _, top_t = torch.topk(scores_map[m_name][:, e], k=prompt_len, largest=True)
                    tids = top_t.cpu().tolist()
                seqs.append(bos_prefix + tids)
                meta.append((e, m_name))

        inp = torch.tensor(seqs, device=run_dev, dtype=torch.long)
        out = adapter.model(input_ids=inp, output_router_logits=True, use_cache=False)
        rl = out.router_logits[l].detach().float()
        if rl.dim() == 2:
            rl = rl.view(len(seqs), inp.shape[1], E)
        topk_e = torch.topk(rl, k=K, dim=-1).indices  # [len(seqs), T, K]

        by_e: dict[int, dict[str, float]] = {}
        by_e_hits: dict[int, dict[str, int]] = {}
        for row_idx, (e, m_name) in enumerate(meta):
            hits_mask = (topk_e[row_idx, start_t:, :] == e).any(dim=-1)
            hit_cnt = int(hits_mask.sum().item())
            hit = float(hits_mask.float().mean().item())
            by_e.setdefault(e, {})[m_name] = hit
            by_e_hits.setdefault(e, {})[f"{m_name}_hits"] = hit_cnt

        layer_means = {m_name: float(np.mean([by_e[e][m_name] for e in chosen_experts])) for m_name in methods}
        per_layer_stats.append({"layer": l, "num_experts_tested": len(chosen_experts), **layer_means})
        for e in chosen_experts:
            records.append({"layer": l, "expert": e, **by_e[e], **by_e_hits[e]})

    summary: dict[str, Any] = {
        "total_experts_tested": len(records),
        "uniform_baseline_top_k_rate": float(K / E),
        "prompt_len": prompt_len,
        "used_bos_prefix": bool(bos_prefix),
        "per_layer": per_layer_stats,
        "records": records,
        "methods": {},
        "paired_wilcoxon_vs_wemg": {},
    }
    wemg_vals = [r["wemg_rmsnorm"] for r in records]
    wemg_hits = [r["wemg_rmsnorm_hits"] for r in records]
    for m_name in methods:
        vals = [r[m_name] for r in records]
        hits = [r[f"{m_name}_hits"] for r in records]
        summary["methods"][m_name] = {
            "mean": float(np.mean(vals)),
            "ci95": bootstrap_mean_ci95(vals),
            "median": float(np.median(vals)),
        }
        if m_name != "wemg_rmsnorm":
            diffs = [w - v for w, v in zip(wemg_vals, vals)]
            summary["paired_wilcoxon_vs_wemg"][m_name] = {
                "mean_diff": float(np.mean(diffs)),
                "diff_ci95": bootstrap_mean_ci95(diffs),
                "two_sided_p": two_sided_wilcoxon(wemg_hits, hits),
                "two_sided_p_float_rate": two_sided_wilcoxon(wemg_vals, vals),
            }
    return summary


@torch.no_grad()
def _eval_nll(adapter: ModelAdapter, enc_batches: list[dict[str, torch.Tensor]]) -> float:
    total_nll = 0.0
    total_toks = 0
    for batch in enc_batches:
        out = adapter.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
        for b in range(out.logits.shape[0]):
            logits_b = out.logits[b, :-1, :].float()
            labels_b = batch["input_ids"][b, 1:]
            mask_b = batch["attention_mask"][b, 1:].float()
            loss_b = F.cross_entropy(logits_b, labels_b, reduction="none") * mask_b
            total_nll += float(loss_b.sum().item())
            total_toks += int(mask_b.sum().item())
    return float(total_nll / max(1, total_toks))


@torch.no_grad()
def eval_loo_expert_dnlls(
    adapter: ModelAdapter,
    layer_idx: int,
    expert_indices: list[int],
    short_batches: list[dict[str, torch.Tensor]],
    base_nll: float,
) -> dict[int, float]:
    """Evaluate single-expert LOO Delta-NLL for a subset of experts on layer `layer_idx`."""
    out: dict[int, float] = {}
    for e in expert_indices:
        with adapter.mask_moe_experts([(layer_idx, int(e))]):
            out[int(e)] = float(_eval_nll(adapter, short_batches) - base_nll)
    return out


@torch.no_grad()
def run_loo_layer(
    adapter: ModelAdapter,
    layer_idx: int,
    short_batches: list[dict[str, torch.Tensor]],
    base_nll: float,
    probe_modes: tuple[str, ...] = ("iso_sphere", "vocab_embed"),
    extra_scores: dict[str, np.ndarray] | None = None,
    precomputed_dnlls: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    """Run exact single-expert LOO Delta-NLL and correlate with Tier-0 / Tier-1 / Tier-2 scores on one layer."""
    from scipy.stats import spearmanr

    E = adapter.num_experts
    dev = adapter.run_device()
    W_R = adapter.get_moe_router_weight(layer_idx, device=dev, dtype=torch.float32)
    pre_gamma = adapter.get_pre_mlp_norm(layer_idx).weight.to(device=dev, dtype=torch.float32)

    aimers = np.zeros(E, dtype=np.float64)
    frobs = np.zeros(E, dtype=np.float64)
    analytic_sfes = np.zeros(E, dtype=np.float64)
    for e, wg_e, wu_e, wd_e in adapter.iter_expert_weights(layer_idx, device=dev, dtype=torch.float16):
        aimers[e] = compute_aimer_concat_score(wg_e, wu_e, wd_e)
        frobs[e] = compute_expert_frobenius(wg_e, wu_e, wd_e)
        analytic_sfes[e] = compute_analytic_sfe_score(wg_e, wu_e, wd_e, pre_norm_gamma=pre_gamma)

    uncond_sfe, _ = compute_uncond_sfe_and_gram(adapter, layer_idx, n_probes=1024, max_k_prune=min(8, E - 1), device=dev)
    own_cone_sfe = compute_own_cone_sfe_scores(adapter, layer_idx, n_probes=256, alpha=0.35, device=dev)

    cone_diags: dict[str, np.ndarray] = {}
    for mode in probe_modes:
        X_l = build_zero_data_probes(adapter, layer_idx, mode=mode, n_probes=1024, seed=42, device=dev, dtype=torch.float32)
        loc = eval_local_moe_outputs(
            X_l, W_R, top_k=adapter.top_k, norm_topk_prob=adapter.norm_topk_prob, adapter=adapter, layer_idx=layer_idx
        )
        G = compute_functional_gram(loc["routed_outputs"]).cpu().numpy()
        cone_diags[mode] = np.diag(G).copy()

    if precomputed_dnlls is not None:
        dnlls = np.asarray(precomputed_dnlls, dtype=np.float64)
        assert dnlls.shape == (E,)
    else:
        dnlls = np.zeros(E, dtype=np.float64)
        for e in range(E):
            with adapter.mask_moe_experts([(layer_idx, e)]):
                dnlls[e] = _eval_nll(adapter, short_batches) - base_nll

    score_map: dict[str, np.ndarray] = {
        "aimer_prune_inv": -aimers,
        "frobenius": frobs,
        "analytic_sfe": analytic_sfes,
        "uncond_sfe": uncond_sfe,
        "own_cone_sfe": own_cone_sfe,
    }
    for mode in probe_modes:
        score_map[f"cone_{mode}"] = cone_diags[mode]
    if extra_scores:
        for k_extra, arr_extra in extra_scores.items():
            score_map[k_extra] = np.asarray(arr_extra, dtype=np.float64)

    row_l: dict[str, Any] = {
        "layer": layer_idx,
        "mean_delta_nll": float(np.mean(dnlls)),
        "spearman_aimer_raw": float(spearmanr(dnlls, aimers).statistic),
        "dnlls": dnlls.tolist(),
        "scores": {k: v.tolist() for k, v in score_map.items()},
    }
    for s_key, s_vals in score_map.items():
        row_l[f"spearman_{s_key}"] = float(spearmanr(dnlls, s_vals).statistic)
    return row_l


def summarize_loo_audit(per_layer_rows: list[dict[str, Any]], base_nll: float) -> dict[str, Any]:
    """Aggregate per-layer LOO Delta-NLL audits into honest mean-within-layer & pooled Spearman/Pearson metrics."""
    from scipy.stats import spearmanr

    all_dnll: list[float] = []
    score_keys = list(per_layer_rows[0]["scores"].keys()) if per_layer_rows else []
    pooled_scores: dict[str, list[float]] = {k: [] for k in score_keys}
    clean_rows = []
    for row in per_layer_rows:
        all_dnll.extend(row["dnlls"])
        for k in score_keys:
            pooled_scores[k].extend(row["scores"][k])
        clean_rows.append(dict(row))

    overall: dict[str, Any] = {}
    for k in score_keys:
        per_l_rho = [float(r[f"spearman_{k}"]) for r in clean_rows]
        overall[f"mean_within_layer_spearman_{k}"] = float(np.mean(per_l_rho))
        overall[f"pooled_spearman_{k}"] = float(spearmanr(all_dnll, pooled_scores[k]).statistic)
        overall[f"pooled_pearson_{k}"] = float(np.corrcoef(all_dnll, pooled_scores[k])[0, 1])

    return {
        "audit_layers": [r["layer"] for r in clean_rows],
        "base_nll": base_nll,
        "per_layer": clean_rows,
        "overall": overall,
    }


@torch.no_grad()
def run_loo_expert_loss_audit(
    adapter: ModelAdapter,
    enc_batches: list[dict[str, torch.Tensor]],
    probe_modes: tuple[str, ...] = ("iso_sphere", "vocab_embed"),
    audit_layers: list[int] | None = None,
) -> dict[str, Any]:
    """Compute exact ground-truth single-expert LOO Delta-NLL on representative layers and correlate with scores."""
    L = adapter.num_layers
    if audit_layers is None:
        audit_layers = sorted(set([1, L // 2, max(1, L - 2)]))
    short_batches = enc_batches[: min(8, len(enc_batches))]
    base_nll = _eval_nll(adapter, short_batches)
    rows = [run_loo_layer(adapter, l, short_batches, base_nll, probe_modes=probe_modes) for l in audit_layers]
    return summarize_loo_audit(rows, base_nll)


def compute_batches_token_sha256(batches: list[dict[str, torch.Tensor]]) -> str:
    """Return deterministic SHA-256 hex digest over concatenated int64 little-endian input_ids."""
    h = hashlib.sha256()
    for batch in batches:
        ids_np = np.ascontiguousarray(batch["input_ids"].detach().cpu().numpy().astype("<i8", copy=False))
        h.update(ids_np.tobytes())
    return h.hexdigest()


def load_multidomain_eval_batches(
    adapter: ModelAdapter,
    device: torch.device,
    allow_humaneval_fallback: bool = False,
) -> dict[str, tuple[list[dict[str, torch.Tensor]], int]]:
    """Load contiguous evaluation batches for WikiText-2, Python Code (MBPP sanitized), GSM8K Math, and WikiText-2 train."""
    from datasets import load_dataset

    bs_eval = 2
    out: dict[str, tuple[list[dict[str, torch.Tensor]], int]] = {}

    def _chunk_text(text: str, num_seqs: int, seq_len: int = 512, bs: int = bs_eval) -> tuple[list[dict[str, torch.Tensor]], int]:
        ids = adapter.tokenizer.encode(text, add_special_tokens=False)
        n_chunks = min(num_seqs, len(ids) // seq_len)
        assert n_chunks >= 4, f"Insufficient tokens ({len(ids)}) for seq_len={seq_len}"
        t_ids = torch.tensor(ids[: n_chunks * seq_len], dtype=torch.long).view(n_chunks, seq_len)
        batches = []
        for i in range(0, n_chunks, bs):
            c = t_ids[i : i + bs].to(device)
            batches.append({"input_ids": c, "attention_mask": torch.ones_like(c)})
        return batches, int(n_chunks * (seq_len - 1))

    # 1. WikiText-2 test + train (for REAP calibration strictly on train)
    ds_wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test_text = "\n\n".join(t for t in ds_wt_test["text"] if isinstance(t, str) and t.strip())
    out["wikitext2"] = _chunk_text(wt_test_text, num_seqs=32, seq_len=512, bs=bs_eval)

    ds_wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_train_lines = [t for t in ds_wt_train["text"][:4000] if isinstance(t, str) and t.strip()]
    out["wikitext2_train_cal"] = _chunk_text("\n\n".join(wt_train_lines), num_seqs=16, seq_len=512, bs=bs_eval)

    # 2. Code domain (fail-closed MBPP sanitized splits; opt-in fallback discards partial splits)
    mbpp_snippets: list[str] = []
    try:
        for spl in ["test", "validation", "train"]:
            ds_c = load_dataset("google-research-datasets/mbpp", "sanitized", split=spl)
            for row in ds_c:
                mbpp_snippets.append(f"# {row['prompt']}\n{row['code']}")
    except Exception as exc:
        if not allow_humaneval_fallback:
            raise RuntimeError(
                "Failed to load MBPP sanitized split; refusing silent fallback to HumanEval "
                "(pass allow_humaneval_fallback=True to opt in explicitly)."
            ) from exc
        mbpp_snippets = []
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        for row in ds_he:
            mbpp_snippets.append(f"{row['prompt']}{row['canonical_solution']}")
    out["code_python"] = _chunk_text("\n\n".join(mbpp_snippets), num_seqs=16, seq_len=512, bs=bs_eval)

    # 3. Math domain (GSM8K test split)
    ds_m = load_dataset("openai/gsm8k", "main", split="test")
    math_texts = [f"Question: {row['question']}\nAnswer: {row['answer']}" for row in ds_m]
    out["math_gsm8k"] = _chunk_text("\n\n".join(math_texts), num_seqs=16, seq_len=512, bs=bs_eval)

    return out


def _eval_domain_ppl(
    adapter: ModelAdapter,
    domain_batches: dict[str, tuple[list[dict[str, torch.Tensor]], int]],
) -> dict[str, float]:
    res = {}
    for dname in ["wikitext2", "code_python", "math_gsm8k"]:
        batches, _ = domain_batches[dname]
        res[dname] = float(math.exp(_eval_nll(adapter, batches)))
    return res


@torch.no_grad()
def prepare_v4_tier1_orders(
    adapter: ModelAdapter,
    device: torch.device,
    max_k_layer: int,
    n_probes_uncond: int = 1024,
    n_probes_own: int = 256,
    n_probes_vocab: int = 2048,
) -> dict[str, Any]:
    """Compute Tier-0 (AIMER, Frobenius) & Tier-1 (0-forward SFE, Uncond Gram, Own-Cone, Vocab-Cone) orders."""
    L, E = adapter.num_layers, adapter.num_experts
    dev = adapter.run_device() if device.type == "meta" else device

    aimer_scores = np.zeros((L, E), dtype=np.float64)
    frob_scores = np.zeros((L, E), dtype=np.float64)
    analytic_sfe_scores = np.zeros((L, E), dtype=np.float64)
    uncond_sfe_scores = np.zeros((L, E), dtype=np.float64)
    own_cone_scores = np.zeros((L, E), dtype=np.float64)

    uncond_gram_orders: list[list[int]] = []
    vocab_cone_orders: list[list[int]] = []

    t_sfe0 = time.perf_counter()
    for l in range(L):
        pre_gamma = adapter.get_pre_mlp_norm(l).weight.to(device=dev, dtype=torch.float32)
        for e, wg_e, wu_e, wd_e in adapter.iter_expert_weights(l, device=dev, dtype=torch.float16):
            aimer_scores[l, e] = compute_aimer_concat_score(wg_e, wu_e, wd_e)
            frob_scores[l, e] = compute_expert_frobenius(wg_e, wu_e, wd_e)
            analytic_sfe_scores[l, e] = compute_analytic_sfe_score(wg_e, wu_e, wd_e, pre_norm_gamma=pre_gamma)
    analytic_seconds = float(time.perf_counter() - t_sfe0)

    t_cone0 = time.perf_counter()
    for l in range(L):
        u_sfe, u_gram_ord = compute_uncond_sfe_and_gram(
            adapter, l, n_probes=n_probes_uncond, max_k_prune=max_k_layer, seed=42, device=dev
        )
        uncond_sfe_scores[l] = u_sfe
        uncond_gram_orders.append(u_gram_ord)
        own_cone_scores[l] = compute_own_cone_sfe_scores(
            adapter, l, n_probes=n_probes_own, alpha=0.35, seed=42, device=dev
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    cone_sfe_seconds = float(time.perf_counter() - t_cone0)

    t_voc0 = time.perf_counter()
    for l in range(L):
        W_R = adapter.get_moe_router_weight(l, device=dev, dtype=torch.float32)
        X_voc = build_zero_data_probes(adapter, l, mode="vocab_embed", n_probes=n_probes_vocab, seed=42, device=dev, dtype=torch.float32)
        voc_ord, _ = cone_mask_greedy(
            X_voc,
            W_R,
            top_k=adapter.top_k,
            norm_topk_prob=adapter.norm_topk_prob,
            k_prune=max_k_layer,
            adapter=adapter,
            layer_idx=l,
        )
        vocab_cone_orders.append(voc_ord)
        del X_voc
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    vocab_cone_seconds = float(time.perf_counter() - t_voc0)

    orders = {
        "aimer_corrected_mask": [np.argsort(aimer_scores[l])[::-1].tolist() for l in range(L)],
        "frobenius_mask": [np.argsort(frob_scores[l]).tolist() for l in range(L)],
        "wemg_analytic_sfe_mask": [np.argsort(analytic_sfe_scores[l]).tolist() for l in range(L)],
        "wemg_uncond_sfe_mask": [np.argsort(uncond_sfe_scores[l]).tolist() for l in range(L)],
        "wemg_uncond_gram_mask": uncond_gram_orders,
        "wemg_own_cone_sfe_mask": [np.argsort(own_cone_scores[l]).tolist() for l in range(L)],
        "wemg_vocab_cone_mask": vocab_cone_orders,
    }
    timings = {
        "analytic_sfe_seconds": analytic_seconds,
        "uncond_and_own_cone_seconds": cone_sfe_seconds,
        "vocab_cone_mask_seconds": vocab_cone_seconds,
    }
    return {"orders": orders, "timings": timings}


@torch.no_grad()
def eval_v4_method_subset(
    adapter: ModelAdapter,
    domain_batches: dict[str, tuple[list[dict[str, torch.Tensor]], int]],
    orders: dict[str, list[list[int]]],
    method_keys: list[str],
    sp: float,
    max_k_layer: int,
) -> dict[str, dict[str, Any]]:
    """Evaluate a subset of pruning methods at sparsity `sp` across all domains."""
    L, E = adapter.num_layers, adapter.num_experts
    k_l = min(int(round(sp * E)), max_k_layer)
    n_total = L * k_l
    res: dict[str, dict[str, Any]] = {}
    for m_key in method_keys:
        ord_l = orders[m_key]
        pairs = [(l, int(e)) for l in range(L) for e in ord_l[l][:k_l]]
        with adapter.mask_moe_experts(pairs):
            ppls = _eval_domain_ppl(adapter, domain_batches)
        res[m_key] = {"sparsity": sp, "k_per_layer": k_l, "num_experts": n_total, "ppl": ppls}
    return res


@torch.no_grad()
def eval_v4_sparsity_random(
    adapter: ModelAdapter, state_or_batches: dict[str, Any], sp: float, seed_indices: list[int], max_k_layer: int | None = None
) -> dict[str, dict[str, float]]:
    L, E = adapter.num_layers, adapter.num_experts
    if "domain_batches" in state_or_batches and "max_k_layer" in state_or_batches:
        batches = state_or_batches["domain_batches"]
        max_k = int(state_or_batches["max_k_layer"])
    else:
        batches = state_or_batches
        max_k = int(max_k_layer) if max_k_layer is not None else (E - adapter.top_k - 1)
    k_l = min(int(round(sp * E)), max_k)
    out: dict[str, dict[str, float]] = {}
    for sd in seed_indices:
        rng = np.random.default_rng(1000 + sd)
        pairs_r = [(l, int(e)) for l in range(L) for e in rng.choice(E, size=k_l, replace=False)]
        with adapter.mask_moe_experts(pairs_r):
            out[str(sd)] = _eval_domain_ppl(adapter, batches)
    return out


@torch.no_grad()
def run_v4_moe_benchmark(
    adapter: ModelAdapter,
    device: torch.device,
    sparsity_pcts: tuple[float, ...] = (0.125, 0.25, 0.375),
    random_seeds: int = 10,
    return_artifacts: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Run complete two-tier v4 MoE benchmark."""
    L, E = adapter.num_layers, adapter.num_experts
    dev = adapter.run_device()
    domain_batches = load_multidomain_eval_batches(adapter, dev)
    baseline_ppl = _eval_domain_ppl(adapter, domain_batches)
    max_k_layer = min(max(int(round(sp * E)) for sp in sparsity_pcts), E - adapter.top_k - 1)

    t1 = prepare_v4_tier1_orders(adapter, dev, max_k_layer=max_k_layer)
    orders = dict(t1["orders"])

    t_reap0 = time.perf_counter()
    reap_wt2 = compute_reap_scores(adapter, domain_batches["wikitext2_train_cal"][0])
    reap_cal_seconds = float(time.perf_counter() - t_reap0)
    orders["reap_wikitext_cal_mask"] = [np.argsort(reap_wt2[l]).tolist() for l in range(L)]

    t_sp0 = time.perf_counter()
    sp_batches, sp_toks, sp_previews = generate_self_prior_batches(adapter, dev, num_seqs=32, seq_len=128, batch_size=16)
    sp_gen_seconds = float(time.perf_counter() - t_sp0)

    t_sp1 = time.perf_counter()
    sp_res = compute_self_prior_reap_and_mask_orders(adapter, sp_batches, max_k_layer=max_k_layer)
    sp_sel_seconds = float(time.perf_counter() - t_sp1)
    orders["wemg_self_prior_reap_mask"] = sp_res["self_prior_reap_orders"]
    orders["wemg_self_prior_reap_full_mask"] = sp_res["self_prior_reap_full_orders"]
    orders["wemg_self_prior_mask"] = sp_res["self_prior_mask_orders"]

    method_keys = [
        "reap_wikitext_cal_mask",
        "aimer_corrected_mask",
        "frobenius_mask",
        "wemg_analytic_sfe_mask",
        "wemg_uncond_sfe_mask",
        "wemg_uncond_gram_mask",
        "wemg_own_cone_sfe_mask",
        "wemg_vocab_cone_mask",
        "wemg_self_prior_reap_mask",
        "wemg_self_prior_reap_full_mask",
        "wemg_self_prior_mask",
    ]
    methods_results: dict[str, list[dict[str, Any]]] = {k: [] for k in method_keys + ["random_10seeds_mask"]}
    for sp in sparsity_pcts:
        step_res = eval_v4_method_subset(adapter, domain_batches, orders, method_keys, sp, max_k_layer)
        for m_k, entry in step_res.items():
            methods_results[m_k].append(entry)
        rand_raw = eval_v4_sparsity_random(adapter, domain_batches, sp, list(range(random_seeds)), max_k_layer=max_k_layer)
        seed_ppls: dict[str, list[float]] = {d: [] for d in ["wikitext2", "code_python", "math_gsm8k"]}
        for sd in range(random_seeds):
            for d, val in rand_raw[str(sd)].items():
                seed_ppls[d].append(val)
        k_l = min(int(round(sp * E)), max_k_layer)
        methods_results["random_10seeds_mask"].append(
            {
                "sparsity": sp,
                "k_per_layer": k_l,
                "num_experts": L * k_l,
                "ppl": {d: float(np.mean(vals)) for d, vals in seed_ppls.items()},
                "ppl_std": {d: float(np.std(vals)) for d, vals in seed_ppls.items()},
                "per_seed": seed_ppls,
            }
        )

    result = {
        "eval_tokens": {d: n for d, (_, n) in domain_batches.items()},
        "self_prior_tokens": sp_toks,
        "self_prior_num_seqs": 32,
        "self_prior_seq_len": 128,
        "self_prior_total_positions": sp_res["total_hidden_positions"],
        "self_prior_mask_hidden_samples": sp_res["max_hidden_samples"],
        "self_prior_previews": sp_previews,
        "baseline_ppl": baseline_ppl,
        "sparsity_pcts": list(sparsity_pcts),
        "random_seeds": random_seeds,
        "norm_topk_prob": adapter.norm_topk_prob,
        "timings": {
            **t1["timings"],
            "reap_cal_seconds": reap_cal_seconds,
            "self_prior_gen_seconds": sp_gen_seconds,
            "self_prior_orders_seconds": sp_sel_seconds,
        },
        "methods": methods_results,
    }
    if not return_artifacts:
        return result
    artifacts = {
        "domain_batches": domain_batches,
        "sp_batches": sp_batches,
        "sp_res": sp_res,
        "orders": orders,
        "self_prior_gen_seeds": [42],
        "self_prior_subsample_seed": 42,
        "eval_token_sha256": {k: compute_batches_token_sha256(b) for k, (b, _) in domain_batches.items()},
        "self_prior_token_sha256": compute_batches_token_sha256(sp_batches),
    }
    return result, artifacts
