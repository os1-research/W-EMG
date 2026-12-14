"""Deterministic CPU unit tests for W-EMG v4 Router-Cone surgery, AIMER fix, and Schur absorption."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from wemg.adapters import ModelAdapter, NormSpec, _materialize_param, _materialize_param_mutable
from wemg.cone_surgery import (
    compute_analytic_sfe_score,
    compute_functional_gram,
    compute_own_cone_sfe_scores,
    compute_self_prior_reap_and_mask_orders,
    compute_uncond_sfe_and_gram,
    cone_gram_greedy,
    cone_mask_greedy,
    cone_schur_absorb,
    eval_local_moe_outputs,
    generate_self_prior_batches,
    two_sided_wilcoxon,
)
from wemg.static_ohmmeter import compute_aimer_concat_score, compute_expert_frobenius


def _make_synthetic_experts(E: int, d: int, I: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    W_R = torch.randn((E, d), generator=g) * 0.25
    W_g = torch.randn((E, I, d), generator=g) * 0.15
    W_u = torch.randn((E, I, d), generator=g) * 0.15
    W_d = torch.randn((E, d, I), generator=g) * 0.15
    return W_R, W_g, W_u, W_d


def test_aimer_concat_and_direction():
    torch.manual_seed(0)
    # Sparse heavy-tailed expert vs dense Gaussian expert
    wg_sparse = torch.zeros(16, 32)
    wu_sparse = torch.zeros(16, 32)
    wd_sparse = torch.zeros(32, 16)
    wg_sparse[0, 0] = 5.0
    wu_sparse[0, 0] = 5.0
    wd_sparse[0, 0] = 5.0

    wg_gauss = torch.randn(16, 32) * 0.1
    wu_gauss = torch.randn(16, 32) * 0.1
    wd_gauss = torch.randn(32, 16) * 0.1

    s_sparse = compute_aimer_concat_score(wg_sparse, wu_sparse, wd_sparse)
    s_gauss = compute_aimer_concat_score(wg_gauss, wu_gauss, wd_gauss)

    # Exact manual concatenation check
    cat_g = torch.cat([wg_gauss.reshape(-1), wu_gauss.reshape(-1), wd_gauss.reshape(-1)])
    manual_g = float((cat_g.abs().mean() / (cat_g.pow(2).mean().sqrt() + 1e-12)).item())
    assert abs(s_gauss - manual_g) < 1e-6

    # Gaussian approaches sqrt(2/pi) (~0.798), sparse outlier is tiny -> AIMER prunes LARGEST score first (the uniform one)
    assert s_gauss > s_sparse
    assert abs(s_gauss - math.sqrt(2.0 / math.pi)) < 0.05

    frob = compute_expert_frobenius(wg_sparse, wu_sparse, wd_sparse)
    assert abs(frob - math.sqrt(75.0)) < 1e-5


def test_cone_mask_avoids_pruning_twins():
    """Verify greedy cone_mask_greedy protects one of two identical twin experts unlike first-order pruning."""
    torch.manual_seed(11)
    E, N, d, I, top_k = 6, 512, 16, 24, 2
    X = F.normalize(torch.randn(N, d), dim=-1) * math.sqrt(d)
    W_R, W_g, W_u, W_d = _make_synthetic_experts(E, d, I, seed=11)

    # Make Experts 0 and 1 near-identical strong twins
    W_R[1] = W_R[0].clone() + 1e-4 * torch.randn(d)
    W_g[1] = W_g[0].clone()
    W_u[1] = W_u[0].clone()
    W_d[1] = W_d[0].clone()
    W_d[0] *= 3.0
    W_d[1] *= 3.0

    # Make Expert 2 tiny weak redundant expert; Experts 3,4,5 strong orthogonal specialists
    W_d[2] *= 0.05
    W_d[3] *= 4.0
    W_d[4] *= 4.0
    W_d[5] *= 4.0

    # Force first-order diagonal ranking vs cone_mask_greedy for k_prune = 2
    pruned_mask, _ = cone_mask_greedy(X, W_R, W_g, W_u, W_d, top_k=top_k, norm_topk_prob=False, k_prune=2)
    # Must prune Expert 2 AND at most ONE of the twins {0, 1} (never both 0 and 1!)
    assert 2 in pruned_mask
    assert not (0 in pruned_mask and 1 in pruned_mask), f"Twin failure: pruned {pruned_mask}"

    # Verify cone_gram_greedy also avoids pruning both twins (Gram off-diagonal between 0 and 1 is large & positive!)
    out = eval_local_moe_outputs(X, W_R, W_g, W_u, W_d, top_k=top_k, norm_topk_prob=False)
    G = compute_functional_gram(out["routed_outputs"]).numpy()
    assert G[0, 1] > 0.5 * min(G[0, 0], G[1, 1])
    pruned_gram = cone_gram_greedy(G, k_prune=2)
    assert not (0 in pruned_gram and 1 in pruned_gram), f"Gram pruned both twins: {pruned_gram}"


def test_schur_absorption_reduces_mse_zero_extra_params():
    """Verify closed-form Schur absorption reduces reconstruction MSE strictly for BOTH norm_topk_prob regimes."""
    torch.manual_seed(23)
    E, N, d, I, top_k = 8, 512, 24, 32, 4
    X_probe = F.normalize(torch.randn(N, d), dim=-1) * math.sqrt(d)
    X_heldout = F.normalize(torch.randn(N, d), dim=-1) * math.sqrt(d)
    W_R, W_g, W_u, W_d = _make_synthetic_experts(E, d, I, seed=23)

    for norm_topk_prob in (False, True):
        pruned, _ = cone_mask_greedy(
            X_probe, W_R, W_g, W_u, W_d, top_k=top_k, norm_topk_prob=norm_topk_prob, k_prune=2
        )
        res = cone_schur_absorb(
            X_probe, W_R, W_g, W_u, W_d, top_k=top_k, norm_topk_prob=norm_topk_prob, pruned_experts=pruned, mode="router_mask"
        )
        assert res["mse_after"] <= res["mse_before"] + 1e-8
        assert len(res["multipliers"]) == E - len(pruned)
        for m in res["multipliers"].values():
            assert 0.5 <= m <= 2.0

        # Check out-of-sample generalization on X_heldout after folding multipliers directly into W_d
        W_d_abs = W_d.clone()
        for e_s, mult in res["multipliers"].items():
            W_d_abs[e_s].mul_(mult)

        active = torch.ones(E, dtype=torch.bool)
        active[pruned] = False

        y_ref = eval_local_moe_outputs(X_heldout, W_R, W_g, W_u, W_d, top_k=top_k, norm_topk_prob=norm_topk_prob)["Y_full"]
        y_uncomp = eval_local_moe_outputs(
            X_heldout, W_R, W_g, W_u, W_d, top_k=top_k, norm_topk_prob=norm_topk_prob, active_mask=active
        )["Y_full"]
        y_comp = eval_local_moe_outputs(
            X_heldout, W_R, W_g, W_u, W_d_abs, top_k=top_k, norm_topk_prob=norm_topk_prob, active_mask=active
        )["Y_full"]

        mse_uncomp = float((y_ref - y_uncomp).pow(2).mean().item())
        mse_comp = float((y_ref - y_comp).pow(2).mean().item())
        assert mse_comp <= mse_uncomp + 1e-6


def test_both_routing_semantics_and_wilcoxon():
    """Verify exact agreement between eval_local_moe_outputs and explicit PyTorch OLMoE/GraniteMoe forwards + two-sided Wilcoxon."""
    torch.manual_seed(31)
    E, N, d, I, top_k = 6, 32, 12, 16, 2
    X = torch.randn(N, d)
    W_R, W_g, W_u, W_d = _make_synthetic_experts(E, d, I, seed=31)

    for norm_topk_prob in (False, True):
        out = eval_local_moe_outputs(X, W_R, W_g, W_u, W_d, top_k=top_k, norm_topk_prob=norm_topk_prob)
        logits = X @ W_R.t()
        if norm_topk_prob:
            tl, ti = torch.topk(logits, k=top_k, dim=-1)
            tw = torch.softmax(tl, dim=-1)
        else:
            tw, ti = torch.topk(torch.softmax(logits, dim=-1), k=top_k, dim=-1)

        y_ref = torch.zeros(N, d)
        for n in range(N):
            for slot in range(top_k):
                e = int(ti[n, slot])
                w = tw[n, slot]
                h = F.silu(X[n] @ W_g[e].t()) * (X[n] @ W_u[e].t())
                y_ref[n] += w * (h @ W_d[e].t())
        assert torch.allclose(out["Y_full"], y_ref, atol=1e-5, rtol=1e-5)

    # Verify two-sided Wilcoxon minimum p on n=20 pairs is 2 / 2^20 (~1.907e-6), NOT 9.54e-7
    p = two_sided_wilcoxon(list(range(1, 21)), [0.0] * 20)
    assert abs(p - (2.0 / (2**20))) < 1e-9


def test_mask_moe_experts_works_on_granite_and_olmoe_routers():
    """Verify mask_moe_experts & apply_expert_modifications on GraniteMoe-style and OLMoE-style mock layers."""
    torch.manual_seed(99)
    E, d, I = 4, 8, 12

    class MockRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(E, d))

        def forward(self, h):
            logits = F.linear(h, self.weight).float()
            tl, ti = logits.topk(2, dim=-1)
            tw = torch.softmax(tl, dim=-1)
            return ti, tw, logits

    class MockExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, d))
            self.down_proj = nn.Parameter(torch.ones(E, d, I))

    class MockLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.block_sparse_moe = nn.Module()
            self.block_sparse_moe.router = MockRouter()
            self.block_sparse_moe.experts = MockExperts()

    adapter = ModelAdapter.__new__(ModelAdapter)
    adapter._layers = nn.ModuleList([MockLayer()])
    adapter.num_layers = 1
    adapter.num_experts = E
    adapter.top_k = 2
    adapter.hidden_size = d
    adapter.intermediate_size = I
    adapter.arch_type = "moe_swiglu"
    adapter.norm_topk_prob = True

    x = torch.randn(10, d)
    # Before masking, mask Expert 0 and check top-2 never selects 0
    with adapter.mask_moe_experts([(0, 0)]):
        ti, tw, logits_masked = adapter._layers[0].block_sparse_moe.router(x)
        assert not (ti == 0).any()
        assert torch.allclose(logits_masked[:, 0], torch.full((10,), -1e4))

    # Outside context, router restores clean logits; also verify reversible scale_map
    with adapter.apply_expert_modifications(zero_pairs=[(0, 1)], scale_map={(0, 2): 1.5}):
        assert torch.allclose(adapter._layers[0].block_sparse_moe.experts.down_proj[1], torch.zeros(d, I))
        assert torch.allclose(adapter._layers[0].block_sparse_moe.experts.down_proj[2], torch.full((d, I), 1.5))
    assert torch.allclose(adapter._layers[0].block_sparse_moe.experts.down_proj[1], torch.ones(d, I))
    assert torch.allclose(adapter._layers[0].block_sparse_moe.experts.down_proj[2], torch.ones(d, I))


def test_meta_tensor_materialization_from_hf_hook():
    """Verify _materialize_param and _materialize_param_mutable recover CPU-offloaded tensors."""
    real_w = torch.randn(8, 6)
    mod = nn.Linear(6, 8, bias=False).to("meta")

    class FakeHook:
        def __init__(self, t: torch.Tensor):
            self.weights_map = {"weight": t}

    mod._hf_hook = FakeHook(real_w)
    got = _materialize_param(mod, "weight")
    assert got.device.type == "cpu"
    assert torch.allclose(got, real_w)

    mut = _materialize_param_mutable(mod, "weight")
    mut.zero_()
    assert torch.allclose(real_w, torch.zeros(8, 6))


def test_analytic_sfe_scale_invariance_and_mc_agreement():
    """Verify compute_analytic_sfe_score is invariant to SwiGLU column rescaling and matches Monte Carlo."""
    # Check empirical RMSNorm Monte Carlo convergence on d=128 (finite-d chi-sphere ratio -> 1)
    torch.manual_seed(7)
    d, I = 128, 24
    wg = torch.randn(I, d) * 0.25
    wu = torch.randn(I, d) * 0.25
    q, _ = torch.linalg.qr(torch.randn(d, I))
    wd = q * 1.4
    gamma = torch.rand(d) * 1.5 + 0.5

    s_base = compute_analytic_sfe_score(wg, wu, wd, pre_norm_gamma=gamma)
    alpha = torch.linspace(0.4, 2.7, I)
    s_rescaled = compute_analytic_sfe_score(wg, wu * alpha[:, None], wd / alpha[None, :], pre_norm_gamma=gamma)
    assert abs(s_base - s_rescaled) < 1e-5, f"Scale invariance broken: {s_base} vs {s_rescaled}"

    # Verify Frobenius changes while analytic SFE does not
    frob_base = compute_expert_frobenius(wg, wu, wd)
    frob_rescaled = compute_expert_frobenius(wg, wu * alpha[:, None], wd / alpha[None, :])
    assert abs(frob_base - frob_rescaled) > 0.2

    # Check empirical RMSNorm Monte Carlo convergence (<3% relative tolerance)
    N = 16384
    z = torch.randn(N, d)
    x = (z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * gamma[None, :]
    f_x = (F.silu(x @ wg.t()) * (x @ wu.t())) @ wd.t()
    s_mc = float(torch.sqrt(f_x.pow(2).sum(dim=-1).mean()).item())
    rel_err = abs(s_mc - s_base) / s_base
    assert rel_err < 0.03, f"Analytic SFE={s_base:.4f} diverged from MC={s_mc:.4f} (rel={rel_err:.4f})"


def _build_tiny_mock_moe_adapter(E: int = 6, d: int = 12, I: int = 16, vocab: int = 32):
    torch.manual_seed(17)

    class TinyRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(E, d) * 0.3)

        def forward(self, h):
            return F.linear(h, self.weight)

    class TinyExp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(d, I, bias=False)
            self.up_proj = nn.Linear(d, I, bias=False)
            self.down_proj = nn.Linear(I, d, bias=False)

    class TinyNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.variance_epsilon = 1e-6

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = TinyNorm()
            self.mlp = nn.Module()
            self.mlp.router = TinyRouter()
            self.mlp.experts = nn.ModuleList([TinyExp() for _ in range(E)])

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([TinyLayer()])

        def forward(self, input_ids=None, attention_mask=None, use_cache=False):
            h = self.embed(input_ids)
            for lyr in self.layers:
                _ = lyr.mlp.router(h)
            return type("Out", (), {"logits": torch.zeros(input_ids.shape[0], input_ids.shape[1], vocab)})()

        def generate(self, input_ids=None, max_new_tokens=1, **kwargs):
            extra = torch.randint(0, vocab, (input_ids.shape[0], max_new_tokens))
            return torch.cat([input_ids, extra], dim=1)

    class TinyTok:
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = 0
        all_special_ids = [0, 1, 2]

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(x) for x in ids)

    model = TinyModel()
    adapter = ModelAdapter.__new__(ModelAdapter)
    adapter.model = model
    adapter.tokenizer = TinyTok()
    adapter._embed = model.embed
    adapter._lm_head = nn.Linear(d, vocab, bias=False)
    adapter._layers = model.layers
    adapter.num_layers = 1
    adapter.num_experts = E
    adapter.top_k = 2
    adapter.hidden_size = d
    adapter.intermediate_size = I
    adapter.vocab_size = vocab
    adapter.arch_type = "moe_swiglu"
    adapter.norm_topk_prob = True
    adapter.valid_vocab_mask = torch.ones(vocab, dtype=torch.bool)
    adapter._mod_to_name = {m: n for n, m in model.named_modules()}
    return adapter


def test_tier1_uncond_own_cone_and_tier2_self_prior():
    """Verify uncond_sfe, own_cone_sfe, self-prior generation, and self-prior REAP/Mask-Greedy on tiny MoE."""
    adapter = _build_tiny_mock_moe_adapter()
    dev = torch.device("cpu")

    # Make expert 0 weaker by scaling down_proj by 0.05
    with torch.no_grad():
        adapter._layers[0].mlp.experts[0].down_proj.weight.mul_(0.05)

    u_sfe, u_gram = compute_uncond_sfe_and_gram(adapter, 0, n_probes=128, max_k_prune=2, device=dev)
    own_sfe = compute_own_cone_sfe_scores(adapter, 0, n_probes=64, device=dev)
    assert u_sfe.shape == (6,) and len(u_gram) == 2
    assert own_sfe.shape == (6,)
    assert u_sfe[0] == min(u_sfe) and own_sfe[0] == min(own_sfe)

    batches, n_toks, previews = generate_self_prior_batches(adapter, dev, num_seqs=4, seq_len=12, batch_size=2)
    assert len(batches) == 2 and n_toks == 44 and len(previews) == 3

    sp_res = compute_self_prior_reap_and_mask_orders(adapter, batches, max_k_layer=2, max_hidden_samples=32)
    assert sp_res["self_prior_reap_scores"].shape == (1, 6)
    assert len(sp_res["self_prior_mask_orders"][0]) == 2


def test_hf_olmoe_and_granite_expert_parity():
    """Verify exact HF output parity on square OLMoE gate_up_proj (48x48 & 2048x2048) and GraniteMoE."""
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM, OlmoeConfig, OlmoeForCausalLM

    class _DummyTok:
        all_special_ids = [0, 1, 2]
        added_tokens_decoder = {}
        bos_token_id = 1
        eos_token_id = 2

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(x) for x in ids)

    torch.manual_seed(11)
    # 1) Tiny OLMoE (hidden_size=48, intermediate_size=24 -> square 48x48 gate_up_proj) + Granite (48, 16)
    olmoe_tiny = OlmoeForCausalLM(
        OlmoeConfig(
            vocab_size=64,
            hidden_size=48,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_local_experts=8,
            num_experts_per_tok=2,
            norm_topk_prob=False,
        )
    ).eval()
    granite_tiny = GraniteMoeForCausalLM(
        GraniteMoeConfig(
            vocab_size=64,
            hidden_size=48,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_local_experts=8,
            num_experts_per_tok=2,
            tie_word_embeddings=True,
        )
    ).eval()
    # 2) Full OLMoE hidden dimensions (hidden_size=2048, intermediate_size=1024 -> 2048x2048 gate_up_proj)
    olmoe_full = OlmoeForCausalLM(
        OlmoeConfig(
            vocab_size=64,
            hidden_size=2048,
            intermediate_size=1024,
            num_hidden_layers=1,
            num_attention_heads=16,
            num_key_value_heads=16,
            num_local_experts=4,
            num_experts_per_tok=2,
            norm_topk_prob=False,
        )
    ).eval()

    for label, mdl in [("olmoe_tiny", olmoe_tiny), ("granite_tiny", granite_tiny), ("olmoe_full", olmoe_full)]:
        adapter = ModelAdapter(label, mdl, _DummyTok())
        X = torch.randn(10, adapter.hidden_size, dtype=torch.float32)
        W_R = adapter.get_moe_router_weight(0, dtype=torch.float32)
        y_adapter = eval_local_moe_outputs(
            X, W_R, top_k=adapter.top_k, norm_topk_prob=adapter.norm_topk_prob, adapter=adapter, layer_idx=0
        )["Y_full"]
        with torch.no_grad():
            y_hf = adapter._get_moe_block(0)(X.unsqueeze(0)).squeeze(0).float()
        rel_err = float((y_adapter - y_hf).norm() / (y_hf.norm() + 1e-12))
        assert rel_err < 1e-5, f"{label} rel_err={rel_err}"

        mask_pairs = [(0, 0), (0, 2)]
        active = torch.ones(adapter.num_experts, dtype=torch.bool)
        active[[0, 2]] = False
        y_masked_local = eval_local_moe_outputs(
            X,
            W_R,
            top_k=adapter.top_k,
            norm_topk_prob=adapter.norm_topk_prob,
            active_mask=active,
            adapter=adapter,
            layer_idx=0,
        )["Y_full"]
        with torch.no_grad(), adapter.mask_moe_experts(mask_pairs):
            y_masked_hf = adapter._get_moe_block(0)(X.unsqueeze(0)).squeeze(0).float()
        masked_err = float((y_masked_local - y_masked_hf).norm() / (y_masked_hf.norm() + 1e-12))
        assert masked_err < 1e-5, f"{label} masked_err={masked_err}"


def test_cone_mask_greedy_exact_parity_both_renorm_modes():
    """Verify exact brute-force greedy parity for both norm_topk_prob=False (OLMoE) and True (Granite)."""
    import pytest
    from wemg.cone_surgery import compute_native_router_weights

    def _brute_force_greedy(X: torch.Tensor, W_R: torch.Tensor, W_g: torch.Tensor, W_u: torch.Tensor, W_d: torch.Tensor, top_k: int, norm_topk_prob: bool, k_prune: int):
        E = W_R.shape[0]
        N = X.shape[0]
        F_e = torch.stack(
            [(F.silu(X @ W_g[e].t()) * (X @ W_u[e].t())) @ W_d[e].t() for e in range(E)],
            dim=1,
        )  # [N, E, d]
        logits = X @ W_R.t()
        _, _, gates_full = compute_native_router_weights(logits, top_k=top_k, norm_topk_prob=norm_topk_prob)
        Y_full = torch.einsum("ne,ned->nd", gates_full, F_e).double()
        active = torch.ones(E, dtype=torch.bool)
        pruned, trace = [], []
        for _ in range(k_prune):
            best_e, best_mse = -1, math.inf
            for e in torch.where(active)[0].tolist():
                active[e] = False
                _, _, g_cand = compute_native_router_weights(logits, top_k=top_k, norm_topk_prob=norm_topk_prob, active_mask=active)
                Y_cand = torch.einsum("ne,ned->nd", g_cand, F_e).double()
                mse = float((Y_full - Y_cand).pow(2).sum().item() / float(N))
                active[e] = True
                if mse < best_mse:
                    best_mse = mse
                    best_e = e
            active[best_e] = False
            pruned.append(int(best_e))
            trace.append(best_mse)
        return pruned, trace

    for norm_topk_prob in (False, True):
        for (E, K, steps, N, n_seeds) in [(8, 2, 3, 16, 50), (64, 8, 3, 64, 10)]:
            d = 12 if E == 8 else 16
            I = 8
            for sd in range(n_seeds):
                g = torch.Generator().manual_seed(5000 + sd + (1000 if norm_topk_prob else 0))
                X = F.normalize(torch.randn((N, d), generator=g), dim=-1) * math.sqrt(d)
                W_R = torch.randn((E, d), generator=g) * 0.6
                W_g = torch.randn((E, I, d), generator=g) * 0.2
                W_u = torch.randn((E, I, d), generator=g) * 0.2
                W_d = torch.randn((E, d, I), generator=g) * 0.2

                got_ord, got_tr = cone_mask_greedy(
                    X, W_R, W_g, W_u, W_d, top_k=K, norm_topk_prob=norm_topk_prob, k_prune=steps
                )
                ref_ord, ref_tr = _brute_force_greedy(X, W_R, W_g, W_u, W_d, top_k=K, norm_topk_prob=norm_topk_prob, k_prune=steps)
                assert got_ord == ref_ord, f"mode={norm_topk_prob} shape={(E,K,N)} seed={sd}: {got_ord} != {ref_ord}"
                assert got_tr == pytest.approx(ref_tr, rel=1e-3, abs=1e-7)


def test_self_prior_matched_budget_and_tomography_records():
    """Verify matched-budget Self-Prior REAP, tomography records preservation, and LOO raw array preservation."""
    from wemg.cone_surgery import run_4way_router_tomography, summarize_loo_audit

    adapter = _build_tiny_mock_moe_adapter()
    dev = torch.device("cpu")

    # Extend tiny mock model.forward to support output_router_logits=True
    orig_fwd = adapter.model.forward

    def fwd_with_router(input_ids=None, attention_mask=None, output_router_logits=False, use_cache=False):
        out = orig_fwd(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        if output_router_logits:
            h = adapter.model.embed(input_ids)
            out.router_logits = tuple(lyr.mlp.router(h) for lyr in adapter.model.layers)
        return out

    adapter.model.forward = fwd_with_router

    batches, _, _ = generate_self_prior_batches(adapter, dev, num_seqs=6, seq_len=12, batch_size=3, seed=7)
    sp_res = compute_self_prior_reap_and_mask_orders(adapter, batches, max_k_layer=2, max_hidden_samples=16, seed=42)
    assert sp_res["max_hidden_samples"] == 16
    assert sp_res["total_hidden_positions"] == 72
    assert sp_res["self_prior_reap_scores"].shape == (1, 6)
    assert sp_res["self_prior_reap_full_scores"].shape == (1, 6)
    assert len(sp_res["self_prior_reap_full_orders"][0]) == 6

    tomo = run_4way_router_tomography(adapter, device=dev, experts_per_layer=4, prompt_len=6)
    assert len(tomo["records"]) == tomo["total_experts_tested"] == 4
    wemg_hits = [r["wemg_rmsnorm_hits"] for r in tomo["records"]]
    wu_hits = [r["expertlens_wu_hits"] for r in tomo["records"]]
    assert abs(tomo["paired_wilcoxon_vs_wemg"]["expertlens_wu"]["two_sided_p"] - two_sided_wilcoxon(wemg_hits, wu_hits)) < 1e-12

    fake_rows = [
        {"layer": 0, "mean_delta_nll": 0.1, "spearman_a": 0.5, "dnlls": [0.1, 0.2, 0.3], "scores": {"a": [1.0, 2.0, 3.0]}},
    ]
    loo = summarize_loo_audit(fake_rows, base_nll=1.0)
    assert loo["per_layer"][0]["dnlls"] == [0.1, 0.2, 0.3]
    assert loo["per_layer"][0]["scores"]["a"] == [1.0, 2.0, 3.0]


def test_cone_mask_greedy_saturation_margins_no_cancellation():
    """Verify hit-excluded non_hit_sq avoids catastrophic cancellation at saturated Top-K margins."""
    from wemg.cone_surgery import compute_native_router_weights

    E, K, N, d, I = 64, 8, 1024, 2, 4
    for margin in (12.0, 20.0, 25.0, 30.0):
        g = torch.Generator().manual_seed(int(margin * 100))
        X = F.normalize(torch.randn((N, d), generator=g), dim=-1) * math.sqrt(d)
        W_R = torch.randn((E, d), generator=g) * 0.2
        W_g = torch.randn((E, I, d), generator=g) * 0.2
        W_u = torch.randn((E, I, d), generator=g) * 0.2
        W_d = torch.randn((E, d, I), generator=g) * 0.2

        logits = X @ W_R.t()
        # Saturate expert 0 on token 0 with huge router margin while making expert 63 nearly zero output
        logits[0, :] = -margin
        logits[0, 0] = 0.0
        with torch.no_grad():
            W_d[63].zero_()
            # Ensure expert 0 has meaningful output if ever pruned on token 0
            W_d[0].fill_(0.5)
            W_g[0].fill_(0.5)
            W_u[0].fill_(0.5)

        F_e = torch.stack(
            [(F.silu(X @ W_g[e].t()) * (X @ W_u[e].t())) @ W_d[e].t() for e in range(E)],
            dim=1,
        )
        # Reconstruct fake cache directly on logits + unweighted F_e to isolate logit-margin cancellation
        _, _, g_full = compute_native_router_weights(logits, top_k=K, norm_topk_prob=False)
        Y_full = torch.einsum("ne,ned->nd", g_full, F_e).double()
        active = torch.ones(E, dtype=torch.bool)
        best_ref, best_mse = -1, math.inf
        for e in range(E):
            active[e] = False
            _, _, g_c = compute_native_router_weights(logits, top_k=K, norm_topk_prob=False, active_mask=active)
            mse = float((Y_full - torch.einsum("ne,ned->nd", g_c, F_e).double()).pow(2).sum().item() / N)
            active[e] = True
            if mse < best_mse:
                best_mse = mse
                best_ref = e

        cache = {
            "logits": logits,
            "F_T": F_e.half(),
            "store_dev": logits.device,
            "Y_full": Y_full.float(),
            "top_k": K,
            "norm_topk_prob": False,
        }
        got_ord, _ = cone_mask_greedy(X, W_R, W_g, W_u, W_d, top_k=K, norm_topk_prob=False, k_prune=1, cache=cache)
        assert got_ord[0] == best_ref, f"margin={margin}: got {got_ord[0]} != ref {best_ref}"


def test_load_multidomain_eval_batches_fails_closed_on_mbpp(monkeypatch):
    """Verify MBPP loader never silently mixes partial MBPP snippets or falls back to HumanEval."""
    import types
    import pytest
    from wemg.cone_surgery import load_multidomain_eval_batches

    adapter = _build_tiny_mock_moe_adapter()

    def _encode(text, add_special_tokens=False):
        return [1] * max(4096, len(text))

    adapter.tokenizer.encode = _encode

    def fake_load_dataset(name, config=None, split=None):
        if name == "Salesforce/wikitext":
            return {"text": ["hello world " * 200] * 100}
        if name == "google-research-datasets/mbpp":
            if split == "validation":
                raise OSError("Simulated network drop on validation split")
            return [{"prompt": "add", "code": "def f(a,b): return a+b"}] * 50
        raise AssertionError(f"Unexpected dataset load: {name}")

    fake_ds_mod = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(__import__("sys").modules, "datasets", fake_ds_mod)

    with pytest.raises(RuntimeError, match="Failed to load MBPP sanitized split"):
        load_multidomain_eval_batches(adapter, torch.device("cpu"))
