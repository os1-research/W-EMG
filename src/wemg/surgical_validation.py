"""Phase 3: Causal Verification, WikiText-2 Surgical Pruning, and MoE Grafting / Pruning Validation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import ModelAdapter, clean_token

NEUTRAL_PROMPTS = [
    "The following is a brief summary of",
    "In this section we examine the",
    "According to recent observations, the main",
    "There are several important factors to consider when",
    "This example illustrates how the system",
]

HELD_OUT_TEXTS = [
    "Quantum mechanics describes physical properties of nature at the scale of atoms and subatomic particles, replacing classical determinism with wavefunctions and probability amplitudes.",
    "During the fourteenth century, trade routes across the Indian Ocean connected East African ports with merchants from Arabia, Persia, India, and southern China.",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "Photosynthesis converts light energy into chemical energy stored in carbohydrate molecules synthesized from carbon dioxide and water inside chloroplasts.",
    "The theorem states that every bounded sequence in Euclidean space contains a convergent subsequence, a foundational result in real analysis.",
    "SQL queries use SELECT, FROM, WHERE, and GROUP BY clauses to aggregate relational records stored across normalized database tables.",
    "Tectonic plates move several centimeters each year driven by mantle convection, generating earthquakes along subduction zones and mid-ocean ridges.",
    "In linguistics, morphology analyzes the internal structure of words through stems, prefixes, suffixes, and inflectional paradigms.",
    "Electric motors convert electrical energy into mechanical torque through the interaction between magnetic fields and current-carrying windings.",
    "Public health campaigns combining clean water infrastructure with routine vaccination dramatically reduced infectious disease mortality in the twentieth century.",
    "Linear regression estimates conditional expectations by minimizing the sum of squared residuals between observed outcomes and affine predictors.",
    "Architectural acoustics balances sound absorption and diffusion so speech remains intelligible across large concert halls and lecture theaters.",
]

_WIKITEXT2_TEXT_CACHE: str | None = None


def _normalized_rank_np(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = arr.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64) / float(n - 1)
    return ranks


def compute_veto_hybrid_safe_rooms(
    live_drive: np.ndarray,
    live_freq: np.ndarray,
    router_kurtosis: np.ndarray,
    out_kurtosis: np.ndarray,
    graft_score: np.ndarray,
    *,
    veto_quantile: float | None = 0.75,
) -> list[int]:
    """Rank 1D layer experts `0..E-1` from safest grafting room to sharpest protected specialist.

    When `veto_quantile` is in `(0, 1]` (default `0.75`), uses Noisy-OR static kurtosis fusion and places a hard
    veto barrier on any expert whose static specialist peak `max(rank(rk), rank(ok), rank(graft_score))` or live
    drive rank reaches `veto_quantile`, preventing single-language calibration from deleting dormant code or
    multilingual specialists. Pass `veto_quantile=None` for linear rank fusion.
    """
    if veto_quantile is not None and not 0.0 < float(veto_quantile) <= 1.0:
        raise ValueError(f"veto_quantile must be None or in (0, 1], got {veto_quantile!r}")
    r_drive = _normalized_rank_np(live_drive)
    r_freq = _normalized_rank_np(live_freq)
    r_rk = _normalized_rank_np(router_kurtosis)
    r_ok = _normalized_rank_np(out_kurtosis)
    if veto_quantile is None:
        k_static = _normalized_rank_np(0.5 * r_rk + 0.5 * r_ok)
        score = 0.60 * r_drive + 0.15 * r_freq + 0.25 * k_static
    else:
        r_gs = _normalized_rank_np(graft_score)
        k_or = _normalized_rank_np(1.0 - (1.0 - r_rk) * (1.0 - r_ok))
        k_peak = np.maximum(np.maximum(r_rk, r_ok), r_gs)
        s_base = 0.60 * r_drive + 0.15 * r_freq + 0.25 * k_or
        protected = (np.maximum(r_drive, k_peak) >= float(veto_quantile)).astype(np.float64)
        score = s_base + protected * (1.0 + s_base)
    return np.argsort(score, kind="mergesort").tolist()


def _bootstrap_mean_ci95(vals: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def _get_wikitext2_text() -> str | None:
    global _WIKITEXT2_TEXT_CACHE
    if _WIKITEXT2_TEXT_CACHE is not None:
        return _WIKITEXT2_TEXT_CACHE
    try:
        from datasets import load_dataset
    except Exception:
        return None

    for ds_name in ["Salesforce/wikitext", "wikitext"]:
        try:
            ds = load_dataset(ds_name, "wikitext-2-raw-v1", split="test")
            lines = [t for t in ds["text"] if isinstance(t, str) and t.strip()]
            text = "\n\n".join(lines)
            if len(text) > 10000:
                _WIKITEXT2_TEXT_CACHE = text
                return text
        except Exception:
            continue
    return None


def load_wikitext2_batches(
    adapter: ModelAdapter,
    device: torch.device,
    num_seqs: int = 32,
    seq_len: int = 512,
    batch_size: int = 2,
) -> tuple[list[dict[str, torch.Tensor]], str, int]:
    """Load contiguous WikiText-2 test chunks (or fallback HELD_OUT_TEXTS if offline)."""
    text = _get_wikitext2_text()
    if text is not None:
        ids = adapter.tokenizer.encode(text, add_special_tokens=False)
        max_chunks = min(num_seqs, len(ids) // seq_len)
        if max_chunks >= 8:
            used_ids = torch.tensor(ids[: max_chunks * seq_len], dtype=torch.long).view(max_chunks, seq_len)
            batches: list[dict[str, torch.Tensor]] = []
            for i in range(0, max_chunks, batch_size):
                chunk = used_ids[i : i + batch_size].to(device)
                batches.append({"input_ids": chunk, "attention_mask": torch.ones_like(chunk)})
            return batches, "wikitext-2-raw-v1", int(max_chunks * (seq_len - 1))

    batches = []
    tot_toks = 0
    for i in range(0, len(HELD_OUT_TEXTS), 4):
        enc = adapter.tokenizer(
            HELD_OUT_TEXTS[i : i + 4],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        batches.append(enc)
        tot_toks += int(enc["attention_mask"][:, 1:].sum().item())
    return batches, "held_out_fallback", tot_toks


@torch.no_grad()
def _eval_perplexity(adapter: ModelAdapter, enc_batches: list[dict[str, torch.Tensor]]) -> float:
    """Memory-safe row-wise cross-entropy perplexity (prevents large [B, T, V] fp32 allocation)."""
    total_nll = 0.0
    total_toks = 0
    for batch in enc_batches:
        out = adapter.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
        bs = out.logits.shape[0]
        for b in range(bs):
            logits_b = out.logits[b, :-1, :].float()
            labels_b = batch["input_ids"][b, 1:]
            mask_b = batch["attention_mask"][b, 1:].float()
            loss_b = F.cross_entropy(logits_b, labels_b, reduction="none") * mask_b
            total_nll += float(loss_b.sum().item())
            total_toks += int(mask_b.sum().item())
    return float(math.exp(total_nll / max(1, total_toks)))


@torch.no_grad()
def run_causal_output_verification(
    adapter: ModelAdapter,
    static_results: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Clamp top high-kurtosis neurons at calibrated physiological scale & verify Pearson r + Spearman rho."""
    from scipy.stats import spearmanr

    arr = static_results["arrays"]
    L = adapter.num_layers
    I = adapter.intermediate_size
    out_kurt = arr["out_kurtosis"]
    norm_down = arr["norm_down"]
    top_prom_ids = arr["top_prom_ids"]
    top_supp_ids = arr["top_supp_ids"]

    W_U = adapter.get_W_U(device=device, dtype=torch.float32)
    final_norm = adapter.get_final_norm()
    gamma_f = final_norm.weight.to(device=device, dtype=torch.float32)
    valid_ids = torch.where(adapter.valid_vocab_mask)[0].numpy()

    late_start = L // 2
    late_score = out_kurt[late_start:] * np.where(norm_down[late_start:] > np.median(norm_down), 1.0, 0.0)
    late_flat = np.argsort(late_score.ravel())[::-1][:30]
    early_end = max(2, L // 3)
    early_score = out_kurt[:early_end] * np.where(norm_down[:early_end] > np.median(norm_down), 1.0, 0.0)
    early_flat = np.argsort(early_score.ravel())[::-1][:10]

    selected = [(late_start + int(fi // I), int(fi % I), "late") for fi in late_flat]
    selected += [(int(fi // I), int(fi % I), "early") for fi in early_flat]
    sel_layers = sorted(set(l for l, _, _ in selected))

    enc = adapter.tokenizer(NEUTRAL_PROMPTS, return_tensors="pt", padding=True).to(device)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    last_pos = attention_mask.sum(dim=1) - 1
    b_idx = torch.arange(input_ids.shape[0], device=device)

    with adapter.capture_mlp_activations(sel_layers) as storage:
        base_out = adapter.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits_base = base_out.logits[b_idx, last_pos].float()
        layer_p99_act: dict[int, float] = {}
        for l in sel_layers:
            act_l = storage[l].pop(0).float()
            amp_l = act_l.clamp_min(0.0) if adapter.arch_type == "gelu" else act_l.abs()
            layer_p99_act[l] = float(torch.quantile(amp_l.reshape(-1), 0.99).item())

    rng = np.random.default_rng(77)
    rand_ids = torch.tensor(rng.choice(valid_ids, size=50, replace=False), device=device, dtype=torch.long)

    per_neuron = []
    for l, ni, zone in selected:
        weights = adapter.get_mlp_weights(l, device=device, dtype=torch.float32)
        wd_col = weights["W_down"][:, ni] if adapter.arch_type == "swiglu" else weights["W_out"][:, ni]
        if final_norm.kind == "layernorm":
            wd_col = wd_col - wd_col.mean()
        delta_wemg = W_U @ (wd_col * gamma_f)
        delta_wemg = delta_wemg - delta_wemg.mean()

        # Calibrated physiological clamp = 2.0 * empirical layer p99 firing amplitude (min 2.0)
        clamp_val = float(max(2.0 * layer_p99_act[l], 2.0))
        with adapter.clamp_neuron(l, ni, clamp_val):
            clamped_out = adapter.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits_clamped = clamped_out.logits[b_idx, last_pos].float()

        delta_live = (logits_clamped - logits_base).mean(dim=0)
        delta_live_c = delta_live - delta_live.mean()

        num = (delta_live_c * delta_wemg).sum()
        den = delta_live_c.norm() * delta_wemg.norm() + 1e-12
        pearson_r = float((num / den).item())
        spearman_rho = float(spearmanr(delta_live_c.cpu().numpy(), delta_wemg.cpu().numpy()).statistic)

        pids = torch.tensor(top_prom_ids[l, ni], device=device, dtype=torch.long)
        sids = torch.tensor(top_supp_ids[l, ni], device=device, dtype=torch.long)

        prom_shift = float(delta_live[pids].mean().item())
        supp_shift = float(delta_live[sids].mean().item())
        rand_shift = float(delta_live[rand_ids].mean().item())

        thresh_top1pct = torch.quantile(delta_live, 0.99)
        top1pct_hit = float((delta_live[pids] >= thresh_top1pct).float().mean().item())

        per_neuron.append(
            {
                "layer": l,
                "neuron": ni,
                "zone": zone,
                "clamp_val": clamp_val,
                "out_kurtosis": float(out_kurt[l, ni]),
                "vocab_pearson_r": pearson_r,
                "vocab_spearman_rho": spearman_rho,
                "promoted_logit_shift": prom_shift,
                "suppressed_logit_shift": supp_shift,
                "random_logit_shift": rand_shift,
                "top1pct_hit_rate": top1pct_hit,
                "promoted_tokens": [clean_token(adapter.tokenizer, int(t)) for t in top_prom_ids[l, ni, :5]],
            }
        )

    late_rows = [r for r in per_neuron if r["zone"] == "late"]
    early_rows = [r for r in per_neuron if r["zone"] == "early"]

    del W_U
    torch.cuda.empty_cache()

    late_r = [r["vocab_pearson_r"] for r in late_rows]
    late_rho = [r["vocab_spearman_rho"] for r in late_rows]
    early_r = [r["vocab_pearson_r"] for r in early_rows]
    early_rho = [r["vocab_spearman_rho"] for r in early_rows]

    return {
        "late_summary": {
            "count": len(late_rows),
            "mean_vocab_pearson_r": float(np.mean(late_r)),
            "median_vocab_pearson_r": float(np.median(late_r)),
            "mean_vocab_pearson_r_ci95": _bootstrap_mean_ci95(late_r),
            "mean_vocab_spearman_rho": float(np.mean(late_rho)),
            "mean_vocab_spearman_rho_ci95": _bootstrap_mean_ci95(late_rho),
            "mean_promoted_shift": float(np.mean([r["promoted_logit_shift"] for r in late_rows])),
            "mean_random_shift": float(np.mean([r["random_logit_shift"] for r in late_rows])),
            "mean_suppressed_shift": float(np.mean([r["suppressed_logit_shift"] for r in late_rows])),
            "mean_top1pct_hit_rate": float(np.mean([r["top1pct_hit_rate"] for r in late_rows])),
        },
        "early_summary": {
            "count": len(early_rows),
            "mean_vocab_pearson_r": float(np.mean(early_r)),
            "mean_vocab_pearson_r_ci95": _bootstrap_mean_ci95(early_r),
            "mean_vocab_spearman_rho": float(np.mean(early_rho)),
            "mean_promoted_shift": float(np.mean([r["promoted_logit_shift"] for r in early_rows])),
            "mean_random_shift": float(np.mean([r["random_logit_shift"] for r in early_rows])),
            "mean_suppressed_shift": float(np.mean([r["suppressed_logit_shift"] for r in early_rows])),
            "mean_top1pct_hit_rate": float(np.mean([r["top1pct_hit_rate"] for r in early_rows])),
        },
        "top_examples": sorted(late_rows, key=lambda x: x["vocab_pearson_r"], reverse=True)[:8],
    }


def _uniform_layer_masks(
    total_layers: int,
    intermediate_size: int,
    target_layers: list[int],
    score_matrix: np.ndarray,
    sparsity: float,
    largest: bool = False,
    exclude_mask: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Prune exact `k_layer = round(sparsity * I)` non-sink neurons per target layer."""
    masks = [np.ones(intermediate_size, dtype=np.float32) for _ in range(total_layers)]
    k_layer = int(round(sparsity * intermediate_size))
    if k_layer <= 0 or not target_layers:
        return masks
    k_layer = min(k_layer, intermediate_size)
    for gl in target_layers:
        row_scores = np.asarray(score_matrix[gl], dtype=np.float64).copy()
        if exclude_mask is not None and not largest:
            row_scores = np.where(exclude_mask[gl], np.inf, row_scores)
        order = np.argsort(row_scores)
        if largest:
            order = order[::-1]
        picked = order[:k_layer]
        if exclude_mask is not None and not largest:
            picked = [int(i) for i in picked if not exclude_mask[gl, int(i)]]
        masks[gl][picked] = 0.0
        if exclude_mask is not None and not largest:
            masks[gl][exclude_mask[gl]] = 1.0
    return masks


def _global_half_masks(
    total_layers: int,
    intermediate_size: int,
    target_layers: list[int],
    score_matrix: np.ndarray,
    k_total: int,
    largest: bool = False,
    max_per_layer_frac: float = 0.55,
    exclude_mask: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Build per-layer keep masks pruning `k_total` non-sink neurons globally within `target_layers` only."""
    masks = [np.ones(intermediate_size, dtype=np.float32) for _ in range(total_layers)]
    if k_total <= 0 or not target_layers:
        return masks

    sub = np.asarray(score_matrix[target_layers], dtype=np.float64).copy()
    if exclude_mask is not None and not largest:
        sub = np.where(exclude_mask[target_layers], np.inf, sub)
    order = np.argsort(sub.ravel())
    if largest:
        order = order[::-1]

    cap = int(round(max_per_layer_frac * intermediate_size))
    counts = np.zeros(len(target_layers), dtype=np.int64)
    pruned = 0
    for fi in order:
        rl = int(fi // intermediate_size)
        if counts[rl] >= cap:
            continue
        ni = int(fi % intermediate_size)
        gl = target_layers[rl]
        if exclude_mask is not None and not largest and exclude_mask[gl, ni]:
            continue
        masks[gl][ni] = 0.0
        counts[rl] += 1
        pruned += 1
        if pruned >= k_total:
            break
    return masks


@torch.no_grad()
def run_surgical_pruning_benchmark(
    adapter: ModelAdapter,
    static_results: dict[str, Any],
    device: torch.device,
    sparsities: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.40),
    random_seeds: int = 3,
) -> dict[str, Any]:
    """WikiText-2 Late-Half Surgical Pruning vs L2 Magnitude, Early-Half Collapse & Random Controls."""
    arr = static_results["arrays"]
    nd_scaled = arr["norm_down_scaled"]
    drive_sphere_exact = arr["drive_sphere_exact"]
    score_two_gate = nd_scaled * arr["trig_rms"]
    sink_mask = arr.get("structural_sink_mask")
    L, I = score_two_gate.shape

    late_layers = list(range(L // 2, L))
    early_layers = list(range(0, L // 2))

    enc_batches, eval_corpus, eval_tokens = load_wikitext2_batches(adapter, device, num_seqs=32, seq_len=512, batch_size=2)
    print(f"  -> Pruning Eval Corpus: {eval_corpus} ({eval_tokens:,} target tokens)")

    torch.cuda.empty_cache()
    baseline_ppl = _eval_perplexity(adapter, enc_batches)
    orig_down = [adapter.get_down_proj_module(l).weight.detach().cpu().clone() for l in range(L)]

    def apply_layer_masks(keep_masks: list[np.ndarray]) -> None:
        for l in range(L):
            mod = adapter.get_down_proj_module(l)
            m = torch.from_numpy(keep_masks[l]).to(device=device, dtype=mod.weight.dtype)
            mod.weight.data.copy_(orig_down[l].to(device=device) * m[None, :])

    def restore_weights() -> None:
        for l in range(L):
            mod = adapter.get_down_proj_module(l)
            mod.weight.data.copy_(orig_down[l].to(device=device))

    def _pt(sp: float, ppl: float) -> dict[str, float]:
        return {"sparsity": sp, "ppl": ppl, "delta_ppl_pct": float(100.0 * (ppl - baseline_ppl) / baseline_ppl)}

    results: dict[str, list[dict[str, float]]] = {
        "wemg_late_sphere_sink_safe": [],
        "wemg_late_two_gate": [],
        "mag_late_down_l2": [],
        "random_late_mean": [],
        "wemg_early_scaffolding": [],
        "inverse_late_control": [],
    }

    rng = np.random.default_rng(1234)
    try:
        for sp in sparsities:
            # 1. W-EMG Late-Half Sphere-Ceiling Sink-Safe (3-wire exact norm-sphere conductance, no W_E unigram bias; sinks protected)
            apply_layer_masks(_uniform_layer_masks(L, I, late_layers, drive_sphere_exact, sp, largest=False, exclude_mask=sink_mask))
            results["wemg_late_sphere_sink_safe"].append(_pt(sp, _eval_perplexity(adapter, enc_batches)))

            # 2. W-EMG Late-Half Two-Gate Uniform Per-Layer (output wire x vocab trigger RMS; structural sinks protected)
            apply_layer_masks(_uniform_layer_masks(L, I, late_layers, score_two_gate, sp, largest=False, exclude_mask=sink_mask))
            results["wemg_late_two_gate"].append(_pt(sp, _eval_perplexity(adapter, enc_batches)))

            # 3. Zero-Data L2 Output-Magnitude Baseline (uniform per-layer ||gamma_f * w_down||_2, no sink protection)
            apply_layer_masks(_uniform_layer_masks(L, I, late_layers, nd_scaled, sp, largest=False))
            results["mag_late_down_l2"].append(_pt(sp, _eval_perplexity(adapter, enc_batches)))

            # 4. Random Late-Half Prune (3 seeds, uniform per-layer)
            rand_ppls = []
            for _ in range(random_seeds):
                rand_scores = rng.random((L, I)).astype(np.float32)
                apply_layer_masks(_uniform_layer_masks(L, I, late_layers, rand_scores, sp, largest=False))
                rand_ppls.append(_eval_perplexity(adapter, enc_batches))
            ppl_rand = float(np.mean(rand_ppls))
            results["random_late_mean"].append(
                {
                    "sparsity": sp,
                    "ppl": ppl_rand,
                    "ppl_std": float(np.std(rand_ppls)),
                    "delta_ppl_pct": float(100.0 * (ppl_rand - baseline_ppl) / baseline_ppl),
                }
            )

            # 5. Early-Half Scaffolding Pruning (structural sinks protected)
            apply_layer_masks(_uniform_layer_masks(L, I, early_layers, drive_sphere_exact, sp, largest=False, exclude_mask=sink_mask))
            results["wemg_early_scaffolding"].append(_pt(sp, _eval_perplexity(adapter, enc_batches)))

            # 6. Inverse Late-Half Control
            apply_layer_masks(_uniform_layer_masks(L, I, late_layers, drive_sphere_exact, sp, largest=True))
            results["inverse_late_control"].append(_pt(sp, _eval_perplexity(adapter, enc_batches)))
    finally:
        restore_weights()
        del orig_down
        torch.cuda.empty_cache()

    return {
        "eval_corpus": eval_corpus,
        "eval_tokens": eval_tokens,
        "baseline_ppl": baseline_ppl,
        "sparsities": list(sparsities),
        "random_seeds": random_seeds,
        "protected_structural_sinks": int(sink_mask.sum()) if sink_mask is not None else 0,
        "late_layer_range": [late_layers[0], late_layers[-1]],
        "early_layer_range": [early_layers[0], early_layers[-1]],
        "curves": results,
    }


@torch.no_grad()
def run_moe_routing_verification(
    adapter: ModelAdapter,
    moe_atlas: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Verify Zero-Inference W-EMG Router Triggers actually win Top-K routing in live OLMoE."""
    arr = moe_atlas["arrays"]
    router_kurtosis = arr["router_kurtosis"]
    top_router_ids = arr["top_router_ids"]
    vocab_top8_rate = arr["vocab_topk_rate"]
    L, E = router_kurtosis.shape
    K = adapter.top_k

    flat_idx = np.argsort(router_kurtosis.ravel())[::-1][:32]
    run_dev = adapter.run_device()
    valid_ids = torch.where(adapter.valid_vocab_mask)[0].numpy()
    rng = np.random.default_rng(999)
    bos_id = adapter.tokenizer.bos_token_id
    bos_prefix = [int(bos_id)] if bos_id is not None else []

    specialist_results = []
    for idx in flat_idx:
        l, e = int(idx // E), int(idx % E)
        trig_ids = top_router_ids[l, e, :12].tolist()
        rand_ids = rng.choice(valid_ids, size=12, replace=False).tolist()

        seq_t = bos_prefix + trig_ids
        seq_r = bos_prefix + rand_ids
        inp = torch.tensor([seq_t, seq_r], device=run_dev, dtype=torch.long)

        out = adapter.model(input_ids=inp, output_router_logits=True, use_cache=False)
        rl = out.router_logits[l].detach().float()
        if rl.dim() == 2:
            rl = rl.view(2, inp.shape[1], E)
        topk_e = torch.topk(rl, k=K, dim=-1).indices
        start_t = 1 if bos_prefix else 0
        hit_trig = float((topk_e[0, start_t:, :] == e).any(dim=-1).float().mean().item())
        hit_rand = float((topk_e[1, start_t:, :] == e).any(dim=-1).float().mean().item())

        specialist_results.append(
            {
                "layer": l,
                "expert": e,
                "router_kurtosis": float(router_kurtosis[l, e]),
                "vocab_top8_rate": float(vocab_top8_rate[l, e]),
                "live_top8_hit_trigger": hit_trig,
                "live_top8_hit_random": hit_rand,
                "trigger_tokens": [clean_token(adapter.tokenizer, tid) for tid in trig_ids[:6]],
            }
        )

    from .reverse_clamp import STANDARD_ENGLISH_PROBES
    eng_enc = adapter.tokenizer(STANDARD_ENGLISH_PROBES[:16], return_tensors="pt", padding=True, truncation=True, max_length=48).to(run_dev)
    eng_out = adapter.model(input_ids=eng_enc["input_ids"], attention_mask=eng_enc["attention_mask"], output_router_logits=True, use_cache=False)

    low_idx = np.argsort(vocab_top8_rate.ravel())[:16]
    dormant_results = []
    for idx in low_idx:
        l, e = int(idx // E), int(idx % E)
        rl_eng = eng_out.router_logits[l].detach().float()
        if rl_eng.dim() == 2:
            rl_eng = rl_eng.view(eng_enc["input_ids"].shape[0], eng_enc["input_ids"].shape[1], E)
        mask_eng = eng_enc["attention_mask"].bool()
        topk_eng = torch.topk(rl_eng, k=K, dim=-1).indices
        hit_eng = float(((topk_eng == e).any(dim=-1) & mask_eng).float().sum().item() / max(1, int(mask_eng.sum().item())))

        trig_ids = top_router_ids[l, e, :12].tolist()
        inp_t = torch.tensor([bos_prefix + trig_ids], device=run_dev, dtype=torch.long)
        out_t = adapter.model(input_ids=inp_t, output_router_logits=True, use_cache=False)
        rl_t = out_t.router_logits[l].detach().float()
        if rl_t.dim() == 2:
            rl_t = rl_t.view(1, inp_t.shape[1], E)
        topk_t = torch.topk(rl_t, k=K, dim=-1).indices
        start_t = 1 if bos_prefix else 0
        hit_trig = float((topk_t[0, start_t:, :] == e).any(dim=-1).float().mean().item())

        dormant_results.append(
            {
                "layer": l,
                "expert": e,
                "vocab_top8_rate": float(vocab_top8_rate[l, e]),
                "live_top8_hit_english": hit_eng,
                "live_top8_hit_trigger": hit_trig,
                "trigger_tokens": [clean_token(adapter.tokenizer, tid) for tid in trig_ids[:6]],
            }
        )

    return {
        "uniform_baseline_top8_rate": float(K / E),
        "specialists_tested": len(specialist_results),
        "mean_specialist_hit_trigger": float(np.mean([r["live_top8_hit_trigger"] for r in specialist_results])),
        "mean_specialist_hit_random": float(np.mean([r["live_top8_hit_random"] for r in specialist_results])),
        "specialist_examples": specialist_results[:10],
        "dormant_tested": len(dormant_results),
        "mean_dormant_hit_english": float(np.mean([r["live_top8_hit_english"] for r in dormant_results])),
        "mean_dormant_hit_trigger": float(np.mean([r["live_top8_hit_trigger"] for r in dormant_results])),
        "dormant_examples": dormant_results[:8],
    }


@torch.no_grad()
def run_moe_grafting_ablation(
    adapter: ModelAdapter,
    moe_atlas: dict[str, Any],
    device: torch.device,
    expert_counts: tuple[int, ...] = (8, 16, 32, 64, 128),
    random_seeds: int = 3,
    eval_mode: str = "both",
) -> dict[str, Any]:
    """WikiText-2 MoE Pre-Graft Zeroing & Router-Masked Pruning vs AIMER (2026), Frobenius Norm & Random."""
    import torch.nn as nn

    arr = moe_atlas["arrays"]
    rk = arr["router_kurtosis"]    # [L, E]
    vr = arr["vocab_topk_rate"]    # [L, E]
    ee = arr["expert_energy"]      # [L, E]
    aimer = arr["aimer_score"]     # [L, E]
    L, E = rk.shape
    run_dev = adapter.run_device()

    enc_batches, eval_corpus, eval_tokens = load_wikitext2_batches(adapter, run_dev, num_seqs=32, seq_len=512, batch_size=1)
    print(f"  -> MoE Eval Corpus: {eval_corpus} ({eval_tokens:,} target tokens)")

    torch.cuda.empty_cache()
    baseline_ppl = _eval_perplexity(adapter, enc_batches)

    def _get_expert_down_tensor(l_idx: int, e_idx: int) -> torch.Tensor:
        experts = adapter._layers[l_idx].mlp.experts
        if isinstance(experts, nn.ModuleList):
            return experts[e_idx].down_proj.weight.data
        return experts.down_proj.data[e_idx]

    saved: dict[tuple[int, int], torch.Tensor] = {}

    def wipe_experts(pairs: list[tuple[int, int]]) -> None:
        for l_idx, e_idx in pairs:
            t = _get_expert_down_tensor(l_idx, e_idx)
            if (l_idx, e_idx) not in saved:
                saved[(l_idx, e_idx)] = t.detach().cpu().clone()
            t.zero_()

    def restore_experts() -> None:
        for (l_idx, e_idx), orig in saved.items():
            t = _get_expert_down_tensor(l_idx, e_idx)
            t.copy_(orig.to(device=t.device, dtype=t.dtype))
        saved.clear()

    # Build Safe Grafting Room Rank in Layers 3..15 (strictly excluding experts containing structural sink neurons)
    exp_sinks = arr.get("expert_sink_neurons", np.zeros((L, E), dtype=np.int32))
    sub_rk = rk[3:].ravel()
    sub_vr = vr[3:].ravel()
    sub_ee = ee[3:].ravel()
    r1 = np.argsort(np.argsort(sub_rk))
    r2 = np.argsort(np.argsort(sub_vr))
    r3 = np.argsort(np.argsort(sub_ee))
    safe_rank_scores = (r1 + r2 + r3).astype(np.float64)
    sink_flat_3_15 = (exp_sinks[3:] > 0).ravel()
    safe_rank_scores = np.where(sink_flat_3_15, np.inf, safe_rank_scores)
    safe_rooms = [(3 + int(idx // E), int(idx % E)) for idx in np.argsort(safe_rank_scores) if not sink_flat_3_15[int(idx)]]

    # Calibration-free baselines
    aimer_all = [(int(idx // E), int(idx % E)) for idx in np.argsort(aimer.ravel())]
    aimer_3_15 = [(3 + int(idx // E), int(idx % E)) for idx in np.argsort(aimer[3:].ravel())]
    frob_3_15 = [(3 + int(idx // E), int(idx % E)) for idx in np.argsort(ee[3:].ravel())]

    impact_3_15 = (vr[3:] * ee[3:]).ravel()
    high_impact_3_15 = [(3 + int(idx // E), int(idx % E)) for idx in np.argsort(impact_3_15)[::-1]]

    spec_0_2 = (np.maximum(rk[:3], 0.0) * vr[:3]).ravel()
    early_specialists = [(int(idx // E), int(idx % E)) for idx in np.argsort(spec_0_2)[::-1]]

    all_3_15 = [(l, e) for l in range(3, L) for e in range(E)]

    def _pt(n_exp: int, ppl: float) -> dict[str, float]:
        return {"num_experts": int(n_exp), "ppl": ppl, "delta_ppl_pct": float(100.0 * (ppl - baseline_ppl) / baseline_ppl)}

    curves: dict[str, list[dict[str, float]]] = {}
    router_pruned_curves: dict[str, list[dict[str, float]]] = {}

    if eval_mode in ("both", "zeroing"):
        curves = {
            "wemg_dark_purple_rooms": [],
            "aimer_2026_all_layers": [],
            "aimer_2026_layers_3_15": [],
            "frobenius_only_3_15": [],
            "random_layers_3_15": [],
            "wemg_high_impact_3_15": [],
            "wemg_layer0_2_specialists": [],
        }
        rng = np.random.default_rng(2026)
        try:
            for n_exp in expert_counts:
                for name, ranked in [
                    ("wemg_dark_purple_rooms", safe_rooms),
                    ("aimer_2026_all_layers", aimer_all),
                    ("aimer_2026_layers_3_15", aimer_3_15),
                    ("frobenius_only_3_15", frob_3_15),
                    ("wemg_high_impact_3_15", high_impact_3_15),
                    ("wemg_layer0_2_specialists", early_specialists),
                ]:
                    wipe_experts(ranked[:n_exp])
                    ppl = _eval_perplexity(adapter, enc_batches)
                    restore_experts()
                    curves[name].append(_pt(n_exp, ppl))

                rand_ppls = []
                for _ in range(random_seeds):
                    chosen_idx = rng.choice(len(all_3_15), size=n_exp, replace=False)
                    wipe_experts([all_3_15[int(ci)] for ci in chosen_idx])
                    rand_ppls.append(_eval_perplexity(adapter, enc_batches))
                    restore_experts()
                ppl_rand = float(np.mean(rand_ppls))
                curves["random_layers_3_15"].append(
                    {
                        "num_experts": int(n_exp),
                        "ppl": ppl_rand,
                        "ppl_std": float(np.std(rand_ppls)),
                        "delta_ppl_pct": float(100.0 * (ppl_rand - baseline_ppl) / baseline_ppl),
                    }
                )
        finally:
            restore_experts()
            torch.cuda.empty_cache()

    if eval_mode in ("both", "router_mask"):
        router_pruned_curves = {
            "wemg_dark_purple_rooms": [],
            "aimer_2026_all_layers": [],
            "aimer_2026_layers_3_15": [],
            "frobenius_only_3_15": [],
            "random_layers_3_15": [],
        }
        rng_r = np.random.default_rng(2026)
        for n_exp in expert_counts:
            for name, ranked in [
                ("wemg_dark_purple_rooms", safe_rooms),
                ("aimer_2026_all_layers", aimer_all),
                ("aimer_2026_layers_3_15", aimer_3_15),
                ("frobenius_only_3_15", frob_3_15),
            ]:
                with adapter.mask_moe_experts(ranked[:n_exp]):
                    ppl = _eval_perplexity(adapter, enc_batches)
                router_pruned_curves[name].append(_pt(n_exp, ppl))

            rand_ppls = []
            for _ in range(random_seeds):
                chosen_idx = rng_r.choice(len(all_3_15), size=n_exp, replace=False)
                with adapter.mask_moe_experts([all_3_15[int(ci)] for ci in chosen_idx]):
                    rand_ppls.append(_eval_perplexity(adapter, enc_batches))
            ppl_rand = float(np.mean(rand_ppls))
            router_pruned_curves["random_layers_3_15"].append(
                {
                    "num_experts": int(n_exp),
                    "ppl": ppl_rand,
                    "ppl_std": float(np.std(rand_ppls)),
                    "delta_ppl_pct": float(100.0 * (ppl_rand - baseline_ppl) / baseline_ppl),
                }
            )
        torch.cuda.empty_cache()

    top_16_rooms = [
        {
            "layer": l,
            "expert": e,
            "router_kurtosis": float(rk[l, e]),
            "vocab_top8_rate": float(vr[l, e]),
            "expert_energy": float(ee[l, e]),
            "aimer_score": float(aimer[l, e]),
        }
        for l, e in safe_rooms[:16]
    ]

    return {
        "eval_corpus": eval_corpus,
        "eval_tokens": eval_tokens,
        "baseline_ppl": baseline_ppl,
        "expert_counts": [int(x) for x in expert_counts],
        "random_seeds": random_seeds,
        "excluded_sink_experts": int(sink_flat_3_15.sum()),
        "top_16_safe_grafting_rooms": top_16_rooms,
        "curves": curves,
        "router_pruned_curves": router_pruned_curves,
    }
