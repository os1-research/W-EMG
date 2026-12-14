"""Phase 2: Smooth Surrogate Reverse-Clamp, Position-Matched AND-Gate Analysis & Live Wake-Up Test."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import ModelAdapter, clean_token

# 48 ordinary everyday English sentences (NO code, NO LaTeX/math, NO non-ASCII scripts)
STANDARD_ENGLISH_PROBES = [
    "The morning sun rose slowly over the quiet green hills behind the village.",
    "She walked down the street to buy fresh bread and milk from the corner bakery.",
    "In autumn the leaves turn yellow and red before falling onto the wet pavement.",
    "Our neighbors planted two young apple trees along the wooden fence last spring.",
    "The train arrived at the central station ten minutes earlier than expected today.",
    "He opened the kitchen window to let the cool evening breeze fill the room.",
    "Many families gathered at the park for a simple picnic on Sunday afternoon.",
    "The old library on Main Street has a large reading room with tall oak tables.",
    "A gentle rain fell throughout the night and left small puddles near the garden.",
    "Children laughed as they chased paper boats floating down the shallow stream.",
    "Before leaving for work, David always checks the weather forecast on the radio.",
    "The soup simmered on the stove for an hour until the vegetables were tender.",
    "During the summer holidays they rented a small cabin beside the mountain lake.",
    "A brown dog waited patiently by the front door holding a red rubber ball.",
    "The museum will open a new photography exhibition next Thursday morning.",
    "Passengers waited in line near the ticket counter with their suitcases ready.",
    "She wrote a short thank-you note and placed it inside the blue envelope.",
    "Clouds drifted across the afternoon sky while fishermen repaired their nets.",
    "The local market sells fresh tomatoes, onions, apples, and honey every Saturday.",
    "He folded the newspaper neatly and set his coffee cup down on the wooden tray.",
    "A long bridge connects the two towns across the wide river valley.",
    "Students listened carefully as the history teacher explained the old map.",
    "The cat curled up on the warm blanket beside the armchair and fell asleep.",
    "Every Tuesday evening the community choir practices songs in the town hall.",
    "They packed sandwiches and bottled water before starting the forest trail.",
    "The baker pulled three loaves of golden crusty bread out of the stone oven.",
    "Winter evenings grow dark early, so street lamps turn on before five o'clock.",
    "She adjusted the mirror on her bicycle and rode along the quiet bike path.",
    "A flock of birds flew south across the pale orange horizon at sunset.",
    "The carpenter measured the oak board twice before making a clean straight cut.",
    "People carried umbrellas through the busy market square during the light drizzle.",
    "His grandmother kept old family photographs inside a carved wooden box.",
    "The ferry crossed the calm harbor smoothly despite the early morning fog.",
    "After dinner we sat on the porch watching fireflies blink in the tall grass.",
    "The post office closes at five on weekdays and stays open until noon on Saturday.",
    "Freshly washed sheets dried quickly in the warm breeze on the clothesline.",
    "A small yellow bird built its nest inside the bush near the back steps.",
    "The hotel lobby was quiet except for the soft sound of the fountain.",
    "She borrowed three novels from the public library for the weekend trip.",
    "Farmers harvested the wheat fields early before the late summer storm arrived.",
    "The waiter brought two glasses of cold water and menus to our table.",
    "Along the coastal road, wildflowers bloomed between the gray rocks.",
    "He tuned his acoustic guitar softly before playing an old folk melody.",
    "The clock on the tower chimed twelve times across the peaceful square.",
    "Volunteers painted the wooden benches in the neighborhood playground bright green.",
    "A cool breeze came off the ocean as people walked barefoot on the wet sand.",
    "She tied her running shoes tightly and jogged three miles around the track.",
    "By the end of the afternoon, the sky cleared and a faint rainbow appeared.",
]


def _amp(act: torch.Tensor, arch_type: str) -> torch.Tensor:
    """Firing amplitude: bidirectional |act| for SwiGLU, positive GELU >= 0 for GELU."""
    if arch_type == "gelu":
        return act.clamp_min(0.0)
    return act.abs()


def detect_live_structural_sinks(act_tokens: np.ndarray | torch.Tensor) -> np.ndarray:
    """Section 2.2.2 Live Calibration Sink Filter on [N_tokens, I] activations."""
    x = (
        act_tokens.detach().float().cpu().numpy()
        if isinstance(act_tokens, torch.Tensor)
        else np.asarray(act_tokens, dtype=np.float32)
    )
    std_t = np.std(x, axis=0)
    mean_abs = np.mean(np.abs(x), axis=0)
    max_abs = np.max(np.abs(x), axis=0)
    cv_live = std_t / (mean_abs + 1e-8)
    med_mean = float(np.median(mean_abs))
    med_max = float(np.median(max_abs))
    return (((cv_live < 0.25) & (mean_abs > 10.0 * med_mean)) | (max_abs > 50.0 * med_max)).astype(bool)


def _live_sinks_from_moments(
    sum_a: np.ndarray,
    sum_a2: np.ndarray,
    sum_abs: np.ndarray,
    max_abs: np.ndarray,
    n_tok: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact live sink classification from streaming [I] token-moment accumulators."""
    n = max(1, n_tok)
    mean_a = sum_a / n
    var_a = np.maximum(0.0, (sum_a2 / n) - mean_a * mean_a)
    std_t = np.sqrt(var_a)
    mean_abs = sum_abs / n
    cv_live = std_t / (mean_abs + 1e-8)
    med_mean = float(np.median(mean_abs))
    med_max = float(np.median(max_abs))
    mask = (((cv_live < 0.25) & (mean_abs > 10.0 * med_mean)) | (max_abs > 50.0 * med_max)).astype(bool)
    return mask, mean_abs, cv_live


def _wilcoxon_details(a: list[float], b: list[float], alternative: str) -> dict[str, Any]:
    """Return paired Wilcoxon signed-rank p-value together with sample/tie/zero metadata."""
    n_total = len(a)
    if n_total < 3 or n_total != len(b):
        return {
            "p": 1.0,
            "alternative": alternative,
            "n_total": int(n_total),
            "n_nonzero": 0,
            "n_zeros": int(n_total),
            "n_ties": 0,
            "method": "scipy.stats.wilcoxon",
        }
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nonzero = diff[np.abs(diff) > 1e-12]
    n_zeros = int(n_total - len(nonzero))
    n_ties = int(len(nonzero) - len(np.unique(np.round(np.abs(nonzero), 12))))
    if len(nonzero) == 0:
        return {
            "p": 1.0,
            "alternative": alternative,
            "n_total": int(n_total),
            "n_nonzero": 0,
            "n_zeros": n_zeros,
            "n_ties": 0,
            "method": "scipy.stats.wilcoxon",
        }
    from scipy.stats import wilcoxon

    res = wilcoxon(nonzero, alternative=alternative)
    return {
        "p": float(res.pvalue),
        "alternative": alternative,
        "n_total": int(n_total),
        "n_nonzero": int(len(nonzero)),
        "n_zeros": n_zeros,
        "n_ties": n_ties,
        "method": "scipy.stats.wilcoxon",
    }


def _wilcoxon_signed_rank(a: list[float], b: list[float], alternative: str) -> float:
    """Paired Wilcoxon signed-rank test p-value for H0: median(a - b) = 0."""
    return float(_wilcoxon_details(a, b, alternative)["p"])


def _wilcoxon_greater(a: list[float], b: list[float]) -> float:
    """One-sided Wilcoxon signed-rank test p-value for H1: median(a - b) > 0."""
    return _wilcoxon_signed_rank(a, b, alternative="greater")


def _wilcoxon_two_sided(a: list[float], b: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank test p-value for H1: median(a - b) != 0."""
    return _wilcoxon_signed_rank(a, b, alternative="two-sided")


def _bootstrap_median_ci95(vals: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    """95% bootstrap confidence interval for the median."""
    if not vals:
        return [0.0, 0.0]
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return [float(lo), float(hi)]


def _select_neutral_carrier_ids(tokenizer: Any, valid_ids: np.ndarray, k: int = 4) -> list[int]:
    """Choose k non-special everyday English carrier token IDs for position-matched controls."""
    valid_set = set(int(x) for x in valid_ids.tolist())
    chosen: list[int] = []
    for cand in [" the", " in", " of", " and", " to", " a", " is", " for"]:
        ids = tokenizer.encode(cand, add_special_tokens=False)
        for tid in ids:
            if int(tid) in valid_set and int(tid) not in chosen:
                chosen.append(int(tid))
                break
        if len(chosen) >= k:
            break
    idx = 0
    while len(chosen) < k and idx < len(valid_ids):
        tid = int(valid_ids[idx])
        if tid not in chosen:
            chosen.append(tid)
        idx += 1
    return chosen[:k]


@torch.no_grad()
def _collect_standard_activations(
    adapter: ModelAdapter,
    all_layers: list[int],
    device: torch.device,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Measure per-neuron peak firing amplitude & live structural sinks across all layers."""
    tok = adapter.tokenizer
    enc = tok(
        STANDARD_ENGLISH_PROBES,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    L = len(all_layers)
    I = adapter.intermediate_size
    max_acts = {l: torch.zeros(I, device=device, dtype=torch.float32) for l in all_layers}
    sum_a = {l: torch.zeros(I, device=device, dtype=torch.float32) for l in all_layers}
    sum_a2 = {l: torch.zeros(I, device=device, dtype=torch.float32) for l in all_layers}
    sum_abs = {l: torch.zeros(I, device=device, dtype=torch.float32) for l in all_layers}
    n_tok = 0

    batch_size = 16
    with adapter.capture_mlp_activations(all_layers) as storage:
        for i in range(0, input_ids.shape[0], batch_size):
            b_ids = input_ids[i : i + batch_size]
            b_mask = attention_mask[i : i + batch_size]
            valid = b_mask.bool()
            n_tok += int(valid.sum().item())
            _ = adapter.model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
            for l in all_layers:
                raw_act = storage[l].pop(0).float()[valid]  # [N_valid, I]
                amp_act = _amp(raw_act, adapter.arch_type)
                max_acts[l] = torch.maximum(max_acts[l], amp_act.amax(dim=0))
                sum_a[l] += amp_act.sum(dim=0)
                sum_a2[l] += (amp_act * amp_act).sum(dim=0)
                sum_abs[l] += amp_act.abs().sum(dim=0)

    live_sink_mask = np.zeros((L, I), dtype=bool)
    live_mean_abs = np.zeros((L, I), dtype=np.float32)
    live_cv = np.zeros((L, I), dtype=np.float32)
    max_dict: dict[int, np.ndarray] = {}
    for l in all_layers:
        ma = max_acts[l].cpu().numpy()
        max_dict[l] = ma
        mask_l, mabs_l, cv_l = _live_sinks_from_moments(
            sum_a[l].cpu().numpy(),
            sum_a2[l].cpu().numpy(),
            sum_abs[l].cpu().numpy(),
            ma,
            n_tok,
        )
        live_sink_mask[l] = mask_l
        live_mean_abs[l] = mabs_l
        live_cv[l] = cv_l

    return max_dict, live_sink_mask, live_mean_abs, live_cv


def _manifold_reverse_clamp(
    adapter: ModelAdapter,
    layer_idx: int,
    neuron_indices: np.ndarray,
    a_sphere_exact_l: np.ndarray,
    norm_down_scaled_l: np.ndarray,
    device: torch.device,
    steps: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Mode A: Symmetric norm-sphere exact ceiling (plus bisector Adam check on SwiGLU)."""
    idx_t = torch.tensor(neuron_indices, device=device, dtype=torch.long)
    a_sph_sel = torch.tensor(a_sphere_exact_l[neuron_indices], device=device, dtype=torch.float32)
    nd_sel = torch.tensor(norm_down_scaled_l[neuron_indices], device=device, dtype=torch.float32)

    if adapter.arch_type == "gelu":
        # Cauchy-Schwarz global maximum on {mean(x)=0, ||x||=sqrt(d)} is mathematically exact.
        return a_sph_sel.cpu().numpy(), (a_sph_sel * nd_sel).cpu().numpy()

    pre_norm = adapter.get_pre_mlp_norm(layer_idx)
    gamma_l = pre_norm.weight.to(device=device, dtype=torch.float32)
    weights = adapter.get_mlp_weights(layer_idx, device=device, dtype=torch.float32)
    wg = weights["W_gate"][idx_t]
    wu = weights["W_up"][idx_t]

    wg_u = F.normalize(wg * gamma_l[None, :], dim=-1)
    wu_u = F.normalize(wu * gamma_l[None, :], dim=-1)
    torch.manual_seed(42 + layer_idx)
    x_pos = (F.normalize(wg_u + wu_u, dim=-1) + 0.05 * torch.randn_like(wg_u)).detach().requires_grad_(True)
    x_neg = (F.normalize(wg_u - wu_u, dim=-1) + 0.05 * torch.randn_like(wg_u)).detach().requires_grad_(True)
    opt = torch.optim.Adam([x_pos, x_neg], lr=0.2)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        hp = pre_norm.apply(x_pos)
        hn = pre_norm.apply(x_neg)
        ap = F.silu((hp * wg).sum(dim=-1)) * (hp * wu).sum(dim=-1)
        an = F.silu((hn * wg).sum(dim=-1)) * (hn * wu).sum(dim=-1)
        loss = -(ap.sum() - an.sum())
        loss.backward()
        opt.step()

    with torch.no_grad():
        hp = pre_norm.apply(x_pos)
        hn = pre_norm.apply(x_neg)
        ap = F.silu((hp * wg).sum(-1)) * (hp * wu).sum(-1)
        an = F.silu((hn * wg).sum(-1)) * (hn * wu).sum(-1)
        a_opt = torch.maximum(ap.abs(), an.abs())
        a_manifold = torch.maximum(a_opt, a_sph_sel)
        drive_manifold = a_manifold * nd_sel

    return a_manifold.cpu().numpy(), drive_manifold.cpu().numpy()


def _e2e_embedding_sphere_reverse_clamp(
    adapter: ModelAdapter,
    layer_idx: int,
    records_l: list[dict[str, Any]],
    top_trig_ids_l: np.ndarray,
    W_E: torch.Tensor,
    valid_mask: torch.Tensor,
    device: torch.device,
    prompt_len: int = 4,
    steps: int = 35,
    return_branches: bool = False,
) -> tuple[list[list[int]], list[float]] | tuple[list[list[int]], list[float], list[float], list[float]]:
    """2-restart smooth-surrogate Embedding-Sphere Gradient Ascent through frozen layers 0..layer_idx."""
    if not records_l:
        if return_branches:
            return [], [], [], []
        return [], []

    n_batch = len(records_l)
    neuron_idx = torch.tensor([r["neuron"] for r in records_l], device=device, dtype=torch.long)
    W_Ef = W_E.float()
    emb_norms = W_Ef.norm(dim=-1)
    target_norm = float(emb_norms[valid_mask].mean().item())
    W_E_unit = F.normalize(W_Ef, dim=-1)

    # Restart 0: Continuous Embedding-Sphere Ascent; Restart 1: Straight-Through PEZ Discrete Ascent
    init_static = []
    for r in records_l:
        tids = top_trig_ids_l[r["neuron"], :prompt_len]
        init_static.append(W_Ef[torch.tensor(tids, device=device, dtype=torch.long)].clone())
    x_stat = torch.stack(init_static, dim=0)

    valid_idx_t = torch.where(valid_mask)[0]
    W_E_unit_valid = W_E_unit[valid_idx_t]

    torch.manual_seed(7 + layer_idx)
    x_r0 = F.normalize(x_stat + 0.05 * target_norm * torch.randn_like(x_stat), dim=-1) * target_norm
    x_r1 = F.normalize(x_stat + 0.08 * target_norm * torch.randn_like(x_stat), dim=-1) * target_norm
    x_pair = torch.cat([x_r0, x_r1], dim=0)

    x_opt = x_pair.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([x_opt], lr=0.06 * target_norm)
    neuron_idx_2x = neuron_idx.repeat(2)
    b_ar = torch.arange(2 * n_batch, device=device)

    bos_id = adapter.tokenizer.bos_token_id
    bos_emb = W_E[int(bos_id)].detach()[None, None, :].expand(2 * n_batch, 1, -1) if bos_id is not None else None

    orig_req = [p.requires_grad for p in adapter.model.parameters()]
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    best_amp_2x = torch.full((2 * n_batch,), -1.0, device=device, dtype=torch.float32)
    best_disc_amp = torch.full((n_batch,), -1.0, device=device, dtype=torch.float32)
    best_disc_ids = torch.zeros((n_batch, prompt_len), device=device, dtype=torch.long)

    try:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            soft_r0 = x_opt[:n_batch].half()
            x_r1_cur = x_opt[n_batch:]
            with torch.no_grad():
                loc_ids = (F.normalize(x_r1_cur, dim=-1) @ W_E_unit_valid.t()).argmax(dim=-1)
                ids_r1 = valid_idx_t[loc_ids]
                q_r1 = W_Ef[ids_r1]
            soft_r1 = (x_r1_cur + (q_r1 - x_r1_cur).detach()).half()
            soft_emb = torch.cat([soft_r0, soft_r1], dim=0)
            if bos_emb is not None:
                inp_emb = torch.cat([bos_emb, soft_emb], dim=1)
                start_t = 1
            else:
                inp_emb = soft_emb
                start_t = 0

            pre = adapter.forward_to_layer_pre_act(inp_emb, layer_idx)
            if adapter.arch_type == "gelu":
                z_sel = pre["z"][b_ar, start_t:, neuron_idx_2x].float()
                exact_amp = F.gelu(z_sel).clamp_min(0.0).amax(dim=-1)
                # Strictly non-vanishing derivative even deep in negative-bias dead zone
                surr = z_sel.amax(dim=-1)
            else:
                g_sel = pre["gate"][b_ar, start_t:, neuron_idx_2x].float()
                u_sel = pre["up"][b_ar, start_t:, neuron_idx_2x].float()
                exact_amp = (F.silu(g_sel) * u_sel).abs().amax(dim=-1)
                # Smooth positive-gate surrogate eliminates SiLU(-1.28) saddle traps
                surr = (F.softplus(g_sel) * (u_sel.pow(2) + 1e-4).sqrt()).amax(dim=-1)

            with torch.no_grad():
                best_amp_2x = torch.maximum(best_amp_2x, exact_amp)
                disc_cur = exact_amp[n_batch:]
                disc_imp = disc_cur > best_disc_amp
                if disc_imp.any():
                    best_disc_amp[disc_imp] = disc_cur[disc_imp]
                    best_disc_ids[disc_imp] = ids_r1[disc_imp]

            loss = -surr.sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x_opt.data.copy_(F.normalize(x_opt.data, dim=-1) * target_norm)
    finally:
        for p, req in zip(adapter.model.parameters(), orig_req):
            p.requires_grad_(req)

    with torch.no_grad():
        soft_amp = best_amp_2x[:n_batch].clamp_min(0.0)
        pez_amp = best_amp_2x[n_batch:].clamp_min(0.0)
        best_amp = torch.maximum(soft_amp, pez_amp)
        nearest_ids = best_disc_ids.cpu().numpy().astype(np.int32)

    if return_branches:
        return (
            [row.tolist() for row in nearest_ids],
            best_amp.cpu().numpy().tolist(),
            soft_amp.cpu().numpy().tolist(),
            pez_amp.cpu().numpy().tolist(),
        )
    return [row.tolist() for row in nearest_ids], best_amp.cpu().numpy().tolist()


def _stratify_pick(pool: list[dict[str, Any]], sort_key, limit: int = 24, reverse: bool = True) -> list[dict[str, Any]]:
    by_l: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in pool:
        by_l[r["layer"]].append(r)
    for l in by_l:
        by_l[l].sort(key=sort_key, reverse=reverse)
    picked: list[dict[str, Any]] = []
    rnd = 0
    while len(picked) < limit:
        added = False
        for l in sorted(by_l.keys()):
            if rnd < len(by_l[l]):
                picked.append(by_l[l][rnd])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        rnd += 1
    return picked


@torch.no_grad()
def run_reverse_clamp_study(
    adapter: ModelAdapter,
    static_results: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Separate Clinically Dead vs Dormant Specialists & prove Position-Matched Contextual AND-Gates."""
    L = adapter.num_layers
    I = adapter.intermediate_size
    layers = sorted(set([1, max(1, L // 4), L // 2, min(L - 2, (3 * L) // 4), max(1, L - 2), L - 1]))
    all_layers = list(range(L))

    max_act_std, live_sink_mask, live_mean_abs, live_cv = _collect_standard_activations(adapter, all_layers, device)
    arr = static_results["arrays"]
    static_sink_mask = arr.get("static_sink_mask", np.zeros((L, I), dtype=bool))
    combined_sink_mask = static_sink_mask | live_sink_mask
    arr["live_sink_mask"] = live_sink_mask
    arr["structural_sink_mask"] = combined_sink_mask

    W_E = adapter.get_W_E(device=device, dtype=torch.float16)
    valid_mask = adapter.valid_vocab_mask.to(device=device)

    records: list[dict[str, Any]] = []
    layer_stats = {}

    for l in layers:
        acts = max_act_std[l]
        pos_acts = acts[acts > 1e-4]
        med_act = float(np.median(pos_acts)) if len(pos_acts) > 0 else float(np.median(acts) + 1e-3)
        med_act = max(med_act, 0.05)
        med_nd = float(np.median(arr["norm_down_scaled"][l]))
        med_drive = med_act * med_nd

        silent_mask = (acts < (0.15 * med_act)) & (~combined_sink_mask[l])
        silent_idx = np.where(silent_mask)[0]
        active_idx = np.where((acts >= 0.5 * med_act) & (~combined_sink_mask[l]))[0]
        used_silence_fallback = len(silent_idx) == 0

        layer_stats[l] = {
            "med_act_std": med_act,
            "med_drive": med_drive,
            "silent_count": int(len(silent_idx)),
            "silent_pct": float(100.0 * len(silent_idx) / I),
            "structural_sink_count": int(combined_sink_mask[l].sum()),
            "used_silence_fallback": bool(used_silence_fallback),
        }

        if used_silence_fallback:
            non_sink_idx = np.where(~combined_sink_mask[l])[0]
            if len(non_sink_idx) == 0:
                non_sink_idx = np.arange(len(acts), dtype=np.int64)
            silent_idx = non_sink_idx[np.argsort(acts[non_sink_idx])[:60]]

        # Non-circular Phase-1 selection within corpus-silent neurons:
        # 1) 20 lowest vocab-mean-energy candidates (unigram-silent)
        ve_sil = arr["vocab_mean_energy"][l, silent_idx]
        pick_unigram_silent = silent_idx[np.argsort(ve_sil)[:20]]
        unigram_set = set(int(x) for x in pick_unigram_silent)

        # 2) 20 trigger-responsive high-kurtosis dormant candidates disjoint from unigram_set
        non_uni = np.array([int(x) for x in silent_idx if int(x) not in unigram_set], dtype=np.int64)
        if len(non_uni) < 20:
            non_uni = silent_idx
        trig_resp_score = np.where(
            arr["trig_abs_max"][l, non_uni] > 0.05 * med_act,
            np.log1p(np.maximum(arr["trig_kurtosis"][l, non_uni], 0.0)) * np.log1p(arr["unigram_energy"][l, non_uni]),
            -1e9 + arr["trig_abs_max"][l, non_uni],
        )
        pick_dorm = non_uni[np.argsort(trig_resp_score)[::-1][:20]]
        dorm_set = set(int(x) for x in pick_dorm)

        remaining = np.setdiff1d(silent_idx, np.concatenate([pick_unigram_silent, pick_dorm]))
        rng = np.random.default_rng(100 + l)
        pick_mid = rng.choice(remaining, size=min(20, len(remaining)), replace=False) if len(remaining) > 0 else np.array([], dtype=np.int64)
        sample_sil = np.unique(np.concatenate([pick_unigram_silent, pick_dorm, pick_mid]))[:60]
        pick_act = rng.choice(active_idx, size=min(10, len(active_idx)), replace=False) if len(active_idx) > 0 else np.array([], dtype=np.int64)

        all_sel = np.concatenate([sample_sil, pick_act]).astype(np.int64)
        is_control = np.concatenate([np.zeros(len(sample_sil), dtype=bool), np.ones(len(pick_act), dtype=bool)])

        with torch.enable_grad():
            a_man, d_man = _manifold_reverse_clamp(
                adapter, l, all_sel, arr["a_sphere_exact"][l], arr["norm_down_scaled"][l], device
            )

        for k, ni in enumerate(all_sel):
            ni_int = int(ni)
            a_std = float(acts[ni_int])
            am = float(a_man[k])
            dm = float(d_man[k])
            ctrl = bool(is_control[k])

            if ctrl:
                cat = "ACTIVE_CONTROL"
            elif dm < 0.25 * med_drive:
                cat = "CLINICALLY_DEAD"
            elif dm >= 0.50 * med_drive:
                cat = "DORMANT_SPECIALIST"
            else:
                cat = "WEAK_INTERMEDIATE"

            pool_tag = "active" if ctrl else ("unigram_silent" if ni_int in unigram_set else ("high_kurt" if ni_int in dorm_set else "mid_silent"))
            dorm_score = (
                float(np.log1p(max(0.0, float(arr["trig_kurtosis"][l, ni_int]))) * np.log1p(float(arr["unigram_energy"][l, ni_int])))
                if arr["trig_abs_max"][l, ni_int] > 0.05 * med_act
                else -1.0
            )

            records.append(
                {
                    "layer": int(l),
                    "neuron": ni_int,
                    "category": cat,
                    "pool_tag": pool_tag,
                    "met_silence_screen": bool(silent_mask[ni_int]),
                    "used_layer_fallback": bool(used_silence_fallback),
                    "dorm_rank_score": dorm_score,
                    "act_std": a_std,
                    "med_act_layer": med_act,
                    "med_drive_layer": med_drive,
                    "a_manifold": am,
                    "drive_manifold": dm,
                    "drive_ratio_vs_layer": float(dm / max(med_drive, 1e-6)),
                    "trig_abs_max": float(arr["trig_abs_max"][l, ni_int]),
                    "vocab_mean_energy": float(arr["vocab_mean_energy"][l, ni_int]),
                    "out_kurtosis": float(arr["out_kurtosis"][l, ni_int]),
                    "trig_kurtosis": float(arr["trig_kurtosis"][l, ni_int]),
                }
            )

    # Non-circular selection: Phase-1 high-kurtosis trigger-responsive pool vs Phase-1 unigram-silent pool
    dorm_cands = [r for r in records if r["pool_tag"] == "high_kurt"]
    test_dorm = _stratify_pick(
        dorm_cands,
        sort_key=lambda r: r["dorm_rank_score"],
        limit=24,
        reverse=True,
    )

    unigram_cands = [r for r in records if r["pool_tag"] == "unigram_silent"]
    test_unigram_silent = _stratify_pick(
        unigram_cands,
        sort_key=lambda r: r["vocab_mean_energy"],
        limit=24,
        reverse=False,
    )

    unique_map: dict[tuple[int, int], dict[str, Any]] = {}
    for r in test_dorm + test_unigram_silent:
        unique_map[(r["layer"], r["neuron"])] = r
    unique_items = list(unique_map.values())

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in unique_items:
        grouped[r["layer"]].append(r)

    for l, grp in grouped.items():
        with torch.enable_grad():
            e2e_toks, best_amps, soft_amps, pez_amps = _e2e_embedding_sphere_reverse_clamp(
                adapter, l, grp, arr["top_trig_ids"][l], W_E, valid_mask, device, return_branches=True
            )
        for r, toks, bamp, samp, pamp in zip(grp, e2e_toks, best_amps, soft_amps, pez_amps):
            r["e2e_token_ids"] = toks
            r["static_token_ids"] = arr["top_trig_ids"][l, r["neuron"], :4].tolist()
            r["act_soft_clamp"] = float(samp)
            r["act_pez_clamp"] = float(pamp)
            r["act_best_clamp"] = float(bamp)
            r["act_continuous_clamp"] = float(bamp)

    # ------------------------------------------------------------------
    # LIVE DISCRETE WAKE-UP & POSITION-MATCHED CONTEXTUAL AND-GATE TEST
    # ------------------------------------------------------------------
    valid_ids = torch.where(valid_mask.cpu())[0].numpy()
    neutral_ids = _select_neutral_carrier_ids(adapter.tokenizer, valid_ids, k=4)
    rng_ctrl = np.random.default_rng(2026)
    bos_id = adapter.tokenizer.bos_token_id
    bos_prefix = [int(bos_id)] if bos_id is not None else []
    start_t = 1 if bos_prefix else 0

    for r in unique_items:
        l = r["layer"]
        ni = r["neuron"]
        toks = r["e2e_token_ids"]

        # 1) Isolated length-1 sequences [bos?, t_k]
        single_seqs = [bos_prefix + [int(t)] for t in toks]
        inp_single = torch.tensor(single_seqs, device=device, dtype=torch.long)

        # 2) Length-4 position-matched & cooperative sequences:
        #    - 4x homogeneous repeats [t_k, t_k, t_k, t_k] (controls length & all RoPE positions)
        #    - 4x neutral-carrier single-token insertions (token t_k at exact position k)
        #    - 1x neutral baseline [n0, n1, n2, n3]
        #    - 1x cooperative e2e 4-token context [t0, t1, t2, t3]
        #    - 1x static top-4 trig context
        #    - 1x random 4-token context
        repeat_seqs = [bos_prefix + [int(t)] * len(toks) for t in toks]
        carrier_seqs = []
        for k_pos, t in enumerate(toks):
            seq_c = list(neutral_ids)
            seq_c[k_pos] = int(t)
            carrier_seqs.append(bos_prefix + seq_c)
        seq_neutral = bos_prefix + list(neutral_ids)
        seq_e2e = bos_prefix + toks
        seq_stat = bos_prefix + r["static_token_ids"]
        seq_rand = bos_prefix + rng_ctrl.choice(valid_ids, size=len(toks), replace=False).tolist()

        inp_4tok = torch.tensor(
            repeat_seqs + carrier_seqs + [seq_neutral, seq_e2e, seq_stat, seq_rand],
            device=device,
            dtype=torch.long,
        )

        with adapter.capture_mlp_activations([l]) as storage:
            _ = adapter.model(input_ids=inp_single, use_cache=False)
            act_s = _amp(storage[l].pop(0)[:, :, ni].float(), adapter.arch_type)
            act_single_isolated = float(act_s[:, start_t:].max().item())

            _ = adapter.model(input_ids=inp_4tok, use_cache=False)
            act_4 = _amp(storage[l].pop(0)[:, :, ni].float(), adapter.arch_type)
            act_single_repeat = float(act_4[0:4, start_t:].max().item())
            act_single_neutral_pos = float(act_4[4:8, start_t:].max().item())
            act_neutral_only = float(act_4[8, start_t:].max().item())
            act_ctx_e2e = float(act_4[9, start_t:].max().item())
            act_ctx_stat = float(act_4[10, start_t:].max().item())
            act_rand = float(act_4[11, start_t:].max().item())

        act_single_pos_matched = max(act_single_isolated, act_single_repeat, act_single_neutral_pos)
        r["act_single_isolated"] = act_single_isolated
        r["act_single_repeat_4tok"] = act_single_repeat
        r["act_single_neutral_pos"] = act_single_neutral_pos
        r["act_neutral_only"] = act_neutral_only
        r["act_single_max"] = act_single_pos_matched
        r["act_context_4tok"] = act_ctx_e2e
        r["act_static_4tok"] = act_ctx_stat
        r["act_wakeup"] = max(act_ctx_e2e, act_ctx_stat)
        win_ids = toks if act_ctx_e2e >= act_ctx_stat else r["static_token_ids"]
        r["act_random"] = act_rand
        r["wakeup_ratio_vs_std"] = float(r["act_wakeup"] / max(r["act_std"], 1e-2))
        r["wakeup_ratio_vs_rand"] = float(r["act_wakeup"] / max(r["act_random"], 1e-2))
        r["and_gate_synergy"] = float(act_ctx_e2e / max(act_single_pos_matched, 1e-2))
        r["e2e_tokens"] = [clean_token(adapter.tokenizer, tid) for tid in toks]
        r["trigger_tokens"] = [clean_token(adapter.tokenizer, tid) for tid in win_ids]
        r["promoted_tokens"] = [clean_token(adapter.tokenizer, int(tid)) for tid in arr["top_prom_ids"][l, ni, :5]]

    # Separate True Clinically Dead vs Lowest-Capacity comparison group cleanly
    true_dead = [
        r
        for r in test_unigram_silent
        if r["act_continuous_clamp"] < 0.15 * r["med_act_layer"] and r["act_wakeup"] < 0.20 * r["med_act_layer"]
    ]
    if len(true_dead) >= 6:
        test_dead_group = true_dead[:20]
        dead_label = "CLINICALLY_DEAD"
    else:
        test_dead_group = sorted(test_unigram_silent, key=lambda r: r["act_continuous_clamp"])[:6]
        dead_label = "LOWEST_CAPACITY_SILENT"

    dorm_test_20 = test_dorm[:20]
    dorm_wake_wins = sum(
        1 for r in dorm_test_20 if r["act_wakeup"] > 2.0 * max(r["act_std"], r["act_random"], 0.05)
    )
    dead_confirmed = sum(
        1 for r in test_dead_group if r["act_wakeup"] < 0.25 * r["med_act_layer"]
    )

    true_death_rate = float(len(true_dead) / max(1, len(test_unigram_silent)))
    and_unlock_rate = float(
        sum(1 for r in test_unigram_silent if r["act_continuous_clamp"] >= 0.50 * r["med_act_layer"])
        / max(1, len(test_unigram_silent))
    )
    soft_only_unlock_rate = float(
        sum(1 for r in test_unigram_silent if r["act_soft_clamp"] >= 0.50 * r["med_act_layer"])
        / max(1, len(test_unigram_silent))
    )
    pez_only_unlock_rate = float(
        sum(1 for r in test_unigram_silent if r["act_pez_clamp"] >= 0.50 * r["med_act_layer"])
        / max(1, len(test_unigram_silent))
    )
    fallback_candidate_count = int(sum(1 for r in test_unigram_silent if r["used_layer_fallback"]))
    strict_screen_candidate_count = int(sum(1 for r in test_unigram_silent if r["met_silence_screen"]))
    synergy_unlock_rate = float(
        sum(
            1
            for r in unique_items
            if r["act_context_4tok"] > 1.5 * max(r["act_single_max"], 0.05)
            or r["act_continuous_clamp"] > 5.0 * max(r["trig_abs_max"], 0.05)
        )
        / max(1, len(unique_items))
    )

    cat_counts: dict[str, int] = {}
    for r in records:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

    dorm_wake_vals = [r["act_wakeup"] for r in dorm_test_20]
    dorm_std_vals = [r["act_std"] for r in dorm_test_20]
    dorm_rand_vals = [r["act_random"] for r in dorm_test_20]
    uni_single_vals = [r["act_single_max"] for r in test_unigram_silent]
    uni_ctx_vals = [r["act_context_4tok"] for r in test_unigram_silent]
    uni_cont_vals = [r["act_continuous_clamp"] for r in test_unigram_silent]

    sink_examples = []
    sink_l_arr, sink_n_arr = np.where(combined_sink_mask)
    if len(sink_l_arr) > 0:
        sink_pairs = [
            (int(ll), int(nn), float(max_act_std[int(ll)][int(nn)]))
            for ll, nn in zip(sink_l_arr, sink_n_arr)
        ]
        sink_pairs.sort(key=lambda x: x[2], reverse=True)
        for ll, nn, ma_val in sink_pairs[:8]:
            sink_examples.append(
                {
                    "layer": ll,
                    "neuron": nn,
                    "caste": "structural_sink",
                    "static_flag": bool(static_sink_mask[ll, nn]),
                    "live_flag": bool(live_sink_mask[ll, nn]),
                    "live_mean_abs": float(live_mean_abs[ll, nn]),
                    "live_max_abs": ma_val,
                    "live_cv": float(live_cv[ll, nn]),
                    "out_kurtosis": float(arr["out_kurtosis"][ll, nn]),
                    "norm_down_scaled": float(arr["norm_down_scaled"][ll, nn]),
                }
            )

    del W_E
    torch.cuda.empty_cache()

    return {
        "layers_probed": layers,
        "layer_stats": layer_stats,
        "category_counts": cat_counts,
        "structural_sinks": {
            "static_sink_count": int(static_sink_mask.sum()),
            "live_sink_count": int(live_sink_mask.sum()),
            "combined_sink_count": int(combined_sink_mask.sum()),
            "pct_of_total_neurons": float(100.0 * combined_sink_mask.sum() / (L * I)),
            "per_layer_structural_sink_count": [int(combined_sink_mask[ll].sum()) for ll in range(L)],
            "top_examples": sink_examples,
        },
        "dead_group_label": dead_label,
        "position_matched_controls": True,
        "neutral_carrier_tokens": [clean_token(adapter.tokenizer, tid) for tid in neutral_ids],
        "wakeup_summary": {
            "num_dormant_tested": len(dorm_test_20),
            "num_dead_tested": len(test_dead_group),
            "dormant_wakeup_win_rate": float(dorm_wake_wins / max(1, len(dorm_test_20))),
            "dead_confirmation_rate": float(dead_confirmed / max(1, len(test_dead_group))),
            "dormant_median_act_std": float(np.median(dorm_std_vals)) if dorm_std_vals else 0.0,
            "dormant_median_act_random": float(np.median(dorm_rand_vals)) if dorm_rand_vals else 0.0,
            "dormant_median_act_wakeup": float(np.median(dorm_wake_vals)) if dorm_wake_vals else 0.0,
            "dormant_median_act_wakeup_ci95": _bootstrap_median_ci95(dorm_wake_vals),
            "dormant_median_act_continuous": float(np.median([r["act_continuous_clamp"] for r in dorm_test_20])) if dorm_test_20 else 0.0,
            "dormant_median_wakeup_ratio": float(np.median([r["wakeup_ratio_vs_std"] for r in dorm_test_20])) if dorm_test_20 else 0.0,
            "wilcoxon_p_wakeup_vs_std": _wilcoxon_greater(dorm_wake_vals, dorm_std_vals),
            "wilcoxon_p_wakeup_vs_rand": _wilcoxon_greater(dorm_wake_vals, dorm_rand_vals),
            "wilcoxon_p_wakeup_vs_std_two_sided": _wilcoxon_two_sided(dorm_wake_vals, dorm_std_vals),
            "wilcoxon_p_wakeup_vs_rand_two_sided": _wilcoxon_two_sided(dorm_wake_vals, dorm_rand_vals),
            "dead_median_act_std": float(np.median([r["act_std"] for r in test_dead_group])) if test_dead_group else 0.0,
            "dead_median_act_random": float(np.median([r["act_random"] for r in test_dead_group])) if test_dead_group else 0.0,
            "dead_median_act_wakeup": float(np.median([r["act_wakeup"] for r in test_dead_group])) if test_dead_group else 0.0,
            "dead_median_act_continuous": float(np.median([r["act_continuous_clamp"] for r in test_dead_group])) if test_dead_group else 0.0,
        },
        "and_gate_analysis": {
            "num_unigram_silent_tested": len(test_unigram_silent),
            "strict_screen_candidate_count": strict_screen_candidate_count,
            "fallback_candidate_count": fallback_candidate_count,
            "true_clinical_death_count": len(true_dead),
            "true_clinical_death_rate": true_death_rate,
            "contextual_and_unlock_rate": and_unlock_rate,
            "soft_only_unlock_rate": soft_only_unlock_rate,
            "pez_only_unlock_rate": pez_only_unlock_rate,
            "synergy_unlock_rate": synergy_unlock_rate,
            "unigram_silent_median_act_std": float(np.median([r["act_std"] for r in test_unigram_silent])) if test_unigram_silent else 0.0,
            "unigram_silent_median_single_isolated": float(np.median([r["act_single_isolated"] for r in test_unigram_silent])) if test_unigram_silent else 0.0,
            "unigram_silent_median_single_repeat_4tok": float(np.median([r["act_single_repeat_4tok"] for r in test_unigram_silent])) if test_unigram_silent else 0.0,
            "unigram_silent_median_single_max": float(np.median(uni_single_vals)) if uni_single_vals else 0.0,
            "unigram_silent_median_context_4tok": float(np.median(uni_ctx_vals)) if uni_ctx_vals else 0.0,
            "unigram_silent_median_context_4tok_ci95": _bootstrap_median_ci95(uni_ctx_vals),
            "unigram_silent_median_continuous_clamp": float(np.median(uni_cont_vals)) if uni_cont_vals else 0.0,
            "unigram_silent_median_continuous_clamp_ci95": _bootstrap_median_ci95(uni_cont_vals),
            "unigram_silent_median_synergy": float(np.median([r["and_gate_synergy"] for r in test_unigram_silent])) if test_unigram_silent else 0.0,
            "wilcoxon_p_4tok_vs_pos_matched_single": _wilcoxon_greater(uni_ctx_vals, uni_single_vals),
            "wilcoxon_p_4tok_vs_pos_matched_single_two_sided": _wilcoxon_two_sided(uni_ctx_vals, uni_single_vals),
            "all_tested_median_single_max": float(np.median([r["act_single_max"] for r in unique_items])) if unique_items else 0.0,
            "all_tested_median_context_4tok": float(np.median([r["act_context_4tok"] for r in unique_items])) if unique_items else 0.0,
            "all_tested_median_continuous_clamp": float(np.median([r["act_continuous_clamp"] for r in unique_items])) if unique_items else 0.0,
            "all_tested_median_synergy": float(np.median([r["and_gate_synergy"] for r in unique_items])) if unique_items else 0.0,
            "top_and_gate_examples": [
                {
                    "layer": r["layer"],
                    "neuron": r["neuron"],
                    "met_silence_screen": r["met_silence_screen"],
                    "used_layer_fallback": r["used_layer_fallback"],
                    "act_std": r["act_std"],
                    "act_single_isolated": r["act_single_isolated"],
                    "act_single_repeat_4tok": r["act_single_repeat_4tok"],
                    "act_single_max": r["act_single_max"],
                    "act_context_4tok": r["act_context_4tok"],
                    "act_soft_clamp": r["act_soft_clamp"],
                    "act_pez_clamp": r["act_pez_clamp"],
                    "act_best_clamp": r["act_best_clamp"],
                    "act_continuous_clamp": r["act_continuous_clamp"],
                    "synergy_ratio": r["and_gate_synergy"],
                    "e2e_tokens": r["e2e_tokens"],
                }
                for r in sorted(unique_items, key=lambda x: x["act_context_4tok"] / max(x["act_single_max"], 0.05), reverse=True)[:8]
            ],
        },
        "dormant_examples": [
            {
                "layer": r["layer"],
                "neuron": r["neuron"],
                "act_std": r["act_std"],
                "act_random": r["act_random"],
                "act_single_max": r["act_single_max"],
                "act_wakeup": r["act_wakeup"],
                "act_continuous_clamp": r["act_continuous_clamp"],
                "wakeup_ratio_vs_std": r["wakeup_ratio_vs_std"],
                "trigger_tokens": r["trigger_tokens"],
                "promoted_tokens": r["promoted_tokens"],
            }
            for r in sorted(dorm_test_20, key=lambda x: x["act_wakeup"], reverse=True)[:10]
        ],
        "dead_examples": [
            {
                "layer": r["layer"],
                "neuron": r["neuron"],
                "met_silence_screen": r["met_silence_screen"],
                "used_layer_fallback": r["used_layer_fallback"],
                "act_std": r["act_std"],
                "act_wakeup": r["act_wakeup"],
                "act_soft_clamp": r["act_soft_clamp"],
                "act_pez_clamp": r["act_pez_clamp"],
                "act_best_clamp": r["act_best_clamp"],
                "act_continuous_clamp": r["act_continuous_clamp"],
                "drive_manifold": r["drive_manifold"],
                "trigger_tokens": r["trigger_tokens"],
            }
            for r in test_dead_group[:6]
        ],
        "wakeup_pairs": [
            {
                "layer": r["layer"],
                "neuron": r["neuron"],
                "met_silence_screen": r["met_silence_screen"],
                "used_layer_fallback": r["used_layer_fallback"],
                "act_std": r["act_std"],
                "act_random": r["act_random"],
                "act_wakeup": r["act_wakeup"],
                "act_soft_clamp": r["act_soft_clamp"],
                "act_pez_clamp": r["act_pez_clamp"],
                "act_best_clamp": r["act_best_clamp"],
                "act_continuous_clamp": r["act_continuous_clamp"],
            }
            for r in dorm_test_20
        ],
        "context_sensitivity_pairs": [
            {
                "layer": r["layer"],
                "neuron": r["neuron"],
                "met_silence_screen": r["met_silence_screen"],
                "used_layer_fallback": r["used_layer_fallback"],
                "act_single_isolated": r["act_single_isolated"],
                "act_single_repeat_4tok": r["act_single_repeat_4tok"],
                "act_single_max": r["act_single_max"],
                "act_context_4tok": r["act_context_4tok"],
                "act_soft_clamp": r["act_soft_clamp"],
                "act_pez_clamp": r["act_pez_clamp"],
                "act_best_clamp": r["act_best_clamp"],
                "act_continuous_clamp": r["act_continuous_clamp"],
            }
            for r in test_unigram_silent
        ],
        "wilcoxon_details": {
            "wakeup_vs_std_one_sided": _wilcoxon_details(dorm_wake_vals, dorm_std_vals, alternative="greater"),
            "wakeup_vs_std_two_sided": _wilcoxon_details(dorm_wake_vals, dorm_std_vals, alternative="two-sided"),
            "wakeup_vs_rand_one_sided": _wilcoxon_details(dorm_wake_vals, dorm_rand_vals, alternative="greater"),
            "context_vs_single_max_one_sided": _wilcoxon_details(uni_ctx_vals, uni_single_vals, alternative="greater"),
            "context_vs_single_max_two_sided": _wilcoxon_details(uni_ctx_vals, uni_single_vals, alternative="two-sided"),
        },
    }
