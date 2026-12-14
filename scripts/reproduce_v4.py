#!/usr/bin/env python3
"""Public reproduction script for W-EMG v4.1 dual-MoE tomography, pruning, and LOO audits."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wemg.adapters import load_adapter
from wemg.cone_surgery import (
    _eval_nll,
    compute_self_prior_reap_and_mask_orders,
    generate_self_prior_batches,
    load_multidomain_eval_batches,
    run_4way_router_tomography,
    run_loo_layer,
    run_v4_moe_benchmark,
    summarize_loo_audit,
)

MODELS = {
    "olmoe": {
        "model_id": "allenai/OLMoE-1B-7B-0924",
        "out_name": "v4_olmoe.json",
    },
    "granite": {
        "model_id": "ibm-granite/granite-3.1-3b-a800m-base",
        "out_name": "v4_granite.json",
    },
}


def _sanitize_previews(previews: list[str]) -> list[str]:
    return ["[omitted raw base-model preview]" for _ in previews]


def reproduce_model(
    model_key: str,
    *,
    output_dir: Path,
    sparsities: tuple[float, ...],
    random_seeds: int,
    offloaded_moe: bool,
) -> Path:
    spec = MODELS[model_key]
    model_id = spec["model_id"]
    out_path = output_dir / spec["out_name"]
    t0 = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = load_adapter(model_id, device=str(device), offloaded_moe=offloaded_moe)
    run_dev = adapter.run_device()
    dev_counts = dict(Counter(str(v) for v in (getattr(adapter.model, "hf_device_map", {}) or {}).values()))

    tomo = run_4way_router_tomography(adapter, device=run_dev, experts_per_layer=8, prompt_len=12)
    bench = run_v4_moe_benchmark(
        adapter,
        device=run_dev,
        sparsity_pcts=sparsities,
        random_seeds=random_seeds,
    )
    bench["self_prior_previews"] = _sanitize_previews(bench.get("self_prior_previews", []))

    domain_batches = load_multidomain_eval_batches(adapter, run_dev)
    short_wt_batches = domain_batches["wikitext2"][0][:2]
    loo_base_nll = _eval_nll(adapter, short_wt_batches)
    loo_layers = sorted(set([1, adapter.num_layers // 2, max(1, adapter.num_layers - 2)]))
    sp_batches, _, _ = generate_self_prior_batches(adapter, run_dev, num_seqs=32, seq_len=128, batch_size=16)
    max_k_layer = min(
        max(int(round(sp * adapter.num_experts)) for sp in sparsities),
        adapter.num_experts - adapter.top_k - 1,
    )
    sp_res = compute_self_prior_reap_and_mask_orders(adapter, sp_batches, max_k_layer=max_k_layer)
    loo_rows = [
        run_loo_layer(
            adapter,
            l_idx,
            short_wt_batches,
            loo_base_nll,
            probe_modes=("iso_sphere", "vocab_embed"),
            extra_scores={
                "self_prior_reap": sp_res["self_prior_reap_scores"][l_idx],
                "self_prior_reap_full": sp_res["self_prior_reap_full_scores"][l_idx],
            },
        )
        for l_idx in loo_layers
    ]
    loo = summarize_loo_audit(loo_rows, loo_base_nll)

    report = {
        "key": model_key,
        "model_id": model_id,
        "arch_class": adapter.arch_class,
        "num_layers": adapter.num_layers,
        "num_experts": adapter.num_experts,
        "top_k": adapter.top_k,
        "hidden_size": adapter.hidden_size,
        "intermediate_size": adapter.intermediate_size,
        "vocab_size": adapter.vocab_size,
        "norm_topk_prob": adapter.norm_topk_prob,
        "hf_device_map_counts": dev_counts,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "norm_metadata": adapter.get_norm_metadata(),
        "tomography_4way": tomo,
        "loo_loss_audit": loo,
        "v4_benchmark": bench,
        "total_wall_seconds": float(time.perf_counter() - t0),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    del adapter, domain_batches, sp_batches, sp_res
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce W-EMG v4.1 dual-MoE experiments")
    parser.add_argument("--models", nargs="+", default=["olmoe", "granite"], choices=list(MODELS.keys()))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.125, 0.25, 0.375])
    parser.add_argument("--random-seeds", type=int, default=10)
    parser.add_argument("--no-offload", action="store_true")
    args = parser.parse_args()

    for mkey in args.models:
        out_path = reproduce_model(
            mkey,
            output_dir=args.output_dir,
            sparsities=tuple(args.sparsities),
            random_seeds=args.random_seeds,
            offloaded_moe=not args.no_offload,
        )
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
