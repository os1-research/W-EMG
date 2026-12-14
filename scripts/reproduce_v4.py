#!/usr/bin/env python3
"""Public reproduction script for W-EMG v4.3 dual-MoE tomography, pruning, and LOO audits."""

from __future__ import annotations

import argparse
import gc
from importlib import metadata as importlib_metadata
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
    run_4way_router_tomography,
    run_loo_layer,
    run_v4_moe_benchmark,
    summarize_loo_audit,
)

MODELS = {
    "olmoe": {
        "model_id": "allenai/OLMoE-1B-7B-0924",
        "revision": "6d84c48581ece794365f2b8e9cfb043c68ade9c5",
        "out_name": "v4_olmoe.json",
    },
    "granite": {
        "model_id": "ibm-granite/granite-3.1-3b-a800m-base",
        "revision": "d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a",
        "out_name": "v4_granite.json",
    },
}


def _collect_runtime_packages() -> dict[str, str]:
    pkgs: dict[str, str] = {"torch": str(torch.__version__)}
    for pkg in ("transformers", "datasets", "scipy"):
        try:
            pkgs[pkg] = str(importlib_metadata.version(pkg))
        except importlib_metadata.PackageNotFoundError:
            pass
    return pkgs


def _sanitize_previews(previews: list[str]) -> list[str]:
    return ["[omitted raw base-model preview]" for _ in previews]


def reproduce_model(
    model_key: str,
    *,
    output_dir: Path,
    sparsities: tuple[float, ...],
    random_seeds: int,
    offloaded_moe: bool,
    revision: str | None = None,
) -> Path:
    spec = MODELS[model_key]
    model_id = spec["model_id"]
    resolved_revision = revision if revision is not None else spec.get("revision")
    out_path = output_dir / spec["out_name"]
    t0 = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = load_adapter(model_id, device=str(device), offloaded_moe=offloaded_moe, revision=resolved_revision)
    run_dev = adapter.run_device()
    dev_counts = dict(Counter(str(v) for v in (getattr(adapter.model, "hf_device_map", {}) or {}).values()))

    tomo = run_4way_router_tomography(adapter, device=run_dev, experts_per_layer=8, prompt_len=12)
    bench, artifacts = run_v4_moe_benchmark(
        adapter,
        device=run_dev,
        sparsity_pcts=sparsities,
        random_seeds=random_seeds,
        return_artifacts=True,
    )
    bench["self_prior_previews"] = _sanitize_previews(bench.get("self_prior_previews", []))

    domain_batches = artifacts["domain_batches"]
    sp_res = artifacts["sp_res"]
    orders = artifacts["orders"]
    short_wt_batches = domain_batches["wikitext2"][0][:2]
    loo_base_nll = _eval_nll(adapter, short_wt_batches)
    loo_layers = sorted(set([1, adapter.num_layers // 2, max(1, adapter.num_layers - 2)]))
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
        "provenance": {
            "schema_version": "4.3",
            "provenance_scope": "live_reproduction_run",
            "model_id": model_id,
            "model_commit_hash": getattr(adapter.config, "_commit_hash", None) or resolved_revision,
            "packages": _collect_runtime_packages(),
            "eval_token_sha256": artifacts["eval_token_sha256"],
            "self_prior_token_sha256": artifacts["self_prior_token_sha256"],
            "self_prior_gen_seeds": artifacts["self_prior_gen_seeds"],
            "self_prior_subsample_seed": artifacts["self_prior_subsample_seed"],
            "pruned_expert_orders": {
                "wemg_self_prior_mask": orders["wemg_self_prior_mask"],
                "wemg_self_prior_reap_mask": orders["wemg_self_prior_reap_mask"],
                "wemg_vocab_cone_mask": orders["wemg_vocab_cone_mask"],
            },
        },
        "total_wall_seconds": float(time.perf_counter() - t0),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    del adapter, domain_batches, sp_res, artifacts
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce W-EMG v4.3 dual-MoE experiments")
    parser.add_argument("--models", nargs="+", default=["olmoe", "granite"], choices=list(MODELS.keys()))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reproductions")
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.125, 0.25, 0.375])
    parser.add_argument("--random-seeds", type=int, default=10)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--no-offload", action="store_true")
    args = parser.parse_args()

    for mkey in args.models:
        out_path = reproduce_model(
            mkey,
            output_dir=args.output_dir,
            sparsities=tuple(args.sparsities),
            random_seeds=args.random_seeds,
            offloaded_moe=not args.no_offload,
            revision=args.revision,
        )
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
