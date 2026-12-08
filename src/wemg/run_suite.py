"""CLI entrypoint and evaluation helpers for the W-EMG diagnostic and surgical suite."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np
import torch

from .adapters import ModelAdapter, load_adapter
from .reverse_clamp import run_reverse_clamp_study
from .static_ohmmeter import run_moe_static_atlas, run_static_ohmmeter
from .surgical_validation import (
    run_causal_output_verification,
    run_moe_grafting_ablation,
    run_moe_routing_verification,
    run_surgical_pruning_benchmark,
)

MODEL_SPECS = {
    "qwen2.5": {"model_id": "Qwen/Qwen2.5-1.5B", "family": "Qwen2.5 (SwiGLU + RMSNorm)", "moe": False},
    "smollm2": {"model_id": "HuggingFaceTB/SmolLM2-1.7B", "family": "SmolLM2 / Llama (SwiGLU + RMSNorm)", "moe": False},
    "pythia": {"model_id": "EleutherAI/pythia-1b", "family": "Pythia / GPT-NeoX (GELU + Bias + LayerNorm)", "moe": False},
    "olmoe": {"model_id": "allenai/OLMoE-1B-7B-0924", "family": "OLMoE (64-Expert Top-8 MoE SwiGLU)", "moe": True},
}


def run_dense_phase1_to_3a(key: str) -> dict[str, Any]:
    """Load dense model and run Phase 1 (Static), Phase 2 (Reverse-Clamp), and Phase 3a (Causal)."""
    spec = MODEL_SPECS[key]
    model_id = spec["model_id"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[W-EMG] Running {key} ({model_id}) on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    t_start = time.perf_counter()
    adapter = load_adapter(model_id, device=str(device), offloaded_moe=False)
    report: dict[str, Any] = {
        "key": key,
        "model_id": model_id,
        "family": spec["family"],
        "arch_class": adapter.arch_class,
        "arch_type": adapter.arch_type,
        "num_layers": adapter.num_layers,
        "hidden_size": adapter.hidden_size,
        "intermediate_size": adapter.intermediate_size,
        "num_experts": adapter.num_experts,
        "vocab_size": adapter.vocab_size,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "norm_metadata": adapter.get_norm_metadata(),
    }

    print("[W-EMG] Phase 1: Zero-Inference Static Ohmmeter...")
    static_res = run_static_ohmmeter(adapter, device=device)
    report["phase1_static"] = static_res["summary"]
    print(
        f"  -> Scanned {static_res['total_neurons']:,} neurons in {static_res['scan_seconds']:.2f}s "
        f"({static_res['summary']['neurons_per_second']:,.0f} neurons/s, 0 forward passes)"
    )

    print("[W-EMG] Phase 2: Reverse-Clamp & Contextual AND-Gate Study...")
    rc_res = run_reverse_clamp_study(adapter, static_res, device=device)
    report["phase2_reverse_clamp"] = rc_res
    ws = rc_res["wakeup_summary"]
    ag = rc_res["and_gate_analysis"]
    ss = rc_res["structural_sinks"]
    print(
        f"  -> Dormant Wake-Up Win Rate: {ws['dormant_wakeup_win_rate']*100:.1f}% "
        f"(median ratio={ws['dormant_median_wakeup_ratio']:.1f}x) | "
        f"True Clinical Death={ag['true_clinical_death_rate']*100:.1f}% | "
        f"AND-Unlock={ag['contextual_and_unlock_rate']*100:.1f}% | "
        f"Sinks={ss['combined_sink_count']}"
    )

    print("[W-EMG] Phase 3a: Causal Output Clamping Verification...")
    causal_res = run_causal_output_verification(adapter, static_res, device=device)
    report["phase3_causal"] = causal_res
    ls = causal_res["late_summary"]
    print(
        f"  -> Late-layer Causal Clamping: Pearson r={ls['mean_vocab_pearson_r']:.3f} "
        f"(Spearman rho={ls['mean_vocab_spearman_rho']:.3f}), "
        f"Promoted Δlogit={ls['mean_promoted_shift']:+.3f} vs Random={ls['mean_random_shift']:+.3f} vs Suppressed={ls['mean_suppressed_shift']:+.3f}"
    )

    return {
        "adapter": adapter,
        "static_res": static_res,
        "report": report,
        "device": device,
        "t_start": t_start,
    }


def run_dense_phase3b_and_save(
    state: dict[str, Any],
    key: str,
    out_dir: Path,
    clear_hf_cache: bool = False,
) -> dict[str, Any]:
    """Run Phase 3b (WikiText-2 Surgical Pruning), save JSON report, and free GPU VRAM."""
    adapter: ModelAdapter = state["adapter"]
    static_res: dict[str, Any] = state["static_res"]
    report: dict[str, Any] = state["report"]
    device: torch.device = state["device"]
    t_start: float = state["t_start"]

    print("[W-EMG] Phase 3b: Late-Half Surgical Pruning Benchmark...")
    prune_res = run_surgical_pruning_benchmark(adapter, static_res, device=device)
    report["phase3_pruning"] = prune_res
    c = prune_res["curves"]
    print(
        f"  -> Baseline PPL ({prune_res['eval_corpus']}, {prune_res['eval_tokens']:,} tok)={prune_res['baseline_ppl']:.2f} | "
        f"At 20% half-prune: SphereSafe={c['wemg_late_sphere_sink_safe'][2]['ppl']:.2f}, "
        f"TwoGate={c['wemg_late_two_gate'][2]['ppl']:.2f}, "
        f"MagL2={c['mag_late_down_l2'][2]['ppl']:.2f}, "
        f"RandomLate={c['random_late_mean'][2]['ppl']:.2f}, "
        f"EarlyScaffold={c['wemg_early_scaffolding'][2]['ppl']:.2f}"
    )

    report["total_wall_seconds"] = float(time.perf_counter() - t_start)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{key}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[W-EMG] Saved {out_file} in {report['total_wall_seconds']:.1f}s")

    del state["static_res"], state["adapter"]
    del adapter, static_res
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if clear_hf_cache:
        hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
        if hub_cache.exists():
            shutil.rmtree(hub_cache, ignore_errors=True)
            print("[W-EMG] Cleared HF hub cache to keep disk free.")

    return report


def run_single_model(key: str, out_dir: Path, clear_hf_cache: bool = False) -> dict[str, Any]:
    spec = MODEL_SPECS[key]
    if not spec["moe"]:
        state = run_dense_phase1_to_3a(key)
        return run_dense_phase3b_and_save(state, key, out_dir, clear_hf_cache=clear_hf_cache)

    model_id = spec["model_id"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[W-EMG] Running {key} ({model_id}) on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")
    t_start = time.perf_counter()
    adapter = load_adapter(model_id, device=str(device), offloaded_moe=True)

    report: dict[str, Any] = {
        "key": key,
        "model_id": model_id,
        "family": spec["family"],
        "arch_class": adapter.arch_class,
        "arch_type": adapter.arch_type,
        "num_layers": adapter.num_layers,
        "hidden_size": adapter.hidden_size,
        "intermediate_size": adapter.intermediate_size,
        "num_experts": adapter.num_experts,
        "vocab_size": adapter.vocab_size,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "norm_metadata": adapter.get_norm_metadata(),
    }

    print("[W-EMG] Phase 1: MoE Zero-Inference Expert Atlas...")
    atlas = run_moe_static_atlas(adapter, device=device)
    report["phase1_moe_atlas"] = atlas["summary"]
    report["moe_matrices"] = {
        "router_kurtosis": atlas["arrays"]["router_kurtosis"].tolist(),
        "vocab_topk_rate": atlas["arrays"]["vocab_topk_rate"].tolist(),
        "expert_energy": atlas["arrays"]["expert_energy"].tolist(),
        "aimer_score": atlas["arrays"]["aimer_score"].tolist(),
        "expert_sink_neurons": atlas["arrays"]["expert_sink_neurons"].tolist(),
    }
    print(f"  -> Scanned {atlas['total_experts']} experts in {atlas['scan_seconds']:.2f}s (0 forward passes)")

    print("[W-EMG] Phase 3: MoE Live Routing Hit-Rate Verification...")
    routing_res = run_moe_routing_verification(adapter, atlas, device=device)
    report["phase3_moe_routing"] = routing_res
    print(
        f"  -> Specialist Live Top-8 Hit Rate: trigger={routing_res['mean_specialist_hit_trigger']*100:.1f}% "
        f"vs random={routing_res['mean_specialist_hit_random']*100:.1f}% "
        f"(uniform={routing_res['uniform_baseline_top8_rate']*100:.1f}%)"
    )

    print("[W-EMG] Phase 3c: OLMoE Safe Grafting Rooms Ablation (Modular Safe-Room Readiness)...")
    graft_res = run_moe_grafting_ablation(adapter, atlas, device=device)
    report["phase3_moe_grafting"] = graft_res
    print(
        f"  -> Baseline PPL ({graft_res['eval_corpus']}, {graft_res['eval_tokens']:,} tok)={graft_res['baseline_ppl']:.2f} | "
        f"Wipe 32 experts: SafeRooms={graft_res['curves']['wemg_dark_purple_rooms'][2]['ppl']:.2f} vs "
        f"AIMER_all={graft_res['curves']['aimer_2026_all_layers'][2]['ppl']:.2f} vs "
        f"Random={graft_res['curves']['random_layers_3_15'][2]['ppl']:.2f}"
    )

    report["total_wall_seconds"] = float(time.perf_counter() - t_start)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{key}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[W-EMG] Saved {out_file} in {report['total_wall_seconds']:.1f}s")

    del adapter, atlas
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if clear_hf_cache:
        hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
        if hub_cache.exists():
            shutil.rmtree(hub_cache, ignore_errors=True)
            print("[W-EMG] Cleared HF hub cache to keep disk free.")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run W-EMG diagnostic and surgical suite")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_SPECS.keys()) + ["all"],
        default=None,
        help="Model key(s) to evaluate (or 'all').",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_SPECS.keys()) + ["all"],
        default=None,
        help="Single model key alias for backwards compatibility.",
    )
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        default=Path("results"),
        help="Output directory for JSON evaluation logs (default: results/).",
    )
    parser.add_argument("--clear-cache", action="store_true")
    args = parser.parse_args()

    selected = args.models if args.models is not None else ([args.model] if args.model is not None else ["all"])
    keys = list(MODEL_SPECS.keys()) if "all" in selected else list(dict.fromkeys(selected))
    for k in keys:
        run_single_model(k, args.output_dir, clear_hf_cache=args.clear_cache)


if __name__ == "__main__":
    main()
