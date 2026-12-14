"""Deterministic CPU tests for v4.3 dual-schema verification, reproduction provenance, and reverse-clamp separation."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from wemg.adapters import ModelAdapter
from wemg.cone_surgery import compute_batches_token_sha256, run_4way_router_tomography, summarize_loo_audit
from wemg.reverse_clamp import _e2e_embedding_sphere_reverse_clamp, run_reverse_clamp_study


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("verify_numbers", ROOT / "paper" / "verify_numbers.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _DummyTok:
    all_special_ids = [0, 1, 2]
    added_tokens_decoder = {}
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        vals = [3 + (ord(ch) % 58) for ch in text[:12]]
        return vals or [3]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(str(int(x)) for x in ids)

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=64):
        seq = [1, 4, 5, 6, 7, 8, 9, 10]
        bs = len(texts)
        input_ids = torch.tensor([seq for _ in range(bs)], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def test_verify_tomography_and_loo_dual_schema_and_tamper_rejection() -> None:
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM, OlmoeConfig, OlmoeForCausalLM

    vn = _load_verify_module()
    tok = _DummyTok()

    # 1) Legacy v4.1 archived schemas (float rates only, no _hits or two_sided_p_float_rate)
    olmoe_arch = json.loads((ROOT / "results" / "v4_olmoe.json").read_text(encoding="utf-8"))
    granite_arch = json.loads((ROOT / "results" / "v4_granite.json").read_text(encoding="utf-8"))
    vn.verify_moe_report("olmoe_arch", olmoe_arch, expected_tomo_records=128)
    vn.verify_moe_report("granite_arch", granite_arch, expected_tomo_records=128)

    # 2) Current v4.2/v4.3 producer schema (_hits + integer two_sided_p + two_sided_p_float_rate) on tiny 16L/32L MoEs
    torch.manual_seed(0)
    olmoe_tiny = OlmoeForCausalLM(
        OlmoeConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=8,
            num_hidden_layers=16,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_local_experts=16,
            num_experts_per_tok=4,
            norm_topk_prob=False,
        )
    ).eval()
    granite_tiny = GraniteMoeForCausalLM(
        GraniteMoeConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=8,
            num_hidden_layers=32,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_local_experts=16,
            num_experts_per_tok=4,
            tie_word_embeddings=True,
        )
    ).eval()

    tomo_ol = run_4way_router_tomography(
        ModelAdapter("tiny-olmoe", olmoe_tiny, tok), device=torch.device("cpu"), experts_per_layer=8, prompt_len=12
    )
    tomo_gr = run_4way_router_tomography(
        ModelAdapter("tiny-granite", granite_tiny, tok), device=torch.device("cpu"), experts_per_layer=4, prompt_len=12
    )
    assert len(tomo_ol["records"]) == 128 and len(tomo_gr["records"]) == 128
    vn._verify_raw_tomography_records("fresh_olmoe", {"tomography_4way": tomo_ol}, expected_records=128)
    vn._verify_raw_tomography_records("fresh_granite", {"tomography_4way": tomo_gr}, expected_records=128)

    from scipy.stats import spearmanr

    raw_rows = [
        {
            "layer": 1,
            "base_nll": 2.0,
            "mean_abs_dnll": 0.01,
            "mean_signed_dnll": 0.005,
            "dnlls": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "scores": {"s1": [0.2, 0.1, 0.4, 0.3, 0.6, 0.5], "s2": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]},
        },
        {
            "layer": 8,
            "base_nll": 2.0,
            "mean_abs_dnll": 0.02,
            "mean_signed_dnll": 0.01,
            "dnlls": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            "scores": {"s1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "s2": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]},
        },
        {
            "layer": 14,
            "base_nll": 2.0,
            "mean_abs_dnll": 0.03,
            "mean_signed_dnll": 0.015,
            "dnlls": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "scores": {"s1": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1], "s2": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]},
        },
    ]
    for row in raw_rows:
        for sk, sc in row["scores"].items():
            row[f"spearman_{sk}"] = float(spearmanr(row["dnlls"], sc).statistic)
    loo_synthetic = summarize_loo_audit(raw_rows, base_nll=2.0)
    vn._verify_raw_loo_records("fresh_loo", {"loo_loss_audit": loo_synthetic})

    # 3) Tamper rejection across 10 mutations (tomography dual schema + LOO)
    fresh_rep = {"tomography_4way": tomo_ol, "loo_loss_audit": loo_synthetic}

    def _mutate_and_check_tomo(fn) -> None:
        bad = copy.deepcopy({"tomography_4way": tomo_ol})
        fn(bad["tomography_4way"])
        with pytest.raises(AssertionError):
            vn._verify_raw_tomography_records("tampered", bad, expected_records=128)

    _mutate_and_check_tomo(lambda t: t["paired_wilcoxon_vs_wemg"]["raw_we"].__setitem__("two_sided_p", 0.9999))
    _mutate_and_check_tomo(lambda t: t["paired_wilcoxon_vs_wemg"]["raw_we"].__setitem__("two_sided_p_float_rate", 0.9999))
    _mutate_and_check_tomo(
        lambda t: t["records"][0].__setitem__(
            "raw_we_hits", 1 if t["records"][0]["raw_we_hits"] == 0 else t["records"][0]["raw_we_hits"] - 1
        )
    )
    _mutate_and_check_tomo(lambda t: t["paired_wilcoxon_vs_wemg"]["raw_we"].pop("two_sided_p_float_rate"))
    _mutate_and_check_tomo(lambda t: t["records"][0].pop("raw_we_hits"))
    _mutate_and_check_tomo(lambda t: t["methods"]["raw_we"].__setitem__("mean", 0.123456))

    bad_legacy = copy.deepcopy(olmoe_arch)
    bad_legacy["tomography_4way"]["records"][0]["raw_we"] = float(bad_legacy["tomography_4way"]["records"][0]["raw_we"]) + 0.01
    with pytest.raises(AssertionError):
        vn._verify_raw_tomography_records("tampered_legacy", bad_legacy, expected_records=128)

    for fn in (
        lambda l: l["per_layer"][0].__setitem__("spearman_s1", 0.123),
        lambda l: l["overall"].__setitem__("pooled_spearman_s1", 0.999),
        lambda l: l["overall"].__setitem__("mean_within_layer_spearman_s1", -0.999),
    ):
        bad_l = copy.deepcopy({"loo_loss_audit": loo_synthetic})
        fn(bad_l["loo_loss_audit"])
        with pytest.raises(AssertionError):
            vn._verify_raw_loo_records("tampered_loo", bad_l)


def test_reproduce_v4_separate_output_dir_and_provenance(tmp_path, monkeypatch) -> None:
    import reproduce_v4
    import wemg.cone_surgery as cs
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

    vn = _load_verify_module()

    # CLI default --output-dir must be ROOT / "reproductions" (never overwriting ROOT / "results")
    captured_args: dict[str, Path | str] = {}
    monkeypatch.setattr(reproduce_v4, "reproduce_model", lambda m, **kw: captured_args.update(kw) or (tmp_path / f"{m}.json"))
    monkeypatch.setattr(sys, "argv", ["reproduce_v4.py", "--models", "granite"])
    reproduce_v4.main()
    assert Path(captured_args["output_dir"]) == ROOT / "reproductions"
    assert reproduce_v4.MODELS["olmoe"]["revision"] == "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
    assert reproduce_v4.MODELS["granite"]["revision"] == "d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a"

    # End-to-end live reproduction smoke run into tmp_path
    torch.manual_seed(3)
    granite_small = GraniteMoeForCausalLM(
        GraniteMoeConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=8,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_local_experts=10,
            num_experts_per_tok=2,
            tie_word_embeddings=True,
        )
    ).eval()
    adapter = ModelAdapter("ibm-granite/granite-3.1-3b-a800m-base", granite_small, _DummyTok())

    def _fake_batches(ad, device, allow_humaneval_fallback=False):
        def _mk(seed_offset: int):
            g = torch.Generator().manual_seed(10 + seed_offset)
            t = torch.randint(3, 60, (4, 16), generator=g, dtype=torch.long)
            return [{"input_ids": t[:2], "attention_mask": torch.ones_like(t[:2])}, {"input_ids": t[2:], "attention_mask": torch.ones_like(t[2:])}], 60

        return {
            "wikitext2": _mk(0),
            "wikitext2_train_cal": _mk(1),
            "code_python": _mk(2),
            "math_gsm8k": _mk(3),
        }

    # Restore original reproduce_model (reload module cleanly) and patch dependencies
    import importlib

    importlib.reload(reproduce_v4)
    monkeypatch.setattr(reproduce_v4, "load_adapter", lambda *a, **kw: adapter)
    monkeypatch.setattr(cs, "load_multidomain_eval_batches", _fake_batches)

    out_path = reproduce_v4.reproduce_model(
        "granite",
        output_dir=tmp_path,
        sparsities=(0.2,),
        random_seeds=2,
        offloaded_moe=False,
    )
    assert out_path == tmp_path / "v4_granite.json" and out_path.exists()
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    prov = rep["provenance"]
    assert prov["schema_version"] == "4.3"
    assert prov["provenance_scope"] == "live_reproduction_run"
    assert prov["model_commit_hash"] == "d4dd87aa3a6c201bc374851d7d7ff4cf39a0b82a"
    assert prov["self_prior_gen_seeds"] == [42]
    assert len(prov["self_prior_token_sha256"]) == 64
    assert "stability_parity_check" not in prov
    assert set(prov["pruned_expert_orders"].keys()) == {
        "wemg_self_prior_mask",
        "wemg_self_prior_reap_mask",
        "wemg_vocab_cone_mask",
    }
    vn.verify_moe_report("fresh_repro_granite", rep, expected_tomo_records=None)


def test_reverse_clamp_branch_separation_and_sink_safe_fallback(monkeypatch) -> None:
    import wemg.reverse_clamp as rc
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(5)
    L, I, V, d = 3, 64, 64, 16
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=V,
            hidden_size=d,
            intermediate_size=I,
            num_hidden_layers=L,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
    ).eval()
    adapter = ModelAdapter("tiny-llama", model, _DummyTok())
    W_E = adapter.get_W_E(device=torch.device("cpu"), dtype=torch.float32)

    recs = [{"neuron": 2}, {"neuron": 5}]
    top_trig_ids = np.tile(np.arange(3, 7, dtype=np.int32), (I, 1))
    toks, best_amps, soft_amps, pez_amps = _e2e_embedding_sphere_reverse_clamp(
        adapter,
        1,
        recs,
        top_trig_ids,
        W_E,
        adapter.valid_vocab_mask,
        torch.device("cpu"),
        prompt_len=4,
        steps=5,
        return_branches=True,
    )
    assert len(toks) == 2 and len(best_amps) == len(soft_amps) == len(pez_amps) == 2
    for b, s, p in zip(best_amps, soft_amps, pez_amps):
        assert b == pytest.approx(max(s, p), abs=1e-6)

    # Mock standard activations so layer 1 triggers silence fallback AND neuron 0 is a marked sink with lowest act!
    def _fake_collect_std(ad, all_layers, device):
        max_act_std = {}
        for l_idx in all_layers:
            arr_a = np.linspace(0.30, 1.50, I, dtype=np.float32)
            if l_idx == 1:
                # All units >= 0.20 * med (~0.90), while sink unit 0 has the strictly lowest act (0.18)
                arr_a[0] = 0.18
            else:
                arr_a[:12] = 0.01  # Plenty of strictly silent (<0.15 * med) units
            max_act_std[l_idx] = arr_a
        live_sink = np.zeros((L, I), dtype=bool)
        live_sink[1, 0] = True
        return max_act_std, live_sink, np.ones((L, I), dtype=np.float32), np.ones((L, I), dtype=np.float32)

    monkeypatch.setattr(rc, "_collect_standard_activations", _fake_collect_std)

    rng = np.random.default_rng(12)
    static_results = {
        "arrays": {
            "static_sink_mask": np.zeros((L, I), dtype=bool),
            "norm_down_scaled": np.ones((L, I), dtype=np.float32),
            "vocab_mean_energy": rng.uniform(0.1, 1.0, size=(L, I)).astype(np.float32),
            "trig_abs_max": np.full((L, I), 0.5, dtype=np.float32),
            "trig_kurtosis": rng.uniform(0.5, 5.0, size=(L, I)).astype(np.float32),
            "unigram_energy": rng.uniform(0.2, 2.0, size=(L, I)).astype(np.float32),
            "a_sphere_exact": np.full((L, I), 1.5, dtype=np.float32),
            "out_kurtosis": np.ones((L, I), dtype=np.float32),
            "top_trig_ids": np.tile(np.arange(3, 15, dtype=np.int32), (L, I, 1)),
            "top_prom_ids": np.tile(np.arange(10, 22, dtype=np.int32), (L, I, 1)),
        }
    }

    res = run_reverse_clamp_study(adapter, static_results, torch.device("cpu"))
    assert res["layer_stats"][1]["used_silence_fallback"] is True
    assert res["layer_stats"][1]["silent_count"] == 0
    assert res["layer_stats"][2]["used_silence_fallback"] is False

    # Sink neuron 0 in layer 1 MUST be excluded even during fallback!
    for pair_list in (res["wakeup_pairs"], res["context_sensitivity_pairs"]):
        assert all(not (p["layer"] == 1 and p["neuron"] == 0) for p in pair_list)
        assert len(pair_list) > 0
        for p in pair_list:
            assert {"act_soft_clamp", "act_pez_clamp", "act_best_clamp", "met_silence_screen", "used_layer_fallback"}.issubset(p.keys())

    ag = res["and_gate_analysis"]
    assert ag["fallback_candidate_count"] > 0
    assert ag["strict_screen_candidate_count"] + ag["fallback_candidate_count"] == ag["num_unigram_silent_tested"]
    assert 0.0 <= ag["soft_only_unlock_rate"] <= 1.0
    assert 0.0 <= ag["pez_only_unlock_rate"] <= 1.0
