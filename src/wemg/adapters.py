"""Unified multi-family Transformer architecture adapters for W-EMG."""

from __future__ import annotations

import inspect
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class _StopAtLayer(Exception):
    """Internal control-flow signal to halt forward pass right at target MLP."""


def clean_token(tokenizer: Any, tid: int) -> str:
    """Decode a single token ID into a compact printable representation."""
    try:
        s = tokenizer.decode([int(tid)], clean_up_tokenization_spaces=False)
    except Exception:
        return f"<id:{tid}>"
    s = s.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    if s == "":
        return f"<empty:{tid}>"
    return s


def build_valid_vocab_mask(tokenizer: Any, vocab_size: int) -> torch.Tensor:
    """Boolean mask excluding special/control tokens for human-readable top-K display."""
    mask = torch.ones(vocab_size, dtype=torch.bool)
    for sid in getattr(tokenizer, "all_special_ids", []) or []:
        if 0 <= int(sid) < vocab_size:
            mask[int(sid)] = False
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    for tid, tok_obj in added.items():
        if 0 <= int(tid) < vocab_size and getattr(tok_obj, "special", False):
            mask[int(tid)] = False
    return mask


def _lookup_hf_weights_map(mod: nn.Module, attr: str) -> torch.Tensor | None:
    """Resolve an offloaded parameter tensor from accelerate's _hf_hook.weights_map when param is on meta."""
    hook = getattr(mod, "_hf_hook", None)
    if hook is None:
        return None
    hooks = getattr(hook, "hooks", [hook])
    for h in hooks:
        wmap = getattr(h, "weights_map", None)
        if wmap is None:
            continue
        try:
            if attr in wmap:
                t = wmap[attr]
                if isinstance(t, torch.Tensor) and t.device.type != "meta":
                    return t
        except Exception:
            pass
        if hasattr(wmap, "keys"):
            try:
                suffix = f".{attr}"
                for k in wmap.keys():
                    if k == attr or k.endswith(suffix):
                        t = wmap[k]
                        if isinstance(t, torch.Tensor) and t.device.type != "meta":
                            return t
            except Exception:
                pass
    return None


def _materialize_param(mod: nn.Module, attr: str = "weight", required: bool = True) -> torch.Tensor | None:
    """Return a detached non-meta tensor for `mod.<attr>`, reading accelerate CPU offload maps if needed."""
    t = getattr(mod, attr, None)
    if t is None:
        if not required:
            return None
        raise RuntimeError(f"Module {type(mod).__name__} has no attribute {attr!r}")
    if isinstance(t, torch.Tensor) and t.device.type != "meta":
        return t.detach()
    offloaded = _lookup_hf_weights_map(mod, attr)
    if offloaded is not None:
        return offloaded.detach()
    if not required:
        return None
    raise RuntimeError(f"Parameter {type(mod).__name__}.{attr} is on meta device and not found in _hf_hook.weights_map")


def _materialize_param_mutable(mod: nn.Module, attr: str = "weight") -> torch.Tensor:
    """Return the underlying mutable backing tensor for `mod.<attr>` (supports accelerate CPU offload)."""
    t = getattr(mod, attr, None)
    if t is not None and t.device.type != "meta":
        return t.data
    offloaded = _lookup_hf_weights_map(mod, attr)
    if offloaded is not None:
        return offloaded
    raise RuntimeError(f"Mutable parameter {type(mod).__name__}.{attr} is on meta device with no backing weights_map")


def detect_zero_centered_rmsnorm(norm_module: nn.Module) -> tuple[bool, str]:
    """Classify norm module as ('layernorm' | 'rmsnorm') and detect (1 + w) zero-centered RMSNorm."""
    cls_name = type(norm_module).__name__.lower()
    has_bias = getattr(norm_module, "bias", None) is not None
    if isinstance(norm_module, nn.LayerNorm) or ("layernorm" in cls_name and "rms" not in cls_name and has_bias):
        return False, "layernorm"
    if has_bias and "rms" not in cls_name:
        return False, "layernorm"

    is_zc = any(tok in cls_name for tok in ("gemma", "qwen3_5", "qwen4"))
    if not is_zc:
        try:
            src = inspect.getsource(type(norm_module).forward)
            compact = "".join(src.split())
            patterns = (
                "1.0+self.weight",
                "1+self.weight",
                "self.weight+1.0",
                "self.weight+1",
                "1.0+weight",
                "1+weight",
                "weight+1.0",
                "weight+1",
            )
            if any(p in compact for p in patterns):
                is_zc = True
        except (OSError, TypeError):
            pass

    if not is_zc and hasattr(norm_module, "weight") and norm_module.weight is not None:
        w_t = _materialize_param(norm_module, "weight", required=False)
        if w_t is not None and w_t.numel() > 0:
            w = w_t.float()
            w_mean = float(w.mean().item())
            w_std = float(w.std().item()) if w.numel() > 1 else 0.0
            if abs(w_mean) < 0.15 and w_std < 0.5:
                warnings.warn(
                    f"Potential undetected zero-centered (1 + w) RMSNorm on {type(norm_module).__name__} "
                    f"(mean={w_mean:.4f}, std={w_std:.4f})",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return is_zc, "rmsnorm"


def effective_norm_gain(norm_module: nn.Module) -> torch.Tensor:
    """Return effective multiplicative gain vector gamma_eff (with 1 + w for zero-centered RMSNorm)."""
    is_zc, kind = detect_zero_centered_rmsnorm(norm_module)
    w = _materialize_param(norm_module, "weight").float()
    if kind == "rmsnorm" and is_zc:
        return 1.0 + w
    return w


@dataclass
class NormSpec:
    kind: str  # "rmsnorm" or "layernorm"
    weight: torch.Tensor
    bias: torch.Tensor | None
    eps: float
    is_zero_centered: bool = False
    raw_weight_mean: float = 1.0

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact pre-MLP or final normalization in float32, returning x.dtype."""
        orig_dtype = x.dtype
        xf = x.float()
        if self.kind == "rmsnorm":
            var = xf.pow(2).mean(dim=-1, keepdim=True)
            out = xf * torch.rsqrt(var + self.eps)
            out = out * self.weight.to(xf.device).float()
        elif self.kind == "layernorm":
            mean = xf.mean(dim=-1, keepdim=True)
            var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
            out = (xf - mean) * torch.rsqrt(var + self.eps)
            out = out * self.weight.to(xf.device).float()
            if self.bias is not None:
                out = out + self.bias.to(xf.device).float()
        else:
            raise ValueError(f"Unsupported norm kind: {self.kind}")
        return out.to(orig_dtype)


class ModelAdapter:
    """Architecture-agnostic interface for W-EMG across SwiGLU, GELU, and MoE models."""

    def __init__(self, model_id: str, model: nn.Module, tokenizer: Any) -> None:
        self.model_id = model_id
        self.model = model
        self.tokenizer = tokenizer
        self.config = model.config
        self.arch_class = type(model).__name__

        self._embed = model.get_input_embeddings()
        self._lm_head = model.get_output_embeddings()
        if self._embed is None or self._lm_head is None:
            raise ValueError(f"Missing input/output embeddings on {self.arch_class}")

        if hasattr(model, "model") and hasattr(model.model, "layers"):
            self._backbone = model.model
            self._layers = model.model.layers
            self._final_norm_mod = model.model.norm
            self._family_style = "llama_like"
        elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
            self._backbone = model.gpt_neox
            self._layers = model.gpt_neox.layers
            self._final_norm_mod = model.gpt_neox.final_layer_norm
            self._family_style = "gpt_neox"
        else:
            raise ValueError(f"Unsupported model structure: {self.arch_class}")

        self.num_layers = len(self._layers)
        self.hidden_size = int(self.config.hidden_size)
        self.vocab_size = int(self._lm_head.weight.shape[0])
        self._mod_to_name: dict[nn.Module, str] = {m: n for n, m in model.named_modules()}

        mlp0 = self._get_moe_block(0)
        if hasattr(mlp0, "experts") and (hasattr(mlp0, "gate") or hasattr(mlp0, "router")):
            self.arch_type = "moe_swiglu"
            exp0 = mlp0.experts
            router0 = self._get_moe_router(0)
            if hasattr(self.config, "num_experts"):
                self.num_experts = int(self.config.num_experts)
            elif hasattr(self.config, "num_local_experts"):
                self.num_experts = int(self.config.num_local_experts)
            elif hasattr(exp0, "num_experts"):
                self.num_experts = int(exp0.num_experts)
            elif isinstance(exp0, nn.ModuleList):
                self.num_experts = len(exp0)
            else:
                self.num_experts = int(router0.weight.shape[0])
            self.top_k = int(getattr(self.config, "num_experts_per_tok", 8))
            if hasattr(self.config, "norm_topk_prob") and self.config.norm_topk_prob is not None:
                self.norm_topk_prob = bool(self.config.norm_topk_prob)
            else:
                self.norm_topk_prob = "granite" in self.arch_class.lower()

            if hasattr(self.config, "intermediate_size"):
                self.intermediate_size = int(self.config.intermediate_size)
            elif isinstance(exp0, nn.ModuleList):
                self.intermediate_size = int(exp0[0].down_proj.weight.shape[1])
            elif hasattr(exp0, "intermediate_dim"):
                self.intermediate_size = int(exp0.intermediate_dim)
            elif hasattr(exp0, "down_proj"):
                sh = exp0.down_proj.shape
                self.intermediate_size = int(sh[1] if sh[2] == self.hidden_size else sh[2])
            else:
                raise ValueError(f"Cannot infer intermediate_size for {type(exp0).__name__}")
        elif hasattr(mlp0, "gate_proj") and hasattr(mlp0, "up_proj") and hasattr(mlp0, "down_proj"):
            self.arch_type = "swiglu"
            self.num_experts = 0
            self.top_k = 0
            self.norm_topk_prob = False
            self.intermediate_size = int(mlp0.down_proj.weight.shape[1])
        elif hasattr(mlp0, "dense_h_to_4h") and hasattr(mlp0, "dense_4h_to_h"):
            self.arch_type = "gelu"
            self.num_experts = 0
            self.top_k = 0
            self.norm_topk_prob = False
            self.intermediate_size = int(mlp0.dense_4h_to_h.weight.shape[1])
        else:
            raise ValueError(f"Unsupported MLP module in {self.arch_class}: {type(mlp0).__name__}")

        self.valid_vocab_mask = build_valid_vocab_mask(tokenizer, self.vocab_size)

    def _resolve_param(self, mod: nn.Module, attr: str = "weight", required: bool = True) -> torch.Tensor | None:
        t = _materialize_param(mod, attr, required=False)
        if t is not None:
            return t
        # Fallback if accelerate attached AlignDevicesHook to an ancestor block rather than leaf module
        mod_map = getattr(self, "_mod_to_name", None)
        root = getattr(self, "model", None)
        if mod_map and root is not None and mod in mod_map:
            full_key = f"{mod_map[mod]}.{attr}" if mod_map[mod] else attr
            for m_name, ancestor in root.named_modules():
                hook = getattr(ancestor, "_hf_hook", None)
                if hook is None:
                    continue
                rel = full_key[len(m_name) + 1 :] if m_name and full_key.startswith(m_name + ".") else None
                for key_try in ([rel, full_key] if rel else [full_key]):
                    res = _lookup_hf_weights_map(ancestor, key_try)
                    if res is not None:
                        return res
        if not required:
            return None
        raise RuntimeError(f"Cannot materialize {type(mod).__name__}.{attr} from meta tensor")

    def _to_norm_spec(self, mod: nn.Module) -> NormSpec:
        is_zc, kind = detect_zero_centered_rmsnorm(mod)
        eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
        w_raw = self._resolve_param(mod, "weight")
        eff_w = (1.0 + w_raw.float()) if (kind == "rmsnorm" and is_zc) else w_raw.float()
        raw_mean = float(w_raw.float().mean().item())
        b_raw = self._resolve_param(mod, "bias", required=False) if kind == "layernorm" else None
        bias = b_raw.float() if b_raw is not None else None
        return NormSpec(
            kind=kind,
            weight=eff_w,
            bias=bias,
            eps=eps,
            is_zero_centered=is_zc,
            raw_weight_mean=raw_mean,
        )

    def get_W_E(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = self._resolve_param(self._embed, "weight")[: self.vocab_size]
        if device is not None:
            w = w.to(device=device)
        return w.to(dtype=dtype)

    def get_W_U(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = self._resolve_param(self._lm_head, "weight")[: self.vocab_size]
        if device is not None:
            w = w.to(device=device)
        return w.to(dtype=dtype)

    def get_lm_head_bias(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
        bt = self._resolve_param(self._lm_head, "bias", required=False)
        if bt is None:
            return None
        bt = bt[: self.vocab_size]
        if device is not None:
            bt = bt.to(device=device)
        return bt.to(dtype=dtype)

    def get_final_norm(self) -> NormSpec:
        return self._to_norm_spec(self._final_norm_mod)

    def get_pre_mlp_norm(self, layer_idx: int) -> NormSpec:
        layer = self._layers[layer_idx]
        norm_mod = getattr(layer, "pre_feedforward_layernorm", None) or layer.post_attention_layernorm
        return self._to_norm_spec(norm_mod)

    def get_norm_metadata(self) -> dict[str, Any]:
        pre0_mod = getattr(self._layers[0], "pre_feedforward_layernorm", None) or self._layers[0].post_attention_layernorm
        pre0 = self._to_norm_spec(pre0_mod)
        final = self.get_final_norm()
        return {
            "pre_mlp_norm_class": type(pre0_mod).__name__,
            "final_norm_class": type(self._final_norm_mod).__name__,
            "norm_kind": final.kind,
            "is_zero_centered_rmsnorm": bool(pre0.is_zero_centered or final.is_zero_centered),
            "final_norm_raw_weight_mean": float(final.raw_weight_mean),
            "final_norm_effective_gain_mean": float(final.weight.float().mean().item()),
        }

    def get_down_proj_module(self, layer_idx: int) -> nn.Linear:
        mlp = self._layers[layer_idx].mlp
        if self.arch_type == "swiglu":
            return mlp.down_proj
        if self.arch_type == "gelu":
            return mlp.dense_4h_to_h
        raise ValueError("get_down_proj_module only applies to dense models")

    def get_mlp_weights(self, layer_idx: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        mlp = self._layers[layer_idx].mlp
        if self.arch_type == "swiglu":
            out = {
                "W_gate": self._resolve_param(mlp.gate_proj, "weight"),
                "W_up": self._resolve_param(mlp.up_proj, "weight"),
                "W_down": self._resolve_param(mlp.down_proj, "weight"),
            }
        elif self.arch_type == "gelu":
            out = {
                "W_in": self._resolve_param(mlp.dense_h_to_4h, "weight"),
                "b_in": self._resolve_param(mlp.dense_h_to_4h, "bias"),
                "W_out": self._resolve_param(mlp.dense_4h_to_h, "weight"),
                "b_out": self._resolve_param(mlp.dense_4h_to_h, "bias"),
            }
        else:
            raise ValueError("Use get_moe_router_weight / iter_expert_weights for MoE")
        if device is not None:
            out = {k: v.to(device=device, dtype=dtype) for k, v in out.items()}
        else:
            out = {k: v.to(dtype=dtype) for k, v in out.items()}
        return out

    def _get_moe_block(self, layer_idx: int) -> nn.Module:
        layer = self._layers[layer_idx]
        if hasattr(layer, "block_sparse_moe"):
            return layer.block_sparse_moe
        return layer.mlp

    def _get_moe_router(self, layer_idx: int) -> nn.Module:
        moe = self._get_moe_block(layer_idx)
        if hasattr(moe, "router"):
            return moe.router
        return moe.gate

    def get_moe_router_weight(self, layer_idx: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = self._resolve_param(self._get_moe_router(layer_idx), "weight")
        if device is not None:
            w = w.to(device=device)
        return w.to(dtype=dtype)

    def iter_expert_weights(
        self, layer_idx: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield (expert_idx, W_gate [I, d], W_up [I, d], W_down [d, I]) handling unfused & fused formats."""
        experts = self._get_moe_block(layer_idx).experts
        if isinstance(experts, nn.ModuleList):
            for e_idx, exp in enumerate(experts):
                wg = self._resolve_param(exp.gate_proj, "weight")
                wu = self._resolve_param(exp.up_proj, "weight")
                wd = self._resolve_param(exp.down_proj, "weight")
                if device is not None:
                    wg, wu, wd = wg.to(device=device), wu.to(device=device), wd.to(device=device)
                yield e_idx, wg.to(dtype), wu.to(dtype), wd.to(dtype)
            return

        if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            gu = self._resolve_param(experts, "gate_up_proj")
            dn = self._resolve_param(experts, "down_proj")
            for e_idx in range(self.num_experts):
                gu_e = gu[e_idx]
                dn_e = dn[e_idx]
                dn_is_in_out = (
                    dn_e.shape[0] == self.intermediate_size
                    and dn_e.shape[1] == self.hidden_size
                    and self.intermediate_size != self.hidden_size
                )
                if self.hidden_size != 2 * self.intermediate_size:
                    gu_is_in_out = gu_e.shape[0] == self.hidden_size and gu_e.shape[1] == 2 * self.intermediate_size
                else:
                    # Square gate_up_proj (e.g., OLMoE 2048x2048): infer layout from down_proj
                    gu_is_in_out = dn_is_in_out
                if gu_is_in_out:
                    gu_e = gu_e.t()
                wg, wu = gu_e.chunk(2, dim=0)
                if dn_is_in_out:
                    dn_e = dn_e.t()
                if device is not None:
                    wg, wu, dn_e = wg.to(device=device), wu.to(device=device), dn_e.to(device=device)
                yield e_idx, wg.to(dtype), wu.to(dtype), dn_e.to(dtype)
            return

        if hasattr(experts, "gate_proj") and hasattr(experts, "up_proj") and hasattr(experts, "down_proj"):
            gp = self._resolve_param(experts, "gate_proj")
            up = self._resolve_param(experts, "up_proj")
            dn = self._resolve_param(experts, "down_proj")
            for e_idx in range(self.num_experts):
                wg, wu, dn_e = gp[e_idx], up[e_idx], dn[e_idx]
                if self.hidden_size != self.intermediate_size:
                    if wg.shape[0] == self.hidden_size and wg.shape[1] == self.intermediate_size:
                        wg = wg.t()
                    if wu.shape[0] == self.hidden_size and wu.shape[1] == self.intermediate_size:
                        wu = wu.t()
                    if dn_e.shape[0] == self.intermediate_size and dn_e.shape[1] == self.hidden_size:
                        dn_e = dn_e.t()
                if device is not None:
                    wg, wu, dn_e = wg.to(device=device), wu.to(device=device), dn_e.to(device=device)
                yield e_idx, wg.to(dtype), wu.to(dtype), dn_e.to(dtype)
            return

        raise ValueError(f"Unrecognized MoE experts container: {type(experts).__name__}")

    def get_moe_expert_tensors(
        self, layer_idx: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return stacked (W_gate [E, I, d], W_up [E, I, d], W_down [E, d, I]) tensors."""
        wgs, wus, wds = [], [], []
        for _, wg, wu, wd in self.iter_expert_weights(layer_idx, device=device, dtype=dtype):
            wgs.append(wg)
            wus.append(wu)
            wds.append(wd)
        return torch.stack(wgs, dim=0), torch.stack(wus, dim=0), torch.stack(wds, dim=0)

    def _expert_down_weight_ref(self, layer_idx: int, expert_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (backing_param, slice_view) for expert down_proj weight mutation."""
        experts = self._get_moe_block(layer_idx).experts
        if isinstance(experts, nn.ModuleList):
            w = _materialize_param_mutable(experts[expert_idx].down_proj, "weight")
            return w, w
        dn = _materialize_param_mutable(experts, "down_proj")
        return dn, dn[expert_idx]

    @contextmanager
    def apply_expert_modifications(
        self,
        zero_pairs: list[tuple[int, int]] | None = None,
        scale_map: dict[tuple[int, int], float] | None = None,
    ):
        """Reversibly apply in-place expert down_proj zeroing and scalar Schur-absorption multipliers."""
        zero_set = set((int(l), int(e)) for l, e in (zero_pairs or []))
        scales = {(int(l), int(e)): float(m) for (l, e), m in (scale_map or {}).items()}
        targets = sorted(zero_set | set(scales.keys()))
        saved: dict[tuple[int, int], torch.Tensor] = {}
        try:
            for l_idx, e_idx in targets:
                _, slice_v = self._expert_down_weight_ref(l_idx, e_idx)
                saved[(l_idx, e_idx)] = slice_v.detach().cpu().clone()
                if (l_idx, e_idx) in zero_set:
                    slice_v.zero_()
                elif (l_idx, e_idx) in scales:
                    slice_v.mul_(scales[(l_idx, e_idx)])
            yield
        finally:
            for (l_idx, e_idx), orig in saved.items():
                _, slice_v = self._expert_down_weight_ref(l_idx, e_idx)
                slice_v.copy_(orig.to(device=slice_v.device, dtype=slice_v.dtype))
            saved.clear()

    def forward_to_layer_mlp(self, inputs_embeds: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Differentiably run layers[0..layer_idx] and return pre-down_proj activations [B, T, I]."""
        return self.forward_to_layer_pre_act(inputs_embeds, layer_idx)["act"]

    def forward_to_layer_pre_act(self, inputs_embeds: torch.Tensor, layer_idx: int) -> dict[str, torch.Tensor]:
        """Differentiably run layers[0..layer_idx] and capture pre-activation & post-activation tensors."""
        captured: dict[str, torch.Tensor] = {}
        mlp = self._layers[layer_idx].mlp
        down_mod = self.get_down_proj_module(layer_idx)
        handles = []

        if self.arch_type == "swiglu":
            def gate_hook(_mod, _inputs, output):
                captured["gate"] = output

            def up_hook(_mod, _inputs, output):
                captured["up"] = output

            handles.append(mlp.gate_proj.register_forward_hook(gate_hook))
            handles.append(mlp.up_proj.register_forward_hook(up_hook))
        elif self.arch_type == "gelu":
            def zin_hook(_mod, _inputs, output):
                captured["z"] = output

            handles.append(mlp.dense_h_to_4h.register_forward_hook(zin_hook))
        else:
            raise ValueError(f"forward_to_layer_pre_act not supported for {self.arch_type}")

        def pre_hook(_mod, inputs):
            captured["act"] = inputs[0]
            raise _StopAtLayer()

        handles.append(down_mod.register_forward_pre_hook(pre_hook))
        try:
            try:
                _ = self.model(inputs_embeds=inputs_embeds, use_cache=False)
            except _StopAtLayer:
                pass
        finally:
            for h in handles:
                h.remove()

        if "act" not in captured:
            raise RuntimeError(f"Failed to capture MLP pre-activation at layer {layer_idx}")
        return captured

    @contextmanager
    def mask_moe_experts(self, pairs: list[tuple[int, int]]):
        """Reversibly mask router logits (-1e4 before softmax/top-K) for selected (layer, expert) pairs."""
        if self.arch_type != "moe_swiglu":
            raise ValueError("mask_moe_experts only applies to moe_swiglu models")

        by_layer: dict[int, list[int]] = {}
        for l_idx, e_idx in pairs:
            by_layer.setdefault(int(l_idx), []).append(int(e_idx))

        handles = []
        patched_forwards: list[tuple[nn.Module, Any]] = []
        orig_linear = F.linear

        try:
            for l_idx, exp_list in by_layer.items():
                unique_exp = sorted(set(exp_list))
                gate = self._get_moe_router(l_idx)
                idx_cpu = torch.tensor(unique_exp, dtype=torch.long)

                if isinstance(gate, nn.Linear):
                    def make_hook(idx_t: torch.Tensor):
                        def fwd_hook(_mod, _inp, output):
                            out = output.clone()
                            out[..., idx_t.to(output.device)] = -1e4
                            return out
                        return fwd_hook

                    handles.append(gate.register_forward_hook(make_hook(idx_cpu)))
                else:
                    orig_fwd = gate.forward
                    patched_forwards.append((gate, orig_fwd))

                    def make_patched_fwd(g_mod: nn.Module, orig_f: Any, idx_t: torch.Tensor):
                        def wrapped_linear(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
                            out = orig_linear(inp, weight, bias)
                            if weight is getattr(g_mod, "weight", None):
                                out = out.clone()
                                out[..., idx_t.to(out.device)] = -1e4
                            return out

                        def patched_forward(*args, **kwargs):
                            with patch("torch.nn.functional.linear", side_effect=wrapped_linear):
                                return orig_f(*args, **kwargs)

                        return patched_forward

                    gate.forward = make_patched_fwd(gate, orig_fwd, idx_cpu)
            yield
        finally:
            for h in handles:
                h.remove()
            for g_mod, orig_f in patched_forwards:
                g_mod.forward = orig_f

    @contextmanager
    def capture_mlp_activations(self, layers: list[int]):
        """Capture exact post-nonlinearity activations (input to down_proj / dense_4h_to_h)."""
        storage: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
        handles = []

        def make_hook(l_idx: int):
            def pre_hook(_mod, inputs):
                storage[l_idx].append(inputs[0].detach())
            return pre_hook

        for l in layers:
            mod = self.get_down_proj_module(l)
            handles.append(mod.register_forward_pre_hook(make_hook(l)))
        try:
            yield storage
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def clamp_neuron(self, layer_idx: int, neuron_idx: int, clamp_value: float):
        """Force a single MLP neuron's intermediate activation to `clamp_value` during forward."""
        mod = self.get_down_proj_module(layer_idx)

        def pre_hook(_mod, inputs):
            x = inputs[0].clone()
            x[..., neuron_idx] = clamp_value
            return (x,) + inputs[1:]

        handle = mod.register_forward_pre_hook(pre_hook)
        try:
            yield
        finally:
            handle.remove()

    def run_device(self) -> torch.device:
        """Primary execution device (handles offloaded device_map='auto' cleanly)."""
        w_dev = self._embed.weight.device
        if w_dev.type != "meta":
            return w_dev
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_adapter(
    model_id: str,
    device: str = "cuda",
    offloaded_moe: bool = False,
    revision: str | None = None,
) -> ModelAdapter:
    """Load HF causal LM and wrap in ModelAdapter."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
    if offloaded_moe and torch.cuda.is_available():
        _, total_b = torch.cuda.mem_get_info(0)
        # Fit Granite (~6.6GB) fully on T4; use hybrid GPU+CPU offload for 7B+ MoEs (e.g. OLMoE ~13.8GB) on 14.6GB T4
        if total_b < int(18 * (1024**3)) and ("olmoe" in model_id.lower() or "7b" in model_id.lower()):
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                dtype=dtype,
                device_map="auto",
                max_memory={0: "11000MiB", "cpu": "10GiB"},
                low_cpu_mem_usage=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                dtype=dtype,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
    model.eval()
    return ModelAdapter(model_id=model_id, model=model, tokenizer=tokenizer)
