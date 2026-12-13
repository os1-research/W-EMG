"""Unified multi-family Transformer architecture adapters for W-EMG."""

from __future__ import annotations

import inspect
import math
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_FP8_DTYPES = tuple(
    dt
    for _dt_name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if (dt := getattr(torch, _dt_name, None)) is not None
)


def dequantize_tensor(
    weight: torch.Tensor,
    *,
    module: nn.Module | None = None,
    attr: str = "weight",
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct float weight tensor from FP32/BF16/FP16, `bitsandbytes` 4-bit/8-bit, or FP8 + scale."""
    target_dev = weight.device if device is None else torch.device(device)

    qstate = getattr(weight, "quant_state", None)
    if qstate is not None:
        import bitsandbytes.functional as bnb_f

        full = bnb_f.dequantize_4bit(weight.data, qstate)
        if module is not None and full.ndim != 2 and hasattr(module, "out_features") and hasattr(module, "in_features"):
            full = full.view(int(module.out_features), int(module.in_features))
        return full.to(device=target_dev, dtype=dtype)

    meta4 = getattr(weight, "_packed_4bit_meta", None)
    if meta4 is not None:
        packed = weight.detach().reshape(-1)
        q_idx = torch.stack([(packed >> 4) & 0x0F, packed & 0x0F], dim=-1).reshape(-1).long()
        cb = meta4["codebook"].to(device=weight.device, dtype=torch.float32)
        bs = int(meta4["block_size"])
        amax = meta4["absmax"].to(device=weight.device, dtype=torch.float32).unsqueeze(-1)
        full = (cb[q_idx].view(-1, bs) * amax).reshape(meta4["shape"])
        return full.to(device=target_dev, dtype=dtype)

    scb = getattr(weight, "SCB", None)
    if scb is None and module is not None:
        scb = getattr(getattr(module, "state", None), "SCB", None)
    if weight.dtype == torch.int8 and scb is not None:
        full = weight.detach().to(device=target_dev, dtype=torch.float32) * (
            scb.detach().to(device=target_dev, dtype=torch.float32).unsqueeze(-1) / 127.0
        )
        return full.to(dtype=dtype)

    scale = getattr(weight, "_weight_scale", None)
    if scale is None and module is not None:
        for s_name in (f"{attr}_scale", f"{attr}_scale_inv", "weight_scale", "weight_scale_inv"):
            cand = getattr(module, s_name, None)
            if isinstance(cand, torch.Tensor):
                scale = cand
                break
    if weight.dtype in _FP8_DTYPES or scale is not None:
        out = weight.detach().to(device=target_dev, dtype=torch.float32)
        if isinstance(scale, torch.Tensor):
            sf = scale.detach().to(device=target_dev, dtype=torch.float32)
            if sf.ndim == 2 and out.ndim == 2 and any(s not in (1, w) for w, s in zip(out.shape, sf.shape)):
                rep_r = math.ceil(out.shape[0] / sf.shape[0])
                rep_c = math.ceil(out.shape[1] / sf.shape[1])
                sf = sf.repeat_interleave(rep_r, dim=0).repeat_interleave(rep_c, dim=1)[: out.shape[0], : out.shape[1]]
            elif sf.ndim == 1 and out.ndim == 2 and sf.shape[0] == out.shape[0]:
                sf = sf[:, None]
            out = out * sf
        return out.to(dtype=dtype)

    return weight.detach().to(device=target_dev, dtype=dtype)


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
        w = norm_module.weight.detach().float()
        if w.numel() > 0:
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
    w = norm_module.weight.detach().float()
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

        mlp0 = next(
            (layer.mlp for layer in self._layers if hasattr(layer.mlp, "experts") and hasattr(layer.mlp, "gate")),
            self._layers[0].mlp,
        )
        if hasattr(mlp0, "experts") and hasattr(mlp0, "gate"):
            self.arch_type = "moe_swiglu"
            exp0 = mlp0.experts
            if hasattr(self.config, "num_experts"):
                self.num_experts = int(self.config.num_experts)
            elif hasattr(exp0, "num_experts"):
                self.num_experts = int(exp0.num_experts)
            elif isinstance(exp0, nn.ModuleList):
                self.num_experts = len(exp0)
            else:
                self.num_experts = int(mlp0.gate.weight.shape[0])
            self.top_k = int(getattr(self.config, "num_experts_per_tok", 8))
            if hasattr(self.config, "intermediate_size"):
                self.intermediate_size = int(self.config.intermediate_size)
            elif isinstance(exp0, nn.ModuleList):
                self.intermediate_size = int(exp0[0].down_proj.weight.shape[1])
            elif hasattr(exp0, "down_proj"):
                sh = exp0.down_proj.shape
                self.intermediate_size = int(sh[1] if sh[2] == self.hidden_size else sh[2])
            else:
                self.intermediate_size = int(exp0.intermediate_dim)
        elif hasattr(mlp0, "gate_proj") and hasattr(mlp0, "up_proj") and hasattr(mlp0, "down_proj"):
            self.arch_type = "swiglu"
            self.num_experts = 0
            self.top_k = 0
            self.intermediate_size = int(
                getattr(mlp0.down_proj, "in_features", None) or dequantize_tensor(mlp0.down_proj.weight, module=mlp0.down_proj).shape[1]
            )
        elif hasattr(mlp0, "dense_h_to_4h") and hasattr(mlp0, "dense_4h_to_h"):
            self.arch_type = "gelu"
            self.num_experts = 0
            self.top_k = 0
            self.intermediate_size = int(
                getattr(mlp0.dense_4h_to_h, "in_features", None) or dequantize_tensor(mlp0.dense_4h_to_h.weight, module=mlp0.dense_4h_to_h).shape[1]
            )
        else:
            raise ValueError(f"Unsupported MLP module in {self.arch_class}: {type(mlp0).__name__}")

        self.valid_vocab_mask = build_valid_vocab_mask(tokenizer, self.vocab_size)

    def _to_norm_spec(self, mod: nn.Module) -> NormSpec:
        is_zc, kind = detect_zero_centered_rmsnorm(mod)
        eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
        eff_w = effective_norm_gain(mod)
        raw_mean = float(mod.weight.detach().float().mean().item()) if getattr(mod, "weight", None) is not None else 1.0
        bias = mod.bias.detach().float() if (kind == "layernorm" and getattr(mod, "bias", None) is not None) else None
        return NormSpec(
            kind=kind,
            weight=eff_w,
            bias=bias,
            eps=eps,
            is_zero_centered=is_zc,
            raw_weight_mean=raw_mean,
        )

    def get_W_E(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = self._embed.weight.detach()[: self.vocab_size]
        if device is not None:
            w = w.to(device=device)
        return w.to(dtype=dtype)

    def get_W_U(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = self._lm_head.weight.detach()[: self.vocab_size]
        if device is not None:
            w = w.to(device=device)
        return w.to(dtype=dtype)

    def get_lm_head_bias(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
        b = getattr(self._lm_head, "bias", None)
        if b is None:
            return None
        bt = b.detach()[: self.vocab_size]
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
            return {
                "W_gate": dequantize_tensor(mlp.gate_proj.weight, module=mlp.gate_proj, device=device, dtype=dtype),
                "W_up": dequantize_tensor(mlp.up_proj.weight, module=mlp.up_proj, device=device, dtype=dtype),
                "W_down": dequantize_tensor(mlp.down_proj.weight, module=mlp.down_proj, device=device, dtype=dtype),
            }
        if self.arch_type == "gelu":
            out = {
                "W_in": dequantize_tensor(mlp.dense_h_to_4h.weight, module=mlp.dense_h_to_4h, device=device, dtype=dtype),
                "b_in": mlp.dense_h_to_4h.bias.detach().to(device=device or mlp.dense_h_to_4h.bias.device, dtype=dtype),
                "W_out": dequantize_tensor(mlp.dense_4h_to_h.weight, module=mlp.dense_4h_to_h, device=device, dtype=dtype),
                "b_out": mlp.dense_4h_to_h.bias.detach().to(device=device or mlp.dense_4h_to_h.bias.device, dtype=dtype),
            }
            return out
        raise ValueError("Use get_moe_router_weight / iter_expert_weights for MoE")

    def get_moe_router_weight(self, layer_idx: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        gate = self._layers[layer_idx].mlp.gate
        return dequantize_tensor(gate.weight, module=gate, device=device, dtype=dtype)

    def iter_expert_weights(
        self, layer_idx: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield (expert_idx, W_gate [I, d], W_up [I, d], W_down [d, I]) handling unfused & fused formats."""
        experts = self._layers[layer_idx].mlp.experts
        if isinstance(experts, nn.ModuleList):
            for e_idx, exp in enumerate(experts):
                wg = dequantize_tensor(exp.gate_proj.weight, module=exp.gate_proj, device=device, dtype=dtype)
                wu = dequantize_tensor(exp.up_proj.weight, module=exp.up_proj, device=device, dtype=dtype)
                wd = dequantize_tensor(exp.down_proj.weight, module=exp.down_proj, device=device, dtype=dtype)
                yield e_idx, wg, wu, wd
            return

        if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            gu = experts.gate_up_proj.detach()
            dn = experts.down_proj.detach()
            gu_scale = getattr(experts, "gate_up_proj_scale", None)
            dn_scale = getattr(experts, "down_proj_scale", None)
            for e_idx in range(self.num_experts):
                gu_e = gu[e_idx].to(device=device or gu.device, dtype=torch.float32)
                if isinstance(gu_scale, torch.Tensor):
                    s_gu = gu_scale[e_idx] if (gu_scale.ndim == gu.ndim and gu_scale.shape[0] == gu.shape[0]) else gu_scale
                    gu_e = gu_e * s_gu.to(device=gu_e.device, dtype=torch.float32)
                dn_e = dn[e_idx].to(device=device or dn.device, dtype=torch.float32)
                if isinstance(dn_scale, torch.Tensor):
                    s_dn = dn_scale[e_idx] if (dn_scale.ndim == dn.ndim and dn_scale.shape[0] == dn.shape[0]) else dn_scale
                    dn_e = dn_e * s_dn.to(device=dn_e.device, dtype=torch.float32)
                if gu_e.shape[0] == self.hidden_size and gu_e.shape[1] == 2 * self.intermediate_size:
                    gu_e = gu_e.t()
                wg, wu = gu_e.chunk(2, dim=0)
                if dn_e.shape[0] == self.intermediate_size and dn_e.shape[1] == self.hidden_size:
                    dn_e = dn_e.t()
                yield e_idx, wg.to(dtype), wu.to(dtype), dn_e.to(dtype)
            return

        if hasattr(experts, "gate_proj") and hasattr(experts, "up_proj") and hasattr(experts, "down_proj"):
            gp, up, dn = experts.gate_proj.detach(), experts.up_proj.detach(), experts.down_proj.detach()
            for e_idx in range(self.num_experts):
                wg, wu, dn_e = gp[e_idx], up[e_idx], dn[e_idx]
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
                gate = self._layers[l_idx].mlp.gate
                idx_t = torch.tensor(unique_exp, device=gate.weight.device, dtype=torch.long)

                if isinstance(gate, nn.Linear):
                    def make_hook(idx_tensor: torch.Tensor):
                        def fwd_hook(_mod, _inp, output):
                            out = output.clone()
                            out[..., idx_tensor] = -1e4
                            return out
                        return fwd_hook

                    handles.append(gate.register_forward_hook(make_hook(idx_t)))
                else:
                    orig_fwd = gate.forward
                    patched_forwards.append((gate, orig_fwd))

                    def make_patched_fwd(g_mod: nn.Module, orig_f: Any, idx_tensor: torch.Tensor):
                        target_w = g_mod.weight

                        def wrapped_linear(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
                            out = orig_linear(inp, weight, bias)
                            if weight is target_w:
                                out = out.clone()
                                out[..., idx_tensor] = -1e4
                            return out

                        def patched_forward(*args, **kwargs):
                            with patch("torch.nn.functional.linear", side_effect=wrapped_linear):
                                return orig_f(*args, **kwargs)

                        return patched_forward

                    gate.forward = make_patched_fwd(gate, orig_fwd, idx_t)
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
        """Device of embed_tokens (handles device_map='auto' cleanly)."""
        return self._embed.weight.device


def load_adapter(model_id: str, device: str = "cuda", offloaded_moe: bool = False) -> ModelAdapter:
    """Load HF causal LM and wrap in ModelAdapter."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
    if offloaded_moe and torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
    model.eval()
    return ModelAdapter(model_id=model_id, model=model, tokenizer=tokenizer)
