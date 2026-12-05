"""Zero-VRAM packed frozen-base linear + batched LoRA projections for Inkling 2 attention and message gates.

Sibling projections reading the same activation tensor (such as ``o_proj.gate_proj``, ``q_proj.linear``,
``relative_position_bias.linear``, ``sink_proj``, ``k_proj.linear``, ``v_proj.linear`` in attention, or
``forget_gate_proj`` + ``message_gate_proj`` in ``Inkling2LoopMessageGate``) have their frozen base weights packed
in-place into one contiguous buffer (zero extra VRAM, preserving exact ``state_dict`` parameter views). Forward runs
one wide base GEMM, one batched ``lora_A`` GEMM (reusing version-keyed casted/concatenated LoRA weights across looped
passes within a step), and in-place ``addmm_`` ``lora_B`` updates directly into the output slices; backward writes
``dh`` directly into contiguous ``dh_cat`` slices with zero ``torch.cat`` copies and zero ``.mul_(scaling)`` kernels
for exact power-of-2 LoRA scales, accumulates ``dX`` in-place via ``addmm_``, and computes fp32-accumulated LoRA weight
gradients via ``mm_fp32``. Also provides 0-VRAM in-place ``[3, ...]`` frozen weight packing for batched QKV message
gates."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.lowp.sm90_fp8_lora import try_sm90_fp8_packed_frozen_linear_group

_HALF_LORA_DTYPES = (torch.bfloat16, torch.float16)
_FAST_LORA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
    )


def _is_exact_pow2(val: float) -> bool:
    """True when ``val`` is a positive finite exact power of two so multiplying by ``val`` shifts only the float
    exponent with zero mantissa rounding loss."""
    return val > 0.0 and math.isfinite(val) and math.frexp(val)[0] == 0.5


class _PackedBaseCache:
    """Contiguous packed base-weight storage, pointer metadata, and version-keyed casted LoRA weight cache for a
    sibling group of frozen linear projections. Returns ``None`` under ``deepcopy`` so copying a model never duplicates
    packed buffers."""

    __slots__ = (
        "packed_w",
        "base_ids",
        "out_widths",
        "w_ptrs",
        "in_features",
        "dtype",
        "device",
        "lora_cache_key",
        "lora_w_a_cat",
        "lora_b_eff",
        "lora_b_prescaled",
        "lora_ranks",
    )

    def __init__(
        self,
        packed_w: torch.Tensor,
        base_ids: tuple[int, ...],
        out_widths: tuple[int, ...],
        w_ptrs: tuple[int, ...],
        in_features: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.packed_w = packed_w
        self.base_ids = base_ids
        self.out_widths = out_widths
        self.w_ptrs = w_ptrs
        self.in_features = in_features
        self.dtype = dtype
        self.device = device
        self.lora_cache_key: Any = None
        self.lora_w_a_cat: torch.Tensor | None = None
        self.lora_b_eff: tuple[torch.Tensor, ...] = ()
        self.lora_b_prescaled: tuple[bool, ...] = ()
        self.lora_ranks: tuple[int, ...] = ()

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


class _FastGroupPlan:
    """Cached structural validation plan for a fixed ``active_modules`` tuple, avoiding ~180 Python attribute checks
    per call while still validating every mutable weight/hook/adapter invariant in O(N)."""

    __slots__ = (
        "active_ids",
        "pack_ids",
        "in_features",
        "dtype",
        "device",
        "base_layers",
        "lora_modules",
        "lora_slots",
        "lora_adapters",
        "lora_a_layers",
        "lora_b_layers",
        "lora_dropouts",
        "scalings",
    )

    def __init__(
        self,
        active_ids: tuple[int, ...],
        pack_ids: tuple[int, ...],
        in_features: int,
        dtype: torch.dtype,
        device: torch.device,
        base_layers: tuple[nn.Linear, ...],
        lora_modules: tuple[nn.Module, ...],
        lora_slots: tuple[int, ...],
        lora_adapters: tuple[str, ...],
        lora_a_layers: tuple[nn.Linear, ...],
        lora_b_layers: tuple[nn.Linear, ...],
        lora_dropouts: tuple[nn.Module | None, ...],
        scalings: tuple[float, ...],
    ) -> None:
        self.active_ids = active_ids
        self.pack_ids = pack_ids
        self.in_features = in_features
        self.dtype = dtype
        self.device = device
        self.base_layers = base_layers
        self.lora_modules = lora_modules
        self.lora_slots = lora_slots
        self.lora_adapters = lora_adapters
        self.lora_a_layers = lora_a_layers
        self.lora_b_layers = lora_b_layers
        self.lora_dropouts = lora_dropouts
        self.scalings = scalings

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


class _PackedQKVMessageGateWeights:
    """Zero-VRAM in-place ``[3, R, 2H]`` and ``[3, 2H, R]`` contiguous frozen weight storage for ``(q, k, v)`` message
    gates. Returns ``None`` under ``deepcopy``."""

    __slots__ = (
        "down_packed",
        "up_packed",
        "linears",
        "w_ptrs",
        "hidden",
        "rank",
        "down_dtype",
        "up_dtype",
        "device",
    )

    def __init__(
        self,
        down_packed: torch.Tensor,
        up_packed: torch.Tensor,
        linears: tuple[nn.Linear, ...],
        w_ptrs: tuple[int, ...],
        hidden: int,
        rank: int,
        down_dtype: torch.dtype,
        up_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.down_packed = down_packed
        self.up_packed = up_packed
        self.linears = linears
        self.w_ptrs = w_ptrs
        self.hidden = hidden
        self.rank = rank
        self.down_dtype = down_dtype
        self.up_dtype = up_dtype
        self.device = device

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


def _is_plain_frozen_linear(mod: nn.Module, device: torch.device) -> bool:
    if type(mod) is not nn.Linear or "forward" in mod.__dict__ or _has_hooks(mod) or mod.bias is not None:
        return False
    w = mod.weight
    return (
        type(w) is nn.Parameter
        and not w.requires_grad
        and w.ndim == 2
        and not hasattr(w, "to_local")
        and w.device == device
        and w.dtype in _FAST_LORA_DTYPES
    )


def get_or_pack_qkv_message_gate_weights(
    owner: nn.Module,
    gates: tuple[nn.Module, nn.Module, nn.Module],
    hidden: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return 0-VRAM in-place packed ``(down_w [3, R, 2H], up_w [3, 2H, R])`` for ``(q, k, v)`` message gates when
    all 9 projections are plain frozen bias-free ``nn.Linear``s with matching shapes and dtypes; else ``None``."""
    cache: _PackedQKVMessageGateWeights | None = getattr(owner, "_packed_qkv_mg_cache", None)
    if isinstance(cache, _PackedQKVMessageGateWeights) and cache.hidden == hidden and cache.device == device:
        g0, g1, g2 = gates
        linears = (
            g0.down_proj,
            g1.down_proj,
            g2.down_proj,
            g0.forget_gate_proj,
            g0.message_gate_proj,
            g1.forget_gate_proj,
            g1.message_gate_proj,
            g2.forget_gate_proj,
            g2.message_gate_proj,
        )
        valid = True
        for lin, cached_lin, ptr in zip(linears, cache.linears, cache.w_ptrs, strict=True):
            w = getattr(lin, "weight", None)
            if (
                lin is not cached_lin
                or not isinstance(w, torch.Tensor)
                or w.data_ptr() != ptr
                or w.requires_grad
                or w.device != device
                or _has_hooks(lin)
                or "forward" in lin.__dict__
            ):
                valid = False
                break
        if valid:
            return cache.down_packed, cache.up_packed
        owner._packed_qkv_mg_cache = None

    downs = (gates[0].down_proj, gates[1].down_proj, gates[2].down_proj)
    ups = (
        gates[0].forget_gate_proj,
        gates[0].message_gate_proj,
        gates[1].forget_gate_proj,
        gates[1].message_gate_proj,
        gates[2].forget_gate_proj,
        gates[2].message_gate_proj,
    )
    all_linears = (*downs, *ups)
    for lin in all_linears:
        if not _is_plain_frozen_linear(lin, device):
            return None

    down_dtype = downs[0].weight.dtype
    up_dtype = ups[0].weight.dtype
    rank = int(downs[0].weight.shape[0])
    if rank <= 0:
        return None
    for d in downs:
        if d.weight.dtype != down_dtype or d.weight.shape != (rank, 2 * hidden):
            return None
    for u in ups:
        if u.weight.dtype != up_dtype or u.weight.shape != (hidden, rank):
            return None

    with torch.no_grad():
        down_packed = torch.stack([d.weight.detach().contiguous() for d in downs], dim=0)
        up_pairs = [
            torch.cat([ups[2 * i].weight.detach().contiguous(), ups[2 * i + 1].weight.detach().contiguous()], dim=0)
            for i in range(3)
        ]
        up_packed = torch.stack(up_pairs, dim=0)
        del up_pairs

        w_ptrs: list[int] = []
        for i, d in enumerate(downs):
            view = down_packed[i]
            d.weight.data = view
            w_ptrs.append(view.data_ptr())
        for i in range(3):
            f_view = up_packed[i, :hidden]
            m_view = up_packed[i, hidden:]
            ups[2 * i].weight.data = f_view
            ups[2 * i + 1].weight.data = m_view
            w_ptrs.append(f_view.data_ptr())
            w_ptrs.append(m_view.data_ptr())

    owner._packed_qkv_mg_cache = _PackedQKVMessageGateWeights(
        down_packed=down_packed,
        up_packed=up_packed,
        linears=all_linears,
        w_ptrs=tuple(w_ptrs),
        hidden=hidden,
        rank=rank,
        down_dtype=down_dtype,
        up_dtype=up_dtype,
        device=device,
    )
    return down_packed, up_packed


def _extract_frozen_linear_or_lora(
    module: nn.Module,
    x: torch.Tensor,
) -> tuple[nn.Linear, str | None, nn.Linear | None, nn.Linear | None, nn.Module | None, float] | None:
    """Return ``(base_linear, adapter, lora_a_lin, lora_b_lin, dropout, scaling)`` when ``module`` is either a frozen
    bias-free plain ``nn.Linear`` or an eligible unmerged single-adapter LoRA linear whose base weight is frozen; else
    ``None``."""
    if _has_hooks(module) or "forward" in module.__dict__:
        return None
    if type(module) is nn.Linear:
        w = module.weight
        if (
            type(w) is not nn.Parameter
            or module.bias is not None
            or w.requires_grad
            or w.ndim != 2
            or hasattr(w, "to_local")
            or w.device != x.device
            or w.dtype != x.dtype
            or w.shape[1] != x.shape[-1]
        ):
            return None
        return module, None, None, None, None, 0.0

    if getattr(module, "merged", True) or getattr(module, "disable_adapters", True):
        return None
    if getattr(module, "merged_adapters", None) or getattr(module, "fan_in_fan_out", False):
        return None
    active = getattr(module, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    lora_a_map = getattr(module, "lora_A", None)
    lora_b_map = getattr(module, "lora_B", None)
    if lora_a_map is None or lora_b_map is None or adapter not in lora_a_map or adapter not in lora_b_map:
        return None
    if getattr(module, "lora_variant", {}).get(adapter) is not None:
        return None
    if getattr(module, "use_dora", {}).get(adapter, False):
        return None
    lora_mag = getattr(module, "lora_magnitude_vector", None)
    if lora_mag and adapter in lora_mag:
        return None
    get_base = getattr(module, "get_base_layer", None)
    if get_base is None:
        return None
    base_layer = get_base()
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    dropout_map = getattr(module, "lora_dropout", None)
    dropout = dropout_map[adapter] if dropout_map is not None and adapter in dropout_map else None
    scaling = getattr(module, "scaling", {}).get(adapter)
    if (
        type(base_layer) is not nn.Linear
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or "forward" in base_layer.__dict__
        or "forward" in lora_a.__dict__
        or "forward" in lora_b.__dict__
        or base_layer.bias is not None
        or lora_a.bias is not None
        or lora_b.bias is not None
        or _has_hooks(base_layer)
        or _has_hooks(lora_a)
        or _has_hooks(lora_b)
        or not isinstance(scaling, (int, float))
    ):
        return None
    if dropout is not None:
        if _has_hooks(dropout) or "forward" in dropout.__dict__:
            return None
        if not (isinstance(dropout, nn.Identity) or (isinstance(dropout, nn.Dropout) and dropout.p == 0.0)):
            return None

    base_w = base_layer.weight
    lora_a_w = lora_a.weight
    lora_b_w = lora_b.weight
    if (
        type(base_w) is not nn.Parameter
        or base_w.requires_grad
        or base_w.ndim != 2
        or hasattr(base_w, "to_local")
        or hasattr(lora_a_w, "to_local")
        or hasattr(lora_b_w, "to_local")
    ):
        return None
    if base_w.device != x.device or lora_a_w.device != x.device or lora_b_w.device != x.device:
        return None
    if base_w.dtype != x.dtype or base_w.shape[1] != x.shape[-1] or lora_a_w.shape[1] != x.shape[-1]:
        return None
    if lora_a_w.dtype != lora_b_w.dtype or lora_b_w.shape != (base_w.shape[0], lora_a_w.shape[0]):
        return None
    if lora_a_w.dtype != x.dtype and not (
        x.is_cuda
        and x.dtype in _HALF_LORA_DTYPES
        and lora_a_w.dtype == torch.float32
        and getattr(module, "cast_input_dtype_enabled", True)
    ):
        return None
    return base_layer, adapter, lora_a, lora_b, dropout, float(scaling)


def _get_or_pack_frozen_bases(
    owner: nn.Module,
    cache_attr: str,
    pack_bases: tuple[nn.Linear, ...],
    n_used: int,
    x: torch.Tensor,
) -> tuple[_PackedBaseCache, torch.Tensor, tuple[int, ...]] | None:
    """Return ``(cache, packed_w_prefix, out_widths_prefix)`` for the first ``n_used`` frozen base layers, packing all
    ``pack_bases`` in-place with zero extra VRAM on the first call or after weight replacement."""
    in_features = x.shape[-1]
    dtype = x.dtype
    device = x.device

    cache: _PackedBaseCache | None = getattr(owner, cache_attr, None)
    if (
        isinstance(cache, _PackedBaseCache)
        and len(cache.base_ids) >= n_used
        and cache.in_features == in_features
        and cache.dtype == dtype
        and cache.device == device
    ):
        valid = True
        for i in range(n_used):
            base = pack_bases[i]
            w = base.weight
            if (
                id(base) != cache.base_ids[i]
                or w.data_ptr() != cache.w_ptrs[i]
                or w.shape != (cache.out_widths[i], in_features)
                or w.dtype != dtype
                or w.device != device
                or not w.is_contiguous()
                or w.requires_grad
            ):
                valid = False
                break
        if valid:
            widths = cache.out_widths[:n_used]
            prefix_end = sum(widths)
            return cache, cache.packed_w[:prefix_end], widths
        setattr(owner, cache_attr, None)

    # Pack all eligible base weights contiguously and repoint each Parameter.data to its slice (zero extra VRAM).
    with torch.no_grad():
        raw_weights = [b.weight.detach() for b in pack_bases]
        out_widths = tuple(int(w.shape[0]) for w in raw_weights)
        packed_w = torch.cat([w.contiguous() for w in raw_weights], dim=0)
        offset = 0
        w_ptrs: list[int] = []
        for b_layer, width in zip(pack_bases, out_widths, strict=True):
            view = packed_w[offset : offset + width]
            b_layer.weight.data = view
            w_ptrs.append(view.data_ptr())
            offset += width
        del raw_weights

    new_cache = _PackedBaseCache(
        packed_w=packed_w,
        base_ids=tuple(id(b) for b in pack_bases),
        out_widths=out_widths,
        w_ptrs=tuple(w_ptrs),
        in_features=in_features,
        dtype=dtype,
        device=device,
    )
    setattr(owner, cache_attr, new_cache)
    used_widths = out_widths[:n_used]
    return new_cache, packed_w[: sum(used_widths)], used_widths


def _get_cached_lora_compute_weights(
    cache: _PackedBaseCache,
    compute_dtype: torch.dtype,
    lora_slots: tuple[int, ...],
    scalings: tuple[float, ...],
    a_weights: tuple[torch.Tensor, ...],
    b_weights: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[bool, ...], tuple[int, ...]]:
    """Return detached compute-dtype ``(w_a_cat, b_eff, b_prescaled, ranks)`` cached on ``cache`` and keyed on every
    LoRA parameter's ``(data_ptr, _version)`` so looped passes within a step skip repeated fp32->bf16 casts and
    ``torch.cat`` launches while optimizer steps invalidate immediately. Power-of-2 scalings are folded into
    ``b_eff`` with zero mantissa rounding loss to eliminate backward ``.mul_(scaling)`` launches."""
    key = (
        compute_dtype,
        lora_slots,
        scalings,
        tuple((w.data_ptr(), w._version) for w in a_weights),
        tuple((w.data_ptr(), w._version) for w in b_weights),
    )
    if cache.lora_cache_key == key and cache.lora_w_a_cat is not None:
        return cache.lora_w_a_cat, cache.lora_b_eff, cache.lora_b_prescaled, cache.lora_ranks

    with torch.no_grad():
        a_compute = [w.detach() if w.dtype == compute_dtype else w.detach().to(compute_dtype) for w in a_weights]
        ranks = tuple(int(w.shape[0]) for w in a_compute)
        w_a_cat = torch.cat(a_compute, dim=0)
        b_eff_list: list[torch.Tensor] = []
        b_prescaled_list: list[bool] = []
        for w, sc in zip(b_weights, scalings, strict=True):
            w_det = w.detach()
            if _is_exact_pow2(sc):
                if sc == 1.0:
                    b_eff = w_det if w_det.dtype == compute_dtype else w_det.to(compute_dtype)
                else:
                    # Exact power-of-2 scaling shifts only the float exponent (0 ULP loss in bf16/fp16/fp32).
                    b_eff = (w_det if w_det.dtype == compute_dtype else w_det.to(compute_dtype)) * sc
                b_eff_list.append(b_eff)
                b_prescaled_list.append(True)
            else:
                b_eff_list.append(w_det if w_det.dtype == compute_dtype else w_det.to(compute_dtype))
                b_prescaled_list.append(False)

    b_eff_t = tuple(b_eff_list)
    b_prescaled_t = tuple(b_prescaled_list)
    cache.lora_cache_key = key
    cache.lora_w_a_cat = w_a_cat
    cache.lora_b_eff = b_eff_t
    cache.lora_b_prescaled = b_prescaled_t
    cache.lora_ranks = ranks
    return w_a_cat, b_eff_t, b_prescaled_t, ranks


class _FusedPackedFrozenLinearGroup(torch.autograd.Function):
    """Runs one fat frozen-base GEMM + one batched ``lora_A`` GEMM + in-place ``addmm_`` ``lora_B`` additions into
    the packed output slices, and computes ``dX`` in-place with zero ``torch.cat`` on ``dh`` and zero elementwise add
    kernels."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        out_widths: tuple[int, ...],
        lora_slots: tuple[int, ...],
        scalings: tuple[float, ...],
        cached_lora: tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[bool, ...], tuple[int, ...]] | None,
        *lora_ab_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        x_shape = x.shape
        in_features = x_shape[-1]
        x_2d = x.reshape(-1, in_features)
        compute_dtype = x_2d.dtype

        out_2d = torch.mm(x_2d, packed_w.t())
        n_lora = len(lora_slots)

        offsets: list[int] = []
        acc = 0
        for w in out_widths:
            offsets.append(acc)
            acc += w
        offsets_t = tuple(offsets)

        if n_lora > 0:
            a_weights = lora_ab_weights[:n_lora]
            b_weights = lora_ab_weights[n_lora:]
            if cached_lora is not None:
                w_a_cat, b_eff, b_prescaled, ranks = cached_lora
            else:
                a_compute = [w if w.dtype == compute_dtype else w.to(compute_dtype) for w in a_weights]
                b_eff = tuple(w if w.dtype == compute_dtype else w.to(compute_dtype) for w in b_weights)
                b_prescaled = (False,) * n_lora
                ranks = tuple(int(w.shape[0]) for w in a_compute)
                w_a_cat = torch.cat(a_compute, dim=0)
            h_cat = torch.mm(x_2d, w_a_cat.t())

            r_off = 0
            for idx in range(n_lora):
                rank = ranks[idx]
                slot = lora_slots[idx]
                col0 = offsets_t[slot]
                col1 = col0 + out_widths[slot]
                if b_prescaled[idx]:
                    out_2d[:, col0:col1].addmm_(h_cat[:, r_off : r_off + rank], b_eff[idx].t())
                else:
                    out_2d[:, col0:col1].addmm_(h_cat[:, r_off : r_off + rank], b_eff[idx].t(), alpha=scalings[idx])
                r_off += rank

            need_x = any(w.requires_grad for w in a_weights)
            ctx.save_for_backward(x_2d if need_x else None, packed_w, w_a_cat, h_cat, *b_eff)
            ctx.ranks = ranks
            ctx.b_prescaled = b_prescaled
            ctx.a_dtypes = tuple(w.dtype for w in a_weights)
            ctx.b_dtypes = tuple(w.dtype for w in b_weights)
        else:
            ctx.save_for_backward(None, packed_w, None, None)
            ctx.ranks = ()
            ctx.b_prescaled = ()
            ctx.a_dtypes = ()
            ctx.b_dtypes = ()

        ctx.x_shape = x_shape
        ctx.out_widths = out_widths
        ctx.offsets = offsets_t
        ctx.lora_slots = lora_slots
        ctx.scalings = scalings
        return out_2d.view(*x_shape[:-1], out_2d.shape[-1]).split(out_widths, dim=-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: torch.Tensor):
        n_lora = len(ctx.lora_slots)
        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[6 : 6 + n_lora]
        needs_b = ctx.needs_input_grad[6 + n_lora : 6 + 2 * n_lora]
        if not needs_x and not any(needs_a) and not any(needs_b):
            return (None,) * (6 + 2 * n_lora)

        saved = ctx.saved_tensors
        x_2d, packed_w, w_a_cat, h_cat = saved[:4]
        b_eff = saved[4:]
        compute_dtype = packed_w.dtype
        in_features = ctx.x_shape[-1]
        n_rows = math.prod(ctx.x_shape[:-1])
        out_widths = ctx.out_widths
        offsets = ctx.offsets

        g_2d: list[torch.Tensor | None] = []
        for g, width in zip(grad_outs, out_widths, strict=True):
            if g is None:
                g_2d.append(None)
            else:
                g_flat = g.reshape(n_rows, width)
                if g_flat.dtype != compute_dtype:
                    g_flat = g_flat.to(compute_dtype)
                g_2d.append(g_flat)

        dx_2d: torch.Tensor | None = None
        if needs_x:
            # Wide branches (width >= in_features) run directly via mm/addmm_ with zero cat copy; maximal contiguous
            # runs of >= 2 narrow branches (width < in_features) concat into one slice GEMM against packed_w.
            run_indices: list[int] = []

            def _flush_run(indices: list[int]) -> None:
                nonlocal dx_2d
                if not indices:
                    return
                if len(indices) == 1:
                    i0 = indices[0]
                    w_slice = packed_w[offsets[i0] : offsets[i0] + out_widths[i0]]
                    g_slice = g_2d[i0]
                    assert g_slice is not None
                else:
                    start = offsets[indices[0]]
                    last = indices[-1]
                    end = offsets[last] + out_widths[last]
                    w_slice = packed_w[start:end]
                    g_slice = torch.cat([g_2d[j] for j in indices], dim=-1)  # type: ignore[misc]
                if dx_2d is None:
                    dx_2d = torch.mm(g_slice, w_slice)
                else:
                    dx_2d.addmm_(g_slice, w_slice)

            for i, width in enumerate(out_widths):
                g_i = g_2d[i]
                if g_i is None:
                    _flush_run(run_indices)
                    run_indices = []
                    continue
                if width >= in_features:
                    _flush_run(run_indices)
                    run_indices = []
                    w_slice = packed_w[offsets[i] : offsets[i] + width]
                    if dx_2d is None:
                        dx_2d = torch.mm(g_i, w_slice)
                    else:
                        dx_2d.addmm_(g_i, w_slice)
                else:
                    if run_indices and offsets[run_indices[-1]] + out_widths[run_indices[-1]] != offsets[i]:
                        _flush_run(run_indices)
                        run_indices = []
                    run_indices.append(i)
            _flush_run(run_indices)

        d_a_out: list[torch.Tensor | None] = [None] * n_lora
        d_b_out: list[torch.Tensor | None] = [None] * n_lora

        if n_lora > 0:
            ranks = ctx.ranks
            scalings = ctx.scalings
            b_prescaled = ctx.b_prescaled
            a_dtypes = ctx.a_dtypes
            b_dtypes = ctx.b_dtypes

            need_any_dh = needs_x or any(needs_a)
            if need_any_dh:
                active_dh = [
                    (g_2d[ctx.lora_slots[idx]] is not None and (needs_x or needs_a[idx])) for idx in range(n_lora)
                ]
                if any(active_dh):
                    total_rank = sum(ranks)
                    dh_cat = (
                        torch.empty((n_rows, total_rank), device=packed_w.device, dtype=compute_dtype)
                        if all(active_dh)
                        else torch.zeros((n_rows, total_rank), device=packed_w.device, dtype=compute_dtype)
                    )
                    r_off = 0
                    all_unscaled_same = not any(b_prescaled) and len(set(scalings)) == 1
                    for idx in range(n_lora):
                        rank = ranks[idx]
                        if active_dh[idx]:
                            g_slot = g_2d[ctx.lora_slots[idx]]
                            assert g_slot is not None
                            dh_slice = dh_cat[:, r_off : r_off + rank]
                            torch.mm(g_slot, b_eff[idx], out=dh_slice)
                            if not b_prescaled[idx] and not all_unscaled_same:
                                dh_slice.mul_(scalings[idx])
                        r_off += rank
                    if all_unscaled_same and scalings[0] != 1.0:
                        dh_cat.mul_(scalings[0])

                    if needs_x:
                        if dx_2d is None:
                            dx_2d = torch.mm(dh_cat, w_a_cat)
                        else:
                            dx_2d.addmm_(dh_cat, w_a_cat)
                    if any(needs_a):
                        wants_fp32_a = compute_dtype in _HALF_LORA_DTYPES and any(
                            need and dt == torch.float32 for need, dt in zip(needs_a, a_dtypes, strict=True)
                        )
                        dw_a_cat = mm_fp32(dh_cat.t(), x_2d) if wants_fp32_a else torch.mm(dh_cat.t(), x_2d)
                        for idx, (need, dw_a, dt) in enumerate(
                            zip(needs_a, dw_a_cat.split(ranks, dim=0), a_dtypes, strict=True)
                        ):
                            if need and active_dh[idx]:
                                d_a_out[idx] = dw_a if dw_a.dtype == dt else dw_a.to(dt)

            if any(needs_b):
                r_off = 0
                for idx in range(n_lora):
                    rank = ranks[idx]
                    if needs_b[idx]:
                        slot = ctx.lora_slots[idx]
                        g_slot = g_2d[slot]
                        if g_slot is not None:
                            h_l = h_cat[:, r_off : r_off + rank]
                            dt = b_dtypes[idx]
                            if dt == torch.float32 and compute_dtype in _HALF_LORA_DTYPES:
                                d_b = mm_fp32(g_slot.t(), h_l)
                                if scalings[idx] != 1.0:
                                    d_b.mul_(scalings[idx])
                            else:
                                d_b = torch.mm(g_slot.t(), h_l)
                                if scalings[idx] != 1.0:
                                    d_b.mul_(scalings[idx])
                                if d_b.dtype != dt:
                                    d_b = d_b.to(dt)
                            d_b_out[idx] = d_b
                    r_off += rank

        dx = dx_2d.view(ctx.x_shape) if dx_2d is not None else None
        return (dx, None, None, None, None, None, *d_a_out, *d_b_out)


def _validate_fast_group_plan(
    plan: _FastGroupPlan,
    active_ids: tuple[int, ...],
    pack_ids: tuple[int, ...],
    x: torch.Tensor,
    cache: _PackedBaseCache,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None:
    """Fast O(N) validation of a cached group plan; returns ``(a_weights, b_weights)`` or ``None`` to re-extract."""
    n_used = len(active_ids)
    if (
        plan.active_ids != active_ids
        or plan.pack_ids != pack_ids
        or plan.in_features != x.shape[-1]
        or plan.dtype != x.dtype
        or plan.device != x.device
        or len(cache.base_ids) < n_used
        or cache.in_features != x.shape[-1]
        or cache.dtype != x.dtype
        or cache.device != x.device
    ):
        return None
    for i in range(n_used):
        base = plan.base_layers[i]
        w = base.weight
        if (
            id(base) != cache.base_ids[i]
            or w.data_ptr() != cache.w_ptrs[i]
            or base.bias is not None
            or w.requires_grad
            or w.dtype != x.dtype
            or w.device != x.device
            or _has_hooks(base)
            or "forward" in base.__dict__
        ):
            return None
    a_weights: list[torch.Tensor] = []
    b_weights: list[torch.Tensor] = []
    for mod, slot, adapter, la, lb, drop, sc in zip(
        plan.lora_modules,
        plan.lora_slots,
        plan.lora_adapters,
        plan.lora_a_layers,
        plan.lora_b_layers,
        plan.lora_dropouts,
        plan.scalings,
        strict=True,
    ):
        if (
            getattr(mod, "merged", True)
            or getattr(mod, "disable_adapters", True)
            or getattr(mod, "merged_adapters", None)
            or _has_hooks(mod)
            or "forward" in mod.__dict__
        ):
            return None
        active = getattr(mod, "active_adapters", None)
        if not active or len(active) != 1 or active[0] != adapter:
            return None
        lora_a_map = getattr(mod.lora_A, "_modules", mod.lora_A)
        lora_b_map = getattr(mod.lora_B, "_modules", mod.lora_B)
        lora_drop = getattr(mod, "lora_dropout", None)
        drop_map = getattr(lora_drop, "_modules", lora_drop) if lora_drop is not None else None
        if (
            mod.scaling.get(adapter) != sc
            or lora_a_map.get(adapter) is not la
            or lora_b_map.get(adapter) is not lb
            or (drop_map.get(adapter) if drop_map is not None else None) is not drop
        ):
            return None
        if (
            la.bias is not None
            or lb.bias is not None
            or _has_hooks(la)
            or _has_hooks(lb)
            or (drop is not None and (_has_hooks(drop) or getattr(drop, "p", 0.0) != 0.0))
        ):
            return None
        aw = la.weight
        bw = lb.weight
        if (
            aw.device != x.device
            or bw.device != x.device
            or aw.dtype != bw.dtype
            or aw.shape[1] != x.shape[-1]
            or bw.shape != (cache.out_widths[slot], aw.shape[0])
            or (aw.dtype != x.dtype and not (x.is_cuda and x.dtype in _HALF_LORA_DTYPES and aw.dtype == torch.float32))
        ):
            return None
        a_weights.append(aw)
        b_weights.append(bw)
    return tuple(a_weights), tuple(b_weights)


def _dispatch_packed_frozen_group(
    owner: nn.Module,
    x: torch.Tensor,
    packed_w: torch.Tensor,
    out_widths: tuple[int, ...],
    lora_slots: tuple[int, ...],
    scalings: tuple[float, ...],
    cached_lora: tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[bool, ...], tuple[int, ...]] | None,
    a_weights: tuple[torch.Tensor, ...],
    b_weights: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    fp8_out = try_sm90_fp8_packed_frozen_linear_group(
        owner,
        x,
        packed_w,
        out_widths,
        lora_slots,
        scalings,
        cached_lora,
        *a_weights,
        *b_weights,
        layer_idx=getattr(owner, "_halo_layer_idx", None),
        num_layers=getattr(owner, "_halo_num_layers", None),
    )
    if fp8_out is not None:
        return fp8_out
    return _FusedPackedFrozenLinearGroup.apply(
        x,
        packed_w,
        out_widths,
        lora_slots,
        scalings,
        cached_lora,
        *a_weights,
        *b_weights,
    )


def try_fused_packed_frozen_linear(
    owner: nn.Module,
    cache_attr: str,
    x: torch.Tensor,
    active_modules: tuple[nn.Module, ...],
    *,
    pack_modules: tuple[nn.Module, ...] | None = None,
) -> tuple[torch.Tensor, ...] | None:
    """Run ``active_modules`` sharing input ``x`` via a single 0-VRAM packed frozen-base GEMM + batched LoRA when
    eligible; returns ``None`` if any module requires fallback (trainable base, hooks, DTensor, autocast, bias,
    dropout > 0, or mismatched dtype/device).

    When ``pack_modules`` is supplied as a superset starting with ``active_modules`` (e.g. all 6 sliding-attention
    projections while a looped pass only needs the first 4), all eligible bases in ``pack_modules`` are packed once
    into a single contiguous buffer so both 6-way and 4-way calls share one allocation with zero extra VRAM."""
    if len(active_modules) < 2 or x.numel() == 0 or x.ndim < 2 or x.is_meta or x.dtype not in _FAST_LORA_DTYPES:
        return None
    if hasattr(x, "to_local"):
        return None
    if x.device.type in ("cuda", "cpu") and torch.is_autocast_enabled(x.device.type):
        return None

    n_used = len(active_modules)
    active_ids = tuple(id(m) for m in active_modules)
    pack_ids = active_ids if pack_modules is None else tuple(id(m) for m in pack_modules)
    plan_attr = f"{cache_attr}_plan_{n_used}"
    cache: _PackedBaseCache | None = getattr(owner, cache_attr, None)
    plan: _FastGroupPlan | None = getattr(owner, plan_attr, None)

    if isinstance(cache, _PackedBaseCache) and isinstance(plan, _FastGroupPlan):
        fast_ab = _validate_fast_group_plan(plan, active_ids, pack_ids, x, cache)
        if fast_ab is not None:
            a_weights, b_weights = fast_ab
            widths = cache.out_widths[:n_used]
            packed_w = cache.packed_w[: sum(widths)]
            capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
            cached_lora = (
                _get_cached_lora_compute_weights(cache, x.dtype, plan.lora_slots, plan.scalings, a_weights, b_weights)
                if (plan.lora_slots and not capturing)
                else None
            )
            return _dispatch_packed_frozen_group(
                owner,
                x,
                packed_w,
                widths,
                plan.lora_slots,
                plan.scalings,
                cached_lora,
                a_weights,
                b_weights,
            )
        setattr(owner, plan_attr, None)

    active_specs = []
    for mod in active_modules:
        spec = _extract_frozen_linear_or_lora(mod, x)
        if spec is None:
            return None
        active_specs.append(spec)

    pack_bases_list = [spec[0] for spec in active_specs]
    if pack_modules is not None and len(pack_modules) > n_used:
        tail_bases: list[nn.Linear] = []
        tail_ok = True
        for mod in pack_modules[n_used:]:
            spec = _extract_frozen_linear_or_lora(mod, x)
            if spec is None:
                tail_ok = False
                break
            tail_bases.append(spec[0])
        if tail_ok:
            pack_bases_list.extend(tail_bases)

    packed = _get_or_pack_frozen_bases(owner, cache_attr, tuple(pack_bases_list), n_used, x)
    if packed is None:
        return None
    cache_obj, packed_w, out_widths = packed

    lora_modules: list[nn.Module] = []
    lora_slots: list[int] = []
    lora_adapters: list[str] = []
    lora_a_layers: list[nn.Linear] = []
    lora_b_layers: list[nn.Linear] = []
    lora_dropouts: list[nn.Module | None] = []
    scalings: list[float] = []
    a_weights_list: list[torch.Tensor] = []
    b_weights_list: list[torch.Tensor] = []
    for slot, (mod, (_, adapter, la, lb, drop, scaling)) in enumerate(zip(active_modules, active_specs, strict=True)):
        if adapter is not None and la is not None and lb is not None:
            lora_modules.append(mod)
            lora_slots.append(slot)
            lora_adapters.append(adapter)
            lora_a_layers.append(la)
            lora_b_layers.append(lb)
            lora_dropouts.append(drop)
            scalings.append(scaling)
            a_weights_list.append(la.weight)
            b_weights_list.append(lb.weight)

    lora_slots_t = tuple(lora_slots)
    scalings_t = tuple(scalings)
    a_weights_t = tuple(a_weights_list)
    b_weights_t = tuple(b_weights_list)

    new_plan = _FastGroupPlan(
        active_ids=active_ids,
        pack_ids=pack_ids,
        in_features=x.shape[-1],
        dtype=x.dtype,
        device=x.device,
        base_layers=tuple(spec[0] for spec in active_specs),
        lora_modules=tuple(lora_modules),
        lora_slots=lora_slots_t,
        lora_adapters=tuple(lora_adapters),
        lora_a_layers=tuple(lora_a_layers),
        lora_b_layers=tuple(lora_b_layers),
        lora_dropouts=tuple(lora_dropouts),
        scalings=scalings_t,
    )
    setattr(owner, plan_attr, new_plan)

    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    cached_lora = (
        _get_cached_lora_compute_weights(cache_obj, x.dtype, lora_slots_t, scalings_t, a_weights_t, b_weights_t)
        if (lora_slots_t and not capturing)
        else None
    )
    return _dispatch_packed_frozen_group(
        owner,
        x,
        packed_w,
        out_widths,
        lora_slots_t,
        scalings_t,
        cached_lora,
        a_weights_t,
        b_weights_t,
    )
