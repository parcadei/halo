"""Zero-VRAM packed frozen-base linear + batched LoRA projections for Inkling 2 attention and message gates.

Sibling projections reading the same activation tensor (such as ``o_proj.gate_proj``, ``q_proj.linear``,
``relative_position_bias.linear``, ``sink_proj``, ``k_proj.linear``, ``v_proj.linear`` in attention, or
``forget_gate_proj`` + ``message_gate_proj`` in ``Inkling2LoopMessageGate``) have their frozen base weights packed
in-place into one contiguous buffer (zero extra VRAM, preserving exact ``state_dict`` parameter views). Forward runs
one wide base GEMM, one batched ``lora_A`` GEMM, and in-place ``addmm_`` ``lora_B`` updates directly into the output
slices; backward accumulates ``dX`` in-place via ``addmm_`` (grouping contiguous small-width branches while avoiding
wasteful ``torch.cat`` copies on wide branches) and computes fp32-accumulated LoRA weight gradients via ``mm_fp32``."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32

_HALF_LORA_DTYPES = (torch.bfloat16, torch.float16)
_FAST_LORA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
    )


class _PackedBaseCache:
    """Contiguous packed base-weight storage and pointer metadata for a sibling group of frozen linear projections.
    Returns ``None`` under ``deepcopy`` so copying a model never duplicates packed buffers."""

    __slots__ = ("packed_w", "base_ids", "out_widths", "w_ptrs", "in_features", "dtype", "device")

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

    def __deepcopy__(self, memo: dict[int, Any]) -> None:
        return None


def _extract_frozen_linear_or_lora(
    module: nn.Module,
    x: torch.Tensor,
) -> tuple[nn.Linear, torch.Tensor | None, torch.Tensor | None, float] | None:
    """Return ``(base_linear, lora_a_w, lora_b_w, scaling)`` when ``module`` is either a frozen bias-free plain
    ``nn.Linear`` or an eligible unmerged single-adapter LoRA linear whose base weight is frozen; else ``None``."""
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
        return module, None, None, 0.0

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
    return base_layer, lora_a_w, lora_b_w, float(scaling)


def _get_or_pack_frozen_bases(
    owner: nn.Module,
    cache_attr: str,
    pack_bases: tuple[nn.Linear, ...],
    n_used: int,
    x: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, ...]] | None:
    """Return ``(packed_w_prefix, out_widths_prefix)`` for the first ``n_used`` frozen base layers, packing all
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
            return cache.packed_w[:prefix_end], widths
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
    return packed_w[: sum(used_widths)], used_widths


class _FusedPackedFrozenLinearGroup(torch.autograd.Function):
    """Runs one fat frozen-base GEMM + one batched ``lora_A`` GEMM + in-place ``addmm_`` ``lora_B`` additions into
    the packed output slices, and computes ``dX`` in-place with zero elementwise add kernels."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_w: torch.Tensor,
        out_widths: tuple[int, ...],
        lora_slots: tuple[int, ...],
        scalings: tuple[float, ...],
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
            a_compute = [w if w.dtype == compute_dtype else w.to(compute_dtype) for w in a_weights]
            b_compute = [w if w.dtype == compute_dtype else w.to(compute_dtype) for w in b_weights]
            ranks = tuple(int(w.shape[0]) for w in a_compute)
            w_a_cat = torch.cat(a_compute, dim=0)
            h_cat = torch.mm(x_2d, w_a_cat.t())

            r_off = 0
            for idx in range(n_lora):
                rank = ranks[idx]
                slot = lora_slots[idx]
                col0 = offsets_t[slot]
                col1 = col0 + out_widths[slot]
                out_2d[:, col0:col1].addmm_(h_cat[:, r_off : r_off + rank], b_compute[idx].t(), alpha=scalings[idx])
                r_off += rank

            need_x = any(w.requires_grad for w in a_weights)
            ctx.save_for_backward(x_2d if need_x else None, packed_w, w_a_cat, h_cat, *b_compute)
            ctx.ranks = ranks
            ctx.a_dtypes = tuple(w.dtype for w in a_weights)
            ctx.b_dtypes = tuple(w.dtype for w in b_weights)
        else:
            ctx.save_for_backward(None, packed_w, None, None)
            ctx.ranks = ()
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
        needs_a = ctx.needs_input_grad[5 : 5 + n_lora]
        needs_b = ctx.needs_input_grad[5 + n_lora : 5 + 2 * n_lora]
        if not needs_x and not any(needs_a) and not any(needs_b):
            return (None,) * (5 + 2 * n_lora)

        saved = ctx.saved_tensors
        x_2d, packed_w, w_a_cat, h_cat = saved[:4]
        b_compute = saved[4:]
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
            a_dtypes = ctx.a_dtypes
            b_dtypes = ctx.b_dtypes

            need_any_dh = needs_x or any(needs_a)
            dh_parts: list[torch.Tensor | None] = [None] * n_lora
            has_any_dh = False
            if need_any_dh:
                for idx in range(n_lora):
                    slot = ctx.lora_slots[idx]
                    g_slot = g_2d[slot]
                    if g_slot is not None and (needs_x or needs_a[idx]):
                        dh_parts[idx] = torch.mm(g_slot, b_compute[idx]).mul_(scalings[idx])
                        has_any_dh = True

            if has_any_dh:
                if all(part is not None for part in dh_parts):
                    dh_cat = torch.cat(dh_parts, dim=-1)  # type: ignore[arg-type]
                else:
                    dh_cat = torch.cat(
                        [
                            part if part is not None else packed_w.new_zeros((n_rows, rank))
                            for part, rank in zip(dh_parts, ranks, strict=True)
                        ],
                        dim=-1,
                    )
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
                        if need and dh_parts[idx] is not None:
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
                                d_b = mm_fp32(g_slot.t(), h_l).mul_(scalings[idx])
                            else:
                                d_b = torch.mm(g_slot.t(), h_l).mul_(scalings[idx])
                                if d_b.dtype != dt:
                                    d_b = d_b.to(dt)
                            d_b_out[idx] = d_b
                    r_off += rank

        dx = dx_2d.view(ctx.x_shape) if dx_2d is not None else None
        return (dx, None, None, None, None, *d_a_out, *d_b_out)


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

    active_specs: list[tuple[nn.Linear, torch.Tensor | None, torch.Tensor | None, float]] = []
    for mod in active_modules:
        spec = _extract_frozen_linear_or_lora(mod, x)
        if spec is None:
            return None
        active_specs.append(spec)

    n_used = len(active_modules)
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
    packed_w, out_widths = packed

    lora_slots: list[int] = []
    scalings: list[float] = []
    a_weights: list[torch.Tensor] = []
    b_weights: list[torch.Tensor] = []
    for slot, (_, a_w, b_w, scaling) in enumerate(active_specs):
        if a_w is not None and b_w is not None:
            lora_slots.append(slot)
            scalings.append(scaling)
            a_weights.append(a_w)
            b_weights.append(b_w)

    return _FusedPackedFrozenLinearGroup.apply(
        x,
        packed_w,
        out_widths,
        tuple(lora_slots),
        tuple(scalings),
        *a_weights,
        *b_weights,
    )
