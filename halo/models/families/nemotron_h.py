"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import contextlib
import functools
import logging
import sys
import threading
from types import ModuleType
from typing import Any, NamedTuple

import peft.tuners.lora.layer as peft_lora_layer
import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.activations import ReLUSquaredActivation

from halo.env import env_flag
from halo.kernels.compacted_ce import FUSED_CE_DTYPES, warm_compacted_ce_kernels
from halo.kernels.fused_grad_norm import fused_grad_norm_enabled, fused_grad_norm_sq, warm_fused_grad_norm_kernels
from halo.kernels.fused_lora_linear import fused_lora_linear, fused_lora_linear_supported
from halo.kernels.fused_relu2 import FusedReLUSquaredActivation, warm_fused_relu2_kernels
from halo.kernels.mamba2_ssd import (
    mamba2_ssd,
    mamba2_ssd_enabled,
    mamba2_ssd_packed_xbc,
    mamba2_ssd_packed_xbc_supported,
    mamba2_ssd_supported,
    mamba2_ssd_triton_available,
    warm_mamba2_ssd_kernels,
)
from halo.kernels.nemotron_gated_norm import (
    nemotron_gated_rms_norm,
    nemotron_gated_rms_norm_supported,
    warm_nemotron_gated_rms_norm_kernels,
)
from halo.kernels.nemotron_sonic_moe import (
    _SPLIT_SANDWICH_MIN_TOKENS,
    SONIC_MOE_DTYPES,
    _wait_pipelined_expert_params,
    flush_deferred_nemotron_dw1,
    nemotron_sonic_moe_enabled,
    nemotron_sonic_moe_grouped,
    nemotron_split_sandwich_moe_forward,
    split_sandwich_enabled,
    warm_nemotron_sonic_moe_kernels,
)
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass, patch_layer_forward
from halo.models.introspection.config_access import config_model_types
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.nemotron_cuda_graphs import active_mamba_graph_runner, get_mamba_graph_runner
from halo.models.nemotron_ep_sync import flush_all_coalesced_dp_allreduce, install_coalesced_dp_allreduce
from halo.models.row_documents import row_documents
from halo.models.tape_sac import (
    TIER_0,
    TIER_1,
    TIER_F,
    TIER_OFFLOAD,
    TapeSACController,
    register_tape_sac_replay,
    replay_rms_norm,
    tape_sac_tier1_region,
)
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# Dedicated per-device side stream for deadlock-free shared-expert + DeepEP dual-stream overlap.
_shared_overlap_streams: dict[int, torch.cuda.Stream] = {}
_FUSED_GRAD_NORM_ATTR = "_halo_nemotron_fused_grad_norm"
_DEFER_EXPERT_DIV_ATTR = "_halo_nemotron_defer_expert_div"
_grad_norm_tls = threading.local()


def _defer_expert_divide_enabled() -> bool:
    """Opt-out switch for folding power-of-two single-group EP expert grad division into AdamWBF16."""
    return env_flag("HALO_DEFER_EXPERT_DIVIDE", True)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Runs the BF16 Triton SSD kernel directly on CUDA when supported (zero D2H syncs); otherwise runs the fp32
    grouped scan with autocast off so state contractions stay in fp32."""
    if mamba2_ssd_supported(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=D,
        dt_bias=dt_bias,
        seq_idx=seq_idx,
        initial_states=initial_states,
        return_final_states=return_final_states,
    ):
        return mamba2_ssd(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            seq_idx=seq_idx,
            initial_states=initial_states,
            return_final_states=return_final_states,
        )
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_LORA_ADAPTER_DTYPES = (torch.bfloat16, torch.float32)
_LORA_FAST_CACHE_ATTR = "_halo_lora_fast_cache"


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _resolve_fused_lora_layer(
    layer: peft_lora_layer.Linear, x: torch.Tensor, args: tuple, kwargs: dict
) -> tuple[nn.Linear, nn.Linear, nn.Linear, float, float, bool] | None:
    """Return ``(base, lora_a, lora_b, scaling, dropout_p, dropout_training)`` when ``layer`` satisfies the zero-cast
    BF16 LoRA contract (frozen base, single unmerged vanilla adapter, plain tensors, no hooks), else ``None``."""
    if x.dtype != torch.bfloat16 or args or kwargs or layer.disable_adapters or layer.merged:
        return None
    if getattr(layer, "fan_in_fan_out", False):
        return None
    active = layer.active_adapters
    if len(active) != 1:
        return None
    adapter = active[0]
    lora_variant = getattr(layer, "lora_variant", None)
    if lora_variant and adapter in lora_variant:
        return None
    lora_mag = getattr(layer, "lora_magnitude_vector", None)
    if lora_mag and adapter in lora_mag:
        return None

    # Fast-path structural cache: skips repeated ModuleDict/type/get_base_layer checks once validated while still
    # re-verifying every dynamic flag, hook dict, parameter identity, shape, dtype, and device on every call.
    cache = getattr(layer, _LORA_FAST_CACHE_ATTR, None)
    if cache is not None and cache[0] == adapter:
        _, base, lora_a, lora_b, dropout, is_dropout_mod, scaling, in_features, out_features, rank = cache
        base_w = base.weight
        base_b = base.bias
        a_w = lora_a.weight
        b_w = lora_b.weight
        if (
            getattr(layer, "base_layer", None) is base
            and layer.lora_A._modules.get(adapter) is lora_a
            and layer.lora_B._modules.get(adapter) is lora_b
            and layer.lora_dropout._modules.get(adapter) is dropout
            and layer.scaling.get(adapter) == scaling
            and not (
                layer._forward_hooks
                or layer._forward_pre_hooks
                or layer._backward_hooks
                or layer._backward_pre_hooks
                or base._forward_hooks
                or base._forward_pre_hooks
                or base._backward_hooks
                or base._backward_pre_hooks
                or lora_a._forward_hooks
                or lora_a._forward_pre_hooks
                or lora_a._backward_hooks
                or lora_a._backward_pre_hooks
                or lora_b._forward_hooks
                or lora_b._forward_pre_hooks
                or lora_b._backward_hooks
                or lora_b._backward_pre_hooks
                or dropout._forward_hooks
                or dropout._forward_pre_hooks
                or dropout._backward_hooks
                or dropout._backward_pre_hooks
            )
            and type(x) in _PLAIN_TENSOR_TYPES
            and x.ndim >= 2
            and x.shape[-1] == in_features
            and type(base_w) in _PLAIN_TENSOR_TYPES
            and not base_w.requires_grad
            and base_w.dtype == torch.bfloat16
            and base_w.device == x.device
            and base_w.shape == (out_features, in_features)
            and (
                base_b is None
                or (
                    type(base_b) in _PLAIN_TENSOR_TYPES
                    and not base_b.requires_grad
                    and base_b.dtype == torch.bfloat16
                    and base_b.device == x.device
                    and base_b.shape == (out_features,)
                )
            )
            and lora_a.bias is None
            and lora_b.bias is None
            and type(a_w) in _PLAIN_TENSOR_TYPES
            and type(b_w) in _PLAIN_TENSOR_TYPES
            and a_w.device == x.device
            and b_w.device == x.device
            and a_w.dtype in _LORA_ADAPTER_DTYPES
            and b_w.dtype in _LORA_ADAPTER_DTYPES
            and a_w.shape == (rank, in_features)
            and b_w.shape == (out_features, rank)
        ):
            if is_dropout_mod:
                dropout_p = float(dropout.p)
                if not 0.0 <= dropout_p < 1.0:
                    return None
                drop_training = bool(dropout.training)
            else:
                dropout_p = 0.0
                drop_training = False
            return base, lora_a, lora_b, scaling, dropout_p, drop_training
        setattr(layer, _LORA_FAST_CACHE_ATTR, None)

    lora_a_map = layer.lora_A
    lora_b_map = layer.lora_B
    if adapter not in lora_a_map or adapter not in lora_b_map:
        return None
    base = layer.get_base_layer()
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    dropout = layer.lora_dropout[adapter]
    if type(base) is not nn.Linear or type(lora_a) is not nn.Linear or type(lora_b) is not nn.Linear:
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if type(dropout) is nn.Identity:
        is_dropout_mod = False
        dropout_p = 0.0
    elif type(dropout) is nn.Dropout:
        is_dropout_mod = True
        dropout_p = float(dropout.p)
    else:
        return None
    if (
        _has_module_hooks(layer)
        or _has_module_hooks(base)
        or _has_module_hooks(lora_a)
        or _has_module_hooks(lora_b)
        or _has_module_hooks(dropout)
    ):
        return None
    scaling = layer.scaling[adapter]
    if not fused_lora_linear_supported(x, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling, dropout_p):
        return None
    scaling_f = float(scaling)
    out_features, in_features = base.weight.shape
    rank = lora_a.weight.shape[0]
    setattr(
        layer,
        _LORA_FAST_CACHE_ATTR,
        (adapter, base, lora_a, lora_b, dropout, is_dropout_mod, scaling_f, in_features, out_features, rank),
    )
    return base, lora_a, lora_b, scaling_f, dropout_p, bool(dropout.training) if is_dropout_mod else False


def _fused_lora_forward(layer: peft_lora_layer.Linear, stock_forward, x: torch.Tensor, *args, **kwargs):
    resolved = _resolve_fused_lora_layer(layer, x, args, kwargs)
    if resolved is not None:
        base, lora_a, lora_b, scaling, dropout_p, dropout_training = resolved
        return fused_lora_linear(
            x,
            base.weight,
            base.bias,
            lora_a.weight,
            lora_b.weight,
            scaling,
            dropout_p=dropout_p,
            training=dropout_training,
            _validated=True,
        )
    return stock_forward(x, *args, **kwargs)


def _install_fused_lora_projections(projections: tuple[nn.Module, ...]) -> None:
    for linear in projections:
        if type(linear) is peft_lora_layer.Linear and not getattr(linear, "_halo_fused_lora_installed", False):
            linear.forward = functools.partial(_fused_lora_forward, linear, linear.forward)
            linear._halo_fused_lora_installed = True


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        _install_fused_lora_projections((self.in_proj, self.out_proj))
        if (
            cache is None
            and "cache_params" not in kwargs
            and not hasattr(self.conv1d, "_hf_hook")
            and nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan
            and nemotron_modeling.mamba2_split_conv1d_scan_combined is _no_fused_scan
            and mamba2_ssd_enabled()
            and mamba2_ssd_triton_available()
            and type(hidden_states) is torch.Tensor
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
        ):
            dtype = hidden_states.dtype
            seq_idx = kwargs.get("seq_idx")
            graph_runner = active_mamba_graph_runner()
            extra_kw = {k: v for k, v in kwargs.items() if k != "seq_idx"}
            if (
                graph_runner is not None
                and attention_mask is None
                and not extra_kw
                and self.training
                and torch.is_grad_enabled()
                and not in_backward_pass()
                and self.conv_dim == self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
                and 16 <= self.chunk_size <= 256
                and 16 <= self.head_dim <= 128
                and 16 <= self.ssm_state_size <= 128
                and self.num_heads % self.n_groups == 0
                and (seq_idx is None or (seq_idx.is_cuda and seq_idx.dtype == torch.int32 and seq_idx.ndim == 2))
            ):

                def _eager_mamba_body(h_in: torch.Tensor, s_idx: torch.Tensor | None) -> torch.Tensor:
                    proj = self.in_proj(h_in)
                    g_part, xbc_part, dt_part = proj.split(
                        [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
                    )
                    conv_kw = {"seq_idx": s_idx} if s_idx is not None else {}
                    xbc_part = nemotron_modeling.causal_conv1d_fn(
                        xbc_part.transpose(1, 2),
                        self.conv1d.weight.squeeze(1),
                        self.conv1d.bias,
                        activation=self.activation,
                        **conv_kw,
                    ).transpose(1, 2)
                    a_vec = -torch.exp(self.A_log.float())
                    scan_out = mamba2_ssd_packed_xbc(
                        xbc_part,
                        dt_part,
                        a_vec,
                        self.num_heads,
                        self.head_dim,
                        self.n_groups,
                        self.ssm_state_size,
                        self.chunk_size,
                        D=self.D,
                        dt_bias=self.dt_bias,
                        dt_softplus=True,
                        dt_limit=self.time_step_limit,
                        seq_idx=s_idx,
                    )
                    scan_out = self.norm(scan_out, g_part)
                    return self.out_proj(scan_out if scan_out.dtype == dtype else scan_out.to(dtype))

                return graph_runner.run_mixer(self, hidden_states, seq_idx, _eager_mamba_body)

            masked_hidden = nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
            projected_states = self.in_proj(masked_hidden)
            gate, hidden_states_B_C, dt = projected_states.split(
                [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
            )
            hidden_states_B_C = nemotron_modeling.causal_conv1d_fn(
                hidden_states_B_C.transpose(1, 2),
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
                **kwargs,
            )
            hidden_states_B_C = nemotron_modeling.apply_mask_to_padding_states(
                hidden_states_B_C.transpose(1, 2), attention_mask
            )
            A = -torch.exp(self.A_log.float())
            if mamba2_ssd_packed_xbc_supported(
                hidden_states_B_C,
                dt,
                A,
                self.num_heads,
                self.head_dim,
                self.n_groups,
                self.ssm_state_size,
                self.chunk_size,
                D=self.D,
                dt_bias=self.dt_bias,
                seq_idx=seq_idx,
            ):
                scan_output = mamba2_ssd_packed_xbc(
                    hidden_states_B_C,
                    dt,
                    A,
                    self.num_heads,
                    self.head_dim,
                    self.n_groups,
                    self.ssm_state_size,
                    self.chunk_size,
                    D=self.D,
                    dt_bias=self.dt_bias,
                    dt_softplus=True,
                    dt_limit=self.time_step_limit,
                    seq_idx=seq_idx,
                )
            else:
                batch_size, seq_len, _ = hidden_states_B_C.shape
                x_part, B_part, C_part = torch.split(
                    hidden_states_B_C,
                    [self.intermediate_size, self.n_groups * self.ssm_state_size, self.n_groups * self.ssm_state_size],
                    dim=-1,
                )
                scan_output = _document_chunk_scan(
                    x_part.reshape(batch_size, seq_len, self.num_heads, self.head_dim),
                    dt,
                    A,
                    B_part.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size),
                    C_part.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size),
                    chunk_size=self.chunk_size,
                    D=self.D,
                    dt_bias=self.dt_bias,
                    initial_states=None,
                    dt_softplus=True,
                    dt_limit=self.time_step_limit,
                    return_final_states=False,
                    **kwargs,
                ).reshape(batch_size, seq_len, self.intermediate_size)
            scan_output = self.norm(scan_output, gate)
            return self.out_proj(scan_output if scan_output.dtype == dtype else scan_output.to(dtype))
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_attention_lora() -> None:
    attn_cls = nemotron_modeling.NemotronHAttention
    original_forward = attn_cls.forward

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        _install_fused_lora_projections((self.q_proj, self.k_proj, self.v_proj, self.o_proj))
        return original_forward(self, *args, **kwargs)

    patch_layer_forward(attn_cls, forward)


def _patch_mlp_lora() -> None:
    mlp_cls = nemotron_modeling.NemotronHMLP
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x, *args, **kwargs):
        _install_fused_lora_projections((self.up_proj, self.down_proj))
        return original_forward(self, x, *args, **kwargs)

    patch_layer_forward(mlp_cls, forward)


def _patch_relu_squared_activations() -> None:
    """Swap ``ReLUSquaredActivation`` for single-pass Triton ``FusedReLUSquaredActivation`` on both routed and shared
    experts; ``EPNemotronHMoELayer`` adopts ``experts.act_fn`` directly."""
    for owner in (nemotron_modeling.NemotronHExperts, nemotron_modeling.NemotronHMLP):
        original_init = owner.__init__

        @functools.wraps(original_init)
        def __init__(self, *args, _orig=original_init, **kwargs):
            _orig(self, *args, **kwargs)
            if isinstance(getattr(self, "act_fn", None), ReLUSquaredActivation):
                self.act_fn = FusedReLUSquaredActivation()

        owner.__init__ = __init__


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and (hasattr(tensor, "_local_tensor") or type(tensor).__name__ == "DTensor")


def _native_nemotron_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Single-pass C++ ``F.rms_norm`` matching ``NemotronHRMSNorm``'s fp32 weight multiply before cast-back."""
    weight = self.weight
    eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
    shape = (hidden_states.shape[-1],)
    if weight.dtype == hidden_states.dtype:
        out = F.rms_norm(hidden_states, shape, weight, eps)
    elif not weight.requires_grad and hidden_states.dtype in (torch.bfloat16, torch.float16):
        out = F.rms_norm(hidden_states, shape, weight.to(hidden_states.dtype), eps)
    else:
        out = F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    register_tape_sac_replay(out, replay_rms_norm, (hidden_states, self, eps))
    return out


def _native_llama_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Single-pass C++ ``F.rms_norm`` for llama-mode ``LigerRMSNorm`` (``offset == 0``)."""
    weight = self.weight
    eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
    shape = (hidden_states.shape[-1],)
    if weight.dtype == hidden_states.dtype:
        out = F.rms_norm(hidden_states, shape, weight, eps)
    elif not weight.requires_grad and hidden_states.dtype in (torch.bfloat16, torch.float16):
        out = F.rms_norm(hidden_states, shape, weight.to(hidden_states.dtype), eps)
    else:
        normed = F.rms_norm(hidden_states, shape, None, eps)
        out = (weight * normed).to(hidden_states.dtype)
    register_tape_sac_replay(out, replay_rms_norm, (hidden_states, self, eps))
    return out


def _is_rebindable_llama_liger_norm(module: nn.Module) -> bool:
    if type(module).__name__ != "LigerRMSNorm":
        return False
    if (
        getattr(module, "offset", 0.0) != 0.0
        or getattr(module, "casting_mode", None) != "llama"
        or not getattr(module, "elementwise_affine", True)
    ):
        return False
    weight = getattr(module, "weight", None)
    if type(weight) not in (torch.Tensor, nn.Parameter) or weight.ndim != 1 or _is_dtensor(weight):
        return False
    if _has_module_hooks(module):
        return False
    return getattr(module, "variance_epsilon", None) is not None or getattr(module, "eps", None) is not None


def rebind_nemotron_rms_norms(model: nn.Module) -> int:
    """Rebind any llama-mode ``LigerRMSNorm`` (``offset == 0``) on a Nemotron-H model to single-pass C++
    ``F.rms_norm``, leaving ``NemotronHRMSNormGated`` on its grouped Triton kernel."""
    rebound = 0
    for module in model.modules():
        if _is_rebindable_llama_liger_norm(module):
            module.forward = functools.partial(_native_llama_rms_norm_forward, module)
            rebound += 1
    return rebound


def _patch_rms_norm() -> None:
    """Route ``NemotronHRMSNorm`` through single-pass C++ ``F.rms_norm`` so both Liger and non-Liger runs avoid the
    eager multi-kernel fp32 norm."""
    norm_cls = nemotron_modeling.NemotronHRMSNorm
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = getattr(self, "weight", None)
        if (
            type(hidden_states) is torch.Tensor
            and type(weight) in (torch.Tensor, nn.Parameter)
            and not _is_dtensor(weight)
            and hidden_states.ndim >= 1
            and weight.ndim == 1
            and weight.shape[0] == hidden_states.shape[-1]
        ):
            return _native_nemotron_rms_norm_forward(self, hidden_states)
        return original_forward(self, hidden_states)

    patch_layer_forward(norm_cls, forward)


def _stock_ep_shared_overlap_enabled() -> bool:
    mod = sys.modules.get("halo.distributed.expert_parallel.moe_layer.layer")
    return bool(getattr(mod, "_SHARED_OVERLAP_ENABLED", False)) if mod is not None else False


def _get_shared_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _shared_overlap_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _shared_overlap_streams[idx] = stream
    return stream


def _can_overlap_ep_shared_expert(mixer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``mixer`` is an EP MoE layer with a shared expert eligible for deadlock-free dual-stream overlap."""
    if (
        not env_flag("HALO_NEMOTRON_SHARED_OVERLAP", True)
        or not isinstance(hidden_states, torch.Tensor)
        or not hidden_states.is_cuda
        or torch.compiler.is_compiling()
        or _stock_ep_shared_overlap_enabled()
        or _has_module_hooks(mixer)
    ):
        return False
    shared_attr = getattr(mixer, "_shared_expert_attr", None)
    if not isinstance(shared_attr, str) or getattr(mixer, shared_attr, None) is None:
        return False
    return (
        callable(getattr(mixer, "_route_hidden_states", None))
        and callable(getattr(mixer, "_dispatch_compute_combine", None))
        and callable(getattr(mixer, "_shared_expert_output", None))
        and hasattr(mixer, "dispatcher")
    )


def _run_ep_shared_overlapped_moe(moe: nn.Module, normed_hidden: torch.Tensor) -> torch.Tensor:
    """Execute EP routed MoE + dense shared expert on two streams in deadlock-free order:
    1. Launch routed path FIRST (lower autograd ``sequence_nr``) so 22-SM DeepEP combine enters the GPU queue ahead
       of the dense shared-expert FFN, co-scheduling across 22 + 110 SMs even under ``CUDA_DEVICE_MAX_CONNECTIONS=1``.
    2. Launch ``shared_experts`` SECOND on a side stream waiting on an input event recorded before dispatch (higher
       ``sequence_nr``), guaranteeing strict deterministic backward ``AccumulateGrad`` hook order
       (``shared_experts`` -> ``router``) on every rank with zero NCCL all-reduce races."""
    current = torch.cuda.current_stream(normed_hidden.device)
    side = _get_shared_overlap_stream(normed_hidden.device)
    ev_in = torch.cuda.Event()
    ev_in.record(current)

    orig_shape = normed_hidden.shape
    flat = normed_hidden.view(-1, orig_shape[-1])
    topk_indices, topk_weights = moe._route_hidden_states(flat)
    routed = moe._dispatch_compute_combine(flat, topk_indices.long(), topk_weights.float(), normed_hidden.dtype).view(
        *orig_shape
    )

    side.wait_event(ev_in)
    normed_hidden.record_stream(side)
    with torch.cuda.stream(side):
        shared = moe._shared_expert_output(normed_hidden)
    current.wait_stream(side)
    shared.record_stream(current)
    return routed + shared


def _nemotron_sonic_moe_eligible(moe: nn.Module, tokens: torch.Tensor, output_dtype: torch.dtype) -> bool:
    """Whether ``moe`` is an ``EPNemotronHMoELayer`` eligible for exact-adjoint gateless ``ReLU^2`` SonicMoE."""
    if not nemotron_sonic_moe_enabled() or torch.compiler.is_compiling():
        return False
    if not isinstance(tokens, torch.Tensor) or not tokens.is_cuda or tokens.ndim != 2 or tokens.shape[0] <= 0:
        return False
    if output_dtype not in SONIC_MOE_DTYPES or tokens.dtype != output_dtype:
        return False
    lowp = getattr(moe, "_lowp", None)
    if lowp is not None and getattr(lowp, "enabled", False):
        return False
    if getattr(moe, "_expert_adapters_enabled", False) and getattr(moe, "_expert_lora_attrs", None):
        return False
    if not isinstance(getattr(moe, "act_fn", None), (FusedReLUSquaredActivation, ReLUSquaredActivation)):
        return False
    if hasattr(moe, "gate_up_proj") or hasattr(moe, "up_proj_bias") or hasattr(moe, "down_proj_bias"):
        return False
    w1 = getattr(moe, "up_proj", None)
    w2 = getattr(moe, "down_proj", None)
    if (
        type(w1) not in _PLAIN_TENSOR_TYPES
        or type(w2) not in _PLAIN_TENSOR_TYPES
        or _is_dtensor(w1)
        or _is_dtensor(w2)
        or w1.ndim != 3
        or w2.ndim != 3
        or w1.device != tokens.device
        or w2.device != tokens.device
    ):
        return False
    num_local = int(getattr(moe, "experts_per_rank", 0))
    hidden = tokens.shape[1]
    return (
        num_local > 0
        and w1.shape[0] == num_local
        and w1.shape[1] == hidden
        and w2.shape[0] == num_local
        and w2.shape[1] == w1.shape[2]
        and w2.shape[2] == hidden
    )


def _nemotron_sonic_compute_experts_grouped(
    moe: nn.Module,
    stock_fn,
    tokens: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    recv_counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    if _nemotron_sonic_moe_eligible(moe, tokens, output_dtype):
        return nemotron_sonic_moe_grouped(
            tokens,
            moe.up_proj,
            moe.down_proj,
            experts,
            weights,
            int(moe.experts_per_rank),
            output_dtype,
            recv_counts=recv_counts,
            ep_size=int(getattr(moe, "ep_size", 1)),
        )
    return stock_fn(tokens, experts, weights, output_dtype, recv_counts=recv_counts)


def _install_nemotron_sonic_moe(moe: nn.Module) -> bool:
    """Idempotently attach exact-adjoint SonicMoE to an ``EPNemotronHMoELayer`` instance without touching
    ``halo/distributed/**``. Returns ``True`` when newly installed."""
    if (
        type(moe).__name__ != "EPNemotronHMoELayer"
        or getattr(moe, "_halo_sonic_moe_installed", False)
        or not callable(getattr(moe, "_compute_experts_grouped", None))
    ):
        return False
    moe._compute_experts_grouped = functools.partial(
        _nemotron_sonic_compute_experts_grouped, moe, moe._compute_experts_grouped
    )
    moe._halo_sonic_moe_installed = True
    return True


def _can_run_split_sandwich_moe(moe: nn.Module, hidden_states: torch.Tensor, norm: nn.Module) -> bool:
    """Whether ``moe`` is an ``EPNemotronHMoELayer`` eligible for 4/4 Shared-Expert Split-Sandwich DeepEP overlap
    (hiding dispatch/combine in both forward and backward behind token-split ``shared_experts`` with zero 3rd stream
    and deterministic single-node backward grad-sync order)."""
    if (
        not split_sandwich_enabled()
        or not nemotron_sonic_moe_enabled()
        or torch.compiler.is_compiling()
        or _stock_ep_shared_overlap_enabled()
    ):
        return False
    if type(moe).__name__ != "EPNemotronHMoELayer":
        return False
    if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_cuda or hidden_states.ndim < 2:
        return False
    norm_w = getattr(norm, "weight", None)
    norm_dtype = norm_w.dtype if isinstance(norm_w, torch.Tensor) else hidden_states.dtype
    if norm_dtype not in SONIC_MOE_DTYPES:
        return False
    hidden = hidden_states.shape[-1]
    if hidden <= 0 or (hidden_states.numel() // hidden) < _SPLIT_SANDWICH_MIN_TOKENS:
        return False
    if int(getattr(moe, "ep_size", 1)) <= 1 or int(getattr(moe, "expert_tp_size", 1)) != 1:
        return False
    if not bool(getattr(moe, "_use_grouped_mm", False)) or getattr(moe, "_capture_routing", False):
        return False
    if active_recompute_scope() is not None or (moe.training and in_backward_pass()):
        return False
    lowp = getattr(moe, "_lowp", None)
    if lowp is not None and getattr(lowp, "enabled", False):
        return False
    if getattr(moe, "_expert_adapters_enabled", False) and getattr(moe, "_expert_lora_attrs", None):
        return False
    if not isinstance(getattr(moe, "fc1_latent_proj", None), nn.Identity) or not isinstance(
        getattr(moe, "fc2_latent_proj", None), nn.Identity
    ):
        return False
    if not isinstance(getattr(moe, "act_fn", None), (FusedReLUSquaredActivation, ReLUSquaredActivation)):
        return False
    if hasattr(moe, "gate_up_proj") or hasattr(moe, "up_proj_bias") or hasattr(moe, "down_proj_bias"):
        return False
    if _has_module_hooks(moe):
        return False
    shared_attr = getattr(moe, "_shared_expert_attr", None)
    shared = getattr(moe, shared_attr, None) if isinstance(shared_attr, str) else None
    if shared is None or _has_module_hooks(shared):
        return False
    shared_up = getattr(shared, "up_proj", None)
    shared_down = getattr(shared, "down_proj", None)
    if type(shared_up) is not nn.Linear or type(shared_down) is not nn.Linear:
        return False
    if shared_up.bias is not None or shared_down.bias is not None:
        return False
    if _has_module_hooks(shared_up) or _has_module_hooks(shared_down):
        return False
    if not isinstance(getattr(shared, "act_fn", None), (FusedReLUSquaredActivation, ReLUSquaredActivation)):
        return False
    w1 = getattr(moe, "up_proj", None)
    w2 = getattr(moe, "down_proj", None)
    wsu = shared_up.weight
    wsd = shared_down.weight
    if any(
        type(t) not in _PLAIN_TENSOR_TYPES or _is_dtensor(t) or t.device != hidden_states.device
        for t in (w1, w2, wsu, wsd)
    ):
        return False
    num_local = int(getattr(moe, "experts_per_rank", 0))
    if (
        num_local <= 0
        or w1.ndim != 3
        or w2.ndim != 3
        or wsu.ndim != 2
        or wsd.ndim != 2
        or w1.shape[0] != num_local
        or w1.shape[1] != hidden
        or w2.shape[0] != num_local
        or w2.shape[1] != w1.shape[2]
        or w2.shape[2] != hidden
        or wsu.shape[1] != hidden
        or wsd.shape[0] != hidden
        or wsd.shape[1] != wsu.shape[0]
    ):
        return False
    return (
        getattr(moe, "dispatcher", None) is not None
        and callable(getattr(moe, "_route_hidden_states", None))
        and callable(getattr(moe, "_warm_expert_kernels", None))
        and callable(getattr(moe, "_record_expert_load", None))
        and callable(getattr(moe, "_rank_uniform_dispatch_input", None))
    )


def _run_split_sandwich_moe(moe: nn.Module, normed_hidden: torch.Tensor) -> torch.Tensor:
    """Execute 4/4 Shared-Expert Split-Sandwich DeepEP + SonicMoE on ``EPNemotronHMoELayer``, matching all
    pre-dispatch warmup, load-recording, and rank-uniform leaf invariants of ``EPMoELayerBase``."""
    orig_shape = normed_hidden.shape
    flat = normed_hidden.reshape(-1, orig_shape[-1])
    topk_indices, topk_weights = moe._route_hidden_states(flat)
    experts_long = topk_indices if topk_indices.dtype == torch.long else topk_indices.long()
    weights_fp32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()

    moe._warm_expert_kernels(flat.device, normed_hidden.dtype, flat.shape[-1], experts_long.shape[1])
    moe._record_expert_load(experts_long)
    flat_in = moe._rank_uniform_dispatch_input(flat, weights_fp32)
    dispatcher = moe.dispatcher
    if not getattr(dispatcher, "_noop", False) and callable(getattr(dispatcher, "_ensure_buffer", None)):
        dispatcher._ensure_buffer(flat_in.shape[0], experts_long.shape[1])

    shared = getattr(moe, moe._shared_expert_attr)
    out_flat = nemotron_split_sandwich_moe_forward(
        flat_in,
        experts_long,
        weights_fp32,
        moe.up_proj,
        moe.down_proj,
        shared.up_proj.weight,
        shared.down_proj.weight,
        dispatcher,
        int(moe.experts_per_rank),
        int(moe.ep_size),
        normed_hidden.dtype,
        allow_async=True,
        defer_dw1=bool(moe.training and int(getattr(moe, "ep_size", 1)) > 1),
    )
    return out_flat.view(*orig_shape)


def _patch_block_forward() -> None:
    """Wrap ``NemotronHBlock.forward`` (preserving ``GradientCheckpointingLayer`` outermost) to enter TapeSAC Tier-1
    replay or Tier-Offload async PCIe regions when scheduled, attach SonicMoE to ``EPNemotronHMoELayer``, and run 4/4
    Split-Sandwich or deadlock-free dual-stream shared-expert + DeepEP overlap on EP MoE blocks."""
    block_cls = nemotron_modeling.NemotronHBlock
    original_forward = block_cls.forward

    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states,
        cache=None,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        **kwargs,
    ):
        def _body():
            if self.block_type == "moe":
                if not getattr(self.mixer, "_halo_sonic_moe_installed", False):
                    _install_nemotron_sonic_moe(self.mixer)
                use_split = _can_run_split_sandwich_moe(self.mixer, hidden_states, self.norm)
                use_overlap = (not use_split) and _can_overlap_ep_shared_expert(self.mixer, hidden_states)
                if use_split or use_overlap:
                    residual = hidden_states
                    norm_dtype = self.norm.weight.dtype
                    norm_in = (
                        hidden_states if hidden_states.dtype == norm_dtype else hidden_states.to(dtype=norm_dtype)
                    )
                    normed = self.norm(norm_in)
                    if getattr(self, "residual_in_fp32", False):
                        residual = residual.to(torch.float32)
                    if use_split and normed.dtype in SONIC_MOE_DTYPES:
                        return residual + _run_split_sandwich_moe(self.mixer, normed)
                    up_proj = getattr(self.mixer, "up_proj", None)
                    if isinstance(up_proj, torch.Tensor):
                        _wait_pipelined_expert_params(up_proj)
                    return residual + _run_ep_shared_overlapped_moe(self.mixer, normed)
                up_proj = getattr(self.mixer, "up_proj", None)
                if isinstance(up_proj, torch.Tensor):
                    _wait_pipelined_expert_params(up_proj)
            return original_forward(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )

        tier = getattr(self, "_halo_tape_sac_tier", TIER_F)
        if self.training and torch.is_grad_enabled():
            if tier == TIER_1:
                with tape_sac_tier1_region():
                    return _body()
            if tier == TIER_OFFLOAD:
                off_spec = getattr(self, "_halo_tape_sac_offload", None)
                if off_spec is not None:
                    engine, l_idx, slack_cap = off_spec
                    with engine.layer_region(l_idx, slack_cap):
                        return _body()
        return _body()

    patch_layer_forward(block_cls, forward)


def _patch_model_tape_sac() -> None:
    """Attach a lazy, world-synchronized :class:`TapeSACController` to ``NemotronHModel.forward`` so idle HBM
    eliminates redundant checkpoint recompute while remaining strictly OOM-proof and restoring all flags in finally."""
    model_cls = nemotron_modeling.NemotronHModel
    original_forward = model_cls.forward

    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        cache=None,
        use_cache=None,
        attention_mask=None,
        **kwargs,
    ):
        controller = getattr(self, "_halo_tape_sac_controller", None)
        if controller is None:
            controller = TapeSACController(self.layers, getattr(self, "config", None))
            self._halo_tape_sac_controller = controller
        token_tensor = inputs_embeds if inputs_embeds is not None else input_ids
        effective_cache = cache if cache is not None else kwargs.get("past_key_values")
        if self.training:
            # Lazily replace per-parameter synchronous EP router/shared-expert AllReduce hooks with 4-layer
            # coalesced async FP32 buckets (runs after PEFT reattach_dp_average_grad_hooks & FSDP2 wrap).
            install_coalesced_dp_allreduce(self)
        else:
            opt_mod = sys.modules.get("halo.optimizers.adamw_bf16")
            if opt_mod is not None:
                flush_fn = getattr(opt_mod, "flush_all_pipelined_optimizers", None)
                if flush_fn is not None:
                    flush_fn()
        with controller.step_context(
            token_tensor,
            training=self.training,
            use_cache=use_cache,
            cache=effective_cache,
        ) as tiers:
            # Do not reject non-None model-level attention_mask here: NemotronHModel resolves an all-ones SFT/LoRA
            # padding mask to mamba_mask=None, and NemotronHMamba2Mixer.forward guards on the resolved per-mixer mask.
            use_mamba_graphs = (
                self.training
                and torch.is_grad_enabled()
                and effective_cache is None
                and not use_cache
                and token_tensor is not None
                and token_tensor.ndim >= 2
            )
            if use_mamba_graphs:
                all_tier_0 = (tiers is not None and all(t == TIER_0 for t in tiers)) or (
                    tiers is None and not any(getattr(layer, "gradient_checkpointing", False) for layer in self.layers)
                )
                graph_ctx = get_mamba_graph_runner(self).step_scope(
                    self.layers,
                    batch_size=int(token_tensor.shape[0]),
                    seq_len=int(token_tensor.shape[1]),
                    device=token_tensor.device,
                    all_tier_0=all_tier_0,
                )
            else:
                graph_ctx = contextlib.nullcontext()
            with graph_ctx:
                out = original_forward(
                    self,
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    position_ids=position_ids,
                    cache=cache,
                    use_cache=use_cache,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            if tiers is not None:
                last_h = out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", None)
                controller.track_in_flight(last_h)
            return out

    model_cls.forward = forward


def _patch_gated_rms_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if (
            mamba2_ssd_enabled()
            and not getattr(self, "norm_before_gate", False)
            and nemotron_gated_rms_norm_supported(hidden_states, self.weight, gate, self.group_size)
        ):
            eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6))
            return nemotron_gated_rms_norm(hidden_states, self.weight, gate, self.group_size, eps)
        return original_forward(self, hidden_states, gate)

    patch_layer_forward(norm_cls, forward)


def _mamba2_ssd_layouts(model: nn.Module) -> set[tuple]:
    layouts: set[tuple] = set()
    for module in model.modules():
        if not isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
            continue
        a_log = getattr(module, "A_log", None)
        if a_log is None or a_log.device.type != "cuda":
            continue
        d_param = getattr(module, "D", None)
        bias_param = getattr(module, "dt_bias", None)
        dt_limit = tuple(getattr(module, "time_step_limit", (0.0, float("inf"))))
        layouts.add(
            (
                a_log.device,
                int(module.num_heads),
                int(module.head_dim),
                int(module.ssm_state_size),
                int(module.n_groups),
                int(module.chunk_size),
                torch.bfloat16,
                torch.float32,
                None if d_param is None else d_param.dtype,
                None if bias_param is None else bias_param.dtype,
                dt_limit,
            )
        )
    return layouts


def _gated_rms_norm_layouts(model: nn.Module) -> set[tuple]:
    layouts: set[tuple] = set()
    for module in model.modules():
        if not isinstance(module, nemotron_modeling.NemotronHRMSNormGated):
            continue
        weight = getattr(module, "weight", None)
        if type(weight) not in (torch.Tensor, nn.Parameter) or weight.device.type != "cuda":
            continue
        eps = float(getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6)))
        layouts.add((weight.device, int(weight.numel()), int(module.group_size), weight.dtype, eps))
    return layouts


def _is_nemotron_h_model(model: nn.Module) -> bool:
    return any(mt.startswith("nemotron_h") for mt in config_model_types(getattr(model, "config", None)))


def _ep_nemotron_moe_layouts(model: nn.Module) -> set[tuple]:
    layouts: set[tuple] = set()
    for module in model.modules():
        if type(module).__name__ != "EPNemotronHMoELayer":
            continue
        _install_nemotron_sonic_moe(module)
        up = getattr(module, "up_proj", None)
        down = getattr(module, "down_proj", None)
        if (
            type(up) in _PLAIN_TENSOR_TYPES
            and type(down) in _PLAIN_TENSOR_TYPES
            and up.device.type == "cuda"
            and up.ndim == 3
            and down.ndim == 3
        ):
            layouts.add(
                (
                    up.device,
                    int(getattr(module, "experts_per_rank", up.shape[0])),
                    int(up.shape[1]),
                    int(up.shape[2]),
                    int(getattr(module, "top_k", 1)),
                )
            )
    return layouts


def _warm_compacted_ce(model: nn.Module) -> None:
    """Compile big-chunk compacted CE Triton kernels for the model's output head on CUDA. Rank-local."""
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if callable(getter) else getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    if (
        isinstance(head, nn.Linear)
        and type(weight) in (torch.Tensor, nn.Parameter)
        and weight.is_cuda
        and not _is_dtensor(weight)
    ):
        ce_dtypes = {torch.bfloat16} if weight.dtype == torch.float32 else {weight.dtype}
        if weight.dtype == torch.float32:
            ce_dtypes.add(torch.float32)
        for ce_dtype in sorted(ce_dtypes & set(FUSED_CE_DTYPES), key=str):
            warm_compacted_ce_kernels(weight.device, ce_dtype, vocab_size=int(weight.shape[0]))


def warm_mamba2_ssd(model: nn.Module) -> None:
    """Rebind llama-mode ``LigerRMSNorm`` to single-pass ``F.rms_norm`` and compile Nemotron-H Mamba-2 SSD kernels
    (both ``seq_idx=None`` and packed ``seq_idx``), gated RMSNorm kernels, single-pass ``ReLU^2`` kernels, and
    big-chunk compacted CE kernels for every CUDA layout on ``model``. Rank-local, zero collectives."""
    is_nemotron = _is_nemotron_h_model(model)
    if is_nemotron:
        rebind_nemotron_rms_norms(model)
        for module in model.modules():
            if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
                _install_fused_lora_projections((module.in_proj, module.out_proj))
            elif isinstance(module, nemotron_modeling.NemotronHAttention):
                _install_fused_lora_projections((module.q_proj, module.k_proj, module.v_proj, module.o_proj))
            elif isinstance(module, nemotron_modeling.NemotronHMLP):
                _install_fused_lora_projections((module.up_proj, module.down_proj))
        for device, num_experts, hidden_dim, inter_dim, top_k in sorted(_ep_nemotron_moe_layouts(model), key=str):
            warm_nemotron_sonic_moe_kernels(
                device,
                num_experts=num_experts,
                hidden_dim=hidden_dim,
                inter_dim=inter_dim,
                top_k=top_k,
                dtype=torch.bfloat16,
            )
    if not mamba2_ssd_triton_available():
        return
    if any(isinstance(module, FusedReLUSquaredActivation) for module in model.modules()):
        cuda_devices = sorted(
            {param.device for param in model.parameters() if param.device.type == "cuda"},
            key=str,
        )
        for device in cuda_devices:
            warm_fused_relu2_kernels(device)
    if is_nemotron:
        _warm_compacted_ce(model)
        for device in sorted(
            {param.device for param in model.parameters() if param.device.type == "cuda"},
            key=str,
        ):
            warm_fused_grad_norm_kernels(device)
    if not mamba2_ssd_enabled():
        return
    for (
        device,
        heads,
        head_dim,
        dstate,
        groups,
        chunk_size,
        dt_dtype,
        a_dtype,
        d_dtype,
        dt_bias_dtype,
        dt_limit,
    ) in sorted(_mamba2_ssd_layouts(model), key=str):
        warm_mamba2_ssd_kernels(
            device,
            heads,
            head_dim,
            dstate,
            groups,
            chunk_size,
            dt_dtype=dt_dtype,
            A_dtype=a_dtype,
            D_dtype=d_dtype,
            dt_bias_dtype=dt_bias_dtype,
            dt_limit=dt_limit,
        )
    for device, hidden_size, group_size, weight_dtype, eps in sorted(_gated_rms_norm_layouts(model), key=str):
        # Warm both master weight dtype (e.g. fp32_non_ep_params) and FSDP2 MixedPrecisionPolicy bf16 cast.
        for w_dtype in sorted({weight_dtype, torch.bfloat16}, key=str):
            warm_nemotron_gated_rms_norm_kernels(
                device,
                hidden_size,
                group_size,
                dtype=torch.bfloat16,
                weight_dtype=w_dtype,
                eps=eps,
            )


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def _has_external_pre_optimizer_step_callback(trainer: Any) -> bool:
    """True if a non-Halo TrainerCallback overrides ``on_pre_optimizer_step`` and may inspect expert ``param.grad``."""
    handler = getattr(trainer, "callback_handler", None)
    if handler is None:
        return False
    try:
        from transformers import TrainerCallback  # noqa: PLC0415
    except ImportError:
        return True
    for cb in getattr(handler, "callbacks", ()):
        cls = type(cb)
        if cls.on_pre_optimizer_step is not TrainerCallback.on_pre_optimizer_step and not cls.__module__.startswith(
            "halo."
        ):
            return True
    return False


def _nemotron_deferrable_expert_optimizer(
    trainer: Any, ep_cfg: Any, expert_params: list[nn.Parameter], expert_divisor: int
) -> Any | None:
    """Return the underlying ``AdamWBF16`` optimizer when single-group Nemotron-H EP expert grad division can be
    folded bit-exactly into the optimizer launch and fp32 global norm scaling, else ``None``."""
    if not _defer_expert_divide_enabled():
        return None
    if not getattr(trainer, "_nemotron_defer_expert_divide_active", False):
        return None
    if getattr(trainer, "_materializing_optimizer_state", False):
        return None
    if expert_divisor <= 1 or (expert_divisor & (expert_divisor - 1)) != 0:
        return None
    if getattr(ep_cfg, "expert_lora", None) is not None:
        return None
    if not expert_params:
        return None
    top_model_fn = getattr(trainer, "_top_level_model", None)
    top_model = top_model_fn() if callable(top_model_fn) else getattr(trainer, "model", None)
    if top_model is None or not _is_nemotron_h_model(top_model):
        return None
    optimizer = getattr(trainer, "optimizer", None)
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if optimizer is None or not hasattr(optimizer, "defer_grad_divisor"):
        return None
    if _has_external_pre_optimizer_step_callback(trainer):
        return None
    for param in expert_params:
        if getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None):
            return None
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if not all(id(p) in owned for p in expert_params):
        return None
    return optimizer


def _maybe_configure_step_pipelined_adamw(trainer: Any) -> None:
    """Idempotently wire Step-Boundary Layer-Pipelined Expert AdamW on ``NemotronH`` EP trainers (0 sensitive paths)."""
    if getattr(trainer, "_materializing_optimizer_state", False):
        return
    optimizer = getattr(trainer, "optimizer", None)
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if (
        optimizer is None
        or getattr(optimizer, "_halo_nemotron_pipe_configured", False)
        or not hasattr(optimizer, "configure_step_pipelining")
    ):
        return
    top_model_fn = getattr(trainer, "_top_level_model", None)
    top_model = top_model_fn() if callable(top_model_fn) else getattr(trainer, "model", None)
    if top_model is None or not _is_nemotron_h_model(top_model):
        return
    ep_cfg = getattr(trainer, "_ep_config", None)
    if ep_cfg is None or getattr(ep_cfg, "expert_lora", None) is not None:
        return
    layer_expert_params: list[list[nn.Parameter]] = []
    for mod in top_model.modules():
        if type(mod).__name__ != "EPNemotronHMoELayer":
            continue
        up = getattr(mod, "up_proj", None)
        down = getattr(mod, "down_proj", None)
        if (
            isinstance(up, nn.Parameter)
            and isinstance(down, nn.Parameter)
            and up.requires_grad
            and down.requires_grad
            and not _is_dtensor(up)
            and not _is_dtensor(down)
        ):
            layer_expert_params.append([up, down])
    optimizer._halo_nemotron_pipe_configured = True
    if len(layer_expert_params) < 2:
        return
    n_piped = optimizer.configure_step_pipelining(layer_expert_params)
    if n_piped > 0:
        if not getattr(top_model, "_halo_nemotron_pipe_sd_hook", False):
            # Ensure model.state_dict() / checkpoint saves always see completed expert parameter updates.
            def _flush_before_state_dict(_mod: nn.Module, _prefix: str, _keep_vars: bool) -> None:
                opt_mod = sys.modules.get("halo.optimizers.adamw_bf16")
                if opt_mod is not None:
                    flush_fn = getattr(opt_mod, "flush_all_pipelined_optimizers", None)
                    if flush_fn is not None:
                        flush_fn()

            top_model.register_state_dict_pre_hook(_flush_before_state_dict)
            top_model._halo_nemotron_pipe_sd_hook = True
        if is_global_main_process():
            logger.info(
                "Nemotron-H step-boundary pipelined expert AdamWBF16 enabled: %d/%d MoE layers overlapped with next "
                "forward",
                n_piped,
                len(layer_expert_params),
            )


def _patch_grad_norm_and_expert_divide() -> bool:
    """Install idempotent 0-sensitive-path hooks for fused Triton ``local_grad_norm_sq`` (replaces hundreds of
    ``multi_tensor_apply_kernel`` launches with ~2-3 fused launches) and Nemotron-H single-group EP power-of-two
    deferred expert gradient division (eliminating the 92-call ``grad.div_(divisor)`` pass)."""
    try:
        import halo.trainers.parallelism.grad_clipping as grad_clipping_mod  # noqa: PLC0415
        import halo.trainers.parallelism.grad_sync as grad_sync_mod  # noqa: PLC0415
    except ImportError:
        return False

    changed = False

    if not getattr(grad_clipping_mod.local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, False):
        orig_local_grad_norm_sq = grad_clipping_mod.local_grad_norm_sq
        already_fused = bool(getattr(orig_local_grad_norm_sq, "_halo_gemma4_fused_grad_norm", False))

        @functools.wraps(orig_local_grad_norm_sq)
        def _nemotron_local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
            res = (
                orig_local_grad_norm_sq(shards, device=device)
                if (already_fused or not fused_grad_norm_enabled())
                else fused_grad_norm_sq(shards, device=device)
            )
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] == id(shards):
                return res * pending[1]
            return res

        setattr(_nemotron_local_grad_norm_sq, _FUSED_GRAD_NORM_ATTR, True)
        grad_clipping_mod.local_grad_norm_sq = _nemotron_local_grad_norm_sq
        changed = True

    clip_mixin = getattr(grad_clipping_mod, "GradientClippingMixin", None)
    sync_mixin = getattr(grad_sync_mod, "GradientSyncMixin", None)
    if (
        clip_mixin is not None
        and sync_mixin is not None
        and not getattr(sync_mixin._run_deferred_grad_sweep, _DEFER_EXPERT_DIV_ATTR, False)
    ):
        orig_global_norm_clip = clip_mixin._global_norm_clip
        orig_bucket_grad_shards = clip_mixin._bucket_grad_shards
        orig_compute_global_grad_norm = clip_mixin._compute_global_grad_norm
        orig_run_deferred_grad_sweep = sync_mixin._run_deferred_grad_sweep
        require_ep_config = grad_sync_mod.require_ep_config
        claim_optimizer_step = grad_sync_mod.claim_optimizer_step

        @functools.wraps(orig_global_norm_clip)
        def _patched_global_norm_clip(self, path: str, sync, *, defer_to_optimizer: bool):
            def _wrapped_sync(params: list) -> None:
                # Guarantee any deferred dW1 and coalesced async replicated-param AllReduce buckets finish
                # before global grad-norm computation and optimizer.step().
                flush_deferred_nemotron_dw1()
                flush_all_coalesced_dp_allreduce()
                if not defer_to_optimizer:
                    sync(params)
                    return
                can_defer = _defer_expert_divide_enabled() and self._grad_scale_deferring_optimizer(params) is not None
                self._nemotron_defer_expert_divide_active = can_defer
                _maybe_configure_step_pipelined_adamw(self)
                try:
                    sync(params)
                finally:
                    self._nemotron_defer_expert_divide_active = False

            return orig_global_norm_clip(self, path, _wrapped_sync, defer_to_optimizer=defer_to_optimizer)

        @functools.wraps(orig_run_deferred_grad_sweep)
        def _patched_run_deferred_grad_sweep(self) -> None:
            flush_deferred_nemotron_dw1()
            flush_all_coalesced_dp_allreduce()
            if not getattr(self, "_nemotron_defer_expert_divide_active", False):
                return orig_run_deferred_grad_sweep(self)
            ep_cfg = require_ep_config(self._ep_config)
            if not ep_cfg.runs_post_backward_sweep or ep_cfg.sweep_reduces_across_replicas:
                return orig_run_deferred_grad_sweep(self)
            expert_params, _, _ = self._classify_deferred_params(ep_cfg)
            expert_divisor = ep_cfg.stage_world_size // ep_cfg.expert_tp_size
            present = [param for param in expert_params if param.grad is not None]
            deferred_opt = _nemotron_deferrable_expert_optimizer(self, ep_cfg, present, expert_divisor)
            if deferred_opt is None:
                return orig_run_deferred_grad_sweep(self)
            if not claim_optimizer_step(self, "_deferred_sweep_last_step"):
                raise RuntimeError(
                    f"_run_deferred_grad_sweep ran twice at global_step={self.state.global_step}: the expert "
                    f"SUM/world_size leg is not idempotent — a second pass halves every expert gradient."
                )
            deferred_opt.defer_grad_divisor(present, float(expert_divisor))
            self._nemotron_deferred_expert_divisor = (self.state, self.state.global_step, float(expert_divisor))

        @functools.wraps(orig_bucket_grad_shards)
        def _patched_bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
            buckets = orig_bucket_grad_shards(self, params)
            pending = getattr(_grad_norm_tls, "deferred_expert", None)
            if pending is not None and pending[0] is None:
                pending[0] = id(buckets["expert"])
            return buckets

        @functools.wraps(orig_compute_global_grad_norm)
        def _patched_compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
            deferred_div = getattr(self, "_nemotron_deferred_expert_divisor", None)
            self._nemotron_deferred_expert_divisor = None
            state = getattr(self, "state", None)
            if (
                deferred_div is None
                or state is None
                or deferred_div[0] is not state
                or deferred_div[1] != state.global_step
            ):
                return orig_compute_global_grad_norm(self, params)
            inv = 1.0 / deferred_div[2]
            prev = getattr(_grad_norm_tls, "deferred_expert", None)
            _grad_norm_tls.deferred_expert = [None, inv * inv]
            try:
                return orig_compute_global_grad_norm(self, params)
            finally:
                _grad_norm_tls.deferred_expert = prev

        setattr(_patched_global_norm_clip, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_run_deferred_grad_sweep, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_bucket_grad_shards, _DEFER_EXPERT_DIV_ATTR, True)
        setattr(_patched_compute_global_grad_norm, _DEFER_EXPERT_DIV_ATTR, True)
        clip_mixin._global_norm_clip = _patched_global_norm_clip
        clip_mixin._bucket_grad_shards = _patched_bucket_grad_shards
        clip_mixin._compute_global_grad_norm = _patched_compute_global_grad_norm
        sync_mixin._run_deferred_grad_sweep = _patched_run_deferred_grad_sweep
        changed = True

    return changed


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.causal_conv1d_fn,
        ("hidden_states", "weight", "bias", "activation", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.apply_mask_to_padding_states,
        ("hidden_states", "attention_mask"),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHAttention.forward,
        ("self", "hidden_states", "attention_mask", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHExperts.__init__, ("self", "config"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHMLP.__init__, ("self", "config", "intermediate_size", "kwargs"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(nemotron_modeling.NemotronHRMSNorm.forward, ("self", "hidden_states"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHBlock.forward,
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHModel.forward,
        ("self", "input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask", "kwargs"),
        patch,
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_attention_lora()
    _patch_mlp_lora()
    _patch_relu_squared_activations()
    _patch_rms_norm()
    _patch_gated_rms_norm()
    _patch_block_forward()
    _patch_model_tape_sac()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    _patch_grad_norm_and_expert_divide()
    register_kernel_warmup(warm_mamba2_ssd)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan (fused BF16 Triton SSD with Intra-Card-CP, post-unshard Mamba CUDA "
            "graphs, and per-group fp32 fallback), native F.rms_norm, gated RMSNorm, fused ReLU^2, zero-cast BF16 "
            "LoRA projections, TapeSAC (with slack-bounded async PCIe offload), 4/4 Split-Sandwich (with cross-layer "
            "deferred dW1 overlap) and dual-stream shared-expert overlap, coalesced async FP32 EP grad AllReduce, "
            "step-pipelined expert AdamWBF16, fused grad norm and deferred EP expert grad division, time-step limit, "
            "Radio's lambda1, and PEFT's Mamba target check to admit out_proj"
        )
