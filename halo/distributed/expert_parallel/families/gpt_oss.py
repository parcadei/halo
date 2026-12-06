"""EP layer for GptOss MoE (interleaved fused experts with bias, fused 2-GEMM grouped layout and bias-fused kernels)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.families.gptoss_sonic_moe import (
    EPGptOssSonicDispatchComputeCombine,
    GptOssSonicExpertFFN,
    resolve_quack_mode,
    sonic_moe_enabled,
    warm_gptoss_sonic_kernels,
)
from halo.distributed.expert_parallel.moe_layer.compute import _WARMUP_TOKENS
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.fused_add_rmsnorm import warm_fused_add_rmsnorm_kernels
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gptoss_moe_fused import (
    GptOssFusedGluBiasPacked,
    GptOssFusedGluBiasSplit,
    GptOssGatherPermute,
    GptOssWeightedUnpermuteBias,
    warm_gptoss_moe_kernels,
)
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _ROUTER_ATTR = "router"

    # GptOssDecoderLayer.forward adds mlp output linearly to the residual stream with no post-MLP norm,
    # so the recompute combine output's values are never read in backward and need not be cached across layers.
    _pure_add_combine_recompute: bool = True

    _BASE_EXPERT_ATTRS = (
        "gate_up_proj_gmm",
        "gate_up_proj_gmm_bias",
        "gate_up_proj",
        "gate_up_proj_bias",
        "gate_proj_gmm",
        "up_proj_gmm",
        "gate_proj_gmm_bias",
        "up_proj_gmm_bias",
        "gate_proj",
        "up_proj",
        "gate_proj_bias",
        "up_proj_bias",
        "down_proj",
        "down_proj_bias",
    )

    @property
    def _accepts_wire_padded_tokens(self) -> bool:
        return self._use_grouped_mm

    def _base_expert_named_params(self) -> list:
        return [(name, getattr(self, name)) for name in self._BASE_EXPERT_ATTRS if hasattr(self, name)]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_alpha = float(experts.alpha)
        self._gptoss_limit = float(experts.limit)
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is natively interleaved ``[g0,u0,g1,u1,...]``. Non-LoRA grouped GEMM retains the native
        interleaved layout in ``gate_up_proj`` (2 GEMMs instead of 3, zero load/save re-interleaving, and directly
        aligned with SM90 fused gated epilogues); ETP and expert-LoRA keep separate halves. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        if self._use_grouped_mm and self.ep_config.expert_lora is None:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone().contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone().contiguous())
        elif self._use_grouped_mm:
            gate, up = split_interleaved_gate_up(local_gate_up)
            self.gate_proj_gmm = nn.Parameter(gate.contiguous())
            self.up_proj_gmm = nn.Parameter(up.contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        logits_f32 = router_logits if router_logits.dtype is torch.float32 else router_logits.float()
        return F.softmax(logits_f32.gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        bias_c = bias if (bias is None or bias.dtype is router_input.dtype) else bias.to(router_input.dtype)
        logits = F.linear(router_input, self.router.weight, bias_c)
        experts, weights = self._biased_route(logits)
        experts_l = experts if experts.dtype is torch.long else experts.long()
        return logits, weights, experts_l

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                if experts.dtype is not torch.long:
                    experts = experts.long()
                if weights.dtype is not torch.float32:
                    weights = weights.float()
                experts, weights = self._replay_router_choice(logits, experts, weights)

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        logits_out = logits if logits.dtype == input_dtype else logits.to(input_dtype)
        return result.view(B, S, H), logits_out

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        elif hasattr(self, "gate_up_proj_gmm"):
            gu = self._proj_with_bias(idx, x, "gate_up_proj_gmm")
            gate, up = gu.chunk(2, dim=-1)
            gated = self._gptoss_glu(gate, up)
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _sonic_gate_up_weight_and_bias(self) -> tuple[nn.Parameter, nn.Parameter | None, bool]:
        """Return ``(gate_up_weight, gate_up_bias, interleaved)`` for packed grouped-MM / SonicMoE execution."""
        if hasattr(self, "gate_up_proj"):
            return self.gate_up_proj, getattr(self, "gate_up_proj_bias", None), True
        return self.gate_up_proj_gmm, getattr(self, "gate_up_proj_gmm_bias", None), False

    def _use_sonic_moe(self) -> bool:
        """True when this layer can execute the exact-adjoint SonicMoE / QuACK path (packed bf16/fp16/fp32
        grouped experts without expert-TP, expert-LoRA, or lowp fake/native quant)."""
        return (
            sonic_moe_enabled()
            and self._use_grouped_mm
            and (hasattr(self, "gate_up_proj") or hasattr(self, "gate_up_proj_gmm"))
            and self.expert_tp_size == 1
            and self._lowp is None
            and not self._expert_lora_attrs
            and fused_glu_enabled()
        )

    def _resolve_quack_mode(self, device: torch.device, dtype: torch.dtype) -> str:
        return resolve_quack_mode(
            device,
            dtype,
            num_experts=self.experts_per_rank,
            hidden=self.hidden_dim,
            intermediate=self._expert_intermediate_width(),
        )

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """Fuse DeepEP dispatch -> SonicMoE exact-adjoint experts -> combine into one autograd node outside
        gradient-checkpoint recompute scopes so backward overlaps async ``dispatch_backward`` with deferred
        ``dW2``/``dW1`` GEMMs. Inside GC scopes or at ``ep_size == 1``, fall back to the base dispatcher while
        still using :class:`GptOssSonicExpertFFN` inside :meth:`_compute_experts_grouped`."""
        if (
            not self._use_sonic_moe()
            or self.ep_size <= 1
            or active_recompute_scope() is not None
            or (self.training and in_backward_pass())
        ):
            return super()._dispatch_compute_combine(flat, experts, weights, input_dtype)

        self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
        self._record_expert_load(experts)
        if self._capture_routing:
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))

        flat = self._rank_uniform_dispatch_input(flat, weights)
        quack_mode = self._resolve_quack_mode(flat.device, input_dtype)
        w1, b1, interleaved = self._sonic_gate_up_weight_and_bias()
        return EPGptOssSonicDispatchComputeCombine.apply(
            flat,
            experts,
            weights,
            w1,
            self.down_proj,
            b1,
            getattr(self, "down_proj_bias", None),
            self,
            input_dtype,
            quack_mode,
            interleaved,
        )

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        already_warmed = self._expert_kernels_warmed
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if already_warmed or not self._use_grouped_mm:
            return
        wire_hidden = (
            getattr(self.dispatcher, "wire_hidden", hidden)
            if getattr(self.dispatcher, "needs_wire_pad", False)
            else hidden
        )
        has_interleaved = hasattr(self, "gate_up_proj")
        packed = has_interleaved or hasattr(self, "gate_up_proj_gmm")
        bias_param = (
            getattr(self, "gate_up_proj_bias", None)
            if has_interleaved
            else (
                getattr(self, "gate_up_proj_gmm_bias", None)
                if hasattr(self, "gate_up_proj_gmm")
                else getattr(self, f"{self._deinterleaved_gate_up_attrs()[0]}_bias", None)
            )
        )
        down_bias = getattr(self, "down_proj_bias", None)
        bias_dtype = (
            bias_param.dtype if bias_param is not None else (down_bias.dtype if down_bias is not None else dtype)
        )
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            warm_fused_add_rmsnorm_kernels(hidden, dtype, dtype, device)
            warm_gptoss_moe_kernels(
                _WARMUP_TOKENS,
                self.experts_per_rank,
                hidden,
                wire_hidden,
                self._expert_intermediate_width(),
                top_k,
                packed=packed,
                has_gate_up_bias=bias_param is not None,
                has_down_bias=down_bias is not None,
                alpha=self._gptoss_alpha,
                limit=self._gptoss_limit,
                device=device,
                dtype=dtype,
                bias_dtype=bias_dtype,
            )
            if self._use_sonic_moe():
                warm_gptoss_sonic_kernels(
                    _WARMUP_TOKENS,
                    self.experts_per_rank,
                    hidden,
                    wire_hidden,
                    self._expert_intermediate_width(),
                    top_k,
                    has_gate_up_bias=bias_param is not None,
                    has_down_bias=down_bias is not None,
                    alpha=self._gptoss_alpha,
                    limit=self._gptoss_limit,
                    device=device,
                    dtype=dtype,
                    bias_dtype=bias_dtype,
                    interleaved=has_interleaved,
                )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Sort (reading wire-padded tokens in place) -> exact-adjoint SonicMoE FFN (or fallback 2-GEMM
        bias-fused FFN) writing zero-tail wire-padded output directly."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        if self._use_sonic_moe():
            quack_mode = self._resolve_quack_mode(tokens.device, output_dtype)
            w1, b1, interleaved = self._sonic_gate_up_weight_and_bias()
            return GptOssSonicExpertFFN.apply(
                tokens,
                sorted_weights,
                w1,
                self.down_proj,
                b1,
                getattr(self, "down_proj_bias", None),
                sorted_token_idx,
                sorted_expert_ids,
                offs,
                inv_map,
                counts,
                self.hidden_dim,
                self._gptoss_alpha,
                self._gptoss_limit,
                output_dtype,
                quack_mode,
                self,
                interleaved,
            )
        wire_hidden = tokens.shape[-1]
        sorted_tokens = GptOssGatherPermute.apply(tokens, sorted_token_idx, inv_map, self.hidden_dim)

        with torch.amp.autocast("cuda", dtype=output_dtype):
            down_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

        if down_out.dtype != output_dtype:
            down_out = down_out.to(output_dtype)
        # Keep sorted_weights in fp32 (DeepEP's native wire dtype) to skip 3 fp32<->bf16 casts per layer;
        # the fused unpermute kernel loads weights as fp32 in both directions.
        return GptOssWeightedUnpermuteBias.apply(
            down_out,
            getattr(self, "down_proj_bias", None),
            sorted_weights,
            sorted_token_idx,
            sorted_expert_ids,
            offs,
            inv_map,
            wire_hidden,
        )

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Two grouped GEMMs (``gate_up_proj_gmm``, ``down_proj``) with bias-fused clamped SwiGLU; falls back to
        three GEMMs for ETP / expert-LoRA while still fusing gate/up bias + GLU. ``down_proj_bias`` is fused into
        :class:`GptOssWeightedUnpermuteBias`."""
        if hasattr(self, "gate_up_proj"):
            gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
            bias = getattr(self, "gate_up_proj_bias", None)
            if bias is not None:
                gate_up = gate_up + MoEExpertBiasGather.apply(bias, sorted_expert_ids)
            gate, up = split_interleaved_gate_up(gate_up)
            gated = self._gptoss_glu(gate, up)
            if gated.dtype != output_dtype:
                gated = gated.to(output_dtype)
            return self._expert_proj(gated, "down_proj", offs, output_dtype)

        if hasattr(self, "gate_up_proj_gmm"):
            gate_up = self._expert_proj(sorted_tokens, "gate_up_proj_gmm", offs, output_dtype)
            bias = getattr(self, "gate_up_proj_gmm_bias", None)
            if fused_glu_enabled():
                gated = GptOssFusedGluBiasPacked.apply(
                    gate_up, bias, sorted_expert_ids, offs, self._gptoss_alpha, self._gptoss_limit
                )
            else:
                if bias is not None:
                    gate_up = gate_up + MoEExpertBiasGather.apply(bias, sorted_expert_ids)
                gate, up = gate_up.chunk(2, dim=-1)
                gated = self._gptoss_glu(gate, up)
            if gated.dtype != output_dtype:
                gated = gated.to(output_dtype)
            return self._expert_proj(gated, "down_proj", offs, output_dtype)

        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate = self._expert_proj(sorted_tokens, gate_attr, offs, output_dtype)
        up = self._expert_proj(sorted_tokens, up_attr, offs, output_dtype)
        gate_bias = getattr(self, f"{gate_attr}_bias", None)
        up_bias = getattr(self, f"{up_attr}_bias", None)
        if fused_glu_enabled():
            gated = GptOssFusedGluBiasSplit.apply(
                gate, up, gate_bias, up_bias, sorted_expert_ids, offs, self._gptoss_alpha, self._gptoss_limit
            )
        else:
            if gate_bias is not None:
                gate = gate + MoEExpertBiasGather.apply(gate_bias, sorted_expert_ids)
            if up_bias is not None:
                up = up + MoEExpertBiasGather.apply(up_bias, sorted_expert_ids)
            gated = self._gptoss_glu(gate, up)
        if gated.dtype != output_dtype:
            gated = gated.to(output_dtype)
        return self._expert_proj(gated, "down_proj", offs, output_dtype)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Every path runs the same Triton kernel and differs only in how the halves reach it: interleaved
        ``gate_up_proj`` splits even/odd columns, while ``gate_up_proj_gmm`` / ETP store contiguous halves."""
        if hasattr(self, "gate_up_proj"):
            gate, up = split_interleaved_gate_up(gate_up)
        elif self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
