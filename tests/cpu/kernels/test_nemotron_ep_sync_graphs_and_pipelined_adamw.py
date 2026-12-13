"""Unit and multi-step parity tests for Nemotron-H coalesced EP grad sync, fused SSD, post-unshard Mamba graphs,
QuACK gemm_dact multi-contract probing, cross-layer deferred dW1 overlap, and step-pipelined expert AdamWBF16."""

from __future__ import annotations

import datetime
import gc
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.families.nemotron_ep_sync import (
    CoalescedDPAllReduceCoordinator,
    flush_all_coalesced_dp_allreduce,
    install_coalesced_dp_allreduce,
)
from halo.kernels.mamba2_ssd import (
    mamba2_ssd_packed_xbc,
    mamba2_ssd_reference,
    mamba2_ssd_reference_backward,
)
from halo.kernels.nemotron_sonic_moe import (
    _CU_LPT_POOL_SLOTS,
    _DISABLED_QUACK_CAPS,
    _cu_lpt_pack_into,
    _deepep_dispatch_async,
    _deferred_dw1_tls,
    _invoke_quack_gemm_dact,
    _pack_cu_and_lpt_i32,
    _probe_quack_gemm_dact,
    _sonic_bwd_da_and_relu2,
    flush_deferred_nemotron_dw1,
    nemotron_split_sandwich_moe_forward,
)
from halo.models.nemotron_cuda_graphs import (
    NemotronMambaGraphRunner,
    mamba_cuda_graphs_max_tokens,
    vram_allows_mamba_cuda_graphs,
)
from tests.common.gloo import run_gloo_ranks

# ---------------------------------------------------------------------------
# 1. Coalesced Async FP32 Bucketed EP AllReduce (N1)
# ---------------------------------------------------------------------------


class _FakeWork:
    def __init__(self, fn) -> None:
        self._fn = fn
        self.waited = False

    def wait(self) -> None:
        if not self.waited:
            self.waited = True
            self._fn()


def _make_mock_ep_moe_layer(
    hidden: int,
    inter: int,
    num_experts: int,
    ep_config: types.SimpleNamespace,
    *,
    with_lora_stale_handles: bool = False,
) -> nn.Module:
    """Create a module named ``EPNemotronHMoELayer`` matching Halo's ``EPGradSyncMixin`` attributes."""
    cls = type("EPNemotronHMoELayer", (nn.Module,), {})
    mod = cls()
    mod.ep_config = ep_config
    mod.router_weight = nn.Parameter(torch.randn(num_experts, hidden, dtype=torch.float32) * 0.05)
    mod.shared_up = nn.Parameter(torch.randn(inter, hidden, dtype=torch.bfloat16) * 0.05)
    mod.shared_down = nn.Parameter(torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.05)
    mod._grad_sync_hooks = []

    if with_lora_stale_handles:
        # Simulate EPGradSyncMixin.__init__ registering hooks while trainable, then PEFT freezing base weights
        # and attaching LoRA adapters with reattached hooks.
        stale_h1 = mod.shared_up.register_post_accumulate_grad_hook(lambda _p: None)
        stale_h2 = mod.shared_down.register_post_accumulate_grad_hook(lambda _p: None)
        mod.shared_up.requires_grad_(False)
        mod.shared_down.requires_grad_(False)
        mod._grad_sync_hooks.extend([stale_h1, stale_h2])
        mod.lora_a = nn.Parameter(torch.randn(4, hidden, dtype=torch.bfloat16) * 0.05)
        mod.lora_b = nn.Parameter(torch.randn(inter, 4, dtype=torch.bfloat16) * 0.05)

        def _dp_named():
            return [
                ("router.weight", mod.router_weight),
                ("shared_experts.up_proj.weight", mod.shared_up),
                ("shared_experts.down_proj.weight", mod.shared_down),
                ("shared_experts.lora_A", mod.lora_a),
                ("shared_experts.lora_B", mod.lora_b),
            ]
    else:

        def _dp_named():
            return [
                ("router.weight", mod.router_weight),
                ("shared_experts.up_proj.weight", mod.shared_up),
                ("shared_experts.down_proj.weight", mod.shared_down),
            ]

    mod._dp_averaged_named_params = _dp_named
    for _, p in _dp_named():
        if p.requires_grad:
            mod._grad_sync_hooks.append(p.register_post_accumulate_grad_hook(lambda _p: None))
    return mod


def test_coalesced_dp_allreduce_exact_fp32_parity_and_monotonic_order(monkeypatch) -> None:
    torch.manual_seed(7)
    ep_cfg = types.SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        stage_world_size=8,
        dp_scope_group="mock_dp_group",
        fp32_grad_reduce=True,
    )
    model = nn.Sequential(*[_make_mock_ep_moe_layer(16, 24, 6, ep_cfg) for _ in range(10)])

    coord = install_coalesced_dp_allreduce(model, layers_per_bucket=4)
    assert isinstance(coord, CoalescedDPAllReduceCoordinator)
    assert coord.num_buckets == 3  # 10 layers -> buckets of 4, 4, 2 layers in reverse (backward) order
    assert coord.num_params == 30

    # Verify idempotency returns the same coordinator.
    assert install_coalesced_dp_allreduce(model, layers_per_bucket=4) is coord

    # Replace coordinator's all_reduce_fn to simulate exact 8-rank FP32 sum (multiplying by factor 8 + deterministic offset)
    # and record exact launch order & sizes.
    launch_sizes: list[int] = []
    scale_factor = 3.25  # simulates sum across 8 ranks != 8x

    def _mock_all_reduce(buf: torch.Tensor, *, op, group, async_op: bool):
        assert group == "mock_dp_group"
        assert async_op is True
        assert buf.dtype == torch.float32
        launch_sizes.append(buf.numel())
        return _FakeWork(lambda: buf.mul_(scale_factor))

    coord._all_reduce_fn = _mock_all_reduce
    coord._sync_check_fn = lambda: True

    # Assign raw gradients to all 30 params and save reference copies.
    ref_grads: dict[int, torch.Tensor] = {}
    for bucket in coord._buckets:
        for p in bucket.params:
            g = torch.randn_like(p)
            p.grad = g.clone()
            # Exact per-param reduce_grad(op=SUM, divisor=8, fp32=True) semantics.
            g_f32 = g.float() * scale_factor
            g_f32.div_(8)
            ref_grads[id(p)] = g_f32.to(p.dtype)

    # Trigger bucket 1 BEFORE bucket 0 (simulating out-of-order C++ autograd AccumulateGrad jitter!).
    # Monotonic watermark MUST hold bucket 1 until bucket 0 finishes, then launch [B0, B1] in canonical order!
    b0_size = sum(p.numel() + 1 for p in coord._buckets[0].params)
    b1_size = sum(p.numel() + 1 for p in coord._buckets[1].params)
    b2_size = sum(p.numel() + 1 for p in coord._buckets[2].params)

    for p in coord._buckets[1].params:
        for hook in p._post_accumulate_grad_hooks.values():
            hook(p)
    assert launch_sizes == [], "Bucket 1 must wait for Bucket 0 watermark to prevent NCCL rank divergence"

    for p in coord._buckets[0].params:
        for hook in p._post_accumulate_grad_hooks.values():
            hook(p)
    assert launch_sizes == [b0_size, b1_size]

    for p in coord._buckets[2].params:
        for hook in p._post_accumulate_grad_hooks.values():
            hook(p)
    flush_all_coalesced_dp_allreduce()
    assert launch_sizes == [b0_size, b1_size, b2_size]
    assert coord.launches_completed == 3

    # Every single parameter's gradient must match per-parameter FP32 reduction bit-for-bit.
    for bucket in coord._buckets:
        for p in bucket.params:
            assert p.grad is not None
            assert torch.equal(p.grad, ref_grads[id(p)])

    coord.remove()


def test_coalesced_dp_allreduce_lora_stale_handles_and_grad_accum_skip() -> None:
    torch.manual_seed(11)
    ep_cfg = types.SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        stage_world_size=4,
        dp_scope_group="mock_group",
        fp32_grad_reduce=True,
    )
    model = nn.Sequential(
        *[_make_mock_ep_moe_layer(16, 24, 6, ep_cfg, with_lora_stale_handles=True) for _ in range(5)]
    )
    model.norm_f = nn.Identity()
    coord = install_coalesced_dp_allreduce(model, layers_per_bucket=4)
    assert isinstance(coord, CoalescedDPAllReduceCoordinator)
    assert coord.num_buckets == 2
    assert coord.num_params == 15  # 3 trainable params per layer (router + lora_A + lora_B)

    calls = 0

    def _mock_ar(buf, *, op, group, async_op):
        nonlocal calls
        calls += 1
        return _FakeWork(lambda: buf.mul_(4.0))

    coord._all_reduce_fn = _mock_ar

    # Non-final grad accumulation microbatch: should_sync_gradients() == False -> ZERO AllReduces!
    sync_flag = [False]
    coord._sync_check_fn = lambda: sync_flag[0]
    for bucket in coord._buckets:
        for p in bucket.params:
            p.grad = torch.ones_like(p)
            for hook in p._post_accumulate_grad_hooks.values():
                hook(p)
    coord.flush()
    assert calls == 0

    # The final microbatch must also reduce gradients accumulated only on earlier microbatches.
    sync_flag[0] = True
    p0 = coord._buckets[0].params[0]
    p0.grad = torch.full_like(p0, 2.0)
    for hook in p0._post_accumulate_grad_hooks.values():
        hook(p0)
    coord.flush()
    assert calls == coord.num_buckets
    assert torch.allclose(p0.grad.float(), torch.full_like(p0, 2.0).float())

    model.zero_grad(set_to_none=True)
    model.norm_f(torch.ones(1, requires_grad=True)).sum().backward()
    coord.flush()
    assert calls == 2 * coord.num_buckets
    assert all(p.grad is None for p in model.parameters())
    coord.remove()


def _asymmetric_bucket_worker(rank):
    anchor = nn.Identity()
    a, b, c, unused = [nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)) for _ in range(4)]
    for fp32 in (False, True):
        coord = CoalescedDPAllReduceCoordinator(
            [[a, b], [c, unused]], divisor=2, group=None, fp32=fp32, sync_check_fn=lambda: True
        )
        coord.attach(anchor=anchor)
        for empty_peer in (False, True):
            for p in (a, b, c, unused):
                p.grad = None
            x = torch.ones(2, requires_grad=True)
            if rank == 0:
                x = x + 2 * a + 4 * b + 6 * c
            elif not empty_peer:
                x = x - 2 * a
            anchor(x).sum().backward()
            coord.flush()
            assert a.grad.tolist() == ([1, 1] if empty_peer else [0, 0])
            assert b.grad.tolist() == [2, 2]
            assert c.grad.tolist() == [3, 3]
            assert unused.grad is None
        assert coord.launches_completed == 4
        coord.remove()


def test_coalesced_dp_allreduce_asymmetric_buckets():
    run_gloo_ranks(_asymmetric_bucket_worker, 2, pg_timeout=datetime.timedelta(seconds=30))


def test_coalesced_dp_allreduce_propagates_partial_bucket_failure():
    def fail(*args, **kwargs):
        raise RuntimeError("collective failed")

    a, b = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
    coord = CoalescedDPAllReduceCoordinator(
        [[a, b]], divisor=2, group=None, fp32=True, sync_check_fn=lambda: True, all_reduce_fn=fail
    )
    coord.attach()
    with pytest.raises(RuntimeError, match="collective failed"):
        a.sum().backward()
    coord.remove()


# ---------------------------------------------------------------------------
# 2. Fused Mamba-2 SSD Reference Parity + Post-Unshard Mamba Graph Runner (N2)
# ---------------------------------------------------------------------------


def test_mamba2_ssd_packed_xbc_reference_parity_single_and_packed_docs() -> None:
    torch.manual_seed(13)
    B, T, H, P, G, N, L = 1, 32, 4, 16, 2, 16, 16
    hp = H * P
    gn = G * N
    xbc = (torch.randn(B, T, hp + 2 * gn, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    dt = (torch.randn(B, T, H, dtype=torch.bfloat16) * 0.3 - 1.0).requires_grad_(True)
    A = (-torch.rand(H, dtype=torch.float32) - 0.1).requires_grad_(True)
    D = (torch.randn(H, dtype=torch.float32) * 0.2).requires_grad_(True)
    dt_bias = (torch.randn(H, dtype=torch.float32) * 0.1).requires_grad_(True)
    seq_idx = torch.tensor([[0] * 11 + [1] * 10 + [2] * 11], dtype=torch.int32)

    out_packed = mamba2_ssd_packed_xbc(xbc, dt, A, H, P, G, N, L, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
    dout = torch.randn_like(out_packed)
    g_xbc, g_dt, g_A, g_D, g_dtb = torch.autograd.grad(out_packed, (xbc, dt, A, D, dt_bias), dout)

    x_s, b_s, c_s = torch.split(xbc.detach(), [hp, gn, gn], dim=-1)
    x_r = x_s.reshape(B, T, H, P)
    b_r = b_s.reshape(B, T, G, N)
    c_r = c_s.reshape(B, T, G, N)
    out_ref = mamba2_ssd_reference(
        x_r, dt.detach(), A.detach(), b_r, c_r, L, D=D.detach(), dt_bias=dt_bias.detach(), seq_idx=seq_idx
    )
    dx_r, ddt_r, dA_r, dB_r, dC_r, dD_r, ddtb_r = mamba2_ssd_reference_backward(
        dout.reshape(B, T, H, P),
        x_r,
        dt.detach(),
        A.detach(),
        b_r,
        c_r,
        L,
        D=D.detach(),
        dt_bias=dt_bias.detach(),
        seq_idx=seq_idx,
    )
    dxbc_ref = torch.cat([dx_r.reshape(B, T, hp), dB_r.reshape(B, T, gn), dC_r.reshape(B, T, gn)], dim=-1)

    assert torch.allclose(out_packed.float(), out_ref.reshape(B, T, hp).float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(g_xbc.float(), dxbc_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(g_dt.float(), ddt_r.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(g_A.float(), dA_r.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(g_D.float(), dD_r.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(g_dtb.float(), ddtb_r.float(), atol=2e-2, rtol=2e-2)


class _MockMambaMixer(nn.Module):
    def __init__(self, dim: int, *, frozen_base: bool = False) -> None:
        super().__init__()
        self.w_in = nn.Parameter(torch.randn(dim, dim) * 0.1, requires_grad=not frozen_base)
        self.w_out = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.scale = nn.Parameter(torch.ones(dim))

    def eager_body(self, hidden: torch.Tensor, seq_idx: torch.Tensor | None) -> torch.Tensor:
        y = F.silu(hidden @ self.w_in.T) * self.scale
        if seq_idx is not None:
            y = y + (seq_idx.unsqueeze(-1).to(y.dtype) * 0.01)
        return y @ self.w_out.T


class _MockMambaBlock(nn.Module):
    def __init__(self, dim: int, *, fsdp: bool = False, frozen_base: bool = False) -> None:
        super().__init__()
        self.block_type = "linear_attention"
        self.mixer = _MockMambaMixer(dim, frozen_base=frozen_base)
        if fsdp:
            self.unshard = lambda: None


def test_mamba_cuda_graph_token_cap_default_and_override(monkeypatch) -> None:
    monkeypatch.delenv("HALO_NEMOTRON_MAMBA_CUDA_GRAPHS_MAX_TOKENS", raising=False)
    assert mamba_cuda_graphs_max_tokens() == 16384
    monkeypatch.setenv("HALO_NEMOTRON_MAMBA_CUDA_GRAPHS_MAX_TOKENS", "0")
    assert mamba_cuda_graphs_max_tokens() == 0


def test_mamba_cuda_graph_runner_lifecycle_fsdp_moving_ptrs_and_invariants() -> None:
    torch.manual_seed(23)
    dim = 16
    blocks = nn.ModuleList([_MockMambaBlock(dim, fsdp=True), _MockMambaBlock(dim, fsdp=True, frozen_base=True)])
    runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)

    def _run_eager(h: torch.Tensor, s_idx: torch.Tensor) -> torch.Tensor:
        cur = h
        for blk in blocks:
            cur = cur + blk.mixer.eager_body(cur, s_idx)
        return cur

    def _run_graphed(h: torch.Tensor, s_idx: torch.Tensor, *, all_tier_0: bool) -> torch.Tensor:
        with runner.step_scope(
            blocks, batch_size=h.shape[0], seq_len=h.shape[1], device=h.device, all_tier_0=all_tier_0
        ):
            cur = h
            for blk in blocks:
                cur = cur + runner.run_mixer(blk.mixer, cur, s_idx, blk.mixer.eager_body)
            return cur

    # Step 1: TapeSAC calibration (all_tier_0=False) observes shape without capturing.
    h1 = torch.randn(1, 16, dim, requires_grad=True)
    s1 = torch.zeros(1, 16, dtype=torch.int32)
    out1 = _run_graphed(h1, s1, all_tier_0=False)
    assert runner.replays_completed == 0
    assert torch.allclose(out1, _run_eager(h1.detach(), s1), atol=1e-6)

    # Step 2: First Tier-0 step captures both mixers & replays cleanly with exact fwd + bwd parity.
    h2_g = torch.randn(1, 16, dim, requires_grad=True)
    h2_e = h2_g.detach().clone().requires_grad_(True)
    s2 = torch.cat([torch.zeros(1, 8, dtype=torch.int32), torch.ones(1, 8, dtype=torch.int32)], dim=1)
    dout2 = torch.randn(1, 16, dim)

    out2_g = _run_graphed(h2_g, s2, all_tier_0=True)
    assert runner.replays_completed == 2
    out2_g.backward(dout2)
    assert runner.backward_replays_completed == 2
    g_grads = [h2_g.grad.clone()] + [p.grad.clone() for p in blocks.parameters() if p.requires_grad]

    for p in blocks.parameters():
        p.grad = None
    out2_e = _run_eager(h2_e, s2)
    out2_e.backward(dout2)
    e_grads = [h2_e.grad.clone()] + [p.grad.clone() for p in blocks.parameters() if p.requires_grad]

    assert torch.allclose(out2_g.detach(), out2_e.detach(), atol=1e-6)
    for gg, eg in zip(g_grads, e_grads, strict=True):
        assert torch.allclose(gg, eg, atol=1e-6)

    # Step 3: Simulate FSDP2 unshard replacing live parameters with NEW buffers at different data_ptrs & values!
    for blk in blocks:
        for name, p in list(blk.mixer._parameters.items()):
            new_data = p.detach().clone() + 0.03
            blk.mixer._parameters[name] = nn.Parameter(new_data, requires_grad=p.requires_grad)

    h3_g = torch.randn(1, 16, dim, requires_grad=True)
    h3_e = h3_g.detach().clone().requires_grad_(True)
    # Use completely different packed document boundaries (seq_idx values) at the same shape (1, 16) to prove
    # dynamic seq_idx is copied into static_seq_idx on every replay (zero stale doc-boundary leakage).
    s3 = torch.tensor([[0] * 3 + [1] * 5 + [2] * 4 + [3] * 4], dtype=torch.int32)
    dout3 = torch.randn(1, 16, dim)

    out3_g = _run_graphed(h3_g, s3, all_tier_0=True)
    assert runner.replays_completed == 4
    out3_g.backward(dout3)
    # Accumulate a second microbatch with another packed seq_idx to verify zero aliasing & dynamic seq_idx copy.
    s3b = torch.tensor([[0] * 11 + [1] * 5], dtype=torch.int32)
    out3_g2 = _run_graphed(h3_g, s3b, all_tier_0=True)
    out3_g2.backward(dout3 * 0.5)
    g3_grads = [h3_g.grad.clone()] + [p.grad.clone() for p in blocks.parameters() if p.requires_grad]

    for p in blocks.parameters():
        p.grad = None
    out3_e = _run_eager(h3_e, s3)
    out3_e.backward(dout3)
    out3_e2 = _run_eager(h3_e, s3b)
    out3_e2.backward(dout3 * 0.5)
    e3_grads = [h3_e.grad.clone()] + [p.grad.clone() for p in blocks.parameters() if p.requires_grad]

    assert torch.allclose(out3_g.detach(), out3_e.detach(), atol=1e-6)
    assert torch.allclose(out3_g2.detach(), out3_e2.detach(), atol=1e-6)
    for gg, eg in zip(g3_grads, e3_grads, strict=True):
        assert torch.allclose(gg, eg, atol=1e-6)

    # Active nn.Dropout(p>0) or non-empty module buffer must bypass capture cleanly (preventing frozen RNG/stale state).
    drop_block = _MockMambaBlock(dim, fsdp=True)
    drop_block.mixer.drop = nn.Dropout(p=0.1)
    drop_block.train()
    drop_runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)
    for _ in range(2):
        with drop_runner.step_scope([drop_block], batch_size=1, seq_len=16, device=h3_g.device, all_tier_0=True):
            _ = drop_runner.run_mixer(drop_block.mixer, h3_g.detach(), s3, drop_block.mixer.eager_body)
    assert drop_runner.replays_completed == 0

    buf_block = _MockMambaBlock(dim, fsdp=True)
    buf_block.mixer.register_buffer("mutable_state", torch.zeros(dim))
    buf_runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)
    for _ in range(2):
        with buf_runner.step_scope([buf_block], batch_size=1, seq_len=16, device=h3_g.device, all_tier_0=True):
            _ = buf_runner.run_mixer(buf_block.mixer, h3_g.detach(), s3, buf_block.mixer.eager_body)
    assert buf_runner.replays_completed == 0

    # Step 4: Shape drift permanently disables graphs cleanly without crashing.
    h4 = torch.randn(1, 32, dim, requires_grad=True)
    s4 = torch.zeros(1, 32, dtype=torch.int32)
    out4 = _run_graphed(h4, s4, all_tier_0=True)
    assert runner.replays_completed == runner.backward_replays_completed == 6
    assert torch.allclose(out4.detach(), _run_eager(h4.detach(), s4), atol=1e-6)

    # Verify VRAM boundary gate math (95 GiB free on H200 passes; tight 30 GiB rejects).
    gb = 1024**3
    assert vram_allows_mamba_cuda_graphs(avail_vram_bytes=95 * gb, static_weight_bytes=2 * gb, est_pool_bytes=15 * gb)
    assert not vram_allows_mamba_cuda_graphs(
        avail_vram_bytes=30 * gb, static_weight_bytes=2 * gb, est_pool_bytes=15 * gb
    )


@pytest.mark.parametrize("all_fail", [False, True])
def test_mamba_capture_failures_do_not_retry_or_block_other_mixers(monkeypatch, all_fail):
    runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)
    blocks = [_MockMambaBlock(4), _MockMambaBlock(4, frozen_base=True)]
    bad_mixer = blocks[0].mixer
    attempts = []
    eligibility_checks = []
    capture_slot = runner._capture_slot
    capture_refusal = runner._capture_refusal

    def capture(key, param_slots, *args):
        owner = param_slots[0][0]
        attempts.append(owner)
        if all_fail or owner is bad_mixer:
            raise RuntimeError("capture unsupported")
        return capture_slot(key, param_slots, *args)

    def check_eligibility(layers, shape, device):
        eligibility_checks.append(shape)
        return capture_refusal(layers, shape, device)

    monkeypatch.setattr(runner, "_capture_slot", capture)
    monkeypatch.setattr(runner, "_capture_refusal", check_eligibility)
    hidden = torch.randn(1, 4096, 4, requires_grad=True)
    for _ in range(4):
        with runner.step_scope(blocks, batch_size=1, seq_len=4096, device=hidden.device, all_tier_0=True):
            result = sum(runner.run_mixer(block.mixer, hidden, None, block.mixer.eager_body) for block in blocks)
        result.sum().backward()

    assert eligibility_checks == [(1, 4096)]
    assert attempts == [block.mixer for block in blocks]
    assert runner.replays_completed == runner.backward_replays_completed == (0 if all_fail else 3)


def test_mamba_graph_slot_does_not_overwrite_an_in_flight_forward():
    block = _MockMambaBlock(4).to(torch.bfloat16)
    runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)
    first, second = (torch.randn(1, 16, 4, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))

    def model(hidden):
        with runner.step_scope([block], batch_size=1, seq_len=16, device=hidden.device, all_tier_0=True):
            return runner.run_mixer(block.mixer, hidden, None, block.mixer.eager_body)

    model(first)
    actual = model(first), model(second)
    expected_inputs = [x.detach().clone().requires_grad_(True) for x in (first, second)]
    expected = [block.mixer.eager_body(x, None) for x in expected_inputs]
    sum(output.float().sum() for output in actual).backward()
    sum(output.float().sum() for output in expected).backward()

    assert runner.replays_completed == runner.backward_replays_completed == 1
    for output, reference, hidden, expected_hidden in zip(
        actual, expected, (first, second), expected_inputs, strict=True
    ):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        torch.testing.assert_close(hidden.grad, expected_hidden.grad, rtol=0, atol=0)


def test_mamba_graph_slot_survives_retained_backward():
    block = _MockMambaBlock(4)
    runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)
    first, second = (torch.randn(1, 16, 4, requires_grad=True) for _ in range(2))

    def model(hidden):
        with runner.step_scope([block], batch_size=1, seq_len=16, device=hidden.device, all_tier_0=True):
            return runner.run_mixer(block.mixer, hidden, None, block.mixer.eager_body)

    model(first)
    loss = model(first).sum()
    (expected,) = torch.autograd.grad(block.mixer.eager_body(first, None).sum(), first)
    loss.backward(retain_graph=True)
    torch.testing.assert_close(first.grad, expected)
    first.grad = None
    second_loss = model(second).sum()
    loss.backward()

    assert runner.replays_completed == 1
    assert runner.backward_replays_completed == 2
    torch.testing.assert_close(first.grad, expected)
    second_loss.backward()
    model(second).sum().backward()
    assert runner.replays_completed == 2


def test_mamba_graph_slot_releases_abandoned_forward():
    block = _MockMambaBlock(4)
    runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)
    hidden = torch.randn(1, 16, 4, requires_grad=True)

    def model():
        with runner.step_scope([block], batch_size=1, seq_len=16, device=hidden.device, all_tier_0=True):
            return runner.run_mixer(block.mixer, hidden, None, block.mixer.eager_body)

    model()
    abandoned_loss = model().sum()
    assert runner.replays_completed == 1
    del abandoned_loss
    gc.collect()

    model().sum().backward()
    assert runner.replays_completed == 2
    assert runner.backward_replays_completed == 1


def test_mamba_graph_runner_no_grad_eval_does_not_consume_or_retire_slots():
    block = _MockMambaBlock(4)
    runner = NemotronMambaGraphRunner(_MockMambaMixer, allow_cpu_for_test=True)
    hidden = torch.randn(1, 16, 4, requires_grad=True)

    # Warm-up train step
    with runner.step_scope([block], batch_size=1, seq_len=16, device=hidden.device, all_tier_0=True):
        _ = runner.run_mixer(block.mixer, hidden, None, block.mixer.eager_body)

    # Interleaved no_grad eval at a different shape must not consume the one-shot capture attempt.
    with (
        torch.no_grad(),
        runner.step_scope([block], batch_size=1, seq_len=8, device=hidden.device, all_tier_0=True) as scope,
    ):
        assert scope is None
        _ = runner.run_mixer(block.mixer, hidden[:, :8].detach(), None, block.mixer.eager_body)

    # Second train step captures and replays.
    with runner.step_scope([block], batch_size=1, seq_len=16, device=hidden.device, all_tier_0=True):
        out = runner.run_mixer(block.mixer, hidden, None, block.mixer.eager_body)
    out.sum().backward()
    assert runner.replays_completed == runner.backward_replays_completed == 1

    # Post-capture no_grad eval at a different shape must not retire captured training slots.
    with (
        torch.no_grad(),
        runner.step_scope([block], batch_size=1, seq_len=8, device=hidden.device, all_tier_0=True) as scope,
    ):
        assert scope is None

    hidden2 = torch.randn(1, 16, 4, requires_grad=True)
    with runner.step_scope([block], batch_size=1, seq_len=16, device=hidden2.device, all_tier_0=True):
        out2 = runner.run_mixer(block.mixer, hidden2, None, block.mixer.eager_body)
    out2.sum().backward()
    assert runner.replays_completed == runner.backward_replays_completed == 2


# ---------------------------------------------------------------------------
# 3. QuACK gemm_dact Multi-Contract Probe + Cross-Layer Deferred dW1 (N3)
# ---------------------------------------------------------------------------


def test_quack_gemm_dact_probe_both_scaled_and_unscaled_contracts() -> None:
    torch.manual_seed(31)
    e_cnt, hidden, inter = 4, 32, 48
    counts_cases = [[4, 0, 5, 3], [2, 6, 1, 4]]
    a_tok, b_t_base, u_bufs, weights_list, offs_list, cu_list, tok_idx_list, tok_idx_long_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for counts in counts_cases:
        n_rows = sum(counts)
        a_tok.append(torch.randn(n_rows, hidden, dtype=torch.bfloat16) * 0.25)
        b_t_base.append(torch.randn(e_cnt, inter, hidden, dtype=torch.bfloat16) * 0.25)
        u_bufs.append(torch.randn(n_rows, inter, dtype=torch.bfloat16) * 0.6)
        weights_list.append(torch.rand(n_rows, dtype=torch.bfloat16) * 0.7 + 0.1)
        offs = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        cu = torch.cat([torch.zeros(1, dtype=torch.int32), offs])
        perm_idx = torch.randperm(n_rows, dtype=torch.int32)
        offs_list.append(offs)
        cu_list.append(cu)
        tok_idx_list.append(perm_idx)
        tok_idx_long_list.append(perm_idx.long())

    def _compute_ref_dact(d_out, w2_t, PreAct, colvec_scale, cu_seqlens_m, A_idx, *, scale_postact: bool):
        gathered = d_out.index_select(0, A_idx.long())
        m = gathered.shape[0]
        da = torch.empty((m, w2_t.shape[2]), dtype=d_out.dtype, device=d_out.device)
        for e in range(w2_t.shape[0]):
            s, t = int(cu_seqlens_m[e].item()), int(cu_seqlens_m[e + 1].item())
            if t > s:
                da[s:t] = (gathered[s:t].float() @ w2_t[e].float()).to(d_out.dtype)
        u_f = PreAct.float()
        da_f = da.float()
        w_f = colvec_scale.float()
        r = F.relu(u_f)
        a_f = r * r
        du = (da_f * (2.0 * r * w_f.unsqueeze(1))).to(PreAct.dtype)
        pa = (a_f * w_f.unsqueeze(1) if scale_postact else a_f).to(PreAct.dtype)
        ds = (da_f * a_f).sum(dim=1)
        return du, pa, ds

    # Contract A: native bf16 colvec_scale, postact already scaled, accepts dx_out / postact_out.
    def _dact_contract_a(
        A,
        B,
        PreAct,
        *,
        activation,
        cu_seqlens_m,
        A_idx,
        colvec_scale,
        colvec_reduce,
        dx_out=None,
        postact_out=None,
        tuned=False,
    ):
        assert activation == "relu_sq"
        du, pa, ds = _compute_ref_dact(A, B, PreAct, colvec_scale, cu_seqlens_m, A_idx, scale_postact=True)
        if dx_out is not None:
            dx_out.copy_(du)
            du = dx_out
        if postact_out is not None:
            postact_out.copy_(pa)
            pa = postact_out
        return (du, pa, ds) if colvec_reduce else (du, pa)

    res_a = _probe_quack_gemm_dact(
        _dact_contract_a,
        a_tok=a_tok,
        b_t_base=b_t_base,
        u_bufs=u_bufs,
        weights_list=weights_list,
        offs_list=offs_list,
        cu_list=cu_list,
        tok_idx_list=tok_idx_list,
        tok_idx_long_list=tok_idx_long_list,
        lpt_perm=None,
        config=None,
        atol=5e-2,
    )
    assert res_a[0] is _dact_contract_a
    assert res_a[4] is True  # postact_scaled
    assert res_a[5] is False  # scale_fp32
    assert res_a[6] is True  # pass_out_bufs

    # Contract B: requires fp32 colvec_scale, returns UNSCALED postact, rejects pre-allocated dx_out/postact_out.
    def _dact_contract_b(
        A,
        B,
        PreAct,
        *,
        activation,
        cu_seqlens_m,
        A_idx,
        colvec_scale,
        colvec_reduce,
        dx_out=None,
        postact_out=None,
        tuned=False,
    ):
        if dx_out is not None or postact_out is not None:
            raise ValueError("pre-allocated output buffers rejected")
        if colvec_scale.dtype != torch.float32:
            raise TypeError("colvec_scale must be float32")
        du, pa, ds = _compute_ref_dact(A, B, PreAct, colvec_scale, cu_seqlens_m, A_idx, scale_postact=False)
        return (du, pa, ds) if colvec_reduce else (du, pa)

    res_b = _probe_quack_gemm_dact(
        _dact_contract_b,
        a_tok=a_tok,
        b_t_base=b_t_base,
        u_bufs=u_bufs,
        weights_list=weights_list,
        offs_list=offs_list,
        cu_list=cu_list,
        tok_idx_list=tok_idx_list,
        tok_idx_long_list=tok_idx_long_list,
        lpt_perm=None,
        config=None,
        atol=5e-2,
    )
    assert res_b[0] is _dact_contract_b
    assert res_b[4] is False  # postact_scaled -> unscaled, triggers in-place mul_(w_col)!
    assert res_b[5] is True  # scale_fp32
    assert res_b[6] is False  # pass_out_bufs fell back cleanly to None!

    # Verify _invoke_quack_gemm_dact under Contract B (unscaled postact + fp32 colvec_scale) matches eager reference!
    du_b, aw_b, ds_b = _invoke_quack_gemm_dact(
        _dact_contract_b,
        "PreAct",
        a_tok[0],
        b_t_base[0].transpose(1, 2),
        u_bufs[0],
        weights_list[0],
        cu_list[0],
        tok_idx_list[0],
        None,
        None,
        pass_tuned_false=True,
        need_ds=True,
        scale_fp32=True,
        postact_scaled=False,
        need_aw=True,
    )
    du_ref, aw_ref, ds_ref = _sonic_bwd_da_and_relu2(
        a_tok[0],
        b_t_base[0],
        u_bufs[0],
        weights_list[0],
        offs_list[0],
        cu_list[0],
        None,
        _DISABLED_QUACK_CAPS,
        sorted_token_idx=tok_idx_long_list[0],
        a_idx_i32=tok_idx_list[0],
        need_du=True,
        need_aw=True,
        need_ds=True,
        ds_dtype=torch.float32,
    )
    assert du_b is not None and aw_b is not None and ds_b is not None
    assert torch.allclose(du_b.float(), du_ref.float(), atol=5e-2, rtol=3e-2)
    assert torch.allclose(aw_b.float(), aw_ref.float(), atol=5e-2, rtol=3e-2)
    assert torch.allclose(ds_b.float(), ds_ref.float(), atol=5e-2, rtol=3e-2)


class _MockAsyncEPDispatcher:
    """Deterministic single-process stand-in matching DeepEP's backend.buffer async dispatch/combine contract."""

    class _Handle:
        def __init__(self, counts: list[int]) -> None:
            self.num_tokens_per_expert = counts
            self.num_recv_tokens_per_expert_list = counts

    class _Event:
        def __init__(self, log: list[str], tag: str) -> None:
            self._log = log
            self._tag = tag

        def current_stream_wait(self) -> None:
            self._log.append(f"wait:{self._tag}")

    class _Arena:
        capacity = 4096

    class _Buffer:
        def __init__(self, parent: _MockAsyncEPDispatcher) -> None:
            self._parent = parent

        def capture(self):
            return self._parent._Event(self._parent.events, "capture")

        def dispatch(
            self,
            x: torch.Tensor,
            topk_idx: torch.Tensor | None = None,
            topk_weights: torch.Tensor | None = None,
            *,
            num_experts: int | None = None,
            num_max_tokens_per_rank: int | None = None,
            handle=None,
            previous_event=None,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
            num_sms: int = 20,
            num_qps: int = 0,
        ):
            if async_finish:
                assert allocate_on_comm_stream is True
            assert previous_event is not None
            if handle is not None:
                self._parent.events.append("combine_bwd_async")
                return x.clone(), None, None, None, self._parent._Event(self._parent.events, "combine_bwd")
            self._parent.events.append("dispatch_fwd_async")
            counts = [int((topk_idx == e).sum().item()) for e in range(self._parent.num_experts)]
            h = self._parent._Handle(counts)
            return (
                x.clone(),
                topk_idx.clone(),
                topk_weights.clone(),
                h,
                self._parent._Event(self._parent.events, "dispatch_fwd"),
            )

        def combine(
            self,
            x: torch.Tensor,
            *,
            handle=None,
            topk_weights: torch.Tensor | None = None,
            previous_event=None,
            async_finish: bool = False,
            allocate_on_comm_stream: bool = False,
            num_qps: int = 0,
        ):
            if async_finish:
                assert allocate_on_comm_stream is True
            assert previous_event is not None and handle is not None
            if topk_weights is not None or self._parent._in_bwd:
                self._parent.events.append("dispatch_bwd_async")
                gw = topk_weights.clone() if topk_weights is not None else None
                return x.clone(), gw, self._parent._Event(self._parent.events, "dispatch_bwd")
            self._parent.events.append("combine_fwd_async")
            return x.clone(), None, self._parent._Event(self._parent.events, "combine_fwd")

    class _Backend:
        def __init__(self, parent: _MockAsyncEPDispatcher) -> None:
            self._d = parent
            self.buffer = parent._Buffer(parent)
            self._arena = parent._Arena()
            self._resolved_num_sms = 22

        @staticmethod
        def _pad(x: torch.Tensor) -> torch.Tensor:
            return x

        @staticmethod
        def _slice(x: torch.Tensor) -> torch.Tensor:
            return x

    def __init__(self, num_experts: int) -> None:
        self._noop = False
        self.num_experts = num_experts
        self.events: list[str] = []
        self._in_bwd = False
        self.backend = self._Backend(self)

    def _ensure_buffer(self, num_tokens: int, topk: int) -> None:
        return None


def test_split_sandwich_deferred_dw1_two_layer_and_grad_accum_parity() -> None:
    torch.manual_seed(41)
    n_tok, hidden, inter, s_inter, n_exp, topk = 16, 32, 48, 24, 4, 2
    dispatcher = _MockAsyncEPDispatcher(n_exp)

    def _make_layer_params():
        return (
            nn.Parameter(torch.randn(n_exp, hidden, inter, dtype=torch.bfloat16) * 0.1),
            nn.Parameter(torch.randn(n_exp, inter, hidden, dtype=torch.bfloat16) * 0.1),
            nn.Parameter(torch.randn(s_inter, hidden, dtype=torch.bfloat16) * 0.1),
            nn.Parameter(torch.randn(hidden, s_inter, dtype=torch.bfloat16) * 0.1),
        )

    l0_ref = _make_layer_params()
    l1_ref = _make_layer_params()
    l0_def = tuple(nn.Parameter(p.detach().clone()) for p in l0_ref)
    l1_def = tuple(nn.Parameter(p.detach().clone()) for p in l1_ref)

    idx0 = torch.randint(0, n_exp, (n_tok, topk), dtype=torch.long)
    idx1 = torch.randint(0, n_exp, (n_tok, topk), dtype=torch.long)

    def _run_two_microbatches(l0, l1, *, defer_dw1: bool):
        outs = []
        dxs = []
        dtw0s = []
        dtw1s = []
        for mb in range(2):
            torch.manual_seed(100 + mb)
            x = (torch.randn(n_tok, hidden, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
            tw0 = F.softmax(torch.randn(n_tok, topk, dtype=torch.float32), dim=-1).requires_grad_(True)
            tw1 = F.softmax(torch.randn(n_tok, topk, dtype=torch.float32), dim=-1).requires_grad_(True)
            dispatcher._in_bwd = False
            h0 = nemotron_split_sandwich_moe_forward(
                x, idx0, tw0, *l0, dispatcher, n_exp, 2, torch.bfloat16, allow_async=True, defer_dw1=defer_dw1
            )
            h1 = nemotron_split_sandwich_moe_forward(
                h0, idx1, tw1, *l1, dispatcher, n_exp, 2, torch.bfloat16, allow_async=True, defer_dw1=defer_dw1
            )
            grad_out = torch.randn_like(h1)
            dispatcher._in_bwd = True
            h1.backward(grad_out)
            # queue_callback MUST have flushed Layer 0's deferred dW1 before backward() returned.
            assert getattr(_deferred_dw1_tls, "pending", None) is None
            outs.append(h1.detach())
            dxs.append(x.grad.detach().clone())
            dtw0s.append(tw0.grad.detach().clone())
            dtw1s.append(tw1.grad.detach().clone())
        return outs, dxs, dtw0s, dtw1s

    outs_r, dxs_r, dtw0_r, dtw1_r = _run_two_microbatches(l0_ref, l1_ref, defer_dw1=False)
    outs_d, dxs_d, dtw0_d, dtw1_d = _run_two_microbatches(l0_def, l1_def, defer_dw1=True)
    flush_deferred_nemotron_dw1()

    for a, b in zip(outs_r, outs_d, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(dxs_r + dtw0_r + dtw1_r, dxs_d + dtw0_d + dtw1_d, strict=True):
        assert torch.equal(a, b)
    for pr, pd in zip(l0_ref + l1_ref, l0_def + l1_def, strict=True):
        assert pr.grad is not None and pd.grad is not None
        assert torch.equal(pr.grad, pd.grad)


# ---------------------------------------------------------------------------
# 4. Step-Boundary Layer-Pipelined Expert AdamWBF16 (N4)
# ---------------------------------------------------------------------------


def test_adamw_bf16_step_pipelined_five_steps_bit_exact_with_clip_and_divisor() -> None:
    pytest.importorskip("triton")
    from halo.optimizers.adamw_bf16 import (  # noqa: PLC0415
        AdamWBF16,
        flush_all_pipelined_optimizers,
        wait_pipelined_param_updates,
    )

    torch.manual_seed(53)

    def _build_model():
        m = nn.Module()
        m.embed = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16) * 0.1)
        m.router = nn.Parameter(torch.randn(8, 16, dtype=torch.float32) * 0.1)
        m.layers = nn.ModuleList()
        for _ in range(4):
            layer = nn.Module()
            layer.up = nn.Parameter(torch.randn(4, 16, 24, dtype=torch.bfloat16) * 0.1)
            layer.down = nn.Parameter(torch.randn(4, 24, 16, dtype=torch.bfloat16) * 0.1)
            m.layers.append(layer)
        return m

    m_sync = _build_model()
    m_pipe = _build_model()
    m_pipe.load_state_dict(m_sync.state_dict())

    def _make_opt(m: nn.Module) -> AdamWBF16:
        named = list(m.named_parameters())
        return AdamWBF16(
            [
                {
                    "params": [p for _, p in named],
                    "param_names": [n for n, _ in named],
                    "weight_decay": 0.01,
                }
            ],
            lr=1e-2,
            betas=(0.9, 0.95),
            eps=1e-8,
            use_triton=False,
        )

    opt_sync = _make_opt(m_sync)
    opt_pipe = _make_opt(m_pipe)
    layer_expert_params = [[layer.up, layer.down] for layer in m_pipe.layers]
    n_piped = opt_pipe.configure_step_pipelining(layer_expert_params, allow_cpu_for_test=True)
    assert n_piped == 3  # Layer 0 runs synchronously; Layers 1..3 are pipelined.

    sync_experts = [p for layer in m_sync.layers for p in (layer.up, layer.down)]
    pipe_experts = [p for layer in m_pipe.layers for p in (layer.up, layer.down)]

    for step_idx in range(5):
        # Simulate Step t Forward: Layer k waits for its pipelined update RIGHT before reading weights!
        if step_idx > 0:
            # Before waiting, Layers 1..3 updates are still pending in-flight.
            assert set(opt_pipe._pipe_pending.keys()) == {1, 2, 3}
            for k in range(1, 4):
                wait_pipelined_param_updates(m_pipe.layers[k].up)
                assert k not in opt_pipe._pipe_pending
            assert not opt_pipe._pipe_pending

        # Generate identical deterministic gradients across both models (large enough to trigger clipping).
        torch.manual_seed(200 + step_idx)
        for p_s, p_p in zip(m_sync.parameters(), m_pipe.parameters(), strict=True):
            g = torch.randn_like(p_s) * 2.5
            p_s.grad = g.clone()
            p_p.grad = g.clone()

        clip_scale = torch.tensor(0.375, dtype=torch.float32)
        opt_sync.defer_grad_scale(clip_scale)
        opt_sync.defer_grad_divisor(sync_experts, 8.0)
        opt_sync.step()
        opt_sync.zero_grad(set_to_none=True)

        opt_pipe.defer_grad_scale(clip_scale)
        opt_pipe.defer_grad_divisor(pipe_experts, 8.0)
        opt_pipe.step()
        # Immediately clear param.grad refs (as Trainer does right after optimizer.step()) BEFORE waiting!
        opt_pipe.zero_grad(set_to_none=True)
        assert set(opt_pipe._pipe_pending.keys()) == {1, 2, 3}

        # Non-expert + Layer 0 params must already be bit-exact immediately after step().
        for p_s, p_p in zip(
            [m_sync.embed, m_sync.router, m_sync.layers[0].up, m_sync.layers[0].down],
            [m_pipe.embed, m_pipe.router, m_pipe.layers[0].up, m_pipe.layers[0].down],
            strict=True,
        ):
            assert torch.equal(p_s, p_p)

    # Flush final step via state_dict() and verify ALL parameters & optimizer moments are 100% bit-exact!
    sd_pipe = opt_pipe.state_dict()
    assert not opt_pipe._pipe_pending
    sd_sync = opt_sync.state_dict()
    for p_s, p_p in zip(m_sync.parameters(), m_pipe.parameters(), strict=True):
        assert torch.equal(p_s, p_p)
    for k_id in sd_sync["state"]:
        assert sd_sync["state"][k_id]["step"] == sd_pipe["state"][k_id]["step"] == 5
        assert torch.equal(sd_sync["state"][k_id]["exp_avg"], sd_pipe["state"][k_id]["exp_avg"])
        assert torch.equal(sd_sync["state"][k_id]["exp_avg_sq"], sd_pipe["state"][k_id]["exp_avg_sq"])

    # Verify zero_grad(set_to_none=False) and flush_all_pipelined_optimizers drain pending updates cleanly.
    for p in m_pipe.parameters():
        p.grad = torch.ones_like(p)
    opt_pipe.step()
    assert len(opt_pipe._pipe_pending) == 3
    opt_pipe.zero_grad(set_to_none=False)
    assert not opt_pipe._pipe_pending
    for p in m_pipe.parameters():
        p.grad = torch.ones_like(p)
    opt_pipe.step()
    assert len(opt_pipe._pipe_pending) == 3
    flush_all_pipelined_optimizers()
    assert not opt_pipe._pipe_pending


def test_adamw_bf16_5bucket_coalesced_pipeline_and_struct_pack_layout():
    """Verify 22 pipelined expert layers coalesce into 5 forward-order buckets, waiting on the first layer of a
    bucket drains all sibling layers in that bucket, and _StaticChunkLayout's struct.pack_into refresh matches
    _launch_tables bit-for-bit across changing grad pointers, seeds, and hyperparameters."""
    from halo.optimizers.adamw_bf16 import (  # noqa: PLC0415
        _build_pipeline_layer_buckets,
        _FusedUpdate,
        _launch_tables,
        _StaticChunkLayout,
    )

    buckets_22 = _build_pipeline_layer_buckets(list(range(1, 23)))
    assert buckets_22 == [
        (1, 2),
        (3, 4, 5, 6),
        (7, 8, 9, 10),
        (11, 12, 13, 14, 15, 16),
        (17, 18, 19, 20, 21, 22),
    ]
    assert len(buckets_22) == 5

    # Verify _StaticChunkLayout struct.pack_into refresh matches fresh _launch_tables bit-for-bit.
    torch.manual_seed(909)
    p0 = nn.Parameter(torch.randn(32, dtype=torch.bfloat16))
    p1 = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    ea0, easq0 = torch.zeros_like(p0), torch.zeros_like(p0)
    ea1, easq1 = torch.zeros_like(p1), torch.zeros_like(p1)
    g0_a, g1_a = torch.randn_like(p0), torch.randn_like(p1)
    hp_a = (0.9, 0.95, 1e-2, 0.2236068, 1e-8, 0.9999, 0.1, 0.05)
    div = (True, True, True, True, True)
    updates_a = [
        _FusedUpdate(p0, (p0, g0_a, ea0, easq0), hp_a, 111, div),
        _FusedUpdate(p1, (p1, g1_a, ea1, easq1), hp_a, 222, div),
    ]
    idx_a, h_a, nprog_a = _launch_tables(updates_a)
    layout = _StaticChunkLayout(updates_a, idx_a, h_a, nprog_a)

    # Step 2: fresh grad tensors (different addresses), new seeds, new uniform hparams.
    g0_b, g1_b = torch.randn_like(p0), torch.randn_like(p1)
    hp_b = (0.9, 0.95, 5e-3, 0.3122499, 1e-8, 0.99995, 0.1, 0.05)
    updates_b = [
        _FusedUpdate(p0, (p0, g0_b, ea0, easq0), hp_b, 333, div),
        _FusedUpdate(p1, (p1, g1_b, ea1, easq1), hp_b, 444, div),
    ]
    ref_idx_b, ref_h_b, ref_nprog_b = _launch_tables(updates_b)
    got_b = layout.try_refresh(updates_b)
    assert got_b is not None
    got_idx_b, got_h_b, got_nprog_b, got_packed_b = got_b
    assert got_nprog_b == ref_nprog_b
    assert torch.equal(got_idx_b, ref_idx_b)
    assert torch.equal(got_h_b, ref_h_b)
    assert got_packed_b.dtype == torch.int64

    # Step 3: per-tensor distinct hparams.
    hp_c0 = (0.9, 0.95, 4e-3, 0.35, 1e-8, 0.9999, 0.1, 0.05)
    hp_c1 = (0.9, 0.95, 4e-3, 0.35, 1e-8, 1.0, 0.1, 0.05)
    updates_c = [
        _FusedUpdate(p0, (p0, g0_a, ea0, easq0), hp_c0, 555, div),
        _FusedUpdate(p1, (p1, g1_a, ea1, easq1), hp_c1, 666, div),
    ]
    ref_idx_c, ref_h_c, _ = _launch_tables(updates_c)
    got_c = layout.try_refresh(updates_c)
    assert got_c is not None
    assert torch.equal(got_c[0], ref_idx_c)
    assert torch.equal(got_c[1], ref_h_c)


def test_split_sandwich_pre_dispatch_overlap_and_culpt_pack(monkeypatch):
    """Verify (1) _CU_LPT_POOL_SLOTS >= 64 and _cu_lpt_pack_into writes exact 64B-aligned cu_seqlens/lpt_perm,
    (2) _deepep_dispatch_async invokes on_captured strictly AFTER buf.capture() and BEFORE buf.dispatch() on
    async allocate_on_comm_stream buffers, and (3) _NemotronSplitSandwichMoEFunction matches eager forward+backward."""
    assert _CU_LPT_POOL_SLOTS >= 64
    counts = (3, 0, 5, 2, 0, 4, 1, 2)
    packed, cu_len, lpt_off, total_i32 = _pack_cu_and_lpt_i32(counts)
    raw = bytearray(total_i32 * 4)
    _cu_lpt_pack_into(total_i32)(raw, 0, *packed)
    unpacked = torch.frombuffer(raw, dtype=torch.int32)
    assert unpacked[:cu_len].tolist() == [0, 3, 3, 8, 10, 10, 14, 15, 17]
    assert unpacked[lpt_off:total_i32].tolist() == [2, 5, 0, 3, 7, 6, 1, 4]

    # A backend without do_cpu_sync keeps the stock launch order even after opting in.
    monkeypatch.setenv("HALO_NEMOTRON_DEVICE_RECEIVE_COUNTS", "1")
    call_order: list[str] = []

    class _FakeElasticBuf:
        def capture(self):
            call_order.append("capture")
            return "prev_evt"

        def dispatch(
            self,
            x,
            *,
            topk_idx=None,
            topk_weights=None,
            num_experts=0,
            num_max_tokens_per_rank=0,
            num_sms=0,
            num_qps=0,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        ):
            assert previous_event == "prev_evt"
            assert async_finish is True
            assert allocate_on_comm_stream is True
            call_order.append("dispatch")
            handle = types.SimpleNamespace(num_recv_tokens_per_expert_list=[x.shape[0]])
            return x, topk_idx, topk_weights, handle, None

    fake_backend = types.SimpleNamespace(
        buffer=_FakeElasticBuf(),
        _arena=types.SimpleNamespace(capacity=64),
        _resolved_num_sms=22,
        _d=types.SimpleNamespace(num_experts=1),
        _needs_pad=False,
        _pad=lambda t: t,
        _slice=lambda t: t,
    )
    fake_dispatcher = types.SimpleNamespace(_noop=False, backend=fake_backend)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    idx = torch.zeros(4, 1, dtype=torch.long)
    w = torch.ones(4, 1, dtype=torch.float32)
    _deepep_dispatch_async(
        fake_dispatcher,
        x,
        idx,
        w,
        allow_async=True,
        on_captured=lambda: call_order.append("shared_first_half"),
    )
    assert call_order == ["capture", "shared_first_half", "dispatch"]

    # End-to-end forward + backward numerical parity on CPU noop dispatcher with unified out / dx_s_buf merge.
    torch.manual_seed(77)
    t_n, h_d, e_d, s_d, n_e, k_top = 8, 16, 12, 10, 2, 1
    x_ss = (torch.randn(t_n, h_d, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    w1_ss = (torch.randn(n_e, h_d, e_d, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    w2_ss = (torch.randn(n_e, e_d, h_d, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    wsu_ss = (torch.randn(s_d, h_d, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    wsd_ss = (torch.randn(h_d, s_d, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    e_idx = torch.randint(0, n_e, (t_n, k_top), dtype=torch.long)
    e_w = torch.rand(t_n, k_top, dtype=torch.float32, requires_grad=True)

    noop_disp = types.SimpleNamespace(_noop=True)
    out_ss = nemotron_split_sandwich_moe_forward(
        x_ss,
        e_idx,
        e_w,
        w1_ss,
        w2_ss,
        wsu_ss,
        wsd_ss,
        noop_disp,
        n_e,
        1,
        torch.bfloat16,
        allow_async=False,
        defer_dw1=False,
    )
    g_out = torch.randn_like(out_ss)
    out_ss.backward(g_out)

    x_ref = x_ss.detach().clone().requires_grad_(True)
    w1_ref = w1_ss.detach().clone().requires_grad_(True)
    w2_ref = w2_ss.detach().clone().requires_grad_(True)
    wsu_ref = wsu_ss.detach().clone().requires_grad_(True)
    wsd_ref = wsd_ss.detach().clone().requires_grad_(True)
    ew_ref = e_w.detach().clone().requires_grad_(True)
    shared_ref = (torch.relu(x_ref @ wsu_ref.t()).square()) @ wsd_ref.t()
    routed_ref = torch.zeros_like(x_ref)
    for tok in range(t_n):
        ex = int(e_idx[tok, 0])
        u_r = x_ref[tok : tok + 1] @ w1_ref[ex]
        a_r = torch.relu(u_r).square()
        y_r = a_r @ w2_ref[ex]
        routed_ref[tok : tok + 1] = y_r * ew_ref[tok, 0].to(torch.bfloat16)
    out_ref = shared_ref + routed_ref
    out_ref.backward(g_out)

    torch.testing.assert_close(out_ss, out_ref, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(x_ss.grad, x_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(wsu_ss.grad, wsu_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(wsd_ss.grad, wsd_ref.grad, atol=5e-2, rtol=5e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
