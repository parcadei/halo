"""Adversarial CPU tests for ``halo.models.cuda_graph_blocks.StaticBlockGraphRunner`` (mixed RoPE/NoPE + gated attn)."""

from __future__ import annotations

import copy
import gc

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.models import cuda_graph_blocks as cgb
from halo.models.cuda_graph_blocks import (
    StaticBlockGraphRunner,
    _is_single_gpu_plain_model,
    _StaticGraphSlot,
)


class _ToyGlimmerLayer(nn.Module):
    """Minimal 2-subgraph decoder layer mimicking Muse Glimmer (RoPE or NoPE Subgraph A -> eager attn -> gated Subgraph B)."""

    def __init__(self, hidden: int = 16, heads: int = 2, *, use_rope: bool = True) -> None:
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.use_rope = use_rope
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp_up = nn.Linear(hidden, hidden * 2, bias=False)
        self.mlp_down = nn.Linear(hidden * 2, hidden, bias=False)

    def sub_a(
        self, x: torch.Tensor, cos: torch.Tensor | None = None, sin: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        if cos is not None and sin is not None:
            q = q * cos.unsqueeze(1)
            k = k + sin.unsqueeze(1) * 0.1
        gate = self.gate_proj(x)
        return q, k, v, gate

    def eager_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = torch.einsum("bhsd,bhtd->bhst", q, k) * (self.head_dim**-0.5)
        probs = scores.softmax(dim=-1)
        return torch.einsum("bhst,bhtd->bshd", probs, v).contiguous()

    def sub_b(self, residual: torch.Tensor, attn_out: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = residual.shape
        gated = attn_out.reshape(bsz, seq_len, self.hidden) * torch.sigmoid(gate_logits)
        h = residual + self.o_proj(gated)
        mlp = self.mlp_down(F.silu(self.mlp_up(h)))
        return h + mlp


class _ToyGlimmerBackbone(nn.Module):
    def __init__(self, rope_flags: tuple[bool, ...] = (True, False, True), hidden: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyGlimmerLayer(hidden=hidden, use_rope=f) for f in rope_flags])

    def forward_eager(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            assert isinstance(layer, _ToyGlimmerLayer)
            c, s = (cos, sin) if layer.use_rope else (None, None)
            q, k, v, gate = layer.sub_a(x, c, s)
            attn_out = layer.eager_attn(q, k, v)
            x = layer.sub_b(x, attn_out, gate)
        return x

    def forward_with_runner(
        self,
        runner: StaticBlockGraphRunner,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        all_tier_0: bool = True,
        full_layer_eligible: bool = False,
        monolithic_eligible: bool = False,
    ) -> torch.Tensor:
        layers = list(self.layers)

        def _build_fns(layer: nn.Module, has_rope: bool):
            assert isinstance(layer, _ToyGlimmerLayer)
            if has_rope:
                fn_a = layer.sub_a
            else:

                def fn_a(x_in: torch.Tensor):
                    return layer.sub_a(x_in, None, None)

            return (
                fn_a,
                (layer.q_proj, layer.k_proj, layer.v_proj, layer.gate_proj),
                layer.sub_b,
                (layer.o_proj, layer.mlp_up, layer.mlp_down),
            )

        def _build_full_fn(layer: nn.Module, has_rope: bool):
            assert isinstance(layer, _ToyGlimmerLayer)
            if has_rope:

                def fn_full(x_in: torch.Tensor, c_in: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
                    q, k, v, gate = layer.sub_a(x_in, c_in, s_in)
                    return layer.sub_b(x_in, layer.eager_attn(q, k, v), gate)
            else:

                def fn_full(x_in: torch.Tensor) -> torch.Tensor:
                    q, k, v, gate = layer.sub_a(x_in, None, None)
                    return layer.sub_b(x_in, layer.eager_attn(q, k, v), gate)

            return (
                fn_full,
                (
                    layer.q_proj,
                    layer.k_proj,
                    layer.v_proj,
                    layer.gate_proj,
                    layer.o_proj,
                    layer.mlp_up,
                    layer.mlp_down,
                ),
            )

        with runner.step_scope(
            layers,
            batch_size=int(x.shape[0]),
            seq_len=int(x.shape[1]),
            device=x.device,
            all_tier_0=all_tier_0,
            build_layer_fns=_build_fns,
            full_layer_eligible=full_layer_eligible,
            monolithic_eligible=monolithic_eligible,
            build_full_layer_fn=_build_full_fn,
        ) as active:
            h = x
            for idx, layer in enumerate(self.layers):
                assert isinstance(layer, _ToyGlimmerLayer)
                c, s = (cos, sin) if layer.use_rope else (None, None)
                if active is not None and active.is_monolithic_replaying:
                    if idx > 0 and active.monolithic_step_active:
                        continue
                    if idx == 0 and active.can_replay_monolithic(h, c, s):
                        h = active.replay_monolithic(h, c, s)
                        continue
                if (
                    active is not None
                    and active.is_full_layer_replaying
                    and active.can_replay_full_layer(idx, h, c, s)
                ):
                    h = active.replay_full_layer(idx, h, c, s)
                elif active is not None and active.is_replaying and active.can_replay_layer(idx, h, c, s):
                    q, k, v, gate = active.replay_subgraph_a(idx, h, c, s)
                    attn_out = layer.eager_attn(q, k, v)
                    h = active.replay_subgraph_b(idx, h, attn_out, gate)
                else:
                    q, k, v, gate = layer.sub_a(h, c, s)
                    attn_out = layer.eager_attn(q, k, v)
                    if active is not None and active.is_observing:
                        active.record_observation(
                            idx, hidden_states=h, cos=c, sin=s, attn_out=attn_out, gate_logits=gate
                        )
                    h = layer.sub_b(h, attn_out, gate)
            if active is not None:
                active.track_step_output(h)
            return h


class _MockGraph:
    """Deterministic CPU stand-in for ``torch.cuda.CUDAGraph`` recording replays and executing a bound closure."""

    def __init__(self, replay_fn) -> None:
        self._replay_fn = replay_fn
        self.replays = 0

    def replay(self) -> None:
        self.replays += 1
        self._replay_fn()


def _install_mock_chained_two_phase_capture(monkeypatch: pytest.MonkeyPatch, event_log: list[str]) -> None:
    """Replace ``_capture_chained_two_phase`` with a faithful CPU executable mock exercising exact 2-phase
    ordering, zero-copy chaining across layers, and shared backward activation gradient buffers."""

    def _mock_capture(
        *,
        layers,
        sig,
        build_layer_fns,
        gpu_step_seed,
        shared_cos,
        shared_sin,
        num_warmup_iters=2,
    ):
        del gpu_step_seed, num_warmup_iters
        n_layers = len(layers)
        device = sig.device

        layer_fns = []
        for idx, layer in enumerate(layers):
            has_rope = sig.rope_mask[idx]
            fn_a, mods_a, fn_b, mods_b = build_layer_fns(layer, has_rope)
            layer_fns.append(
                (fn_a, cgb._unique_trainable_params(mods_a), fn_b, cgb._unique_trainable_params(mods_b), has_rope)
            )

        static_x_0 = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=sig.x0_requires_grad)
        u_a_list: list[tuple[torch.Tensor, ...]] = []
        u_b_list: list[tuple[torch.Tensor, ...]] = []
        out_a_bufs: list[tuple[torch.Tensor, ...]] = []
        out_b_bufs: list[tuple[torch.Tensor, ...]] = []
        live_a: list[tuple[torch.Tensor, ...] | None] = [None] * n_layers
        live_b: list[torch.Tensor | None] = [None] * n_layers

        prev_b_buf: torch.Tensor | None = None
        for idx, (fn_a, _, fn_b, _, has_rope) in enumerate(layer_fns):
            event_log.append(f"cap_fwd_a:{idx}")
            x_rg = sig.x0_requires_grad if idx == 0 else True
            x_a = static_x_0 if idx == 0 else prev_b_buf.detach().requires_grad_(True)
            u_a = (
                (x_a, shared_cos, shared_sin)
                if (has_rope and shared_cos is not None and shared_sin is not None)
                else (x_a,)
            )
            u_a_list.append(u_a)
            raw_a = fn_a(*u_a)
            live_a[idx] = raw_a
            bufs_a = tuple(o.detach().clone() for o in raw_a)
            out_a_bufs.append(bufs_a)

            event_log.append(f"cap_fwd_b:{idx}")
            res_b = x_a.detach().requires_grad_(x_rg)
            attn_b = torch.zeros(sig.attn_out_shape, device=device, dtype=sig.attn_out_dtype, requires_grad=True)
            gate_b = bufs_a[3].detach().requires_grad_(True)
            u_b = (res_b, attn_b, gate_b)
            u_b_list.append(u_b)
            raw_b = fn_b(*u_b)
            live_b[idx] = raw_b
            buf_b = raw_b.detach().clone()
            out_b_bufs.append((buf_b,))
            prev_b_buf = buf_b

        # Shared backward activation grad buffers (matching production CUDA runner's exact sharing contract!).
        shared_gi_b_res = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype)
        shared_gi_b_attn = torch.zeros(sig.attn_out_shape, device=device, dtype=sig.attn_out_dtype)
        shared_gi_b_gate = torch.zeros(sig.gate_shape, device=device, dtype=sig.gate_dtype)
        shared_gi_a_x = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype)
        shared_go_b = (torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype),)
        shared_go_a = (
            torch.zeros_like(out_a_bufs[0][0]),
            torch.zeros_like(out_a_bufs[0][1]),
            torch.zeros_like(out_a_bufs[0][2]),
            shared_gi_b_gate,
        )

        gi_a_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
        gi_b_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
        go_a_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
        go_b_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers

        for idx in range(n_layers - 1, -1, -1):
            _, params_a, _, params_b, _ = layer_fns[idx]
            event_log.append(f"cap_bwd_b:{idx}")
            u_b = u_b_list[idx]
            go_b_list[idx] = shared_go_b
            gi_b_list[idx] = (
                shared_gi_b_res if u_b[0].requires_grad else None,
                shared_gi_b_attn if u_b[1].requires_grad else None,
                shared_gi_b_gate if u_b[2].requires_grad else None,
                *(torch.zeros_like(p) for p in params_b),
            )
            live_b[idx] = None

            event_log.append(f"cap_bwd_a:{idx}")
            u_a = u_a_list[idx]
            go_a_list[idx] = shared_go_a
            gi_a_list[idx] = (
                shared_gi_a_x if u_a[0].requires_grad else None,
                *((None,) * (len(u_a) - 1)),
                *(torch.zeros_like(p) for p in params_a),
            )
            live_a[idx] = None

        slots_a: list[_StaticGraphSlot] = []
        slots_b: list[_StaticGraphSlot] = []
        for idx, (fn_a, params_a, fn_b, params_b, _) in enumerate(layer_fns):
            saved_a: list[tuple[torch.Tensor, ...] | None] = [None]
            saved_b: list[torch.Tensor | None] = [None]

            def _make_fwd_a(_fn=fn_a, _u=u_a_list[idx], _outs=out_a_bufs[idx], _box=saved_a, _i=idx):
                def _run():
                    event_log.append(f"rep_fwd_a:{_i}")
                    with torch.enable_grad():
                        raw = _fn(*_u)
                    _box[0] = raw
                    for dst, src in zip(_outs, raw, strict=True):
                        dst.copy_(src.detach())

                return _run

            def _make_bwd_a(
                _u=u_a_list[idx], _p=params_a, _go=go_a_list[idx], _gi=gi_a_list[idx], _box=saved_a, _i=idx
            ):
                def _run():
                    event_log.append(f"rep_bwd_a:{_i}")
                    raw = _box[0]
                    assert raw is not None
                    surface = _u + _p
                    req = tuple(t for t in surface if t.requires_grad)
                    out_req = tuple(o for o in raw if o.requires_grad)
                    go_req = tuple(g for g in _go if g is not None)
                    grads = torch.autograd.grad(out_req, req, go_req, only_inputs=True, allow_unused=True)
                    pos = 0
                    for t, dst in zip(surface, _gi, strict=True):
                        if t.requires_grad:
                            val = grads[pos]
                            pos += 1
                            if dst is not None and val is not None:
                                dst.copy_(val.detach())
                    _box[0] = None

                return _run

            def _make_fwd_b(_fn=fn_b, _u=u_b_list[idx], _outs=out_b_bufs[idx], _box=saved_b, _i=idx):
                def _run():
                    event_log.append(f"rep_fwd_b:{_i}")
                    with torch.enable_grad():
                        raw = _fn(*_u)
                    _box[0] = raw
                    _outs[0].copy_(raw.detach())

                return _run

            def _make_bwd_b(
                _u=u_b_list[idx], _p=params_b, _go=go_b_list[idx], _gi=gi_b_list[idx], _box=saved_b, _i=idx
            ):
                def _run():
                    event_log.append(f"rep_bwd_b:{_i}")
                    raw = _box[0]
                    assert raw is not None
                    surface = _u + _p
                    req = tuple(t for t in surface if t.requires_grad)
                    grads = torch.autograd.grad((raw,), req, (_go[0],), only_inputs=True, allow_unused=True)
                    pos = 0
                    for t, dst in zip(surface, _gi, strict=True):
                        if t.requires_grad:
                            val = grads[pos]
                            pos += 1
                            if dst is not None and val is not None:
                                dst.copy_(val.detach())
                    _box[0] = None

                return _run

            slots_a.append(
                _StaticGraphSlot(
                    fwd_graph=_MockGraph(_make_fwd_a()),
                    bwd_graph=_MockGraph(_make_bwd_a()),
                    static_user_inputs=u_a_list[idx],
                    static_outputs=out_a_bufs[idx],
                    static_grad_outputs=go_a_list[idx],
                    static_grad_inputs=gi_a_list[idx],
                    trainable_params=params_a,
                    single_output=False,
                )
            )
            slots_b.append(
                _StaticGraphSlot(
                    fwd_graph=_MockGraph(_make_fwd_b()),
                    bwd_graph=_MockGraph(_make_bwd_b()),
                    static_user_inputs=u_b_list[idx],
                    static_outputs=out_b_bufs[idx],
                    static_grad_outputs=go_b_list[idx],
                    static_grad_inputs=gi_b_list[idx],
                    trainable_params=params_b,
                    single_output=True,
                )
            )
        return tuple(slots_a), tuple(slots_b)

    monkeypatch.setattr(cgb, "_capture_chained_two_phase", _mock_capture)


def test_static_graph_runner_mixed_rope_nope_chaining_shared_grads_and_grad_accum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed RoPE + NoPE + gated attention layers capture in exact 2-phase order, chain static IO zero-copy across
    layers, share ONE set of backward activation grad buffers across all layers, and match eager bit-for-bit across
    both ``zero_grad(set_to_none=True/False)`` and multi-micro-step gradient accumulation."""
    events: list[str] = []
    _install_mock_chained_two_phase_capture(monkeypatch, events)
    torch.manual_seed(11)

    model = _ToyGlimmerBackbone(rope_flags=(True, False, True), hidden=16)
    ref = copy.deepcopy(model)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)

    opt_m = torch.optim.SGD(model.parameters(), lr=0.05)
    opt_r = torch.optim.SGD(ref.parameters(), lr=0.05)

    for step in range(4):
        opt_m.zero_grad(set_to_none=(step % 2 == 0))
        opt_r.zero_grad(set_to_none=(step % 2 == 0))

        for _micro in range(2):
            x = torch.randn(2, 6, 16, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_(True)
            cos = torch.randn(1, 6, 8)
            sin = torch.randn(1, 6, 8)
            target = torch.randn(2, 6, 16)

            y_m = model.forward_with_runner(runner, x, cos, sin, all_tier_0=True)
            y_r = ref.forward_eager(x_ref, cos, sin)
            torch.testing.assert_close(y_m, y_r, atol=1e-5, rtol=1e-5)

            ((y_m - target) ** 2).mean().backward()
            ((y_r - target) ** 2).mean().backward()
            torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

        for (nm, pm), (nr, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            assert nm == nr
            torch.testing.assert_close(pm.grad, pr.grad, atol=1e-5, rtol=1e-5)

        opt_m.step()
        opt_r.step()

    assert runner.is_captured
    # Capture order MUST be Phase 1 (fwd_a/b 0..2) strictly before Phase 2 (bwd_b/a 2..0).
    cap_events = [e for e in events if e.startswith("cap_")]
    assert cap_events == [
        "cap_fwd_a:0",
        "cap_fwd_b:0",
        "cap_fwd_a:1",
        "cap_fwd_b:1",
        "cap_fwd_a:2",
        "cap_fwd_b:2",
        "cap_bwd_b:2",
        "cap_bwd_a:2",
        "cap_bwd_b:1",
        "cap_bwd_a:1",
        "cap_bwd_b:0",
        "cap_bwd_a:0",
    ]
    # Zero-copy chaining invariants: B[i-1] -> A[i], x_a[i] -> res_b[i], gate[i] -> gate_b[i].
    assert runner._slots_a[1].static_user_inputs[0].data_ptr() == runner._slots_b[0].static_outputs[0].data_ptr()
    assert runner._slots_a[2].static_user_inputs[0].data_ptr() == runner._slots_b[1].static_outputs[0].data_ptr()
    for i in range(3):
        assert (
            runner._slots_b[i].static_user_inputs[0].data_ptr() == runner._slots_a[i].static_user_inputs[0].data_ptr()
        )
        assert runner._slots_b[i].static_user_inputs[2].data_ptr() == runner._slots_a[i].static_outputs[3].data_ptr()
    # Shared backward activation grad buffer invariant across all layers!
    assert runner._slots_b[0].static_grad_inputs[0].data_ptr() == runner._slots_b[2].static_grad_inputs[0].data_ptr()
    assert runner._slots_a[0].static_grad_outputs[3].data_ptr() == runner._slots_b[0].static_grad_inputs[2].data_ptr()
    # GPU step seed advanced once per replayed micro-step (7 replays after 1 observation micro-step).
    assert runner._gpu_step_seed is not None and int(runner._gpu_step_seed.item()) == 8


def test_static_graph_runner_dynamic_shape_fallback_multiforward_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _install_mock_chained_two_phase_capture(monkeypatch, events)
    torch.manual_seed(23)

    model = _ToyGlimmerBackbone(rope_flags=(True, False), hidden=16)
    ref = copy.deepcopy(model)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)

    for _ in range(2):
        x = torch.randn(2, 6, 16)
        cos = torch.randn(1, 6, 8)
        sin = torch.randn(1, 6, 8)
        y = model.forward_with_runner(runner, x, cos, sin)
        y.sum().backward()
    assert runner.is_captured
    replays_after_step2 = runner._slots_a[0].fwd_graph.replays
    assert replays_after_step2 == 1

    # Dynamic seq_len falls back to eager without invalidating captured graphs.
    x_dyn = torch.randn(2, 9, 16)
    cos_dyn = torch.randn(1, 9, 8)
    sin_dyn = torch.randn(1, 9, 8)
    y_dyn = model.forward_with_runner(runner, x_dyn, cos_dyn, sin_dyn)
    torch.testing.assert_close(y_dyn, ref.forward_eager(x_dyn, cos_dyn, sin_dyn), atol=1e-5, rtol=1e-5)
    y_dyn.sum().backward()
    assert runner.is_captured
    assert runner._slots_a[0].fwd_graph.replays == replays_after_step2

    # Multi-forward guard: 2nd live forward before 1st backward MUST fall back to eager.
    x1 = torch.randn(2, 6, 16)
    x2 = torch.randn(2, 6, 16)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)
    y1 = model.forward_with_runner(runner, x1, cos, sin)
    assert runner._slots_a[0].fwd_graph.replays == replays_after_step2 + 1
    assert runner._in_flight_replay is True

    y2 = model.forward_with_runner(runner, x2, cos, sin)
    assert runner._slots_a[0].fwd_graph.replays == replays_after_step2 + 1
    torch.testing.assert_close(y1, ref.forward_eager(x1, cos, sin), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y2, ref.forward_eager(x2, cos, sin), atol=1e-5, rtol=1e-5)
    (y1.sum() + y2.sum()).backward()
    del y1, y2
    gc.collect()
    assert runner._in_flight_replay is False

    # Parameter storage swap invalidates captured graphs cleanly.
    with torch.no_grad():
        model.layers[0].q_proj.weight.data = model.layers[0].q_proj.weight.data.clone()
    x3 = torch.randn(2, 6, 16)
    y3 = model.forward_with_runner(runner, x3, cos, sin)
    y3.sum().backward()
    assert not runner.is_captured


def test_static_graph_runner_opt_out_capture_error_and_safety_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _ToyGlimmerBackbone(rope_flags=(True,), hidden=16)

    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS", "0")
    disabled_runner = StaticBlockGraphRunner(allow_cpu_for_test=True)
    x = torch.randn(1, 4, 16)
    cos = torch.randn(1, 4, 8)
    sin = torch.randn(1, 4, 8)
    y = model.forward_with_runner(disabled_runner, x, cos, sin)
    y.sum().backward()
    assert not disabled_runner.is_captured
    assert not disabled_runner.is_observing

    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS", "1")

    def _boom(**_kwargs):
        raise RuntimeError("simulated graph capture failure")

    monkeypatch.setattr(cgb, "_capture_chained_two_phase", _boom)
    err_runner = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        y = model.forward_with_runner(err_runner, x, cos, sin)
        y.sum().backward()
    assert not err_runner.is_captured
    assert err_runner._failed is True

    assert not _is_single_gpu_plain_model(list(model.layers))
    hook = model.layers[0].register_forward_hook(lambda _m, _i, o: o)
    try:
        assert not _is_single_gpu_plain_model(list(model.layers))
    finally:
        hook.remove()


def test_static_graph_runner_hysteresis_latch_and_pool_bytes_prevent_ping_pong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once a captured signature is invalidated by ``not all_tier_0``, the 1-way hysteresis latch prevents that
    signature from ever re-capturing and ping-ponging across steps, while ``captured_pool_bytes`` accurately tracks
    live graph memory and clears to 0 on invalidation."""
    events: list[str] = []
    _install_mock_chained_two_phase_capture(monkeypatch, events)
    torch.manual_seed(41)

    model = _ToyGlimmerBackbone(rope_flags=(True, False), hidden=16)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)
    x = torch.randn(2, 6, 16, requires_grad=True)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)

    # Step 1 observes, Step 2 captures once and exposes non-zero pool & extra byte counters.
    assert runner.captured_pool_bytes == 0 and runner.captured_extra_bytes == 0
    for _ in range(2):
        y = model.forward_with_runner(runner, x.detach().requires_grad_(True), cos, sin, all_tier_0=True)
        y.sum().backward()
    assert runner.is_captured
    assert runner.captured_pool_bytes > 0
    assert runner.captured_extra_bytes > 0
    assert events.count("cap_fwd_a:0") == 1

    # Demotion to all_tier_0=False invalidates, clears byte counters, and latches signature into abandoned_sigs.
    y_demoted = model.forward_with_runner(runner, x.detach().requires_grad_(True), cos, sin, all_tier_0=False)
    y_demoted.sum().backward()
    assert not runner.is_captured
    assert runner.captured_pool_bytes == 0 and runner.captured_extra_bytes == 0
    assert len(runner.abandoned_sigs) == 1

    # Even if all_tier_0 returns True for the abandoned shape across 5 steps, it NEVER re-captures (zero ping-pong!).
    for _ in range(5):
        y_after = model.forward_with_runner(runner, x.detach().requires_grad_(True), cos, sin, all_tier_0=True)
        y_after.sum().backward()
    assert not runner.is_captured
    assert events.count("cap_fwd_a:0") == 1

    # A different shape (e.g. shorter sequence length) is NOT latched and can still observe + capture cleanly.
    x_other = torch.randn(2, 4, 16, requires_grad=True)
    cos_o = torch.randn(1, 4, 8)
    sin_o = torch.randn(1, 4, 8)
    for _ in range(2):
        y_o = model.forward_with_runner(runner, x_other.detach().requires_grad_(True), cos_o, sin_o, all_tier_0=True)
        y_o.sum().backward()
    assert runner.is_captured
    assert events.count("cap_fwd_a:0") == 2


def _install_mock_full_layer_two_phase_capture(
    monkeypatch: pytest.MonkeyPatch,
    event_log: list[str],
    *,
    simulate_fwd_pool_overwrite: bool = True,
) -> None:
    """Replace ``_capture_full_layer_two_phase`` with a faithful CPU executable mock exercising exact 2-phase
    ordering, zero-copy forward ``out[i-1] -> x[i]`` chaining, zero-copy backward ``d_x[i+1] -> grad_out[i]``
    chaining, and adversarial mempool address reuse (forward replay overwrites prior layers' param-grad slots)."""

    def _mock_full_capture(
        *,
        layers,
        sig,
        build_full_layer_fn,
        gpu_step_seed,
        shared_cos,
        shared_sin,
        num_warmup_iters=2,
    ):
        del gpu_step_seed, num_warmup_iters
        n_layers = len(layers)
        device = sig.device

        layer_fns = []
        for idx, layer in enumerate(layers):
            has_rope = sig.rope_mask[idx]
            fn_full, mods_full = build_full_layer_fn(layer, has_rope)
            layer_fns.append((fn_full, cgb._unique_trainable_params(mods_full), has_rope))

        static_x_0 = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=sig.x0_requires_grad)
        u_list: list[tuple[torch.Tensor, ...]] = []
        out_bufs: list[tuple[torch.Tensor, ...]] = []
        live_outs: list[torch.Tensor | None] = [None] * n_layers
        prev_buf: torch.Tensor | None = None

        for idx, (fn_full, _, has_rope) in enumerate(layer_fns):
            event_log.append(f"cap_full_fwd:{idx}")
            x_in = static_x_0 if idx == 0 else prev_buf.detach().requires_grad_(True)
            u_in = (
                (x_in, shared_cos, shared_sin)
                if (has_rope and shared_cos is not None and shared_sin is not None)
                else (x_in,)
            )
            u_list.append(u_in)
            raw = fn_full(*u_in)
            live_outs[idx] = raw
            buf = raw.detach().clone()
            out_bufs.append((buf,))
            prev_buf = buf

        go_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers
        gi_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_layers

        for idx in range(n_layers - 1, -1, -1):
            _, params_full, _ = layer_fns[idx]
            event_log.append(f"cap_full_bwd:{idx}")
            u_in = u_list[idx]
            if idx + 1 < n_layers and gi_list[idx + 1] and gi_list[idx + 1][0] is not None:
                go_0 = gi_list[idx + 1][0]
            else:
                go_0 = torch.zeros_like(out_bufs[idx][0])
            go_list[idx] = (go_0,)
            gi_list[idx] = (
                torch.zeros_like(u_in[0]) if u_in[0].requires_grad else None,
                *((None,) * (len(u_in) - 1)),
                *(torch.zeros_like(p) for p in params_full),
            )
            live_outs[idx] = None

        all_param_grad_bufs = [
            buf for idx in range(n_layers) for buf in gi_list[idx][len(u_list[idx]) :] if buf is not None
        ]

        slots: list[_StaticGraphSlot] = []
        for idx, (fn_full, params_full, _) in enumerate(layer_fns):
            saved: list[torch.Tensor | None] = [None]

            def _make_fwd(_fn=fn_full, _u=u_list[idx], _outs=out_bufs[idx], _box=saved, _i=idx):
                def _run():
                    event_log.append(f"rep_full_fwd:{_i}")
                    # Adversarially poison pool-resident param grad slots during the last layer's forward to prove
                    # pre-forward alias detachment prevents silent corruption under grad_accum / set_to_none=False!
                    if simulate_fwd_pool_overwrite and _i == n_layers - 1:
                        for pbuf in all_param_grad_bufs:
                            pbuf.fill_(999.0)
                    with torch.enable_grad():
                        raw = _fn(*_u)
                    _box[0] = raw
                    _outs[0].copy_(raw.detach())

                return _run

            def _make_bwd(_u=u_list[idx], _p=params_full, _go=go_list[idx], _gi=gi_list[idx], _box=saved, _i=idx):
                def _run():
                    event_log.append(f"rep_full_bwd:{_i}")
                    raw = _box[0]
                    assert raw is not None
                    surface = _u + _p
                    req = tuple(t for t in surface if t.requires_grad)
                    grads = torch.autograd.grad((raw,), req, (_go[0],), only_inputs=True, allow_unused=True)
                    pos = 0
                    for t, dst in zip(surface, _gi, strict=True):
                        if t.requires_grad:
                            val = grads[pos]
                            pos += 1
                            if dst is not None and val is not None:
                                dst.copy_(val.detach())
                    _box[0] = None

                return _run

            slots.append(
                _StaticGraphSlot(
                    fwd_graph=_MockGraph(_make_fwd()),
                    bwd_graph=_MockGraph(_make_bwd()),
                    static_user_inputs=u_list[idx],
                    static_outputs=out_bufs[idx],
                    static_grad_outputs=go_list[idx],
                    static_grad_inputs=gi_list[idx],
                    trainable_params=params_full,
                    single_output=True,
                )
            )
        return tuple(slots)

    monkeypatch.setattr(cgb, "_capture_full_layer_two_phase", _mock_full_capture)


def test_static_graph_runner_full_layer_chaining_mixed_rope_nope_mempool_alias_and_packed_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-layer chained mode captures in 2 phases, chains both ``out[i-1] -> x[i]`` and ``d_x[i+1] -> grad_out[i]``
    zero-copy, protects mempool-aliased ``param.grad`` before forward replay under ``grad_accum > 1`` and
    ``zero_grad(set_to_none=False)``, and runs non-uniform packed steps eager without dropping the capture."""
    events: list[str] = []
    _install_mock_full_layer_two_phase_capture(monkeypatch, events, simulate_fwd_pool_overwrite=True)
    _install_mock_chained_two_phase_capture(monkeypatch, events)
    torch.manual_seed(53)

    model = _ToyGlimmerBackbone(rope_flags=(True, False, True), hidden=16)
    ref = copy.deepcopy(model)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)

    opt_m = torch.optim.SGD(model.parameters(), lr=0.05)
    opt_r = torch.optim.SGD(ref.parameters(), lr=0.05)

    for step in range(4):
        opt_m.zero_grad(set_to_none=(step % 2 == 0))
        opt_r.zero_grad(set_to_none=(step % 2 == 0))

        for _micro in range(2):
            x = torch.randn(2, 6, 16, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_(True)
            cos = torch.randn(1, 6, 8)
            sin = torch.randn(1, 6, 8)
            target = torch.randn(2, 6, 16)

            y_m = model.forward_with_runner(runner, x, cos, sin, all_tier_0=True, full_layer_eligible=True)
            y_r = ref.forward_eager(x_ref, cos, sin)
            torch.testing.assert_close(y_m, y_r, atol=1e-5, rtol=1e-5)

            ((y_m - target) ** 2).mean().backward()
            ((y_r - target) ** 2).mean().backward()
            torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

        for (nm, pm), (nr, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            assert nm == nr
            torch.testing.assert_close(pm.grad, pr.grad, atol=1e-5, rtol=1e-5)

        opt_m.step()
        opt_r.step()

    assert runner.is_captured
    assert runner._captured_sig is not None and runner._captured_sig.full_layer is True
    assert len(runner._slots_full) == 3
    assert runner._slots_a == () and runner._slots_b == ()

    cap_events = [e for e in events if e.startswith("cap_")]
    assert cap_events == [
        "cap_full_fwd:0",
        "cap_full_fwd:1",
        "cap_full_fwd:2",
        "cap_full_bwd:2",
        "cap_full_bwd:1",
        "cap_full_bwd:0",
    ]
    # Forward zero-copy chaining: out[i-1] -> x[i].
    assert runner._slots_full[1].static_user_inputs[0].data_ptr() == runner._slots_full[0].static_outputs[0].data_ptr()
    assert runner._slots_full[2].static_user_inputs[0].data_ptr() == runner._slots_full[1].static_outputs[0].data_ptr()
    # Backward zero-copy chaining: d_x[i+1] -> grad_out[i].
    assert (
        runner._slots_full[0].static_grad_outputs[0].data_ptr()
        == runner._slots_full[1].static_grad_inputs[0].data_ptr()
    )
    assert (
        runner._slots_full[1].static_grad_outputs[0].data_ptr()
        == runner._slots_full[2].static_grad_inputs[0].data_ptr()
    )

    replays_before = runner._slots_full[0].fwd_graph.replays
    assert replays_before == 7

    # Non-uniform packed batch falls back to eager cleanly WITHOUT invalidating the captured full-layer graphs.
    x_packed = torch.randn(2, 6, 16, requires_grad=True)
    x_packed_ref = x_packed.detach().clone().requires_grad_(True)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)
    y_packed = model.forward_with_runner(runner, x_packed, cos, sin, all_tier_0=True, full_layer_eligible=False)
    torch.testing.assert_close(y_packed, ref.forward_eager(x_packed_ref, cos, sin), atol=1e-5, rtol=1e-5)
    y_packed.sum().backward()
    assert runner.is_captured
    assert runner._slots_full[0].fwd_graph.replays == replays_before

    # Next uniform batch immediately resumes full-layer replay.
    x_u = torch.randn(2, 6, 16, requires_grad=True)
    y_u = model.forward_with_runner(runner, x_u, cos, sin, all_tier_0=True, full_layer_eligible=True)
    y_u.sum().backward()
    assert runner._slots_full[0].fwd_graph.replays == replays_before + 1


def test_static_graph_runner_full_layer_fallback_to_split_env_opt_out_and_hysteresis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``HALO_STATIC_CUDA_GRAPHS_FULL_LAYER=0`` selects split mode, a full-layer capture failure falls back
    automatically to split 2-subgraph CUDA graphs without disabling graphs, and ``all_tier_0=False`` latches
    hysteresis on full-layer captures cleanly."""
    events: list[str] = []
    _install_mock_full_layer_two_phase_capture(monkeypatch, events)
    _install_mock_chained_two_phase_capture(monkeypatch, events)
    torch.manual_seed(67)

    model = _ToyGlimmerBackbone(rope_flags=(True, False), hidden=16)
    ref = copy.deepcopy(model)
    x = torch.randn(2, 6, 16, requires_grad=True)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)

    # 1. Explicit opt-out selects split mode even when full_layer_eligible=True.
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_FULL_LAYER", "0")
    runner_opt_out = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        y = model.forward_with_runner(
            runner_opt_out, x.detach().requires_grad_(True), cos, sin, all_tier_0=True, full_layer_eligible=True
        )
        y.sum().backward()
    assert runner_opt_out.is_captured
    assert runner_opt_out._captured_sig is not None and runner_opt_out._captured_sig.full_layer is False
    assert len(runner_opt_out._slots_a) == 2 and runner_opt_out._slots_full == ()

    # 2. Full-layer capture error falls back cleanly to split 2-subgraph capture without setting _failed=True.
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_FULL_LAYER", "1")

    def _full_boom(**_kwargs):
        raise RuntimeError("simulated FA3 full-layer capture failure")

    monkeypatch.setattr(cgb, "_capture_full_layer_two_phase", _full_boom)
    runner_fb = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        x_in = x.detach().clone().requires_grad_(True)
        y = model.forward_with_runner(runner_fb, x_in, cos, sin, all_tier_0=True, full_layer_eligible=True)
        torch.testing.assert_close(y, ref.forward_eager(x_in.detach(), cos, sin), atol=1e-5, rtol=1e-5)
        y.sum().backward()
    assert runner_fb.is_captured
    assert runner_fb._failed is False
    assert runner_fb._captured_sig is not None and runner_fb._captured_sig.full_layer is False
    assert len(runner_fb._slots_a) == 2

    # 3. Hysteresis latch on a full-layer capture prevents ping-pong after demotion out of all_tier_0.
    events.clear()
    _install_mock_full_layer_two_phase_capture(monkeypatch, events)
    runner_hyst = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        y = model.forward_with_runner(
            runner_hyst, x.detach().requires_grad_(True), cos, sin, all_tier_0=True, full_layer_eligible=True
        )
        y.sum().backward()
    assert runner_hyst.is_captured and runner_hyst._captured_sig.full_layer is True
    assert events.count("cap_full_fwd:0") == 1

    y_demoted = model.forward_with_runner(
        runner_hyst, x.detach().requires_grad_(True), cos, sin, all_tier_0=False, full_layer_eligible=True
    )
    y_demoted.sum().backward()
    assert not runner_hyst.is_captured
    assert runner_hyst.captured_pool_bytes == 0 and runner_hyst.captured_extra_bytes == 0
    assert len(runner_hyst.abandoned_sigs) == 1

    for _ in range(4):
        y_retry = model.forward_with_runner(
            runner_hyst, x.detach().requires_grad_(True), cos, sin, all_tier_0=True, full_layer_eligible=True
        )
        y_retry.sum().backward()
    assert not runner_hyst.is_captured
    assert events.count("cap_full_fwd:0") == 1


def _install_mock_monolithic_two_phase_capture(
    monkeypatch: pytest.MonkeyPatch,
    event_log: list[str],
    *,
    simulate_fwd_pool_overwrite: bool = True,
) -> None:
    """Replace ``_capture_monolithic_two_phase`` with a faithful CPU executable mock capturing ALL L layers into ONE
    forward graph and ONE backward graph, including adversarial forward mempool overwrite of parameter grad buffers."""

    def _mock_mono_capture(
        *,
        layers,
        sig,
        build_full_layer_fn,
        gpu_step_seed,
        shared_cos,
        shared_sin,
        num_warmup_iters=2,
    ):
        del gpu_step_seed, num_warmup_iters
        device = sig.device
        layer_fns = []
        all_mods = []
        for idx, layer in enumerate(layers):
            has_rope = sig.rope_mask[idx]
            fn_full, mods_full = build_full_layer_fn(layer, has_rope)
            all_mods.extend(mods_full)
            layer_fns.append((fn_full, has_rope))
        all_params = cgb._unique_trainable_params(all_mods)

        static_x_0 = torch.zeros(sig.x_shape, device=device, dtype=sig.x_dtype, requires_grad=sig.x0_requires_grad)
        uses_rope = any(sig.rope_mask) and shared_cos is not None and shared_sin is not None
        u_in = (static_x_0, shared_cos, shared_sin) if uses_rope else (static_x_0,)

        event_log.append("cap_mono_fwd")
        h = static_x_0
        for fn_full, has_rope in layer_fns:
            h = fn_full(h, shared_cos, shared_sin) if (has_rope and uses_rope) else fn_full(h)
        out_buf = h.detach().clone()

        event_log.append("cap_mono_bwd")
        go_last = torch.zeros_like(out_buf)
        gi_list = (
            torch.zeros_like(static_x_0) if static_x_0.requires_grad else None,
            *((None,) * (len(u_in) - 1)),
            *(torch.zeros_like(p) for p in all_params),
        )
        param_grad_bufs = [buf for buf in gi_list[len(u_in) :] if buf is not None]
        saved: list[torch.Tensor | None] = [None]

        def _run_fwd():
            event_log.append("rep_mono_fwd")
            if simulate_fwd_pool_overwrite:
                for pbuf in param_grad_bufs:
                    pbuf.fill_(999.0)
            with torch.enable_grad():
                cur = static_x_0
                for fn_full, has_rope in layer_fns:
                    cur = fn_full(cur, shared_cos, shared_sin) if (has_rope and uses_rope) else fn_full(cur)
            saved[0] = cur
            out_buf.copy_(cur.detach())

        def _run_bwd():
            event_log.append("rep_mono_bwd")
            raw = saved[0]
            assert raw is not None
            surface = u_in + all_params
            req = tuple(t for t in surface if t.requires_grad)
            grads = torch.autograd.grad((raw,), req, (go_last,), only_inputs=True, allow_unused=True)
            pos = 0
            for t, dst in zip(surface, gi_list, strict=True):
                if t.requires_grad:
                    val = grads[pos]
                    pos += 1
                    if dst is not None and val is not None:
                        dst.copy_(val.detach())
            saved[0] = None

        return _StaticGraphSlot(
            fwd_graph=_MockGraph(_run_fwd),
            bwd_graph=_MockGraph(_run_bwd),
            static_user_inputs=u_in,
            static_outputs=(out_buf,),
            static_grad_outputs=(go_last,),
            static_grad_inputs=gi_list,
            trainable_params=all_params,
            single_output=True,
        )

    monkeypatch.setattr(cgb, "_capture_monolithic_two_phase", _mock_mono_capture)


def test_static_graph_runner_monolithic_full_backbone_parity_grad_accum_and_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monolithic full-backbone CUDA graph collapses all L layers into 1 fwd + 1 bwd replay, preserves exact
    output/input-grad/param-grad parity under ``grad_accum > 1``, ``zero_grad(set_to_none=False)``, and adversarial
    mempool overwrites, passes layers ``1..L-1`` through as no-ops, and falls back to eager on packed batches without
    dropping the capture."""
    events: list[str] = []
    _install_mock_monolithic_two_phase_capture(monkeypatch, events, simulate_fwd_pool_overwrite=True)
    _install_mock_full_layer_two_phase_capture(monkeypatch, events)
    _install_mock_chained_two_phase_capture(monkeypatch, events)
    torch.manual_seed(81)

    model = _ToyGlimmerBackbone(rope_flags=(True, False, True), hidden=16)
    ref = copy.deepcopy(model)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)

    opt_m = torch.optim.SGD(model.parameters(), lr=0.05)
    opt_r = torch.optim.SGD(ref.parameters(), lr=0.05)

    for step in range(4):
        opt_m.zero_grad(set_to_none=(step % 2 == 0))
        opt_r.zero_grad(set_to_none=(step % 2 == 0))

        for _micro in range(2):
            x = torch.randn(2, 6, 16, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_(True)
            cos = torch.randn(1, 6, 8)
            sin = torch.randn(1, 6, 8)
            target = torch.randn(2, 6, 16)

            y_m = model.forward_with_runner(
                runner, x, cos, sin, all_tier_0=True, full_layer_eligible=True, monolithic_eligible=True
            )
            y_r = ref.forward_eager(x_ref, cos, sin)
            torch.testing.assert_close(y_m, y_r, atol=1e-5, rtol=1e-5)

            ((y_m - target) ** 2).mean().backward()
            ((y_r - target) ** 2).mean().backward()
            torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

        for (nm, pm), (nr, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            assert nm == nr
            torch.testing.assert_close(pm.grad, pr.grad, atol=1e-5, rtol=1e-5)

        opt_m.step()
        opt_r.step()

    assert runner.is_captured
    assert runner._captured_sig is not None and runner._captured_sig.monolithic is True
    assert runner._mono_slot is not None
    assert runner._slots_full == () and runner._slots_a == () and runner._slots_b == ()
    assert not runner.monolithic_step_active

    assert [e for e in events if e.startswith("cap_")] == ["cap_mono_fwd", "cap_mono_bwd"]
    assert runner._mono_slot.fwd_graph.replays == 7
    assert runner._mono_slot.bwd_graph.replays == 7

    # Non-uniform packed batch executes eager cleanly WITHOUT invalidating the monolithic graph.
    x_packed = torch.randn(2, 6, 16, requires_grad=True)
    x_packed_ref = x_packed.detach().clone().requires_grad_(True)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)
    y_packed = model.forward_with_runner(
        runner, x_packed, cos, sin, all_tier_0=True, full_layer_eligible=False, monolithic_eligible=False
    )
    torch.testing.assert_close(y_packed, ref.forward_eager(x_packed_ref, cos, sin), atol=1e-5, rtol=1e-5)
    y_packed.sum().backward()
    assert runner.is_captured and runner._mono_slot.fwd_graph.replays == 7

    # Next uniform step resumes monolithic replay immediately.
    x_u = torch.randn(2, 6, 16, requires_grad=True)
    y_u = model.forward_with_runner(
        runner, x_u, cos, sin, all_tier_0=True, full_layer_eligible=True, monolithic_eligible=True
    )
    y_u.sum().backward()
    assert runner._mono_slot.fwd_graph.replays == 8


def test_static_graph_runner_monolithic_cascade_token_cap_nope0_and_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``HALO_STATIC_CUDA_GRAPHS_MONOLITHIC=0``, token cap (``>_MAX_MONOLITHIC_TOKENS``), NoPE-at-layer-0 with
    later RoPE, and the 3-level failure cascade (monolithic -> per-layer full-layer -> split 2-subgraph)."""
    events: list[str] = []
    _install_mock_monolithic_two_phase_capture(monkeypatch, events)
    _install_mock_full_layer_two_phase_capture(monkeypatch, events)
    _install_mock_chained_two_phase_capture(monkeypatch, events)
    torch.manual_seed(83)

    model = _ToyGlimmerBackbone(rope_flags=(True, False), hidden=16)
    ref = copy.deepcopy(model)
    x = torch.randn(2, 6, 16, requires_grad=True)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)

    # 1. HALO_STATIC_CUDA_GRAPHS_MONOLITHIC=0 drops straight to per-layer full-layer mode.
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_MONOLITHIC", "0")
    r_opt = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        y = model.forward_with_runner(
            r_opt,
            x.detach().requires_grad_(True),
            cos,
            sin,
            all_tier_0=True,
            full_layer_eligible=True,
            monolithic_eligible=True,
        )
        y.sum().backward()
    assert r_opt.is_captured and r_opt._mono_slot is None and len(r_opt._slots_full) == 2

    # 2. Token count exceeding _MAX_MONOLITHIC_TOKENS selects per-layer full-layer mode.
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_MONOLITHIC", "1")
    monkeypatch.setattr(cgb, "_MAX_MONOLITHIC_TOKENS", 8)
    r_cap = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        y = model.forward_with_runner(
            r_cap,
            x.detach().requires_grad_(True),
            cos,
            sin,
            all_tier_0=True,
            full_layer_eligible=True,
            monolithic_eligible=True,
        )
        y.sum().backward()
    assert r_cap.is_captured and r_cap._mono_slot is None and len(r_cap._slots_full) == 2

    # 3. Layer 0 NoPE while Layer 1 is RoPE safely falls back to per-layer full-layer (layer 0 cannot copy shared RoPE).
    monkeypatch.setattr(cgb, "_MAX_MONOLITHIC_TOKENS", 4096)
    nope0_model = _ToyGlimmerBackbone(rope_flags=(False, True), hidden=16)
    r_nope0 = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        y = nope0_model.forward_with_runner(
            r_nope0,
            x.detach().requires_grad_(True),
            cos,
            sin,
            all_tier_0=True,
            full_layer_eligible=True,
            monolithic_eligible=True,
        )
        y.sum().backward()
    assert r_nope0.is_captured and r_nope0._mono_slot is None and len(r_nope0._slots_full) == 2

    # 4. Monolithic failure -> per-layer full-layer; both failing -> split 2-subgraph, with exact parity and _failed=False.
    def _boom(**_kwargs):
        raise RuntimeError("simulated capture failure")

    monkeypatch.setattr(cgb, "_capture_monolithic_two_phase", _boom)
    r_fb1 = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        xin = x.detach().clone().requires_grad_(True)
        y = model.forward_with_runner(
            r_fb1, xin, cos, sin, all_tier_0=True, full_layer_eligible=True, monolithic_eligible=True
        )
        torch.testing.assert_close(y, ref.forward_eager(xin.detach(), cos, sin), atol=1e-5, rtol=1e-5)
        y.sum().backward()
    assert r_fb1.is_captured and r_fb1._failed is False and r_fb1._mono_slot is None and len(r_fb1._slots_full) == 2

    monkeypatch.setattr(cgb, "_capture_full_layer_two_phase", _boom)
    r_fb2 = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        xin = x.detach().clone().requires_grad_(True)
        y = model.forward_with_runner(
            r_fb2, xin, cos, sin, all_tier_0=True, full_layer_eligible=True, monolithic_eligible=True
        )
        torch.testing.assert_close(y, ref.forward_eager(xin.detach(), cos, sin), atol=1e-5, rtol=1e-5)
        y.sum().backward()
    assert r_fb2.is_captured and r_fb2._failed is False and len(r_fb2._slots_a) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
