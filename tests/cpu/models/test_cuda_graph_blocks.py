"""Adversarial CPU tests for ``halo.models.cuda_graph_blocks.StaticBlockGraphRunner``."""

from __future__ import annotations

import copy
import gc

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.compacted_ce import compacted_linear_cross_entropy, run_static_compacted_ce
from halo.models import cuda_graph_blocks as cgb
from halo.models.cuda_graph_blocks import (
    StaticBlockGraphRunner,
    _is_single_gpu_plain_model,
    _StaticGraphSlot,
)


class _ToyLayer(nn.Module):
    """Minimal 2-subgraph decoder layer mimicking Qwen3 (Subgraph A -> eager attn -> Subgraph B)."""

    def __init__(self, hidden: int = 16, heads: int = 2) -> None:
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp_up = nn.Linear(hidden, hidden * 2, bias=False)
        self.mlp_down = nn.Linear(hidden * 2, hidden, bias=False)

    def sub_a(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.heads, self.head_dim) * cos.unsqueeze(2)
        k = self.k_proj(x).view(bsz, seq_len, self.heads, self.head_dim) + sin.unsqueeze(2) * 0.1
        v = self.v_proj(x).view(bsz, seq_len, self.heads, self.head_dim)
        return q, k, v

    def eager_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Pure tensor attention standing in for variable-length FlashAttention.
        scores = torch.einsum("bshd,bthd->bhst", q, k) * (self.head_dim**-0.5)
        probs = scores.softmax(dim=-1)
        return torch.einsum("bhst,bthd->bshd", probs, v).contiguous()

    def sub_b(self, residual: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = residual.shape
        h = residual + self.o_proj(attn_out.reshape(bsz, seq_len, self.hidden))
        mlp = self.mlp_down(F.silu(self.mlp_up(h)))
        return h + mlp

    def full_layer(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = self.sub_a(x, cos, sin)
        attn_out = self.eager_attn(q, k, v)
        return self.sub_b(x, attn_out)


class _ToyBackbone(nn.Module):
    def __init__(self, num_layers: int = 2, hidden: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(hidden=hidden) for _ in range(num_layers)])

    def forward_eager(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            q, k, v = layer.sub_a(x, cos, sin)
            attn_out = layer.eager_attn(q, k, v)
            x = layer.sub_b(x, attn_out)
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
        provide_full_builder: bool = False,
    ) -> torch.Tensor:
        layers = list(self.layers)

        def _build_fns(layer: nn.Module):
            assert isinstance(layer, _ToyLayer)
            return (
                layer.sub_a,
                (layer.q_proj, layer.k_proj, layer.v_proj),
                layer.sub_b,
                (layer.o_proj, layer.mlp_up, layer.mlp_down),
            )

        def _build_full_fn(layer: nn.Module):
            assert isinstance(layer, _ToyLayer)
            return (
                layer.full_layer,
                (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj, layer.mlp_up, layer.mlp_down),
            )

        with runner.step_scope(
            layers,
            batch_size=int(x.shape[0]),
            seq_len=int(x.shape[1]),
            device=x.device,
            all_tier_0=all_tier_0,
            build_layer_fns=_build_fns,
            full_layer_eligible=full_layer_eligible,
            build_full_layer_fn=_build_full_fn if provide_full_builder else None,
        ) as active:
            h = x
            for idx, layer in enumerate(self.layers):
                assert isinstance(layer, _ToyLayer)
                if active is not None and active.is_replaying:
                    if active.is_full_layer_replaying and active.can_replay_full_layer(idx, h, cos, sin):
                        h = active.replay_full_layer(idx, h, cos, sin)
                        continue
                    if active.can_replay_layer(idx, h, cos, sin):
                        q, k, v = active.replay_subgraph_a(idx, h, cos, sin)
                        attn_out = layer.eager_attn(q, k, v)
                        h = active.replay_subgraph_b(idx, h, attn_out)
                        continue
                q, k, v = layer.sub_a(h, cos, sin)
                attn_out = layer.eager_attn(q, k, v)
                if active is not None and active.is_observing:
                    active.record_observation(idx, hidden_states=h, cos=cos, sin=sin, attn_out=attn_out)
                h = layer.sub_b(h, attn_out)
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


def _install_mock_two_phase_capture(monkeypatch: pytest.MonkeyPatch, event_log: list[str]) -> None:
    """Replace ``_capture_slots_two_phase`` with a faithful CPU executable mock that verifies the exact 2-phase
    ordering (``fwd 0..N-1`` then ``bwd N-1..0``) and populates static IO/grad buffers on replay."""

    def _mock_capture(
        *,
        specs,
        gpu_step_seed,
        autocast_enabled,
        autocast_dtype,
        device,
        num_warmup_iters=2,
        fwd_input_links=None,
        bwd_go_links=None,
    ):
        del autocast_enabled, autocast_dtype, device, num_warmup_iters
        n_slots = len(specs)
        static_outputs_list: list[tuple[torch.Tensor, ...]] = []
        static_go_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots
        static_gi_list: list[tuple[torch.Tensor | None, ...]] = [()] * n_slots
        effective_inputs: list[tuple[torch.Tensor, ...]] = []
        live_out_boxes: list[list[tuple[torch.Tensor, ...] | None]] = [[None] for _ in range(n_slots)]

        # Phase 1: forward 0..N-1 (honoring fwd_input_links aliasing!)
        for idx, (fn, base_inputs, _, _, _) in enumerate(specs):
            event_log.append(f"cap_fwd:{idx}")
            ui = list(base_inputs)
            if fwd_input_links and idx in fwd_input_links:
                for in_pos, src_slot, src_out in fwd_input_links[idx]:
                    ui[in_pos] = (
                        static_outputs_list[src_slot][src_out].detach().requires_grad_(ui[in_pos].requires_grad)
                    )
            user_inputs = tuple(ui)
            effective_inputs.append(user_inputs)
            raw = fn(*user_inputs)
            flat = (raw,) if isinstance(raw, torch.Tensor) else tuple(raw)
            live_out_boxes[idx][0] = flat
            static_outputs_list.append(tuple(o.detach().clone() for o in flat))

        # Phase 2: backward N-1..0 (honoring bwd_go_links aliasing!)
        for idx in range(n_slots - 1, -1, -1):
            event_log.append(f"cap_bwd:{idx}")
            _, _, trainable_params, _, _ = specs[idx]
            user_inputs = effective_inputs[idx]
            flat = live_out_boxes[idx][0]
            assert flat is not None
            surface = user_inputs + trainable_params
            go_ov: dict[int, torch.Tensor] = {}
            if bwd_go_links and idx in bwd_go_links:
                for out_pos, c_slot, c_in in bwd_go_links[idx]:
                    c_gi = static_gi_list[c_slot][c_in]
                    if c_gi is not None:
                        go_ov[out_pos] = c_gi
            s_go = tuple(
                (go_ov[pos] if pos in go_ov else torch.zeros_like(o)) if o.requires_grad else None
                for pos, o in enumerate(flat)
            )
            out_req = tuple(o for o in flat if o.requires_grad)
            go_req = tuple(g for g in s_go if g is not None)
            req_inputs = tuple(t for t in surface if t.requires_grad)
            raw_g = (
                torch.autograd.grad(out_req, req_inputs, go_req, only_inputs=True, allow_unused=True)
                if (out_req and req_inputs)
                else None
            )
            gi: list[torch.Tensor | None] = []
            pos = 0
            for t in surface:
                if t.requires_grad and raw_g is not None:
                    val = raw_g[pos]
                    gi.append(val.detach().clone() if val is not None else None)
                    pos += 1
                else:
                    gi.append(None)
            static_go_list[idx] = s_go
            static_gi_list[idx] = tuple(gi)
            live_out_boxes[idx][0] = None

        slots: list[_StaticGraphSlot] = []
        for idx, (fn, _, trainable_params, single_output, _) in enumerate(specs):
            user_inputs = effective_inputs[idx]
            out_bufs = static_outputs_list[idx]
            go_bufs = static_go_list[idx]
            gi_bufs = static_gi_list[idx]
            saved_box: list[tuple[torch.Tensor, ...] | None] = [None]

            def _make_fwd(
                _fn=fn,
                _inputs=user_inputs,
                _out_bufs=out_bufs,
                _saved_box=saved_box,
                _idx=idx,
            ):
                def _run():
                    event_log.append(f"rep_fwd:{_idx}")
                    with torch.enable_grad():
                        raw = _fn(*_inputs)
                    flat = (raw,) if isinstance(raw, torch.Tensor) else tuple(raw)
                    _saved_box[0] = flat
                    for dst, src in zip(_out_bufs, flat, strict=True):
                        dst.copy_(src.detach())

                return _run

            def _make_bwd(
                _inputs=user_inputs,
                _params=trainable_params,
                _go_bufs=go_bufs,
                _gi_bufs=gi_bufs,
                _saved_box=saved_box,
                _idx=idx,
            ):
                def _run():
                    event_log.append(f"rep_bwd:{_idx}")
                    flat = _saved_box[0]
                    assert flat is not None
                    surface = _inputs + _params
                    out_req = tuple(o for o in flat if o.requires_grad)
                    go_req = tuple(g for g in _go_bufs if g is not None)
                    req_inputs = tuple(t for t in surface if t.requires_grad)
                    raw_g = torch.autograd.grad(out_req, req_inputs, go_req, only_inputs=True, allow_unused=True)
                    pos = 0
                    for t, dst in zip(surface, _gi_bufs, strict=True):
                        if t.requires_grad:
                            val = raw_g[pos]
                            pos += 1
                            if dst is not None and val is not None:
                                dst.copy_(val.detach())
                    _saved_box[0] = None

                return _run

            slots.append(
                _StaticGraphSlot(
                    fwd_graph=_MockGraph(_make_fwd()),
                    bwd_graph=_MockGraph(_make_bwd()),
                    static_user_inputs=user_inputs,
                    static_outputs=out_bufs,
                    static_grad_outputs=go_bufs,
                    static_grad_inputs=gi_bufs,
                    trainable_params=trainable_params,
                    single_output=single_output,
                )
            )
        return tuple(slots)

    monkeypatch.setattr(cgb, "_capture_slots_two_phase", _mock_capture)


def test_static_graph_runner_observe_capture_replay_parity_and_grad_accum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _install_mock_two_phase_capture(monkeypatch, events)
    torch.manual_seed(11)

    model = _ToyBackbone(num_layers=2, hidden=16)
    ref = copy.deepcopy(model)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)

    opt_m = torch.optim.SGD(model.parameters(), lr=0.05)
    opt_r = torch.optim.SGD(ref.parameters(), lr=0.05)

    for step in range(4):
        opt_m.zero_grad(set_to_none=(step % 2 == 0))
        opt_r.zero_grad(set_to_none=(step % 2 == 0))

        # Run 2 gradient-accumulation micro-steps per optimizer step to hammer the p.grad alias guard!
        for _micro in range(2):
            x = torch.randn(2, 6, 16)
            cos = torch.randn(1, 6, 8)
            sin = torch.randn(1, 6, 8)
            target = torch.randn(2, 6, 16)

            y_m = model.forward_with_runner(runner, x, cos, sin, all_tier_0=True)
            y_r = ref.forward_eager(x, cos, sin)
            torch.testing.assert_close(y_m, y_r, atol=1e-5, rtol=1e-5)

            ((y_m - target) ** 2).mean().backward()
            ((y_r - target) ** 2).mean().backward()

        for (nm, pm), (nr, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            assert nm == nr
            torch.testing.assert_close(pm.grad, pr.grad, atol=1e-5, rtol=1e-5)

        opt_m.step()
        opt_r.step()

    assert runner.is_captured
    # Capture order MUST be Phase 1 (fwd 0..3) strictly before Phase 2 (bwd 3..0).
    cap_events = [e for e in events if e.startswith("cap_")]
    assert cap_events == [
        "cap_fwd:0",
        "cap_fwd:1",
        "cap_fwd:2",
        "cap_fwd:3",
        "cap_bwd:3",
        "cap_bwd:2",
        "cap_bwd:1",
        "cap_bwd:0",
    ]
    # GPU step seed must have advanced once per replayed micro-step (7 replays after 1 observation micro-step).
    assert runner._gpu_step_seed is not None and int(runner._gpu_step_seed.item()) == 8


def test_static_graph_runner_dynamic_shape_fallback_multiforward_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _install_mock_two_phase_capture(monkeypatch, events)
    torch.manual_seed(23)

    model = _ToyBackbone(num_layers=2, hidden=16)
    ref = copy.deepcopy(model)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)

    # Step 1: observe; Step 2: capture + replay.
    for _ in range(2):
        x = torch.randn(2, 6, 16)
        cos = torch.randn(1, 6, 8)
        sin = torch.randn(1, 6, 8)
        y = model.forward_with_runner(runner, x, cos, sin)
        y.sum().backward()
    assert runner.is_captured
    replays_after_step2 = runner._slots_a[0].fwd_graph.replays
    assert replays_after_step2 == 1

    # Dynamic seq_len -> must fall back cleanly to eager WITHOUT invalidating captured graphs.
    x_dyn = torch.randn(2, 9, 16)
    cos_dyn = torch.randn(1, 9, 8)
    sin_dyn = torch.randn(1, 9, 8)
    y_dyn = model.forward_with_runner(runner, x_dyn, cos_dyn, sin_dyn)
    torch.testing.assert_close(y_dyn, ref.forward_eager(x_dyn, cos_dyn, sin_dyn), atol=1e-5, rtol=1e-5)
    y_dyn.sum().backward()
    assert runner.is_captured
    assert runner._slots_a[0].fwd_graph.replays == replays_after_step2

    # Multi-forward guard: 1st forward replays (arming _in_flight_replay), 2nd live forward before 1st backward
    # MUST fall back to eager so static buffers are not overwritten.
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
    model = _ToyBackbone(num_layers=1, hidden=16)

    # 1. Opt-out via env var.
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS", "0")
    disabled_runner = StaticBlockGraphRunner(allow_cpu_for_test=True)
    x = torch.randn(1, 4, 16)
    cos = torch.randn(1, 4, 8)
    sin = torch.randn(1, 4, 8)
    y = model.forward_with_runner(disabled_runner, x, cos, sin)
    y.sum().backward()
    assert not disabled_runner.is_captured
    assert not disabled_runner.is_observing

    # 2. Capture error disables runner cleanly and falls back to eager.
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS", "1")

    def _boom(**_kwargs):
        raise RuntimeError("simulated graph capture failure")

    monkeypatch.setattr(cgb, "_capture_slots_two_phase", _boom)
    err_runner = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        y = model.forward_with_runner(err_runner, x, cos, sin)
        y.sum().backward()
    assert not err_runner.is_captured
    assert err_runner._failed is True

    # 3. Forward hooks and CPU params rejected by _is_single_gpu_plain_model.
    assert not _is_single_gpu_plain_model(list(model.layers))
    hook = model.layers[0].register_forward_hook(lambda _m, _i, o: o)
    try:
        assert not _is_single_gpu_plain_model(list(model.layers))
    finally:
        hook.remove()


def test_full_layer_chained_cuda_graphs_zero_copy_and_piecewise_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _install_mock_two_phase_capture(monkeypatch, events)
    torch.manual_seed(41)

    model = _ToyBackbone(num_layers=3, hidden=16)
    ref = copy.deepcopy(model)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)

    opt_m = torch.optim.SGD(model.parameters(), lr=0.05)
    opt_r = torch.optim.SGD(ref.parameters(), lr=0.05)

    for step in range(3):
        opt_m.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)
        x = torch.randn(2, 6, 16)
        cos = torch.randn(1, 6, 8)
        sin = torch.randn(1, 6, 8)
        target = torch.randn(2, 6, 16)

        y_m = model.forward_with_runner(
            runner, x, cos, sin, all_tier_0=True, full_layer_eligible=True, provide_full_builder=True
        )
        y_r = ref.forward_eager(x, cos, sin)
        torch.testing.assert_close(y_m, y_r, atol=1e-5, rtol=1e-5)

        ((y_m - target) ** 2).mean().backward()
        ((y_r - target) ** 2).mean().backward()
        for (_, pm), (_, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            torch.testing.assert_close(pm.grad, pr.grad, atol=1e-5, rtol=1e-5)
        opt_m.step()
        opt_r.step()

    assert runner.is_captured
    assert len(runner._slots_full) == 3 and len(runner._slots_a) == 0
    # Verify inter-layer zero-copy chaining in BOTH forward and backward!
    for i in range(1, 3):
        assert (
            runner._slots_full[i].static_user_inputs[0].data_ptr()
            == runner._slots_full[i - 1].static_outputs[0].data_ptr()
        )
    for i in range(0, 2):
        assert (
            runner._slots_full[i].static_grad_outputs[0].data_ptr()
            == runner._slots_full[i + 1].static_grad_inputs[0].data_ptr()
        )
    assert [e for e in events if e.startswith("cap_")] == [
        "cap_fwd:0",
        "cap_fwd:1",
        "cap_fwd:2",
        "cap_bwd:2",
        "cap_bwd:1",
        "cap_bwd:0",
    ]

    # Packed non-plain step (full_layer_eligible=False) must fall back to eager cleanly WITHOUT invalidating!
    replays_before = runner._slots_full[0].fwd_graph.replays
    x_p = torch.randn(2, 6, 16)
    cos_p = torch.randn(1, 6, 8)
    sin_p = torch.randn(1, 6, 8)
    y_p = model.forward_with_runner(
        runner, x_p, cos_p, sin_p, all_tier_0=True, full_layer_eligible=False, provide_full_builder=True
    )
    torch.testing.assert_close(y_p, ref.forward_eager(x_p, cos_p, sin_p), atol=1e-5, rtol=1e-5)
    y_p.sum().backward()
    assert runner.is_captured and runner._slots_full[0].fwd_graph.replays == replays_before

    # If full-layer capture raises, runner MUST automatically fall back to Chained Piecewise mode!
    orig_mock = cgb._capture_slots_two_phase
    calls = [0]

    def _fail_full_then_piecewise(**kwargs):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("simulated FA capture rejection")
        return orig_mock(**kwargs)

    monkeypatch.setattr(cgb, "_capture_slots_two_phase", _fail_full_then_piecewise)
    fb_runner = StaticBlockGraphRunner(allow_cpu_for_test=True)
    for _ in range(2):
        xf = torch.randn(2, 6, 16)
        yf = model.forward_with_runner(
            fb_runner, xf, cos_p, sin_p, all_tier_0=True, full_layer_eligible=True, provide_full_builder=True
        )
        yf.sum().backward()
    assert fb_runner.is_captured and not fb_runner._failed
    assert len(fb_runner._slots_full) == 0 and len(fb_runner._slots_a) == 3 and len(fb_runner._slots_b) == 3
    # Verify inter-layer forward chaining in Piecewise fallback!
    for i in range(1, 3):
        prev_out_ptr = fb_runner._slots_b[i - 1].static_outputs[0].data_ptr()
        assert fb_runner._slots_a[i].static_user_inputs[0].data_ptr() == prev_out_ptr
        assert fb_runner._slots_b[i].static_user_inputs[0].data_ptr() == prev_out_ptr


def test_static_graph_runner_hysteresis_latch_and_fsdp_ep_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _install_mock_two_phase_capture(monkeypatch, events)
    torch.manual_seed(53)

    model = _ToyBackbone(num_layers=2, hidden=16)
    runner = StaticBlockGraphRunner(allow_cpu_for_test=True)
    x = torch.randn(2, 6, 16)
    cos = torch.randn(1, 6, 8)
    sin = torch.randn(1, 6, 8)

    # Observe (step 1) + capture (step 2).
    for _ in range(2):
        y = model.forward_with_runner(runner, x, cos, sin, all_tier_0=True)
        y.sum().backward()
    assert runner.is_captured
    cap_count = sum(1 for e in events if e.startswith("cap_fwd:"))

    # TapeSAC downgrade (all_tier_0=False) MUST invalidate graphs AND latch the regime (no recapture ping-pong!).
    y_down = model.forward_with_runner(runner, x, cos, sin, all_tier_0=False)
    y_down.sum().backward()
    assert not runner.is_captured
    assert len(runner._abandoned_sigs) == 1

    # Even if all_tier_0 flips back to True on later steps, the 1-way latch prevents recapture ping-pong.
    for _ in range(3):
        y_back = model.forward_with_runner(runner, x, cos, sin, all_tier_0=True)
        y_back.sum().backward()
    assert not runner.is_captured
    assert sum(1 for e in events if e.startswith("cap_fwd:")) == cap_count

    # _is_single_gpu_plain_model rejects FSDP2-managed and EP layers even on fake CUDA params.
    class _FakeCudaParam(nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    plain = nn.ModuleList([nn.Linear(4, 4, bias=False)])
    plain[0].weight = _FakeCudaParam(torch.randn(4, 4))
    assert _is_single_gpu_plain_model(list(plain))

    plain[0]._is_fsdp_managed_module = True
    assert not _is_single_gpu_plain_model(list(plain))
    delattr(plain[0], "_is_fsdp_managed_module")

    plain[0].ep_size = 8
    assert not _is_single_gpu_plain_model(list(plain))


def test_monolithic_full_iter_graph_runner_grad_accum_guards_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``MonolithicFullIterGraphRunner`` + ``_MonolithicFwdCEFn`` exact parity against eager on CPU with mock
    graph capture: direct static ``param.grad`` assignment on ``grad_accum=1``, safe accumulation on ``grad_accum=2``,
    ``zero_grad(set_to_none=False)`` safety, ``_in_flight_replay`` guard, and ``>4096`` token cap rejection."""
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS", "1")
    monkeypatch.setenv("HALO_STATIC_CUDA_GRAPHS_FULL_LAYER", "1")
    monkeypatch.setenv("HALO_MONOLITHIC_CUDA_GRAPH", "1")
    monkeypatch.setenv("HALO_MONOLITHIC_CUDA_GRAPH_MAX_TOKENS", "64")

    torch.manual_seed(314)
    vocab, hidden, bsz, seq_len = 48, 16, 2, 8

    class _ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.embed.weight.requires_grad_(False)
            self.layers = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(2)])
            self.norm = nn.LayerNorm(hidden, elementwise_affine=False)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.lm_head.weight.requires_grad_(False)

        def rotary(self, h: torch.Tensor, pos_ids: torch.Tensor):
            return pos_ids.float().unsqueeze(-1), pos_ids.float().unsqueeze(-1)

        def run_layer(self, layer: nn.Module, h: torch.Tensor, _cos: torch.Tensor, _sin: torch.Tensor) -> torch.Tensor:
            return h + torch.tanh(layer(h))

        def eager_loss(self, input_ids: torch.Tensor, labels: torch.Tensor, num_items=None):
            h = self.embed(input_ids)
            cos, sin = self.rotary(h, torch.arange(input_ids.shape[1]).unsqueeze(0).expand_as(input_ids))
            for ly in self.layers:
                h = self.run_layer(ly, h, cos, sin)
            h_n = self.norm(h)
            shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:].reshape(-1)
            return compacted_linear_cross_entropy(
                h_n.reshape(-1, hidden),
                self.lm_head.weight,
                shifted,
                ignore_index=-100,
                num_items_in_batch=num_items,
                return_token_accuracy=True,
            )

    m_eager = _ToyLM()
    m_mono = _ToyLM()
    with torch.no_grad():
        for p1, p2 in zip(m_eager.parameters(), m_mono.parameters(), strict=True):
            p2.copy_(p1)

    # Install a CPU-runnable mock monolithic state directly exercising _MonolithicFwdCEFn + MonolithicFullIterGraphRunner!
    runner = cgb.MonolithicFullIterGraphRunner(allow_cpu_for_test=True)

    def _mock_try_capture(
        *,
        sig: cgb.MonolithicCaptureSignature,
        layers,
        embed_tokens,
        rotary_emb,
        final_norm,
        lm_head,
        run_full_layer_fn,
        run_static_ce_fn,
    ) -> bool:
        trainable = cgb._unique_trainable_params([*layers, final_norm])
        static_ids = torch.zeros((sig.batch_size, sig.seq_len), dtype=sig.input_ids_dtype)
        static_pos = (
            torch.arange(sig.seq_len, dtype=torch.long).unsqueeze(0).expand(sig.batch_size, sig.seq_len).contiguous()
        )
        static_targets = torch.full((sig.batch_size * sig.seq_len,), sig.ignore_index, dtype=torch.long)
        static_denom = torch.tensor(-1.0, dtype=torch.float32)
        static_loss = torch.zeros((), dtype=torch.float32)
        static_acc = torch.zeros((), dtype=torch.float32)
        static_grad_loss = torch.ones((), dtype=torch.float32)
        gpu_step_seed = torch.ones((), dtype=torch.int64)
        grad_bufs = [torch.zeros_like(p) for p in trainable]
        holder: dict[str, torch.Tensor | None] = {"h_live": None, "d_hidden": None}

        class _FwdGraph:
            def replay(self) -> None:
                with torch.enable_grad():
                    h = embed_tokens(static_ids)
                    cos, sin = rotary_emb(h, static_pos)
                    for ly in layers:
                        h = run_full_layer_fn(ly, h, cos, sin)
                    h_n = final_norm(h)
                loss_v, acc_v, dh_2d = run_static_ce_fn(
                    h_n.detach().reshape(-1, h_n.shape[-1]),
                    lm_head.weight,
                    static_targets,
                    static_denom=static_denom,
                    ignore_index=sig.ignore_index,
                    label_smoothing=0.0,
                    return_token_accuracy=sig.return_token_accuracy,
                )
                static_loss.copy_(loss_v)
                static_acc.copy_(acc_v)
                holder["h_live"] = h_n
                holder["d_hidden"] = dh_2d.view_as(h_n)

        class _BwdGraph:
            def replay(self) -> None:
                h_n = holder["h_live"]
                dh = holder["d_hidden"]
                assert h_n is not None and dh is not None
                g_h = (dh.float() * static_grad_loss).to(dh.dtype)
                grads = torch.autograd.grad((h_n,), trainable, grad_outputs=(g_h,), only_inputs=True)
                for buf, g in zip(grad_bufs, grads, strict=True):
                    buf.copy_(g)
                holder["h_live"] = None
                holder["d_hidden"] = None

        runner._state = cgb._MonolithicGraphState(
            fwd_graph=_FwdGraph(),
            bwd_graph=_BwdGraph(),
            static_input_ids=static_ids,
            static_pos_ids=static_pos,
            static_targets=static_targets,
            static_denom=static_denom,
            static_loss=static_loss,
            static_token_accuracy=static_acc,
            static_grad_loss=static_grad_loss,
            gpu_step_seed=gpu_step_seed,
            param_grad_pairs=tuple(zip(trainable, grad_bufs, strict=True)),
            return_token_accuracy=sig.return_token_accuracy,
        )
        runner._captured_sig = sig
        runner._param_guards = cgb._all_layer_param_guards([*layers, embed_tokens, final_norm, lm_head])
        runner._anchor = torch.zeros((), dtype=torch.float32, requires_grad=True)
        return True

    monkeypatch.setattr(runner, "_try_capture", _mock_try_capture)

    # 1. Token count > max_tokens (64) MUST return None cleanly (e.g. 16K stays on chained graphs!).
    big_ids = torch.randint(0, vocab, (2, 40))
    big_lbl = big_ids.clone()
    assert (
        runner.try_run_step(
            layers=list(m_mono.layers),
            embed_tokens=m_mono.embed,
            rotary_emb=m_mono.rotary,
            final_norm=m_mono.norm,
            lm_head=m_mono.lm_head,
            input_ids=big_ids,
            labels=big_lbl,
            shift_labels=None,
            ignore_index=-100,
            num_items_in_batch=None,
            return_token_accuracy=True,
            all_tier_0=True,
            tape_sac_calibrated=True,
            run_full_layer_fn=m_mono.run_layer,
            run_static_ce_fn=run_static_compacted_ce,
        )
        is None
    )

    # 2. grad_accum == 1: captures on calibrated step, matches eager loss/acc/grads, AND assigns static grad ptrs!
    ids1 = torch.randint(0, vocab, (bsz, seq_len))
    lbl1 = ids1.clone()
    lbl1[0, 3] = -100
    l_e1, a_e1 = m_eager.eager_loss(ids1, lbl1)
    l_e1.backward()

    out1 = runner.try_run_step(
        layers=list(m_mono.layers),
        embed_tokens=m_mono.embed,
        rotary_emb=m_mono.rotary,
        final_norm=m_mono.norm,
        lm_head=m_mono.lm_head,
        input_ids=ids1,
        labels=lbl1,
        shift_labels=None,
        ignore_index=-100,
        num_items_in_batch=None,
        return_token_accuracy=True,
        all_tier_0=True,
        tape_sac_calibrated=True,
        run_full_layer_fn=m_mono.run_layer,
        run_static_ce_fn=run_static_compacted_ce,
    )
    assert out1 is not None and runner.is_captured
    l_m1, a_m1 = out1
    assert runner._in_flight_replay is True
    # Overlapping forward while first backward has not run MUST fall back to None cleanly!
    assert (
        runner.try_run_step(
            layers=list(m_mono.layers),
            embed_tokens=m_mono.embed,
            rotary_emb=m_mono.rotary,
            final_norm=m_mono.norm,
            lm_head=m_mono.lm_head,
            input_ids=ids1,
            labels=lbl1,
            shift_labels=None,
            ignore_index=-100,
            num_items_in_batch=None,
            return_token_accuracy=True,
            all_tier_0=True,
            tape_sac_calibrated=True,
            run_full_layer_fn=m_mono.run_layer,
            run_static_ce_fn=run_static_compacted_ce,
        )
        is None
    )
    l_m1.backward()
    assert runner._in_flight_replay is False
    torch.testing.assert_close(l_m1, l_e1)
    assert a_m1 is not None and a_e1 is not None
    torch.testing.assert_close(a_m1, a_e1)
    assert runner._state is not None
    for (p_m, g_buf), p_e in zip(runner._state.param_grad_pairs, m_eager.layers, strict=True):
        assert p_m.grad is not None and p_m.grad.data_ptr() == g_buf.data_ptr()
        torch.testing.assert_close(p_m.grad, p_e.weight.grad)

    # 3. The same capture uses pre-shifted labels for the second microstep.
    ids2 = torch.randint(0, vocab, (bsz, seq_len))
    lbl2 = ids2.clone()
    l_e2, _ = m_eager.eager_loss(ids2, lbl2, num_items=20)
    (l_e2 * 0.5).backward()
    static_targets = runner._state.static_targets
    precomputed_shifted = torch.full_like(lbl2, -100)
    precomputed_shifted[:, :-1].copy_(lbl2[:, 1:])

    out2 = runner.try_run_step(
        layers=list(m_mono.layers),
        embed_tokens=m_mono.embed,
        rotary_emb=m_mono.rotary,
        final_norm=m_mono.norm,
        lm_head=m_mono.lm_head,
        input_ids=ids2,
        labels=lbl2,
        shift_labels=None,
        ignore_index=-100,
        num_items_in_batch=20,
        return_token_accuracy=True,
        all_tier_0=True,
        tape_sac_calibrated=True,
        run_full_layer_fn=m_mono.run_layer,
        run_static_ce_fn=run_static_compacted_ce,
        precomputed_shifted=precomputed_shifted,
    )
    assert out2 is not None
    assert runner._state.static_targets is static_targets
    torch.testing.assert_close(static_targets.view_as(lbl2), precomputed_shifted, rtol=0, atol=0)
    weighted_loss = out2[0] * 0.5
    del out2
    assert runner._in_flight_replay
    weighted_loss.backward()
    for ly_m, ly_e in zip(m_mono.layers, m_eager.layers, strict=True):
        torch.testing.assert_close(ly_m.weight.grad, ly_e.weight.grad)

    # 4. zero_grad(set_to_none=False) safety: in-place zeroing of p.grad still produces exact fresh step grads!
    for ly_m, ly_e in zip(m_mono.layers, m_eager.layers, strict=True):
        ly_m.weight.grad.zero_()
        ly_e.weight.grad.zero_()
    l_e3, _ = m_eager.eager_loss(ids2, lbl2)
    l_e3.backward()
    out3 = runner.try_run_step(
        layers=list(m_mono.layers),
        embed_tokens=m_mono.embed,
        rotary_emb=m_mono.rotary,
        final_norm=m_mono.norm,
        lm_head=m_mono.lm_head,
        input_ids=ids2,
        labels=lbl2,
        shift_labels=None,
        ignore_index=-100,
        num_items_in_batch=None,
        return_token_accuracy=True,
        all_tier_0=True,
        tape_sac_calibrated=True,
        run_full_layer_fn=m_mono.run_layer,
        run_static_ce_fn=run_static_compacted_ce,
    )
    assert out3 is not None
    out3[0].backward()
    for ly_m, ly_e in zip(m_mono.layers, m_eager.layers, strict=True):
        torch.testing.assert_close(ly_m.weight.grad, ly_e.weight.grad)


def test_has_only_input_require_grads_hook_allows_hf_embed_hook_and_rejects_others() -> None:
    """Verify HF's ``make_inputs_require_grads`` embedding hook does not block monolithic CUDA Graph capture,
    while any arbitrary forward/pre/backward hook still safely disables capture."""
    emb = nn.Embedding(16, 8)
    assert cgb.has_only_input_require_grads_hook(emb) is True

    def make_inputs_require_grads(_module, _inp, output):
        output.requires_grad_(True)

    h1 = emb.register_forward_hook(make_inputs_require_grads)
    assert cgb.has_only_input_require_grads_hook(emb) is True

    h2 = emb.register_forward_hook(lambda _m, _i, o: o)
    assert cgb.has_only_input_require_grads_hook(emb) is False
    h2.remove()
    assert cgb.has_only_input_require_grads_hook(emb) is True

    h3 = emb.register_forward_pre_hook(lambda _m, i: i)
    assert cgb.has_only_input_require_grads_hook(emb) is False
    h3.remove()
    h1.remove()
    assert cgb.has_only_input_require_grads_hook(emb) is True


@pytest.mark.parametrize("tie_weights", [True, False])
def test_backbone_graph_runner_full_sft_parity_grad_accum_and_guards(
    monkeypatch: pytest.MonkeyPatch,
    tie_weights: bool,
) -> None:
    """Verify 2-graph BackboneGraphRunner (embed -> layers -> norm) + eager CE preserves exact loss and gradients
    for both tied and untied trainable embeddings, across grad_accum, set_to_none=False, and overlapping forwards."""
    torch.manual_seed(77 if tie_weights else 88)
    vocab, hidden, bsz, seq_len = 64, 16, 2, 12

    class _TinyFullSFTModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(2)])
            self.norm = nn.RMSNorm(hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            if tie_weights:
                self.lm_head.weight = self.embed.weight

        def rotary(self, h: torch.Tensor, pos_ids: torch.Tensor):
            return torch.ones_like(h), torch.zeros_like(h)

        def run_layer(self, layer: nn.Module, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            return h + layer(h) * 0.25

        def eager_loss(self, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            h = self.embed(ids)
            cos, sin = self.rotary(h, torch.arange(ids.shape[1]).expand_as(ids))
            for ly in self.layers:
                h = self.run_layer(ly, h, cos, sin)
            h_n = self.norm(h)
            logits = self.lm_head(h_n)
            return torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, vocab),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )

    m_eager = _TinyFullSFTModel()
    m_graph = copy.deepcopy(m_eager)
    if tie_weights:
        m_graph.lm_head.weight = m_graph.embed.weight

    runner = cgb.BackboneGraphRunner(allow_cpu_for_test=True)

    def _mock_try_capture(
        *,
        sig: cgb.BackboneCaptureSignature,
        layers,
        embed_tokens,
        rotary_emb,
        final_norm,
        tied_embed_weight,
        run_full_layer_fn,
    ) -> bool:
        trainable = cgb._unique_trainable_params([embed_tokens, *layers, final_norm])
        static_ids = torch.zeros((sig.batch_size, sig.seq_len), dtype=sig.input_ids_dtype)
        static_pos = torch.arange(sig.seq_len, dtype=torch.long).expand(sig.batch_size, sig.seq_len).contiguous()
        static_h_norm = torch.zeros((sig.batch_size, sig.seq_len, hidden), dtype=torch.float32)
        static_grad_h = torch.zeros_like(static_h_norm)
        gpu_step_seed = torch.ones((), dtype=torch.int64)
        all_grad_bufs = [torch.zeros_like(p) for p in trainable]
        holder: dict[str, torch.Tensor | None] = {"h_live": None}

        class _FwdGraph:
            def replay(self) -> None:
                with torch.enable_grad():
                    h = embed_tokens(static_ids)
                    cos, sin = rotary_emb(h, static_pos)
                    for ly in layers:
                        h = run_full_layer_fn(ly, h, cos, sin)
                    h_n = final_norm(h)
                holder["h_live"] = h_n
                static_h_norm.copy_(h_n.detach())

        class _BwdGraph:
            def replay(self) -> None:
                h_n = holder["h_live"]
                assert h_n is not None
                grads = torch.autograd.grad((h_n,), trainable, grad_outputs=(static_grad_h,), only_inputs=True)
                for buf, g in zip(all_grad_bufs, grads, strict=True):
                    buf.copy_(g)
                holder["h_live"] = None

        pairs = []
        tied_buf = None
        for p, buf in zip(trainable, all_grad_bufs, strict=True):
            if tied_embed_weight is not None and p is tied_embed_weight:
                tied_buf = buf
            else:
                pairs.append((p, buf))

        runner._state = cgb._BackboneGraphState(
            fwd_graph=_FwdGraph(),
            bwd_graph=_BwdGraph(),
            static_input_ids=static_ids,
            static_pos_ids=static_pos,
            static_h_norm=static_h_norm,
            static_grad_h=static_grad_h,
            gpu_step_seed=gpu_step_seed,
            param_grad_pairs=tuple(pairs),
            tied_embed_grad_buf=tied_buf,
        )
        runner._captured_sig = sig
        runner._param_guards = cgb._all_layer_param_guards([*layers, embed_tokens, final_norm])
        runner._anchor = torch.zeros((), dtype=torch.float32, requires_grad=True)
        return True

    monkeypatch.setattr(runner, "_try_capture", _mock_try_capture)
    tied_w = m_graph.embed.weight if tie_weights else None

    def _run_graph_loss(ids: torch.Tensor, labels: torch.Tensor, *, calibrated: bool = True) -> torch.Tensor | None:
        h = runner.try_run_backbone(
            layers=list(m_graph.layers),
            embed_tokens=m_graph.embed,
            rotary_emb=m_graph.rotary,
            final_norm=m_graph.norm,
            input_ids=ids,
            tied_embed_weight=tied_w,
            all_tier_0=True,
            tape_sac_calibrated=calibrated,
            run_full_layer_fn=m_graph.run_layer,
        )
        if h is None:
            return None
        logits = m_graph.lm_head(h)
        return torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, vocab),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )

    # 1. Step 1 uncalibrated MUST return None (preserves eager step-1 parity).
    ids1 = torch.randint(0, vocab, (bsz, seq_len))
    lbl1 = ids1.clone()
    lbl1[0, 4] = -100
    assert _run_graph_loss(ids1, lbl1, calibrated=False) is None
    assert not runner.is_captured

    # 2. Step 2 captures and matches eager loss and ALL parameter grads (including tied/untied embed + lm_head).
    l_e1 = m_eager.eager_loss(ids1, lbl1)
    l_e1.backward()
    l_g1 = _run_graph_loss(ids1, lbl1, calibrated=True)
    assert l_g1 is not None and runner.is_captured
    assert runner._in_flight_replay is True
    # Overlapping forward while first backward is pending MUST return None.
    assert _run_graph_loss(ids1, lbl1, calibrated=True) is None
    l_g1.backward()
    assert runner._in_flight_replay is False
    torch.testing.assert_close(l_g1, l_e1)
    for (ng, pg), (ne, pe) in zip(m_graph.named_parameters(), m_eager.named_parameters(), strict=True):
        assert ng == ne and pg.grad is not None and pe.grad is not None
        torch.testing.assert_close(pg.grad, pe.grad, atol=1e-5, rtol=1e-5)

    # 3. Gradient accumulation (2nd micro-step without zero_grad) matches eager across ALL params!
    ids2 = torch.randint(0, vocab, (bsz, seq_len))
    lbl2 = ids2.clone()
    (m_eager.eager_loss(ids2, lbl2) * 0.5).backward()
    l_g2 = _run_graph_loss(ids2, lbl2, calibrated=True)
    assert l_g2 is not None
    (l_g2 * 0.5).backward()
    for (ng, pg), (ne, pe) in zip(m_graph.named_parameters(), m_eager.named_parameters(), strict=True):
        assert ng == ne and pg.grad is not None and pe.grad is not None
        torch.testing.assert_close(pg.grad, pe.grad, atol=1e-5, rtol=1e-5)

    # 4. zero_grad(set_to_none=False) safety + dynamic shape fallback without invalidation.
    for p in m_graph.parameters():
        assert p.grad is not None
        p.grad.zero_()
    for p in m_eager.parameters():
        assert p.grad is not None
        p.grad.zero_()
    ids_dyn = torch.randint(0, vocab, (bsz, seq_len + 3))
    assert _run_graph_loss(ids_dyn, ids_dyn.clone(), calibrated=True) is None
    assert runner.is_captured

    m_eager.eager_loss(ids2, lbl2).backward()
    l_g3 = _run_graph_loss(ids2, lbl2, calibrated=True)
    assert l_g3 is not None
    l_g3.backward()
    for (ng, pg), (ne, pe) in zip(m_graph.named_parameters(), m_eager.named_parameters(), strict=True):
        assert ng == ne and pg.grad is not None and pe.grad is not None
        torch.testing.assert_close(pg.grad, pe.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
