"""Adversarial CPU tests for ``halo.models.cuda_graph_blocks.StaticBlockGraphRunner``."""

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
