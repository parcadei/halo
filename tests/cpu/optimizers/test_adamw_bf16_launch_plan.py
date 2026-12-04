"""Exact optimizer replay and stream ordering without a CUDA device."""

import contextlib
import copy
from types import SimpleNamespace

import pytest
import torch

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16, wait_for_pipelined_layer


def _bits(tensor):
    return tensor.flatten().view(torch.uint8)


def test_cached_chunk_refreshes_grad_address_seed_and_scalars_and_rejects_changed_layout():
    params = [torch.nn.Parameter(torch.ones(32, 64, dtype=torch.bfloat16)) for _ in range(2)]
    opt = AdamWBF16([{"params": params, "param_names": ["left", "right"]}], use_triton=False)
    group = opt.param_groups[0]
    for p in params:
        p.grad = torch.zeros_like(p)
    opt.step()

    def updates():
        return [
            adamw_bf16._fused_update(p, name, opt.state[p], group)
            for name, p in zip(group["param_names"], params, strict=True)
        ]

    cache = {}
    first = updates()
    adamw_bf16._resolve_chunk_tables(first, cache, ("bf16",), torch.device("cpu"))
    layout = cache[("bf16",)]
    params[1].grad = torch.ones_like(params[1])
    opt.state[params[1]]["step"] += 1
    group["lr"] *= 2
    changed = updates()
    idx, hp, programs = adamw_bf16._resolve_chunk_tables(changed, cache, ("bf16",), torch.device("cpu"))
    expected_idx, expected_hp, expected_programs = adamw_bf16._launch_tables(changed)
    assert cache[("bf16",)] is layout
    assert torch.equal(idx, expected_idx)
    assert torch.equal(_bits(hp), _bits(expected_hp))
    assert programs == expected_programs

    state = opt.state[params[1]]
    state["exp_avg"] = state["exp_avg"].t()
    with pytest.raises(ValueError, match="contiguous, element-aligned"):
        adamw_bf16._resolve_chunk_tables(updates(), cache, ("bf16",), torch.device("cpu"))


def test_post_clip_pipeline_matches_synchronous_weights_moments_and_resume(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "1")
    shape = (32, 64)
    initial = (torch.arange(2048).reshape(shape) % 23 / 32).bfloat16()

    def build(pipelined):
        params = [torch.nn.Parameter(initial.clone()) for _ in range(3)]
        layers = [object() for _ in params]
        # Optimizer group order is not forward order.
        opt = AdamWBF16([{"params": params[::-1], "param_names": ["layer2", "layer1", "layer0"]}], use_triton=False)
        opt.configure_pipelined_expert_layers(
            [(key, [p]) for key, p in zip(layers, params, strict=True)], enabled=pipelined
        )
        opt._defer_eager_for_test = pipelined
        return opt, params, layers

    def step(opt, params, skip):
        opt.zero_grad()
        for p, gain in zip(params, (1, 2, 8), strict=True):
            for micro in (1, 2):
                (p.float().square().sum() * gain * micro).backward()
        norm = torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in params]))
        opt.defer_grad_scale((1 / norm).clamp(max=1))
        opt.skip_next_step_if(torch.tensor(skip))
        opt.step()
        opt.settle_step(skip)

    baseline, ref_params, _ = build(False)
    opt, params, layers = build(True)
    versions = [p._version for p in params]
    for iteration, skip in enumerate((False, False, True, False)):
        baseline_start = [p.detach().clone() for p in ref_params]
        step(baseline, ref_params, skip)
        step(opt, params, skip)
        if iteration:
            assert all(
                torch.equal(_bits(p), _bits(old)) for p, old in zip(params[1:], baseline_start[1:], strict=True)
            )
            assert wait_for_pipelined_layer(layers[1])
            assert torch.equal(_bits(params[1]), _bits(ref_params[1]))
            assert torch.equal(_bits(params[2]), _bits(baseline_start[2]))

        # State serialization also fences the unread tail.
        state_dict = copy.deepcopy(opt.state_dict())
        ref_state = baseline.state_dict()
        assert state_dict["param_groups"] == ref_state["param_groups"]
        for idx, entry in state_dict["state"].items():
            expected = ref_state["state"][idx]
            assert entry["step"] == expected["step"] == iteration + 1 - (iteration >= 2)
            for role in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(_bits(entry[role]), _bits(expected[role]))
        for p, ref, version in zip(params, ref_params, versions, strict=True):
            assert torch.equal(_bits(p), _bits(ref))
            assert p._version == ref._version == version + 2 * (iteration + 1)
        if skip:
            opt.load_state_dict(state_dict)


def test_tied_expert_weight_has_no_safe_layer_owner(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "1")
    shared = torch.nn.Parameter(torch.ones(32, dtype=torch.bfloat16))
    first, second = object(), object()
    opt = AdamWBF16([{"params": [shared], "param_names": ["shared"]}], lr=0.1, use_triton=False)
    opt._defer_eager_for_test = True
    assert opt.configure_pipelined_expert_layers([(first, [shared]), (second, [shared])], enabled=True) == 0
    for _ in range(2):
        shared.grad = torch.ones_like(shared)
        old_weight = shared.detach().clone()
        opt.step()
        assert torch.all(shared < old_weight)
    assert not wait_for_pipelined_layer(first)
    assert not wait_for_pipelined_layer(second)


@pytest.mark.parametrize("reuse_plan", [False, True])
def test_cuda_submission_waits_for_clip_and_keeps_each_versions_reader_event(monkeypatch, reuse_plan):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", str(int(reuse_plan)))
    monkeypatch.delenv("HALO_ADAMW_PIPE_MAX_PROGRAMS", raising=False)
    device = torch.device("cuda:0")
    params = [torch.nn.Parameter(torch.ones(16)) for _ in range(4)]
    layers = [object() for _ in params]
    opt = AdamWBF16([{"params": params, "param_names": list("abcd")}])
    opt.configure_pipelined_expert_layers([(key, [p]) for key, p in zip(layers, params, strict=True)], enabled=True)
    history = []
    stream = "caller"

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            history.append((self.name, "wait", event.name))

    class Event:
        def __init__(self, name):
            self.name = name

        def record(self, target):
            history.append((target.name, "record", self.name))

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: Stream(stream))
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: contextlib.nullcontext())
    monkeypatch.setattr(opt, "_get_pipe_stream", lambda _dev: Stream("optimizer"))
    monkeypatch.setattr(opt, "_get_pipe_ready_event", lambda _dev, _ring: Event("clip-ready"))
    monkeypatch.setattr(opt, "_get_pipe_bucket_event", lambda _dev, _ring, bucket: Event(f"weights-{bucket}"))
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _dev: 256)
    monkeypatch.setattr(adamw_bf16, "_resolve_chunk_tables_packed", lambda *_args: (None, None, 1024, None))
    monkeypatch.setattr(adamw_bf16, "_stage_packed_chunks", lambda _dev, inputs: ([(None, None)] * len(inputs), None))
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda rows, *_args: history.append(("optimizer", "launch", tuple(row.layer for row in rows))),
    )

    def queue(active_layers=(3, 1, 2)):
        pipe_rows = {
            layer: {
                ("signature", 1.0): [SimpleNamespace(layer=layer, tensors=(SimpleNamespace(device=device), params[0]))]
            }
            for layer in active_layers
        }
        opt.step()
        history.append(("caller", "clip", None))
        opt._enqueue_pipelined_cuda_layers(pipe_rows, {}, {i: [] for i in pipe_rows}, lambda *_: None, None, {})

    queue()
    assert history == [
        ("caller", "clip", None),
        ("caller", "record", "clip-ready"),
        ("optimizer", "wait", "clip-ready"),
        ("optimizer", "launch", (1, 2)),
        ("optimizer", "record", "weights-0"),
        ("optimizer", "launch", (3,)),
        ("optimizer", "record", "weights-1"),
    ]
    assert not wait_for_pipelined_layer(layers[0])
    assert wait_for_pipelined_layer(layers[1])
    stream = "other-reader"
    assert wait_for_pipelined_layer(layers[2]) is reuse_plan
    assert history[-1] == ("other-reader" if reuse_plan else "caller", "wait", "weights-0")
    stream = "caller"
    assert opt.flush_pipelined_steps() == (3 if reuse_plan else 1)
    assert not wait_for_pipelined_layer(layers[2])
    queue()
    if not reuse_plan:
        assert opt._pipeline_launch_plan is None
        return

    assert opt._pipeline_launch_plan.cache_info().hits == 1
    queue((3, 1))
    assert history[-2:] == [("optimizer", "launch", (1, 3)), ("optimizer", "record", "weights-0")]
    assert not wait_for_pipelined_layer(layers[2])
    pending = opt._pending_pipe_layers[id(layers[1])]
    pending.version -= 1
    with pytest.raises(RuntimeError, match="stale optimizer step"):
        wait_for_pipelined_layer(layers[1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
