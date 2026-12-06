#!/usr/bin/env python
"""HF's mixed-mesh gradient norm must never replace the toolkit's clip.
It would skip the global norm over EP/TP/FSDP groups, the deferred EP sweep and the TP-replicated sync."""

from types import SimpleNamespace

import pytest
import torch
import transformers.trainer
from transformers import Trainer

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


class _Accelerator:
    distributed_type = "MULTI_GPU"

    def __init__(self):
        self.clip_calls = []

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        self.clip_calls.append(max_norm)
        return torch.tensor(2.0)


class _HFBase:
    _clip_grad_norm = Trainer._clip_grad_norm
    _get_grad_norm = Trainer._get_grad_norm
    _has_mixed_mesh_grads = Trainer._has_mixed_mesh_grads
    _mixed_mesh_grad_norm = Trainer._mixed_mesh_grad_norm


class _Composed(GradientClippingMixin, _HFBase):
    pass


def _trainer(cls):
    me = object.__new__(cls)
    me.accelerator = _Accelerator()
    me.model = torch.nn.Linear(2, 2)
    for param in me.model.parameters():
        param.grad = torch.ones_like(param)
    me._mixed_mesh_grads = None
    me.args = SimpleNamespace(max_grad_norm=1.0)
    return me


@pytest.fixture
def mixed_grads(monkeypatch):
    monkeypatch.setattr(transformers.trainer, "has_mixed_dtensor", lambda tensors: True)


def test_the_clip_goes_through_the_patched_accelerator_clip(mixed_grads):
    me = _trainer(_Composed)

    me._clip_grad_norm(me.model)

    assert me.accelerator.clip_calls == [1.0], "HF's per-mesh norm ran instead of the toolkit clip"


def test_the_unclipped_norm_goes_through_the_patched_accelerator_clip(mixed_grads):
    me = _trainer(_Composed)

    me._get_grad_norm(me.model, grad_norm=None)

    assert me.accelerator.clip_calls == [float("inf")], "HF's per-mesh norm ran instead of the toolkit clip"


def test_premise_hf_alone_takes_its_own_branch_on_mixed_grads(mixed_grads):
    me = _trainer(_HFBase)

    me._clip_grad_norm(me.model)

    assert me.accelerator.clip_calls == []


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_deferred_single_device_clip_matches_pytorch_update(dtype):
    model = torch.nn.Linear(2, 2, dtype=dtype)
    reference = torch.nn.Linear(2, 2, dtype=dtype)
    reference.load_state_dict(model.state_dict())
    for module in (model, reference):
        module.weight.grad = torch.tensor([[3.0, -2.0], [1.0, 4.0]], dtype=dtype)
        module.bias.grad = torch.tensor([0.3, -0.7], dtype=dtype)
    clip = GradientClippingMixin()
    clip.optimizer = AdamWBF16(
        [{"params": list(model.parameters()), "param_names": ["weight", "bias"]}], use_triton=False
    )
    reference_optimizer = AdamWBF16(
        [{"params": list(reference.parameters()), "param_names": ["weight", "bias"]}], use_triton=False
    )

    before = model.weight.grad.clone()
    assert clip._defer_single_device_clip([model.weight], 0.7) is None
    norm = clip._defer_single_device_clip(list(model.parameters()), 0.7)
    assert torch.equal(model.weight.grad, before)
    assert torch.equal(norm, torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.7))
    clip.optimizer.step()
    reference_optimizer.step()
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        assert torch.equal(actual, expected)
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(clip.optimizer.state[actual][key], reference_optimizer.state[expected][key])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
