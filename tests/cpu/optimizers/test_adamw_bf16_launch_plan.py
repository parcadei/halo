"""CPU checks for AdamWBF16's packed host launch plan."""

from unittest.mock import Mock

import pytest
import torch

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _ROW_GRAD,
    _ROW_SEED,
    _divisibility,
    _FusedUpdate,
    _launch_tables,
    _resolve_chunk_tables,
    _StaticChunkLayout,
)

_HPARAMS = (0.9, 0.999, 0.001, 0.05, 1e-8, 0.99, 0.1, 0.001)


def test_cached_launch_plan_refreshes_only_changed_rows(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "1")
    counts = (32768, 32784)
    grad_bank = torch.empty(sum(counts) + 16, dtype=torch.bfloat16)
    updates = []
    for count, offset in zip(counts, (0, counts[0]), strict=True):
        param = torch.zeros(count, dtype=torch.bfloat16)
        tensors = (param, grad_bank[offset : offset + count], torch.zeros_like(param), torch.zeros_like(param))
        updates.append(_FusedUpdate(param, tensors, _HPARAMS, 0, _divisibility(tensors)))

    cache = {}
    device = torch.device("cpu")
    key = ("launch",)
    first_index, first_hp, first_programs = _resolve_chunk_tables(updates, cache, key, device)
    plan = cache[key]
    pack_row = Mock(wraps=plan._pack_row_i64)
    plan._pack_row_i64 = pack_row

    refreshed = _resolve_chunk_tables(updates, cache, key, device)
    pack_row.assert_not_called()
    assert torch.equal(refreshed[0], first_index)
    assert torch.equal(refreshed[1], first_hp)
    assert refreshed[2] == first_programs

    last = updates[-1]
    param, _, exp_avg, exp_avg_sq = last.tensors
    new_grad = grad_bank[counts[0] + 16 :]
    tensors = (param, new_grad, exp_avg, exp_avg_sq)
    updates[-1] = _FusedUpdate(param, tensors, (0.8, *_HPARAMS[1:]), 42, _divisibility(tensors))
    index, hparams, programs = _resolve_chunk_tables(updates, cache, key, device)
    expect_index, expect_hp, expect_programs = _launch_tables(updates)
    assert cache[key] is plan
    assert pack_row.call_count == 2
    assert torch.equal(index, expect_index)
    assert torch.equal(hparams.view(torch.int32), expect_hp.view(torch.int32))
    assert programs == expect_programs == first_programs
    static_rows = [row for row in range(index.size(0)) if row not in (_ROW_GRAD.value, _ROW_SEED.value)]
    assert torch.equal(index[static_rows], first_index[static_rows])

    # Replacing moment storage invalidates the static address table even if the launch key is unchanged.
    tensors = (param, new_grad, torch.zeros_like(exp_avg), exp_avg_sq)
    updates[-1] = updates[-1]._replace(tensors=tensors)
    index, _, _ = _resolve_chunk_tables(updates, cache, key, device)
    assert cache[key] is not plan
    assert torch.equal(index, _launch_tables(updates)[0])


def test_launch_plan_off_rewrites_dynamic_rows(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "0")
    tensors = tuple(torch.zeros(16, dtype=torch.float32) for _ in range(4))
    update = _FusedUpdate(tensors[0], tensors, _HPARAMS, 0, _divisibility(tensors))
    plan = _StaticChunkLayout([update], *_launch_tables([update]))
    pack_row = Mock(wraps=plan._pack_row_i64)
    plan._pack_row_i64 = pack_row
    assert plan.try_refresh([update]) is not None
    assert pack_row.call_count == 2


def test_cached_launch_plan_writes_only_changed_uniform_scalars(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "1")
    tensors = tuple(torch.zeros(16, dtype=torch.bfloat16) for _ in range(4))
    initial_hp = (*_HPARAMS[:4], 0.0, *_HPARAMS[5:])
    update = _FusedUpdate(tensors[0], tensors, initial_hp, 1, _divisibility(tensors))
    plan = _StaticChunkLayout([update], *_launch_tables([update]))
    pack_scalar = Mock(wraps=adamw_bf16._PACK_F32)
    monkeypatch.setattr(adamw_bf16, "_PACK_F32", pack_scalar)

    update = update._replace(hparams=(0.8, *initial_hp[1:4], -0.0, *initial_hp[5:]))
    _, hparams, _, _ = plan.try_refresh([update])
    assert pack_scalar.call_count == 2
    assert torch.equal(hparams.view(torch.int32), _launch_tables([update])[1].view(torch.int32))


def test_launch_plan_rejects_changed_layout_at_same_address(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "1")
    tensors = tuple(torch.zeros((4, 4), dtype=torch.bfloat16) for _ in range(4))
    update = _FusedUpdate(tensors[0], tensors, _HPARAMS, 0, _divisibility(tensors))
    cache = {}
    device = torch.device("cpu")
    _resolve_chunk_tables([update], cache, ("launch",), device)

    param, grad, exp_avg, exp_avg_sq = tensors
    changed = update._replace(tensors=(param, grad, exp_avg.t(), exp_avg_sq))
    with pytest.raises(ValueError, match="contiguous, element-aligned"):
        _resolve_chunk_tables([changed], cache, ("launch",), device)


def test_launch_staging_keeps_static_rows_only_in_the_owning_slot(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: None)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda _tensor, _stream: None)
    device = torch.device("cuda")
    pool = adamw_bf16._LaunchStagingPool(device)
    monkeypatch.setitem(adamw_bf16._staging_pools, device, pool)

    for _ in range(2):
        slot = object.__new__(adamw_bf16._LaunchStagingSlot)
        slot.capacity = adamw_bf16._MAX_TENSORS_PER_LAUNCH
        slot.pinned_raw = torch.empty(adamw_bf16._staging_byte_layout(slot.capacity)[2], dtype=torch.uint8)
        slot.dev_raw = torch.empty_like(slot.pinned_raw)
        slot.event = Mock()
        slot.event.query.return_value = True
        slot.packed_source = None
        slot.used = True
        pool._slots.append(slot)
    owner, spare = pool._slots

    tensors = tuple(torch.zeros(16, dtype=torch.bfloat16) for _ in range(4))
    update = _FusedUpdate(tensors[0], tensors, _HPARAMS, 1, _divisibility(tensors))
    plan = _StaticChunkLayout([update], *_launch_tables([update]))
    adamw_bf16._stage_launch_tables(device, plan.index, plan.hparams, packed=plan.packed)

    copy_sizes = []
    copy_tensor = torch.Tensor.copy_

    def record_copy(tensor, src, *args, **kwargs):
        copy_sizes.append(tensor.numel())
        return copy_tensor(tensor, src, *args, **kwargs)

    update = update._replace(seed=2)
    index, hparams, _, packed = plan.try_refresh([update])
    monkeypatch.setattr(torch.Tensor, "copy_", record_copy)
    dev_index, dev_hparams, chosen = adamw_bf16._stage_launch_tables(device, index, hparams, packed=packed)
    dynamic_bytes = packed.numel() - _ROW_SEED.value * index.size(1) * index.element_size()
    assert chosen is owner
    assert copy_sizes == [dynamic_bytes, dynamic_bytes]
    assert torch.equal(dev_index, index)
    assert torch.equal(dev_hparams.view(torch.int32), hparams.view(torch.int32))

    copy_sizes.clear()
    owner.event.query.return_value = False
    dev_index, _, chosen = adamw_bf16._stage_launch_tables(device, index, hparams, packed=packed)
    assert chosen is spare
    assert copy_sizes == [packed.numel(), packed.numel()]
    assert torch.equal(dev_index, index)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
