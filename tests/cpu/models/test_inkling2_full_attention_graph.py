"""Exact packed descriptors and replay guards for Inkling 2's full-attention seam."""

import pytest
import torch

from halo.kernels import inkling2_relative_attn as relative
from halo.models.families import inkling2


def _positions(*lengths: int) -> torch.Tensor:
    return torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)


@pytest.mark.parametrize("lengths", [(12,), (3, 3, 3, 3), (2, 6, 4)])
def test_prefetched_plan_matches_eager_without_second_host_read(lengths, monkeypatch):
    position_ids = _positions(*lengths)
    eager = relative._distant_doc_plan(position_ids.clone(), 3, 2, 12)
    labels = torch.zeros_like(position_ids)
    labels[0, -1] = -100
    idx = inkling2._prefetch_batch_metadata(labels, torch.ones_like(labels), position_ids)
    torch.testing.assert_close(idx, torch.arange(10), rtol=0, atol=0)

    def reject_sync(*_args, **_kwargs):
        pytest.fail("prefetched document metadata must not rescan positions on the host")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", reject_sync)
        patch.setattr(torch.Tensor, "nonzero", reject_sync)
        patch.setattr(torch.Tensor, "tolist", reject_sync)
        staged = relative._distant_doc_plan(position_ids, 3, 2, 12)
    assert (staged.mode, staged.total_dist, staged.max_seqlen) == (eager.mode, eager.total_dist, eager.max_seqlen)
    for field in ("q_idx", "kv_idx", "cu_seqlens"):
        torch.testing.assert_close(getattr(staged, field), getattr(eager, field), rtol=0, atol=0)


def test_full_attention_signature_uses_sizes_but_replays_live_descriptors(monkeypatch):
    monkeypatch.setattr(
        relative,
        "_resolve_distant_flash_backend",
        lambda *_: relative._DistantFlashBackend("flash_attention_3", None, None),
    )
    proj = torch.zeros((16, 3), dtype=torch.bfloat16)

    def prepare(*lengths):
        pos = _positions(*lengths)
        inkling2._prefetch_batch_metadata(torch.zeros_like(pos), None, pos)
        return relative.prepare_inkling2_full_attention_graph(pos, proj, 1.0, seq_len=12, dtype=proj.dtype)

    key, _, run = prepare(6, 4, 2)
    shifted_key, shifted, _ = prepare(2, 4, 6)
    assert key == shifted_key
    assert key != prepare(5, 5, 2)[0]  # Same total prefix count, different maximum length.

    def read_indices(inputs, plan, *_):
        first, last = inputs[-2:]
        return first, last, plan.q_idx, plan.kv_idx, plan.cu_seqlens

    monkeypatch.setattr(relative, "_apply_distant_plan", read_indices)
    for replayed, expected in zip(run(*(None,) * 5, *shifted), shifted, strict=True):
        torch.testing.assert_close(replayed, expected, rtol=0, atol=0)


def test_prefetch_replaces_descriptors_for_reused_position_storage():
    position_ids = _positions(12)
    labels = torch.zeros_like(position_ids)
    inkling2._prefetch_batch_metadata(labels, None, position_ids)
    assert relative._distant_doc_plan(position_ids, 3, 1, 12).mode == "dense"
    first, _ = relative._document_bounds(position_ids, 3, 1, 12)

    position_ids.copy_(_positions(6, 6))
    inkling2._prefetch_batch_metadata(labels, None, position_ids)
    assert relative._distant_doc_plan(position_ids, 3, 1, 12).mode == "varlen"
    next_first, _ = relative._document_bounds(position_ids, 3, 1, 12)
    assert first[0, 6] == 4
    assert next_first[0, 6] == 6


def test_full_attention_graph_declines_unstaged_packed_rows():
    proj = torch.zeros((16, 3), dtype=torch.bfloat16)
    pos = _positions(2, 6, 4)
    assert relative.prepare_inkling2_full_attention_graph(pos, proj, 1.0, seq_len=12, dtype=proj.dtype) is None
