"""Exact packed descriptors and replay guards for Inkling 2's full-attention seam."""

import pytest
import torch

from halo.kernels import inkling2_relative_attn as relative
from halo.models.families import inkling2


def _positions(*lengths: int) -> torch.Tensor:
    return torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)


@pytest.mark.parametrize("lengths", [(12,), (3, 3, 3, 3), (2, 6, 4)])
def test_prefetched_plan_matches_eager_without_second_host_read(lengths, monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_FULL_ATTENTION_GRAPHS", "1")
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
    monkeypatch.setenv("HALO_INKLING2_FULL_ATTENTION_GRAPHS", "1")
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


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("graph_owned", [False, True])
def test_document_plan_and_bounds_follow_in_place_position_edits(mode, graph_owned):
    with mode():
        pos = _positions(16)
        pos._halo_graph_force_pos = graph_owned
        assert relative._distant_doc_plan(pos, 4, 1, 16).mode == "dense"
        first, last = relative._document_bounds(pos, 4, 1, 16)
        assert first[0, 8] == 5
        assert last[0, 7] == 10

        pos[:, 8:].copy_(torch.arange(8))
        assert relative._distant_doc_plan(pos, 4, 1, 16).mode == "varlen"
        first, last = relative._document_bounds(pos, 4, 1, 16)
        assert first[0, 8] == 8
        assert last[0, 7] == 7


def test_inference_positions_decline_prefetched_document_starts():
    with torch.inference_mode():
        pos = _positions(8, 8)
        relative.cache_inkling2_document_starts(pos, [False] * 15)
        assert relative._distant_doc_plan(pos, 4, 1, 16).mode == "varlen"


def test_inference_does_not_cache_training_descriptors():
    pos = _positions(8, 8)
    with torch.inference_mode():
        relative._distant_doc_plan(pos, 4, 1, 16)
        relative._document_bounds(pos, 4, 1, 16)

    plan = relative._distant_doc_plan(pos, 4, 1, 16)
    first, last = relative._document_bounds(pos, 4, 1, 16)
    assert not any(t.is_inference() for t in (plan.q_idx, plan.kv_idx, plan.cu_seqlens, first, last))


def test_flag_only_prefetch_and_convolution_follow_position_edits(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_FULL_ATTENTION_GRAPHS", "0")
    pos = _positions(16)
    inkling2._prefetch_batch_metadata(torch.zeros_like(pos), None, pos)
    assert not inkling2._has_restart(pos)
    assert inkling2.crossing_taps(pos, 2) == ()

    pos[:, 8:].copy_(torch.arange(8))
    assert inkling2._has_restart(pos)
    ((lag, tokens),) = inkling2.crossing_taps(pos, 2)
    assert lag == 1
    torch.testing.assert_close(tokens, torch.tensor([8]))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("search", ["0", "1"])
def test_blackwell_profile_uses_generic_tiles_without_tma(monkeypatch, dtype, head_dim, search):
    monkeypatch.setattr(relative, "_device_capability", lambda _: (10, 0))
    monkeypatch.setattr(relative, "triton", object())
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.setenv("HALO_INKLING2_REL_ATTN_AUTO", search)
    monkeypatch.setenv("HALO_INKLING2_REL_ATTN_BENCH", search)
    monkeypatch.setenv("HALO_INKLING2_REL_ATTN_TMA", "1")
    monkeypatch.setenv("HALO_INKLING2_REL_ATTN_ALIGNED_BIAS", "1")
    monkeypatch.setattr(relative, "_rel_attn_profile_cache", {})
    monkeypatch.setattr(relative, "_rel_attn_profile_logged", set())
    monkeypatch.setattr(relative, "_is_cuda_graph_capturing", lambda: False)

    def reject_tma():
        pytest.fail("Blackwell must not enter the Hopper TMA search")

    monkeypatch.setattr(relative, "_ensure_triton_tma_allocator", reject_tma)
    tile = (64, 64, 4, 2)
    assert relative._select_rel_attn_profile(dtype, torch.device("cuda:0"), head_dim) == relative._RelAttnProfile(
        tile, tile, tile
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
