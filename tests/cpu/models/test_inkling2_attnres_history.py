"""Attention-residual history must retain the first forward's exact statistics."""

import pytest
import torch

from halo.kernels.inkling2_residual import _history_rstd_entry, inkling2_attention_residual_history_scope


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_residual_history_preserves_statistics_and_invalidates_on_mutation(dtype):
    blocks = torch.arange(1, 49, dtype=dtype).reshape(1, 3, 2, 8).transpose(0, 1)
    profile = (1e-5, 1)
    original = torch.rsqrt(blocks.float().square().mean(-1) + profile[0])
    other = original + 1

    with inkling2_attention_residual_history_scope():
        found, live, active = _history_rstd_entry(blocks, profile, original)
        assert found is original and not live and active

        found, live, active = _history_rstd_entry(blocks, profile, other)
        assert found is original and live and active

        assert _history_rstd_entry(blocks, (1e-5, 3), other)[0] is other
        assert _history_rstd_entry(blocks.clone(), profile, other)[0] is other

        blocks.add_(1)
        found, live, active = _history_rstd_entry(blocks, profile, other)
        assert found is other and not live and active

    found, live, active = _history_rstd_entry(blocks, profile, original)
    assert found is original and not live and not active


def test_residual_history_is_scoped_and_can_be_disabled(monkeypatch):
    blocks = torch.zeros((1, 2, 1, 8), dtype=torch.bfloat16)
    stats = torch.ones((2, 2))
    other = stats + 1
    profile = (1e-5, 1)

    with inkling2_attention_residual_history_scope():
        assert _history_rstd_entry(blocks, profile, stats)[0] is stats
        with inkling2_attention_residual_history_scope():
            found, live, active = _history_rstd_entry(blocks, profile, other)
            assert found is other and not live and active
        assert _history_rstd_entry(blocks, profile, other)[0] is stats

    monkeypatch.setenv("HALO_INKLING2_ATTNRES_HISTORY", "0")
    with inkling2_attention_residual_history_scope():
        assert _history_rstd_entry(blocks, profile, stats) == (stats, 0, False)
        assert _history_rstd_entry(blocks, profile, other) == (other, 0, False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
