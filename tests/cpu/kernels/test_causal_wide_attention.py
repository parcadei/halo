"""Gradient clipping and update parity for tiled wide-head attention."""

import pytest
import torch

from halo.kernels.causal_wide_attention import causal_wide_attention
from halo.kernels.fused_grad_norm import fused_grad_norm_sq
from halo.models.attention.sdpa_flex_sliding import _matmul_global_attention


def test_bf16_causal_tiles_match_global_attention_through_two_clipped_updates():
    dtype = torch.bfloat16
    initial = (
        torch.tensor([[[[0.0, 0.0], [0.0, 2048.0]]]], dtype=dtype),
        torch.tensor([[[[512.0, 0.0], [-512.0, 0.0]]]], dtype=dtype),
        # The two value columns round their midpoints in opposite directions.
        torch.tensor([[[[1.0, 1.0078125], [1.0078125, 1.015625]]]], dtype=dtype),
    )
    tiled = [torch.nn.Parameter(t.clone()) for t in initial]
    baseline = [torch.nn.Parameter(t.clone()) for t in initial]
    tiled_opt = torch.optim.AdamW(tiled, lr=0.125, weight_decay=0.0)
    baseline_opt = torch.optim.AdamW(baseline, lr=0.125, weight_decay=0.0)

    for _ in range(2):
        tiled_out = causal_wide_attention(*tiled, scale=1.0, q_tile=1)
        baseline_out = _matmul_global_attention(*baseline, None, 1.0, True)
        torch.testing.assert_close(tiled_out, baseline_out, rtol=0, atol=0)
        (tiled_out[:, 1, :, 0] - tiled_out[:, 1, :, 1]).sum().backward()
        (baseline_out[:, 1, :, 0] - baseline_out[:, 1, :, 1]).sum().backward()

        tiled_grads = [p.grad for p in tiled]
        baseline_grads = [p.grad for p in baseline]
        tiled_norm = fused_grad_norm_sq(tiled_grads, device=tiled[0].device).sqrt()
        baseline_norm = torch.linalg.vector_norm(torch.cat([grad.float().flatten() for grad in baseline_grads]))
        assert baseline_norm > 0.25
        torch.testing.assert_close(tiled_norm, baseline_norm, rtol=0, atol=0)
        torch.nn.utils.clip_grads_with_norm_(tiled, 0.25, tiled_norm)
        torch.nn.utils.clip_grads_with_norm_(baseline, 0.25, baseline_norm)
        torch.testing.assert_close(tiled_grads, baseline_grads, rtol=0, atol=0)

        tiled_opt.step()
        baseline_opt.step()
        torch.testing.assert_close(tiled, baseline, rtol=0, atol=0)
        tiled_opt.zero_grad()
        baseline_opt.zero_grad()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
