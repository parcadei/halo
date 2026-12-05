"""Split-Q dK/dV grid order under the Triton CPU interpreter."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "INKLING2_DKV_REORDER_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from halo.kernels import inkling2_relative_attn as attn

b, h_q, h_kv, d, extent, tile = 2, 4, 2, 64, 32, 32
cfg = (tile, tile, 4, 2)
profile = attn._RelAttnProfile(cfg, cfg, cfg, use_split_q_dkdv=True, dk_split_cfg=cfg)
attn._select_rel_attn_profile = lambda *_: profile
kernel = attn._rel_attn_bwd_dk_dv_split_q_kernel
launches = []

class RecordLaunch:
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            launches.append((grid, kwargs["REORDER"]))
            return kernel[grid](*args, **kwargs)
        return launch

attn._rel_attn_bwd_dk_dv_split_q_kernel = RecordLaunch()
gen = torch.Generator().manual_seed(42)
flag = "HALO_INKLING2_DKV_REORDER_GRID"
for s, docs, q_chunk in ((96, (96,), 96), (103, (33, 70), 64)):
    attn._q_chunk_size = lambda *_: q_chunk
    q = torch.randn(b, h_q, s, d, generator=gen)
    k = torch.randn(b, h_kv, s, d, generator=gen, requires_grad=True)
    v = torch.randn(b, h_kv, s, d, generator=gen, requires_grad=True)
    r = torch.randn(b, s, h_q, 16, generator=gen) * 0.1
    p = torch.randn(16, extent, generator=gen) * 0.1
    sinks = torch.randn(b, h_q, s, 1, generator=gen)
    positions = torch.cat([torch.arange(n) for n in docs]).unsqueeze(0)
    first, last = attn._document_bounds(positions, None, b, s)
    out = attn._Inkling2RelativeAttention.apply(
        q, k, v, r, p, sinks, first, last, None, d ** -0.5, True, False, len(docs) == 1
    )
    grad = torch.randn(b, s, h_q, d, generator=gen)
    n_k = (s + tile - 1) // tile
    n_chunks = (s + q_chunk - 1) // q_chunk

    launches.clear()
    os.environ.pop(flag, None)
    incumbent = torch.autograd.grad(out, (k, v), grad, retain_graph=True)
    assert launches == [((n_k, b * h_q), False)] * n_chunks

    launches.clear()
    os.environ[flag] = "1"
    reordered = torch.autograd.grad(out, (k, v), grad)
    assert launches == [((n_k * h_q, b), True)] * n_chunks
    for name, before, after in zip(("dK", "dV"), incumbent, reordered, strict=True):
        assert torch.isfinite(before).all() and torch.count_nonzero(before) == before.numel(), (s, name)
        assert torch.equal(before.contiguous().view(torch.uint8), after.contiguous().view(torch.uint8)), (s, name)

print({_MARKER!r})
"""


def test_split_q_dkv_grid_reorder_is_bitwise_exact():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
