"""Rank-16 Toeplitz on-chip R @ P_rev contraction tests (CPU reference + Triton interpreter)."""

from __future__ import annotations

import math
import sys
import types

import pytest
import torch

from tests.common.repo import load_script_module, probe_findings

_MARKER = "INKLING2_TOEPLITZ_ONCHIP_FINDINGS:"
_TRITON_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from halo.kernels import inkling2_relative_attn as attn

b, h_q, h_kv, d, extent, tile = 2, 4, 2, 64, 32, 32
cfg = (tile, tile, 4, 2)
flag = "HALO_INKLING2_TOEPLITZ_ONCHIP"

orig_mat = attn._materialize_bias_rev_chunk
mat_calls = []

def _tracked_mat(*args, **kwargs):
    mat_calls.append((args[2], args[3]))
    return orig_mat(*args, **kwargs)

attn._materialize_bias_rev_chunk = _tracked_mat

for use_split_q in (True, False):
    profile = attn._RelAttnProfile(cfg, cfg, cfg, use_split_q_dkdv=use_split_q, dk_split_cfg=cfg)
    attn._select_rel_attn_profile = lambda *_, p=profile: p
    gen = torch.Generator().manual_seed(17 if use_split_q else 29)
    for s, docs, q_chunk in ((96, (96,), 96), (103, (33, 70), 64)):
        attn._q_chunk_size = lambda *_, qc=q_chunk: qc
        q0 = torch.randn(b, h_q, s, d, generator=gen)
        k0 = torch.randn(b, h_kv, s, d, generator=gen)
        v0 = torch.randn(b, h_kv, s, d, generator=gen)
        r0 = torch.randn(b, s, h_q, 16, generator=gen) * 0.1
        p0 = torch.randn(16, extent, generator=gen) * 0.1
        sinks0 = torch.randn(b, h_q, s, 1, generator=gen) * 0.1
        grad_out = torch.randn(b, s, h_q, d, generator=gen)
        positions = torch.cat([torch.arange(n) for n in docs]).unsqueeze(0)
        first, last = attn._document_bounds(positions, None, b, s)
        single_doc = len(docs) == 1

        def _run(onchip: bool, proj_requires_grad: bool):
            if onchip:
                os.environ[flag] = "1"
            else:
                os.environ.pop(flag, None)
            q = q0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(True)
            v = v0.clone().requires_grad_(True)
            r = r0.clone().requires_grad_(True)
            p = p0.clone().requires_grad_(proj_requires_grad)
            sinks = sinks0.clone().requires_grad_(True)
            out = attn._Inkling2RelativeAttention.apply(
                q, k, v, r, p, sinks, first, last, None, d ** -0.5, True, False, single_doc
            )
            inputs = (q, k, v, r, p, sinks) if proj_requires_grad else (q, k, v, r, sinks)
            grads = torch.autograd.grad(out, inputs, grad_out)
            return out.detach(), grads

        for proj_grad in (True, False):
            mat_calls.clear()
            out_ref, grads_ref = _run(False, proj_grad)
            assert len(mat_calls) > 0, (use_split_q, s, proj_grad, "incumbent should materialize bias_rev")

            mat_calls.clear()
            out_opt, grads_opt = _run(True, proj_grad)
            assert len(mat_calls) == 0, (use_split_q, s, proj_grad, "on-chip path must never materialize bias_rev")

            assert torch.allclose(out_opt, out_ref, rtol=1e-4, atol=1e-4), (
                use_split_q, s, proj_grad, "O", (out_opt - out_ref).abs().max().item()
            )
            names = ("dQ", "dK", "dV", "dR", "dP", "dSinks") if proj_grad else ("dQ", "dK", "dV", "dR", "dSinks")
            for name, g_ref, g_opt in zip(names, grads_ref, grads_opt, strict=True):
                assert torch.isfinite(g_opt).all(), (use_split_q, s, proj_grad, name)
                assert torch.allclose(g_opt, g_ref, rtol=1e-4, atol=1e-4), (
                    use_split_q, s, proj_grad, name, (g_opt - g_ref).abs().max().item()
                )

print({_MARKER!r})
"""


def _tiled_onchip_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    first_key: torch.Tensor,
    valid_k: torch.Tensor | None,
    scaling: float,
    *,
    bm: int = 32,
    bn: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Exact CPU mirror of the tiled rank-16 Toeplitz on-chip forward + backward math (zero bias_rev)."""
    b_size, h_q, s_len, head_dim = query.shape
    h_kv = key.shape[1]
    groups = h_q // h_kv
    extent = proj.shape[1]
    d_rel = relative_states.shape[-1]
    p_rev = proj.detach().flip(-1).to(torch.float32)

    q_f = query.to(torch.float32)
    k_f = key.to(torch.float32)
    v_f = value.to(torch.float32)
    r_f = relative_states.to(torch.float32)
    sinks_f = sinks.squeeze(-1).to(torch.float32)

    out = torch.zeros((b_size, s_len, h_q, head_dim), dtype=torch.float32)
    lse = torch.zeros((b_size, h_q, s_len), dtype=torch.float32)
    log2e = math.log2(math.e)
    ln2 = math.log(2.0)

    # Forward: tiled on-chip rank-16 contraction without bias_rev materialization.
    for b in range(b_size):
        for h in range(h_q):
            h_kv_i = h // groups
            for q0 in range(0, s_len, bm):
                q_hi = min(q0 + bm, s_len)
                q_offs = torch.arange(q0, q_hi)
                fk = first_key[b, q0:q_hi]
                m_i = sinks_f[b, h, q0:q_hi] * log2e
                l_i = torch.ones_like(m_i)
                acc = torch.zeros((q_hi - q0, head_dim), dtype=torch.float32)
                k_start = (int(fk.min().item()) // bn) * bn
                for k0 in range(k_start, q_hi, bn):
                    k_hi = min(k0 + bn, s_len)
                    k_offs = torch.arange(k0, k_hi)
                    qk_log2 = (q_f[b, h, q0:q_hi] @ k_f[b, h_kv_i, k0:k_hi].t()) * (scaling * log2e)
                    rev_d = (extent - 1 - q_offs[:, None]) + k_offs[None, :]
                    bias_mask = (rev_d >= 0) & (rev_d < extent)
                    rev_clamped = rev_d.clamp(0, extent - 1)
                    for c in range(d_rel):
                        r_c = r_f[b, q0:q_hi, h, c] * log2e
                        p_c = torch.where(bias_mask, p_rev[c][rev_clamped], torch.zeros_like(qk_log2))
                        qk_log2 = qk_log2 + r_c[:, None] * p_c
                    valid = (k_offs[None, :] >= fk[:, None]) & (k_offs[None, :] <= q_offs[:, None])
                    if valid_k is not None:
                        valid = valid & (valid_k[b, k0:k_hi][None, :] != 0)
                    qk_masked = torch.where(valid, qk_log2, torch.full_like(qk_log2, float("-inf")))
                    m_new = torch.maximum(m_i, qk_masked.max(dim=1).values)
                    alpha = torch.exp2(m_i - m_new)
                    p = torch.where(valid, torch.exp2(qk_masked - m_new[:, None]), torch.zeros_like(qk_masked))
                    l_i = l_i * alpha + p.sum(dim=1)
                    acc = acc * alpha[:, None] + p @ v_f[b, h_kv_i, k0:k_hi]
                    m_i = m_new
                lse[b, h, q0:q_hi] = (m_i + torch.log2(l_i)) * ln2
                out[b, q0:q_hi, h] = acc / l_i[:, None]

    # Backward: verify on-chip dQ, dR, dK, dV, dP, dSinks match exact autograd.
    def _bwd(grad_out: torch.Tensor) -> dict[str, torch.Tensor]:
        do_f = grad_out.to(torch.float32)
        delta = (out * do_f).sum(dim=-1).transpose(1, 2)  # [B, H_q, S]
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq = torch.zeros_like(q_f)
        dk = torch.zeros_like(k_f)
        dv = torch.zeros_like(v_f)
        dr = torch.zeros_like(r_f)
        dp_rev = torch.zeros_like(p_rev)
        for b in range(b_size):
            for h in range(h_q):
                h_kv_i = h // groups
                for q0 in range(0, s_len, bm):
                    q_hi = min(q0 + bm, s_len)
                    q_offs = torch.arange(q0, q_hi)
                    fk = first_key[b, q0:q_hi]
                    k_start = (int(fk.min().item()) // bn) * bn
                    for k0 in range(k_start, q_hi, bn):
                        k_hi = min(k0 + bn, s_len)
                        k_offs = torch.arange(k0, k_hi)
                        qk_log2 = (q_f[b, h, q0:q_hi] @ k_f[b, h_kv_i, k0:k_hi].t()) * (scaling * log2e)
                        rev_d = (extent - 1 - q_offs[:, None]) + k_offs[None, :]
                        bias_mask = (rev_d >= 0) & (rev_d < extent)
                        rev_clamped = rev_d.clamp(0, extent - 1)
                        for c in range(d_rel):
                            r_c = r_f[b, q0:q_hi, h, c] * log2e
                            p_c = torch.where(bias_mask, p_rev[c][rev_clamped], torch.zeros_like(qk_log2))
                            qk_log2 = qk_log2 + r_c[:, None] * p_c
                        valid = (k_offs[None, :] >= fk[:, None]) & (k_offs[None, :] <= q_offs[:, None])
                        if valid_k is not None:
                            valid = valid & (valid_k[b, k0:k_hi][None, :] != 0)
                        p = torch.where(
                            valid,
                            torch.exp2(qk_log2 - lse[b, h, q0:q_hi][:, None] * log2e),
                            torch.zeros_like(qk_log2),
                        )
                        dp_mat = do_f[b, q0:q_hi, h] @ v_f[b, h_kv_i, k0:k_hi].t()
                        ds = torch.where(valid, p * (dp_mat - delta[b, h, q0:q_hi][:, None]), torch.zeros_like(p))
                        dq[b, h, q0:q_hi] += (ds @ k_f[b, h_kv_i, k0:k_hi]) * scaling
                        dk[b, h_kv_i, k0:k_hi] += (ds.t() @ q_f[b, h, q0:q_hi]) * scaling
                        dv[b, h_kv_i, k0:k_hi] += p.t() @ do_f[b, q0:q_hi, h]
                        ds_bias = torch.where(bias_mask, ds, torch.zeros_like(ds))
                        for c in range(d_rel):
                            p_c = torch.where(bias_mask, p_rev[c][rev_clamped], torch.zeros_like(ds))
                            dr[b, q0:q_hi, h, c] += (ds_bias * p_c).sum(dim=1)
                            contrib = r_f[b, q0:q_hi, h, c][:, None] * ds_bias
                            dp_rev[c].index_add_(0, rev_clamped[bias_mask], contrib[bias_mask])
        return {
            "dQ": dq.to(query.dtype),
            "dK": dk.to(key.dtype),
            "dV": dv.to(value.dtype),
            "dR": dr.to(relative_states.dtype),
            "dP": dp_rev.flip(-1).to(proj.dtype),
            "dSinks": dsinks.unsqueeze(-1).to(sinks.dtype),
        }

    return out.to(query.dtype), lse, _bwd


def _load_inkling2_attn_module():
    """Load inkling2_relative_attn directly so CPU tests run without optional transformers hub hooks."""
    if "halo" not in sys.modules:
        halo_pkg = types.ModuleType("halo")
        halo_pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["halo"] = halo_pkg
    if "halo.kernels" not in sys.modules:
        kernels_pkg = types.ModuleType("halo.kernels")
        kernels_pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["halo.kernels"] = kernels_pkg
    if "halo.env" not in sys.modules:
        load_script_module("halo/env.py", "halo.env", register=True)
    if "halo.kernels.fp32_matmul" not in sys.modules:
        load_script_module("halo/kernels/fp32_matmul.py", "halo.kernels.fp32_matmul", register=True)
    if "halo.kernels.jit_cache" not in sys.modules:
        load_script_module("halo/kernels/jit_cache.py", "halo.kernels.jit_cache", register=True)
    return load_script_module(
        "halo/kernels/inkling2_relative_attn.py", "halo.kernels.inkling2_relative_attn", register=True
    )


def test_toeplitz_onchip_env_flag_default_off(monkeypatch: pytest.MonkeyPatch):
    attn = _load_inkling2_attn_module()
    monkeypatch.delenv("HALO_INKLING2_TOEPLITZ_ONCHIP", raising=False)
    assert attn._toeplitz_onchip_enabled() is False
    monkeypatch.setenv("HALO_INKLING2_TOEPLITZ_ONCHIP", "1")
    assert attn._toeplitz_onchip_enabled() is True
    monkeypatch.setenv("HALO_INKLING2_TOEPLITZ_ONCHIP", "0")
    assert attn._toeplitz_onchip_enabled() is False


@pytest.mark.parametrize(
    ("seq_len", "docs", "dtype", "with_pad_mask"),
    [
        (96, (96,), torch.float32, False),
        (128, (128,), torch.bfloat16, False),
        (103, (33, 70), torch.float32, False),
        (103, (33, 70), torch.bfloat16, False),
        (103, (33, 70), torch.float32, True),
    ],
)
def test_toeplitz_onchip_fwd_bwd_parity_vs_eager(
    seq_len: int,
    docs: tuple[int, ...],
    dtype: torch.dtype,
    with_pad_mask: bool,
):
    attn = _load_inkling2_attn_module()
    b, h_q, h_kv, d, extent = 2, 4, 2, 64, 32
    gen = torch.Generator().manual_seed(100 + seq_len)

    q = torch.randn(b, h_q, seq_len, d, generator=gen, dtype=dtype, requires_grad=True)
    k = torch.randn(b, h_kv, seq_len, d, generator=gen, dtype=dtype, requires_grad=True)
    v = torch.randn(b, h_kv, seq_len, d, generator=gen, dtype=dtype, requires_grad=True)
    r = (torch.randn(b, seq_len, h_q, 16, generator=gen, dtype=dtype) * 0.1).detach().requires_grad_(True)
    p = (torch.randn(16, extent, generator=gen, dtype=dtype) * 0.1).detach().requires_grad_(True)
    sinks = (torch.randn(b, h_q, seq_len, 1, generator=gen, dtype=dtype) * 0.1).detach().requires_grad_(True)
    grad_out = torch.randn(b, seq_len, h_q, d, generator=gen, dtype=dtype)

    positions = torch.cat([torch.arange(n) for n in docs]).unsqueeze(0).expand(b, -1).contiguous()
    first, _ = attn._document_bounds(positions, None, b, seq_len)
    attn_mask = None
    valid_k = None
    if with_pad_mask:
        attn_mask = torch.ones((b, seq_len), dtype=torch.bool)
        attn_mask[0, -7:] = False
        attn_mask[1, :5] = False
        valid_k = attn_mask.to(torch.int8)

    scaling = d**-0.5
    out_ref = attn.eager_inkling2_relative_attention(
        q, k, v, r, p, sinks, scaling, position_ids=positions, attention_mask=attn_mask
    )
    grads_ref = torch.autograd.grad(out_ref, (q, k, v, r, p, sinks), grad_out)

    out_opt, _lse_opt, bwd_fn = _tiled_onchip_reference(q, k, v, r, p, sinks, first, valid_k, scaling)
    grads_opt = bwd_fn(grad_out)

    atol = 1e-4 if dtype == torch.float32 else 1.5e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(out_opt, out_ref, rtol=rtol, atol=atol), (
        f"O mismatch: max_abs={(out_opt - out_ref).abs().max().item()}"
    )
    for name, g_ref in zip(("dQ", "dK", "dV", "dR", "dP", "dSinks"), grads_ref, strict=True):
        g_opt = grads_opt[name]
        assert torch.isfinite(g_opt).all(), name
        assert torch.allclose(g_opt, g_ref, rtol=rtol, atol=atol), (
            f"{name} mismatch: max_abs={(g_opt - g_ref).abs().max().item()}"
        )


def test_toeplitz_onchip_triton_interpreter_parity():
    pytest.importorskip("triton")
    assert probe_findings(_TRITON_PROBE, _MARKER) == []


def test_toeplitz_onchip_dispatch_avoids_bias_materialization(monkeypatch: pytest.MonkeyPatch):
    """Verify host dispatch routes to on-chip kernels with zero bias_rev materialization and zero Q-chunking."""
    attn = _load_inkling2_attn_module()
    b, h_q, h_kv, s, d, extent = 1, 4, 2, 103, 64, 32
    q = torch.randn(b, h_q, s, d)
    k = torch.randn(b, h_kv, s, d)
    v = torch.randn(b, h_kv, s, d)
    r = torch.randn(b, s, h_q, 16)
    p_rev = torch.randn(16, extent)
    sinks_3d = torch.randn(b, h_q, s)
    first_key = torch.zeros(b, s, dtype=torch.int32)
    last_query = torch.full((b, s), s - 1, dtype=torch.int32)
    out = torch.empty(b, s, h_q, d)
    lse = torch.empty(b * h_q, s)
    grad_out = torch.randn(b, s, h_q, d)
    delta = torch.zeros(b * h_q, s)
    tag = torch.empty(0, dtype=torch.uint8)

    calls: list[tuple[str, tuple[int, ...], dict[str, object]]] = []

    class _FakeTriton:
        @staticmethod
        def cdiv(a: int, b_: int) -> int:
            return (a + b_ - 1) // b_

    def _recorder(name: str):
        class _Rec:
            def __getitem__(self, grid):
                def _launch(*_args, **kwargs):
                    calls.append((name, grid, kwargs))

                return _launch

        return _Rec()

    cfg = (32, 32, 4, 2)
    profile = attn._RelAttnProfile(cfg, cfg, cfg, use_split_q_dkdv=True, dk_split_cfg=cfg)
    monkeypatch.setattr(attn, "triton", _FakeTriton)
    monkeypatch.setattr(attn, "_select_rel_attn_profile", lambda *_: profile)
    monkeypatch.setattr(attn, "_q_chunk_size", lambda *_: 64)
    monkeypatch.setattr(attn, "_ensure_triton_tma_allocator", lambda: False)
    monkeypatch.setattr(attn, "_rel_attn_fwd_onchip_kernel", _recorder("fwd_onchip"), raising=False)
    monkeypatch.setattr(attn, "_rel_attn_bwd_dq_onchip_kernel", _recorder("dq_onchip"), raising=False)
    monkeypatch.setattr(
        attn, "_rel_attn_bwd_dk_dv_split_q_onchip_kernel", _recorder("dkv_split_onchip"), raising=False
    )
    monkeypatch.setattr(attn, "_reduce_gqa_dk_dv_kernel", _recorder("reduce_gqa"), raising=False)

    def _forbid_mat(*_args, **_kwargs):
        raise AssertionError("bias_rev materialization must not run when HALO_INKLING2_TOEPLITZ_ONCHIP=1")

    monkeypatch.setattr(attn, "_materialize_bias_rev_chunk", _forbid_mat)
    monkeypatch.setattr(attn, "_materialize_bias_aligned_chunk", _forbid_mat)
    monkeypatch.setenv("HALO_INKLING2_TOEPLITZ_ONCHIP", "1")

    attn._launch_local_fwd(
        q,
        k,
        v,
        r,
        p_rev,
        sinks_3d,
        first_key,
        None,
        out,
        lse,
        tag,
        scaling=d**-0.5,
        has_distant=True,
        in_recompute=False,
    )
    assert len(calls) == 1
    assert calls[0][0] == "fwd_onchip"
    assert calls[0][1] == (4, b * h_q)  # single full-sequence launch, no Q-chunking

    # Backward with needs_p=False: zero Q-chunking in BOTH dq and dkv, zero dBias_rev!
    calls.clear()
    dq_buf = torch.empty(b, s, h_q, d)
    dk_buf = torch.empty(b, s, h_kv, d)
    dv_buf = torch.empty(b, s, h_kv, d)
    dr_buf = torch.empty(b, s, h_q, 16)
    attn._launch_local_bwd(
        q,
        k,
        v,
        r,
        p_rev,
        grad_out,
        lse,
        delta,
        first_key,
        last_query,
        None,
        None,
        dq_buf,
        dk_buf,
        dv_buf,
        dr_buf,
        None,
        scaling=d**-0.5,
        has_distant=True,
        add_into_dq=False,
        add_into_dk_dv=False,
        q_chunk=64,
        dq_cfg=cfg,
        dk_cfg=cfg,
        use_split_q_dkdv=True,
        dk_split_cfg=cfg,
        use_toeplitz_onchip=True,
    )
    assert [c[0] for c in calls] == ["dq_onchip", "dkv_split_onchip", "reduce_gqa"]
    assert calls[0][1] == (4, b * h_q)
    assert calls[0][2]["WRITE_DQ"] is True
    assert calls[0][2]["WRITE_DR"] is True
    assert calls[0][2]["WRITE_DBIAS"] is False
    assert calls[1][1] == (4, b * (h_q // 2))  # G_PACK=2 single full-sequence launch, no Q-chunking
    assert calls[1][2]["G_PACK"] == 2
    assert calls[2][2]["G"] == (h_q // h_kv) // 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
