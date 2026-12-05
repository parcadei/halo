"""CPU unit tests for diagonal-first VFA max-freeze, split-Q G_PACK=2 K/V reuse, and Hopper Triton PDL."""

from __future__ import annotations

import ast
import math
import sys
import types
from pathlib import Path

import pytest
import torch

from tests.common.repo import REPO_ROOT, load_script_module

_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)


def _load_pdl_module():
    return load_script_module("halo/kernels/pdl.py", "halo.kernels.pdl")


def _load_inkling2_attn_module():
    env_mod = load_script_module("halo/env.py", "halo.env")
    fp32_mod = load_script_module("halo/kernels/fp32_matmul.py", "halo.kernels.fp32_matmul")
    jit_cache_mod = load_script_module("halo/kernels/jit_cache.py", "halo.kernels.jit_cache")
    halo_pkg = sys.modules.setdefault("halo", types.ModuleType("halo"))
    kernels_pkg = sys.modules.setdefault("halo.kernels", types.ModuleType("halo.kernels"))
    halo_pkg.env = env_mod
    halo_pkg.kernels = kernels_pkg
    kernels_pkg.fp32_matmul = fp32_mod
    kernels_pkg.jit_cache = jit_cache_mod
    sys.modules["halo.env"] = env_mod
    sys.modules["halo.kernels.fp32_matmul"] = fp32_mod
    sys.modules["halo.kernels.jit_cache"] = jit_cache_mod
    return load_script_module(
        "halo/kernels/inkling2_relative_attn.py", "halo.kernels.inkling2_relative_attn", register=True
    )


def _online_softmax_tiled_ref(
    scores: torch.Tensor,
    values: torch.Tensor,
    valid: torch.Tensor,
    sinks: torch.Tensor,
    *,
    tile_n: int,
    diagonal_first: bool,
    max_freeze_guard: bool,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Reference tiled online-softmax mirroring `_rel_attn_fwd_onchip_kernel` (ascending vs diagonal-first)."""
    s_q, s_k = scores.shape
    head_dim = values.shape[-1]
    m_i = sinks.to(torch.float32) * _LOG2E
    l_i = torch.ones((s_q,), dtype=torch.float32)
    acc = torch.zeros((s_q, head_dim), dtype=torch.float32)

    tile_starts = list(range(0, s_k, tile_n))
    if diagonal_first:
        tile_starts = list(reversed(tile_starts))

    rescales = 0
    for idx, k0 in enumerate(tile_starts):
        k1 = min(k0 + tile_n, s_k)
        v_mask = valid[:, k0:k1]
        qk_log2 = torch.where(v_mask, scores[:, k0:k1].to(torch.float32) * _LOG2E, float("-inf"))
        v_tile = values[k0:k1].to(torch.float32)
        tile_max = qk_log2.max(dim=1).values
        if max_freeze_guard and idx > 0:
            if float((tile_max - m_i).max().item()) > 0.0:
                m_new = torch.maximum(m_i, tile_max)
                alpha = torch.exp2(m_i - m_new)
                l_i = l_i * alpha
                acc = acc * alpha[:, None]
                m_i = m_new
                rescales += 1
            p = torch.where(v_mask, torch.exp2(qk_log2 - m_i[:, None]), 0.0)
            l_i = l_i + p.sum(dim=1)
            acc = acc + p @ v_tile
        else:
            m_new = torch.maximum(m_i, tile_max)
            alpha = torch.exp2(m_i - m_new)
            p = torch.where(v_mask, torch.exp2(qk_log2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + p.sum(dim=1)
            acc = acc * alpha[:, None] + p @ v_tile
            m_i = m_new
            rescales += 1

    lse = (m_i + torch.log2(l_i)) * _LN2
    out = acc / l_i[:, None]
    return out, lse, rescales


@pytest.mark.parametrize("scenario", ["diagonal_dominant", "distant_spike", "multi_doc_masked"])
def test_diagonal_first_vfa_max_freeze_exact_equivalence(scenario: str):
    """Diagonal-first max-freeze with exact-max guard matches ascending online softmax across all regimes."""
    gen = torch.Generator().manual_seed(123)
    s_q, s_k, d, tile_n = 64, 256, 32, 32
    scores = torch.randn((s_q, s_k), generator=gen) * 0.5
    values = torch.randn((s_k, d), generator=gen)
    sinks = torch.randn((s_q,), generator=gen) * 0.25

    q_idx = torch.arange(s_q)[:, None] + (s_k - s_q)
    k_idx = torch.arange(s_k)[None, :]
    valid = k_idx <= q_idx

    if scenario == "diagonal_dominant":
        # Strong near-diagonal scores on the diagonal tiles covering q_idx (typical local relative-bias peak).
        scores = scores + torch.where(k_idx >= s_k - s_q, 4.0, 0.0)
    elif scenario == "distant_spike":
        # Adversarial spike far away from the diagonal to force the exact-max guard to trigger.
        scores[:, 0:tile_n] += 12.0
    elif scenario == "multi_doc_masked":
        # Block out middle tiles completely (all -inf rows) to verify zero NaNs on empty tiles.
        valid = valid & ~((k_idx >= 64) & (k_idx < 128))

    out_ref, lse_ref, _ = _online_softmax_tiled_ref(
        scores, values, valid, sinks, tile_n=tile_n, diagonal_first=False, max_freeze_guard=False
    )
    out_vfa, lse_vfa, rescales_vfa = _online_softmax_tiled_ref(
        scores, values, valid, sinks, tile_n=tile_n, diagonal_first=True, max_freeze_guard=True
    )

    assert torch.isfinite(out_vfa).all()
    assert torch.isfinite(lse_vfa).all()
    torch.testing.assert_close(out_vfa, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lse_vfa, lse_ref, rtol=1e-5, atol=1e-5)

    if scenario == "diagonal_dominant":
        # Near-diagonal tiles stabilize m_i; all interior/distant tiles take the zero-rescale fast path.
        assert rescales_vfa <= 2 < (s_k // tile_n)
    elif scenario == "distant_spike":
        # Exact-max guard must have fired on the distant spike tile.
        assert rescales_vfa >= 2


def test_vfa_max_freeze_and_g_pack_env_gating(monkeypatch: pytest.MonkeyPatch):
    attn = _load_inkling2_attn_module()

    monkeypatch.delenv("HALO_INKLING2_VFA_MAX_FREEZE", raising=False)
    assert attn._vfa_max_freeze_enabled() is True
    monkeypatch.setenv("HALO_INKLING2_VFA_MAX_FREEZE", "0")
    assert attn._vfa_max_freeze_enabled() is False

    monkeypatch.delenv("HALO_INKLING2_DKV_G_PACK", raising=False)
    assert attn._dkv_g_pack_size(4) == 2
    assert attn._dkv_g_pack_size(2) == 2
    assert attn._dkv_g_pack_size(1) == 1
    assert attn._dkv_g_pack_size(3) == 1

    monkeypatch.setenv("HALO_INKLING2_DKV_G_PACK", "0")
    assert attn._dkv_g_pack_size(4) == 1
    assert attn._dkv_g_pack_size(2) == 1


def test_pdl_fail_closed_detection_and_kwargs(monkeypatch: pytest.MonkeyPatch):
    pdl = _load_pdl_module()
    pdl.clear_pdl_cache()
    try:
        assert pdl.triton_pdl_enabled(torch.device("cpu")) is False
        assert pdl.pdl_launch_kwargs(False) == {}
        assert pdl.pdl_launch_kwargs(True) == {"launch_pdl": True}

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
        monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: True)
        monkeypatch.setattr(pdl, "_is_cuda_graph_capturing", lambda: False)
        monkeypatch.setattr(pdl, "_probe_pdl_launch", lambda _dev: True)

        # Env disable
        monkeypatch.setenv("HALO_TRITON_PDL", "0")
        assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False
        monkeypatch.setenv("HALO_TRITON_PDL", "1")

        # TRITON_INTERPRET disable
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False
        monkeypatch.setenv("TRITON_INTERPRET", "0")

        # Pre-SM90 GPU fails closed
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
        assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False

        # Missing intrinsics fails closed
        pdl.clear_pdl_cache()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
        monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: False)
        assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False

        # Active CUDA graph capture fails closed without poisoning cache
        pdl.clear_pdl_cache()
        monkeypatch.setattr(pdl, "_has_pdl_intrinsics", lambda: True)
        monkeypatch.setattr(pdl, "_is_cuda_graph_capturing", lambda: True)
        assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False
        monkeypatch.setattr(pdl, "_is_cuda_graph_capturing", lambda: False)
        assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is True

        # Probe failure fails closed
        pdl.clear_pdl_cache()
        monkeypatch.setattr(pdl, "_probe_pdl_launch", lambda _dev: False)
        assert pdl.triton_pdl_enabled(torch.device("cuda:0")) is False
    finally:
        pdl.clear_pdl_cache()


def _parse_triton_kernels(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    kernels: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src:
                    kernels[node.name] = node
                    break
    return kernels


def test_ast_signature_and_launch_contracts_across_modified_kernels():
    """Verify every modified Triton kernel's signature, PDL intrinsics, launch kwargs, and loop_var.to() hygiene."""
    pdl_files = [
        REPO_ROOT / "halo/kernels/inkling2_swiglu.py",
        REPO_ROOT / "halo/kernels/inkling2_norms_gates.py",
        REPO_ROOT / "halo/kernels/inkling2_residual.py",
    ]
    rel_attn_path = REPO_ROOT / "halo/kernels/inkling2_relative_attn.py"

    # 1. Verify PDL kernels: every kernel declaring USE_PDL calls both gdc_wait and gdc_launch_dependents,
    #    and every launch site passing USE_PDL targets a kernel declaring USE_PDL.
    total_pdl_kernels = 0
    for path in pdl_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        kernels = _parse_triton_kernels(path)
        pdl_kernel_names: set[str] = set()
        for name, fn in kernels.items():
            arg_names = {a.arg for a in fn.args.args}
            if "USE_PDL" in arg_names:
                pdl_kernel_names.add(name)
                fn_src = ast.unparse(fn)
                assert "gdc_wait" in fn_src, f"{path.name}:{name} missing gdc_wait"
                assert "gdc_launch_dependents" in fn_src, f"{path.name}:{name} missing gdc_launch_dependents"
        assert pdl_kernel_names, f"{path.name} has no USE_PDL kernels"
        total_pdl_kernels += len(pdl_kernel_names)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                if "USE_PDL" in kw_names:
                    target = node.func.value
                    if isinstance(target, ast.Name) and target.id in kernels:
                        assert target.id in pdl_kernel_names, (
                            f"{path.name}: launch of {target.id} passes USE_PDL but kernel lacks USE_PDL"
                        )
    assert total_pdl_kernels >= 16

    # 2. Verify VFA_MAX_FREEZE and G_PACK signatures and launches in inkling2_relative_attn.py.
    rel_src = rel_attn_path.read_text(encoding="utf-8")
    rel_tree = ast.parse(rel_src)
    rel_kernels = _parse_triton_kernels(rel_attn_path)
    fwd_args = {a.arg for a in rel_kernels["_rel_attn_fwd_onchip_kernel"].args.args}
    dkv_args = {a.arg for a in rel_kernels["_rel_attn_bwd_dk_dv_split_q_onchip_kernel"].args.args}
    assert "VFA_MAX_FREEZE" in fwd_args
    assert "G_PACK" in dkv_args

    fwd_launch_seen = False
    dkv_launch_seen = False
    for node in ast.walk(rel_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            target = node.func.value
            if isinstance(target, ast.Name):
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                if target.id == "_rel_attn_fwd_onchip_kernel":
                    assert "VFA_MAX_FREEZE" in kw_names
                    fwd_launch_seen = True
                elif target.id == "_rel_attn_bwd_dk_dv_split_q_onchip_kernel":
                    assert "G_PACK" in kw_names
                    dkv_launch_seen = True
                elif target.id in rel_kernels:
                    k_args = {a.arg for a in rel_kernels[target.id].args.args}
                    for kw in ("VFA_MAX_FREEZE", "G_PACK"):
                        if kw in kw_names:
                            assert kw in k_args, f"{target.id} launch passes {kw} not in signature"
    assert fwd_launch_seen and dkv_launch_seen

    # 3. Verify zero Triton 3.6 `loop_var.to(...)` calls in modified kernels.
    for path in [*pdl_files, rel_attn_path]:
        kernels = _parse_triton_kernels(path)
        for name, fn in kernels.items():
            for node in ast.walk(fn):
                if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                    loop_var = node.target.id
                    for sub in ast.walk(node):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "to"
                            and isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id == loop_var
                        ):
                            raise AssertionError(f"{path.name}:{name} calls {loop_var}.to(...) inside loop")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
