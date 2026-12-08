"""Offline CUDA compilation checks for the CE and RMSNorm cache policies."""

import pytest

from halo.kernels import compacted_ce, fused_add_rmsnorm


@pytest.mark.parametrize("arch", [90, 100, 103])
def test_ce_and_rmsnorm_lower_cache_policies(arch):
    triton = pytest.importorskip("triton")
    compiler = pytest.importorskip("triton.compiler")
    backend = pytest.importorskip("triton.backends.compiler")
    target = backend.GPUTarget("cuda", arch, 32)
    norm = {"D": 4096, "BLOCK_N": 4096, "ZERO_CENTERED": True, "USE_PDL": False}
    cases = (
        (
            compacted_ce._compacted_ce_chunk_kernel,
            {
                "HAS_LABEL_SMOOTHING": True,
                "RETURN_ACCURACY": True,
                "WRITE_GRAD": True,
                "PRESCALE_GRAD": True,
                "BLOCK_V": 4096,
                "ROW_ALIGN": 8,
            },
            {
                "targets_ptr": "*i64",
                "correct_ptr": "*i32",
                "losses_ptr": "*fp32",
                "inv_denom_ptr": "*fp32",
                "label_smoothing": "fp32",
            },
        ),
        (fused_add_rmsnorm._fused_add_rmsnorm_fwd_kernel, dict(norm, ROWS=1), {"eps": "fp32"}),
        (
            fused_add_rmsnorm._fused_add_rmsnorm_bwd_kernel,
            dict(norm, HAS_DH=True, HAS_DY=True, COMPUTE_DX=True, COMPUTE_DW=True),
            {"partial_dw_ptr": "*fp32"},
        ),
        (
            fused_add_rmsnorm._fused_add_rmsnorm_bwd_nodw_kernel,
            dict(norm, ROWS=1, HAS_DH=True, HAS_DY=True),
            {},
        ),
    )
    for kernel, constexprs, types in cases:
        types = {"rstd_ptr": "*fp32", "w_ptr": "*fp32", **types}
        signature = {
            name: "constexpr" if name in constexprs else types.get(name, "*bf16" if name.endswith("_ptr") else "i32")
            for name in kernel.arg_names
        }
        source = compiler.ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
        ptx = triton.compile(source, target=target, options={"num_warps": 8}).asm["ptx"]
        assert "createpolicy.fractional.L2::evict_first" in ptx, kernel.__name__
        assert "createpolicy.fractional.L2::evict_last" in ptx, kernel.__name__
        assert "ld.global.L1::evict_first.L2::cache_hint" in ptx, kernel.__name__
        assert "ld.global.L1::evict_last.L2::cache_hint" in ptx, kernel.__name__
        assert "st.global.L1::evict_first.L2::cache_hint" in ptx, kernel.__name__


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
