"""Single-pass Triton partial rotary embedding (rotating ``0..rotary_dim`` while copying the pass-through tail without
``torch.cat``) and fused strided gated attention output (``attn_output * sigmoid(gate)``)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def partial_rope_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference partial RoPE matching ``Qwen3_5*``'s ``apply_rotary_pos_emb``."""
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos_u.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos_u) + (_rotate_half_eager(q_rot) * sin_u)
    k_embed = (k_rot * cos_u) + (_rotate_half_eager(k_rot) * sin_u)
    if rotary_dim < q.shape[-1]:
        q_embed = torch.cat([q_embed, q_pass], dim=-1)
        k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


@triton.jit(
    do_not_specialize=[
        "S",
        "H_q",
        "sq_b",
        "sq_s",
        "sq_h",
        "sk_b",
        "sk_s",
        "sk_h",
        "soq_b",
        "soq_s",
        "soq_h",
        "sok_b",
        "sok_s",
        "sok_h",
        "sc_b",
        "sc_s",
        "ss_b",
        "ss_s",
    ]
)
def _partial_rope_qk_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    oq_ptr,
    ok_ptr,
    S,
    H_q,
    sq_b,
    sq_s,
    sq_h,
    sk_b,
    sk_s,
    sk_h,
    soq_b,
    soq_s,
    soq_h,
    sok_b,
    sok_s,
    sok_h,
    sc_b,
    sc_s,
    ss_b,
    ss_s,
    HALF_ROT: tl.constexpr,
    PASS_DIM: tl.constexpr,
    QK_SCALE: tl.constexpr,
    CS_SCALE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    IS_BWD: tl.constexpr,
):
    pid_bs = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bs // S
    s = pid_bs % S

    rot_off = tl.arange(0, BLOCK_HALF)
    rot_mask = rot_off < HALF_ROT
    rot_off64 = rot_off.to(tl.int64)

    c_base = (b * sc_b + s * sc_s) * CS_SCALE
    s_base = (b * ss_b + s * ss_s) * CS_SCALE
    c1 = tl.load(cos_ptr + c_base + rot_off64, mask=rot_mask, other=1.0).to(tl.float32)
    c2 = tl.load(cos_ptr + c_base + HALF_ROT + rot_off64, mask=rot_mask, other=1.0).to(tl.float32)
    s1 = tl.load(sin_ptr + s_base + rot_off64, mask=rot_mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + s_base + HALF_ROT + rot_off64, mask=rot_mask, other=0.0).to(tl.float32)

    if pid_h < H_q:
        in_base = (b * sq_b + s * sq_s + pid_h * sq_h) * QK_SCALE
        out_base = (b * soq_b + s * soq_s + pid_h * soq_h) * QK_SCALE
        x1 = tl.load(q_ptr + in_base + rot_off64, mask=rot_mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + in_base + HALF_ROT + rot_off64, mask=rot_mask, other=0.0).to(tl.float32)
        if IS_BWD:
            y1 = x1 * c1 + x2 * s2
            y2 = -x1 * s1 + x2 * c2
        else:
            y1 = x1 * c1 - x2 * s1
            y2 = x2 * c2 + x1 * s2
        tl.store(oq_ptr + out_base + rot_off64, y1.to(oq_ptr.dtype.element_ty), mask=rot_mask)
        tl.store(oq_ptr + out_base + HALF_ROT + rot_off64, y2.to(oq_ptr.dtype.element_ty), mask=rot_mask)
        if PASS_DIM > 0:
            rot_dim = 2 * HALF_ROT
            for start in range(0, PASS_DIM, BLOCK_PASS):
                p_off = start + tl.arange(0, BLOCK_PASS)
                p_mask = p_off < PASS_DIM
                p_off64 = rot_dim + p_off.to(tl.int64)
                val = tl.load(q_ptr + in_base + p_off64, mask=p_mask, other=0.0)
                tl.store(oq_ptr + out_base + p_off64, val, mask=p_mask)
    else:
        h = pid_h - H_q
        in_base = (b * sk_b + s * sk_s + h * sk_h) * QK_SCALE
        out_base = (b * sok_b + s * sok_s + h * sok_h) * QK_SCALE
        x1 = tl.load(k_ptr + in_base + rot_off64, mask=rot_mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + in_base + HALF_ROT + rot_off64, mask=rot_mask, other=0.0).to(tl.float32)
        if IS_BWD:
            y1 = x1 * c1 + x2 * s2
            y2 = -x1 * s1 + x2 * c2
        else:
            y1 = x1 * c1 - x2 * s1
            y2 = x2 * c2 + x1 * s2
        tl.store(ok_ptr + out_base + rot_off64, y1.to(ok_ptr.dtype.element_ty), mask=rot_mask)
        tl.store(ok_ptr + out_base + HALF_ROT + rot_off64, y2.to(ok_ptr.dtype.element_ty), mask=rot_mask)
        if PASS_DIM > 0:
            rot_dim = 2 * HALF_ROT
            for start in range(0, PASS_DIM, BLOCK_PASS):
                p_off = start + tl.arange(0, BLOCK_PASS)
                p_mask = p_off < PASS_DIM
                p_off64 = rot_dim + p_off.to(tl.int64)
                val = tl.load(k_ptr + in_base + p_off64, mask=p_mask, other=0.0)
                tl.store(ok_ptr + out_base + p_off64, val, mask=p_mask)


def _bsh_strides(t: torch.Tensor, unsqueeze_dim: int) -> tuple[int, int, int]:
    """``(stride_b, stride_s, stride_h)`` for a 4-D ``[B, H, S, D]`` (``unsqueeze_dim=1``) or ``[B, S, H, D]``
    (``unsqueeze_dim=2``) tensor."""
    if unsqueeze_dim == 1:
        return t.stride(0), t.stride(2), t.stride(1)
    return t.stride(0), t.stride(1), t.stride(2)


def _supports_triton_partial_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int
) -> bool:
    if not (q.is_cuda and k.is_cuda and cos.is_cuda and sin.is_cuda):
        return False
    if unsqueeze_dim not in (1, 2) or q.ndim != 4 or k.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        return False
    if q.dtype != k.dtype or q.dtype not in _SUPPORTED_DTYPES:
        return False
    if cos.requires_grad or sin.requires_grad:
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return False
    batch_q, head_dim_q = q.shape[0], q.shape[-1]
    seq_q = q.shape[2] if unsqueeze_dim == 1 else q.shape[1]
    seq_k = k.shape[2] if unsqueeze_dim == 1 else k.shape[1]
    rotary_dim = cos.shape[-1]
    if k.shape[0] != batch_q or seq_k != seq_q or k.shape[-1] != head_dim_q:
        return False
    if cos.shape != sin.shape or cos.shape[1] != seq_q or cos.shape[0] not in (1, batch_q):
        return False
    return rotary_dim > 0 and rotary_dim <= head_dim_q and rotary_dim % 2 == 0


def _launch_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    oq: torch.Tensor,
    ok: torch.Tensor,
    *,
    unsqueeze_dim: int,
    is_bwd: bool,
) -> None:
    batch = q.shape[0]
    seq_len = q.shape[2] if unsqueeze_dim == 1 else q.shape[1]
    h_q = q.shape[1] if unsqueeze_dim == 1 else q.shape[2]
    h_k = k.shape[1] if unsqueeze_dim == 1 else k.shape[2]
    if batch == 0 or seq_len == 0 or (h_q + h_k) == 0:
        return
    head_dim = q.shape[-1]
    rotary_dim = cos.shape[-1]
    half_rot = rotary_dim // 2
    pass_dim = head_dim - rotary_dim
    block_half = max(triton.next_power_of_2(half_rot), 16)
    block_pass = min(max(triton.next_power_of_2(max(pass_dim, 16)), 16), 256)
    sq_b, sq_s, sq_h = _bsh_strides(q, unsqueeze_dim)
    sk_b, sk_s, sk_h = _bsh_strides(k, unsqueeze_dim)
    soq_b, soq_s, soq_h = _bsh_strides(oq, unsqueeze_dim)
    sok_b, sok_s, sok_h = _bsh_strides(ok, unsqueeze_dim)
    sc_b = cos.stride(0) if cos.shape[0] > 1 else 0
    ss_b = sin.stride(0) if sin.shape[0] > 1 else 0
    sc_s = cos.stride(1)
    ss_s = sin.stride(1)
    qk_strides = (sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, soq_b, soq_s, soq_h, sok_b, sok_s, sok_h)
    cs_strides = (sc_b, sc_s, ss_b, ss_s)
    qk_scale = 8 if all(st % 8 == 0 for st in qk_strides) else 1
    cs_scale = 8 if all(st % 8 == 0 for st in cs_strides) else 1
    _partial_rope_qk_kernel[(batch * seq_len, h_q + h_k)](
        q,
        k,
        cos,
        sin,
        oq,
        ok,
        seq_len,
        h_q,
        sq_b // qk_scale,
        sq_s // qk_scale,
        sq_h // qk_scale,
        sk_b // qk_scale,
        sk_s // qk_scale,
        sk_h // qk_scale,
        soq_b // qk_scale,
        soq_s // qk_scale,
        soq_h // qk_scale,
        sok_b // qk_scale,
        sok_s // qk_scale,
        sok_h // qk_scale,
        sc_b // cs_scale,
        sc_s // cs_scale,
        ss_b // cs_scale,
        ss_s // cs_scale,
        HALF_ROT=half_rot,
        PASS_DIM=pass_dim,
        QK_SCALE=qk_scale,
        CS_SCALE=cs_scale,
        BLOCK_HALF=block_half,
        BLOCK_PASS=block_pass,
        IS_BWD=is_bwd,
        num_warps=4,
    )


class _PartialRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        ok = torch.empty(k.shape, device=k.device, dtype=k.dtype)
        _launch_partial_rope(q, k, cos, sin, oq, ok, unsqueeze_dim=unsqueeze_dim, is_bwd=False)
        ctx.save_for_backward(cos, sin)
        ctx.unsqueeze_dim = unsqueeze_dim
        return oq, ok

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dq_in = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
        dk_in = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
        dq = torch.empty(dq_in.shape, device=dq_in.device, dtype=dq_in.dtype)
        dk = torch.empty(dk_in.shape, device=dk_in.device, dtype=dk_in.dtype)
        _launch_partial_rope(dq_in, dk_in, cos, sin, dq, dk, unsqueeze_dim=ctx.unsqueeze_dim, is_bwd=True)
        return dq, dk, None, None, None


def partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Triton partial RoPE on CUDA (eliminates ``rotate_half`` and both ``torch.cat`` copies), with an
    exact eager fallback off CUDA or for unsupported layouts."""
    if _supports_triton_partial_rope(q, k, cos, sin, unsqueeze_dim):
        return _PartialRoPEFunction.apply(q, k, cos, sin, unsqueeze_dim)
    return partial_rope_eager(q, k, cos, sin, unsqueeze_dim)


def partial_rope_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke the Triton partial-RoPE autograd function directly (for interpreted/CUDA kernel testing)."""
    return _PartialRoPEFunction.apply(q, k, cos, sin, unsqueeze_dim)


@triton.jit(do_not_specialize=["S", "sa_b", "sa_s", "sa_h", "sg_b", "sg_s", "sg_h", "so_b", "so_s", "so_h"])
def _gated_attn_output_fwd_kernel(
    a_ptr,
    g_ptr,
    o_ptr,
    S,
    sa_b,
    sa_s,
    sa_h,
    sg_b,
    sg_s,
    sg_h,
    so_b,
    so_s,
    so_h,
    D: tl.constexpr,
    STRIDE_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bs = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bs // S
    s = pid_bs % S
    a_base = (b * sa_b + s * sa_s + pid_h * sa_h) * STRIDE_SCALE
    g_base = (b * sg_b + s * sg_s + pid_h * sg_h) * STRIDE_SCALE
    o_base = (b * so_b + s * so_s + pid_h * so_h) * STRIDE_SCALE
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        offs64 = offs.to(tl.int64)
        a_f32 = tl.load(a_ptr + a_base + offs64, mask=mask, other=0.0).to(tl.float32)
        g_f32 = tl.load(g_ptr + g_base + offs64, mask=mask, other=0.0).to(tl.float32)
        y_f32 = a_f32 * tl.sigmoid(g_f32)
        tl.store(o_ptr + o_base + offs64, y_f32.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "S",
        "sa_b",
        "sa_s",
        "sa_h",
        "sg_b",
        "sg_s",
        "sg_h",
        "sdy_b",
        "sdy_s",
        "sdy_h",
        "sda_b",
        "sda_s",
        "sda_h",
        "sdg_b",
        "sdg_s",
        "sdg_h",
    ]
)
def _gated_attn_output_bwd_kernel(
    a_ptr,
    g_ptr,
    dy_ptr,
    da_ptr,
    dg_ptr,
    S,
    sa_b,
    sa_s,
    sa_h,
    sg_b,
    sg_s,
    sg_h,
    sdy_b,
    sdy_s,
    sdy_h,
    sda_b,
    sda_s,
    sda_h,
    sdg_b,
    sdg_s,
    sdg_h,
    D: tl.constexpr,
    STRIDE_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DG: tl.constexpr,
):
    pid_bs = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bs // S
    s = pid_bs % S
    a_base = (b * sa_b + s * sa_s + pid_h * sa_h) * STRIDE_SCALE
    g_base = (b * sg_b + s * sg_s + pid_h * sg_h) * STRIDE_SCALE
    dy_base = (b * sdy_b + s * sdy_s + pid_h * sdy_h) * STRIDE_SCALE
    da_base = (b * sda_b + s * sda_s + pid_h * sda_h) * STRIDE_SCALE
    dg_base = (b * sdg_b + s * sdg_s + pid_h * sdg_h) * STRIDE_SCALE
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        offs64 = offs.to(tl.int64)
        dy_f32 = tl.load(dy_ptr + dy_base + offs64, mask=mask, other=0.0).to(tl.float32)
        g_f32 = tl.load(g_ptr + g_base + offs64, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g_f32)
        if COMPUTE_DA:
            da_f32 = dy_f32 * sig
            tl.store(da_ptr + da_base + offs64, da_f32.to(da_ptr.dtype.element_ty), mask=mask)
        if COMPUTE_DG:
            a_f32 = tl.load(a_ptr + a_base + offs64, mask=mask, other=0.0).to(tl.float32)
            dg_f32 = dy_f32 * a_f32 * sig * (1.0 - sig)
            tl.store(dg_ptr + dg_base + offs64, dg_f32.to(dg_ptr.dtype.element_ty), mask=mask)


def gated_attn_output_eager(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Reference gated attention output: flatten ``[B, S, H, D]`` to ``[B, S, H * D]`` and multiply by
    ``sigmoid(gate)``."""
    lead_shape = gate.shape[:-2]
    flat_dim = attn_output.shape[-2] * attn_output.shape[-1]
    return attn_output.reshape(*lead_shape, flat_dim) * torch.sigmoid(gate.reshape(*lead_shape, flat_dim))


def _supports_triton_gated_attn(attn_output: torch.Tensor, gate: torch.Tensor) -> bool:
    if not (attn_output.is_cuda and gate.is_cuda):
        return False
    if attn_output.ndim != 4 or gate.ndim != 4 or attn_output.shape != gate.shape:
        return False
    if attn_output.dtype != gate.dtype or attn_output.dtype not in _SUPPORTED_DTYPES:
        return False
    return attn_output.stride(-1) == 1 and gate.stride(-1) == 1 and attn_output.shape[-1] > 0


class _GatedAttnOutputFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        batch, seq_len, heads, head_dim = gate.shape
        out_4d = torch.empty((batch, seq_len, heads, head_dim), device=attn_output.device, dtype=attn_output.dtype)
        if batch > 0 and seq_len > 0 and heads > 0:
            block_d = min(max(triton.next_power_of_2(head_dim), 32), 256)
            all_strides = (
                attn_output.stride(0),
                attn_output.stride(1),
                attn_output.stride(2),
                gate.stride(0),
                gate.stride(1),
                gate.stride(2),
                out_4d.stride(0),
                out_4d.stride(1),
                out_4d.stride(2),
            )
            stride_scale = 8 if all(st % 8 == 0 for st in all_strides) else 1
            _gated_attn_output_fwd_kernel[(batch * seq_len, heads)](
                attn_output,
                gate,
                out_4d,
                seq_len,
                *(st // stride_scale for st in all_strides),
                D=head_dim,
                STRIDE_SCALE=stride_scale,
                BLOCK_D=block_d,
                num_warps=4,
            )
        ctx.save_for_backward(attn_output, gate)
        return out_4d.view(batch, seq_len, heads * head_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        attn_output, gate = ctx.saved_tensors
        need_da, need_dg = ctx.needs_input_grad
        batch, seq_len, heads, head_dim = gate.shape
        if not (need_da or need_dg) or batch == 0 or seq_len == 0 or heads == 0:
            da = torch.zeros_like(attn_output) if need_da else None
            dg = torch.zeros_like(gate) if need_dg else None
            return da, dg

        dy_4d = grad_out.contiguous().view(batch, seq_len, heads, head_dim)
        da = (
            torch.empty((batch, seq_len, heads, head_dim), device=attn_output.device, dtype=attn_output.dtype)
            if need_da
            else attn_output
        )
        dg = torch.empty((batch, seq_len, heads, head_dim), device=gate.device, dtype=gate.dtype) if need_dg else gate
        block_d = min(max(triton.next_power_of_2(head_dim), 32), 256)
        all_strides = (
            attn_output.stride(0),
            attn_output.stride(1),
            attn_output.stride(2),
            gate.stride(0),
            gate.stride(1),
            gate.stride(2),
            dy_4d.stride(0),
            dy_4d.stride(1),
            dy_4d.stride(2),
            da.stride(0),
            da.stride(1),
            da.stride(2),
            dg.stride(0),
            dg.stride(1),
            dg.stride(2),
        )
        stride_scale = 8 if all(st % 8 == 0 for st in all_strides) else 1
        _gated_attn_output_bwd_kernel[(batch * seq_len, heads)](
            attn_output,
            gate,
            dy_4d,
            da,
            dg,
            seq_len,
            *(st // stride_scale for st in all_strides),
            D=head_dim,
            STRIDE_SCALE=stride_scale,
            BLOCK_D=block_d,
            COMPUTE_DA=need_da,
            COMPUTE_DG=need_dg,
            num_warps=4,
        )
        return (da if need_da else None), (dg if need_dg else None)


def gated_attn_output(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused strided ``attn_output * sigmoid(gate)`` collapsing ``[B, S, H, D]`` directly into contiguous
    ``[B, S, H * D]`` without copying strided ``gate`` or ``attn_output``."""
    if gate.ndim == 4 and attn_output.ndim != 4 and attn_output.numel() == gate.numel():
        attn_output = attn_output.reshape(gate.shape)
    if _supports_triton_gated_attn(attn_output, gate):
        return _GatedAttnOutputFunction.apply(attn_output, gate)
    return gated_attn_output_eager(attn_output, gate)


def gated_attn_output_triton(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Invoke the Triton gated-attention-output autograd function directly (for interpreted/CUDA kernel testing)."""
    return _GatedAttnOutputFunction.apply(attn_output, gate)
