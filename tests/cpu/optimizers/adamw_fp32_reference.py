"""Reference oracle for fused multi-tensor FP32 AdamW parity tests."""

import math
from collections import defaultdict

import torch
from torch import Tensor

from halo.optimizers.adamw_bf16 import (
    _DIVISIBILITY,
    _MAX_TENSORS_PER_LAUNCH,
    _fused_fp32_update,
    _FusedUpdate,
    _launch_fused_fp32,
    _launch_tables,
    _scaled_grad,
)
from tests.common.adamw_bf16_reference import BETAS, CASE, EPS, LR


def _truncate_to_bf16_as_fp32(tensor: Tensor) -> Tensor:
    """Mirror Triton's CPU interpreter ``fp32 -> bf16`` cast, which truncates the lower 16 mantissa bits."""
    bits = tensor.float().view(torch.int32) & (-1 << 16)
    return bits.view(torch.float32)


def _fp32_reference_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    *,
    step: int,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    grad_scale: Tensor | None,
    use_cuda_aten: bool,
) -> None:
    """Reference fp32 AdamW step: PyTorch CUDA ATen ops on CUDA, or the exact unfused fp32 ops matching Triton's
    CPU interpreter (whose ``create_fma`` computes ``a * b + c`` and whose bf16 cast truncates)."""
    beta1, beta2 = betas
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    step_size = lr / (1.0 - beta1**step)
    wd_factor = 1.0 - lr * weight_decay
    if use_cuda_aten:
        grad_fp32 = _scaled_grad(grad, grad_scale).float()
        exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
        if weight_decay != 0.0:
            p.mul_(wd_factor)
        denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(eps)
        p.addcdiv_(exp_avg, denom, value=-step_size)
        return
    grad_fp32 = grad.float()
    if grad_scale is not None:
        if grad.dtype == torch.bfloat16:
            scale = _truncate_to_bf16_as_fp32(grad_scale)
            grad_fp32 = _truncate_to_bf16_as_fp32(grad_fp32 * scale)
        else:
            scale = grad_scale.to(grad.dtype).float()
            grad_fp32 = (grad_fp32 * scale).to(grad.dtype).float()
    b1 = torch.tensor(beta1, dtype=torch.float32, device=p.device)
    b2 = torch.tensor(beta2, dtype=torch.float32, device=p.device)
    omb1 = torch.tensor(1.0 - beta1, dtype=torch.float32, device=p.device)
    omb2 = torch.tensor(1.0 - beta2, dtype=torch.float32, device=p.device)
    inv_bc2 = torch.tensor(1.0 / bc2_sqrt, dtype=torch.float32, device=p.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=p.device)
    wd_t = torch.tensor(wd_factor, dtype=torch.float32, device=p.device)
    neg_ss = torch.tensor(-step_size, dtype=torch.float32, device=p.device)
    exp_avg.copy_(omb1 * grad_fp32 + b1 * exp_avg)
    exp_avg_sq.copy_(omb2 * (grad_fp32 * grad_fp32) + b2 * exp_avg_sq)
    p.mul_(wd_t)
    denom = exp_avg_sq.sqrt() * inv_bc2 + eps_t
    p.copy_(neg_ss * (exp_avg / denom) + p)


def _fp32_case_tensors(device: str) -> list[list[Tensor]]:
    """fp32 params and states with mixed fp32/bf16 grads and shared/reversed buffers exercising negative offsets."""
    generator = torch.Generator().manual_seed(2)
    boundary = _DIVISIBILITY.value // torch.float32.itemsize
    sizes = [n for n, _, _, _ in CASE]
    room = sum(sizes) + boundary * (len(CASE) + 1)

    def packed(buf: Tensor, order: list[int], elem_boundary: int) -> list[Tensor]:
        views: list[Tensor | None] = [None] * len(CASE)
        cursor = 0
        for i in order:
            n, _, _, aligned = CASE[i]
            cursor = -(-cursor // elem_boundary) * elem_boundary + (0 if aligned else 1)
            views[i] = buf.narrow(0, cursor, n)
            cursor += n
        return views

    shared_params = packed(torch.randn(room, generator=generator).to(device), list(range(len(CASE))), boundary)
    params = [
        shared_params[i] if i % 2 == 0 else torch.randn(n, generator=generator).to(device) for i, n in enumerate(sizes)
    ]
    shared_fp32_grads = packed(
        torch.randn(room, generator=generator).to(device), list(reversed(range(len(CASE)))), boundary
    )
    grads = [
        torch.randn(n, generator=generator).bfloat16().to(device) if i == 6 else shared_fp32_grads[i]
        for i, n in enumerate(sizes)
    ]
    exp_avgs = [(torch.randn(n, generator=generator) * 1e-3).to(device) for n in sizes]
    exp_avg_sqs = [(torch.rand(n, generator=generator) * 1e-6).to(device) for n in sizes]
    return [params, grads, exp_avgs, exp_avg_sqs]


def fused_fp32_kernel_mismatches(device: str) -> list[str]:
    """Step :data:`CASE` in fp32 through :func:`_launch_fused_fp32` against the reference across plain, deferred
    ``grad_scale``, and ``skip`` (False/True with inf/nan grads) steps."""
    oracle, fused = _fp32_case_tensors(device), _fp32_case_tensors(device)
    initial = [p.clone() for p in fused[0]]
    use_cuda_aten = device.startswith("cuda")
    mismatches = []
    # Keep 0.3 on CUDA for bit-exact ATen parity; on CPU TRITON_INTERPRET, bf16 casts truncate rather than round to
    # nearest even, so use an exact power-of-two scale (0.25) that has zero bf16 rounding ambiguity.
    grad_scale_val = 0.3 if use_cuda_aten else 0.25
    schedules = (
        (None, None, False),
        (torch.tensor(grad_scale_val, device=device), torch.tensor(False, device=device), False),
        (None, torch.tensor(True, device=device), True),
        (None, None, False),
    )
    for step_offset, (grad_scale, skip, skipped) in enumerate(schedules):
        if skipped:
            saved_fused = [[t.clone() for t in role] for role in fused]
            for i, (n, _, _, _) in enumerate(CASE):
                if n:
                    fused[1][i].view(-1)[0] = float("nan") if i % 2 == 0 else float("inf")
        launches: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        for i, (n, base_step, wd, _) in enumerate(CASE):
            step = base_step + step_offset
            group = {"lr": LR, "betas": BETAS, "eps": EPS, "weight_decay": wd}
            state = {"step": step, "exp_avg": fused[2][i], "exp_avg_sq": fused[3][i]}
            p_f = fused[0][i]
            p_f.grad_dtype = None
            p_f.grad = fused[1][i]
            update = _fused_fp32_update(p_f, state, group)
            if n:
                launches[update.group_key].append(update)
            if not skipped:
                _fp32_reference_step(
                    *(role[i] for role in oracle),
                    step=step,
                    lr=LR,
                    betas=BETAS,
                    eps=EPS,
                    weight_decay=wd,
                    grad_scale=grad_scale,
                    use_cuda_aten=use_cuda_aten,
                )
        for live in launches.values():
            index, hparams, num_programs = _launch_tables(live)
            _launch_fused_fp32(
                live, index.to(device), hparams.to(device), num_programs, grad_scale, skip, _MAX_TENSORS_PER_LAUNCH
            )
        if skipped:
            for role, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq")):
                for i, (before, after) in enumerate(zip(saved_fused[role], fused[role], strict=True)):
                    if not torch.equal(before, after):
                        mismatches.append(f"skip=True wrote {name}[{i}]")
            for i, (n, _, _, _) in enumerate(CASE):
                if n:
                    fused[1][i].copy_(oracle[1][i])
            continue
        for role, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq")):
            for i, (expected, got) in enumerate(zip(oracle[role], fused[role], strict=True)):
                # CUDA matches PyTorch ATen bit-for-bit; CPU TRITON_INTERPRET truncates bf16 grad scales and
                # differs by 1 ULP on fused fma vs separate multiply-add.
                ok = (
                    torch.equal(expected, got)
                    if use_cuda_aten
                    else torch.allclose(got, expected, rtol=1e-5, atol=1e-6)
                )
                if not ok:
                    mismatches.append(
                        f"step_offset={step_offset} scale={grad_scale is not None} {name}[{i}] ({CASE[i][0]} elements)"
                    )
    unmoved = [i for i, (p0, p) in enumerate(zip(initial, fused[0], strict=True)) if p.numel() and torch.equal(p0, p)]
    if unmoved:
        mismatches.append(f"fp32 params never moved: {unmoved}")
    return mismatches
