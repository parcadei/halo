"""``torch.nn.functional.grouped_mm`` with a verified Hopper SM90 QuACK persistent WGMMA fast path, a backward that
materializes the broadcast (zero-stride) grads SM100+ rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), and offsets
cast to the int32 the kernel requires."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.nemotron_sonic_moe import quack_try_varlen_k, quack_try_varlen_m

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = None
    if needs_a:
        if offs is not None and grad_output.is_cuda:
            grad_a = quack_try_varlen_m(grad_output, mat_b.transpose(-2, -1), offs)
        if grad_a is None:
            grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs)
    grad_b = None
    if needs_b:
        if offs is not None and grad_output.is_cuda:
            grad_b = quack_try_varlen_k(mat_a.transpose(-2, -1), grad_output, offs, may_have_empty=True)
        if grad_b is None:
            grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        if offs is not None and mat_a.is_cuda and mat_a.ndim == 2 and mat_b.ndim == 3:
            out = quack_try_varlen_m(mat_a, mat_b, offs)
            if out is not None:
                return out
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
