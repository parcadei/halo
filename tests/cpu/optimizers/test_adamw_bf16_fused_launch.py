#!/usr/bin/env python
"""The fused AdamWBF16 launch: its host tables, and its kernel against the per-parameter one. In a fresh process,
since ``TRITON_INTERPRET`` is read at kernel definition."""

import collections
import importlib
import math
import re
import shutil
import subprocess
import tempfile
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature, native_specialize_impl

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _ADAM_MAX_REGISTERS,
    _ADAM_NUM_WARPS,
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    _MULTI_TENSOR_LAUNCH_CAPABILITIES,
    _ROLE_ROWS,
    _ROW_FIRST_PROGRAM,
    _ROW_NUMEL,
    _ROW_SEED,
    _SR_KEY,
    _STAGING_POOL_SLOTS,
    AdamWBF16,
    _adam_bf16_sr_kernel,
    _adam_fp32_kernel,
    _cached_sr_param_index,
    _divisibility,
    _finish_staging_slot,
    _fused_fp32_update,
    _fused_update,
    _FusedUpdate,
    _launch_fused,
    _launch_fused_fp32,
    _launch_tables,
    _specialization,
    _stage_launch_tables,
    _staging_pools,
    _supports_fused_fp32,
    _tensors_per_launch,
    adamw_bf16_optimizer_from_args,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE, sr_param_index, sr_seed_pair
from tests.common.adamw_bf16_reference import _per_parameter_kernel
from tests.common.repo import probe_findings

_HPARAMS = (0.9, 0.999, 1.0 / 3.0, 0.1, 1e-8, 1.0 - 1e-3, 1.0 - 0.9, 1.0 - 0.999)
_MARKER = "FUSED_ADAMW_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import fused_kernel_mismatches
findings = fused_kernel_mismatches("cpu")
if not fused_kernel_mismatches("cpu", seed_shift=1):
    findings.append("a shifted seed changed no output: the comparison is blind to the rounding noise")
print({_MARKER!r} + "|".join(findings))
"""
_LOOKUP_MARKER = "ADAMW_LOOKUP_MISMATCHES:"
_LOOKUP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import lookup_mismatches
print({_LOOKUP_MARKER!r} + "|".join(lookup_mismatches()))
"""
_FIRST_STEP_MARKER = "ADAMW_FIRST_STEP_MISMATCHES:"
_CANCELLATION_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import first_step_cancellation_mismatches
print({_FIRST_STEP_MARKER!r} + "|".join(first_step_cancellation_mismatches()))
"""
_FUSED_VS_EAGER_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import first_step_eager_mismatches
print({_FIRST_STEP_MARKER!r} + "|".join(first_step_eager_mismatches()))
"""
_FP32_MARKER = "FUSED_ADAMW_FP32_MISMATCHES:"
_FP32_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.optimizers.adamw_fp32_reference import fused_fp32_kernel_mismatches
print({_FP32_MARKER!r} + "|".join(fused_fp32_kernel_mismatches("cpu")))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
# Ampere (outside), Hopper + two Blackwell capabilities (enabled), and two newer Blackwell ones outside it.
_CAPABILITIES = ((8, 0), (9, 0), (10, 0), (10, 3), (11, 0), (12, 0))
_LAYOUT_DEF = re.compile(r"^(#\w+) = (#ttg\.\w+<.*>)$", re.M)
_TENSOR_OP = re.compile(r"^\s*(?:(%[\w.]+) = )?(\w+\.\w+)\b(.*)$")
_SSA_NAME = re.compile(r"%[\w.]+")
_ATTRIBUTES = re.compile(r"\{[^{}]*\}")
_LAYOUT_NAME = re.compile(r"#\w+")
# ``%a:2 = ``, ``%a, %b = ``, which _TENSOR_OP does not take apart.
_MULTI_RESULT = re.compile(r"^\s*%[\w.]+(?::\d+|, %)")
_GLOBAL_ACCESS = re.compile(r"^\s+(?:@%p\d+\s+)?((?:ld|st)\.global[\w.]*)", re.M)
_FLOAT_OP = re.compile(r"^\s*(?:@%p\d+\s+)?((?:fma|mul|add|sub|div|sqrt|rcp|cvt|max|min|neg|abs|mad)\.[\w.]+)\s", re.M)
_TABLE_LOADS = ("ld.global.b64", "ld.global.v2.b64", "ld.global.v4.b64", "ld.global.b32")
_SKIP_FLAG_LOAD = "ld.global.b8"
# (grad dtype, grad scale, _FusedUpdate.divisible, skip flag): what step() meets, two other partial alignments, and none.
_SPECIALIZATIONS = (
    ("bf16", False, (True, True, True, True, True), True),
    ("bf16", True, (False, True, True, True, True), False),
    ("bf16", False, (True, True, False, True, True), True),
    ("bf16", True, (False, False, False, True, True), False),
    ("bf16", True, (True, False, False, True, True), True),
    ("fp32", True, (False, True, False, True, True), False),
    ("bf16", True, (True, False, False, True, False), True),
    ("bf16", False, (True, False, True, False, False), False),
    ("bf16", True, (False, False, False, False, False), True),
)
# sm103 compiles the multi-tensor launch of sm100 under another target string, so one cell builds it there.
_COMPILED_CELLS = [
    (*specialization, target)
    for specialization in _SPECIALIZATIONS
    for target in _TARGETS
    if target.arch != 103 or specialization == _SPECIALIZATIONS[0]
]


def _update(
    p: torch.Tensor, seed: int, *, grad: torch.Tensor | None = None, hparams: tuple = _HPARAMS
) -> _FusedUpdate:
    grad = torch.zeros_like(p) if grad is None else grad
    tensors = (p, grad, torch.zeros_like(p), torch.zeros_like(p))
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture
def capability(monkeypatch):
    _tensors_per_launch.cache_clear()
    yield lambda major_minor: monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    _tensors_per_launch.cache_clear()


def _compiled_asm(
    kernel, target: GPUTarget, signature: dict, constexprs: dict, divisible: tuple[str, ...], **options
) -> dict:
    """Marked 16-divisible, as Triton's launch specialization marks a 16-byte-aligned pointer or a multiple-of-16
    integer."""
    names = kernel.arg_names
    attrs = {(names.index(name),): [["tt.divisibility", 16]] for name in divisible}
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    asm = triton.compile(source, target=target, options={"num_warps": _ADAM_NUM_WARPS, **options}).asm
    # With a GPU visible, a compile that drops the target builds for that GPU instead of raising.
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    return asm


def _store_dataflow(ttgir: str, interned: dict) -> list[int]:
    """Each store as a graph of tensor ops with layouts resolved, since FMA association can differ between
    registers. Hash-consed: same ids compute every element alike."""
    layouts = dict(_LAYOUT_DEF.findall(ttgir))
    defs, stores = {}, []
    for line in ttgir.splitlines():
        match = _TENSOR_OP.match(line)
        if not match:
            assert not (_MULTI_RESULT.match(line) and "tensor<" in line), f"unparsed tensor op: {line.strip()}"
            continue
        result, op, rest = match.groups()
        rest = rest.split(" loc(")[0]
        operands, _, types = _ATTRIBUTES.sub("", rest).partition(" : ")
        if "tensor<" not in types:
            continue
        node = (
            op,
            _SSA_NAME.sub("%", operands).strip() + "".join(_ATTRIBUTES.findall(rest)),
            _LAYOUT_NAME.sub(lambda name: layouts.get(name.group(0), name.group(0)), types),
            tuple(_SSA_NAME.findall(operands)),
        )
        if result:
            defs[result] = node
        if op == "tt.store":
            stores.append(node)

    ids: dict[str, int] = {}

    def intern(node: tuple) -> int:
        op, attributes, types, operands = node
        key = (op, attributes, types, tuple(value_id(name) for name in operands))
        return interned.setdefault(key, len(interned))

    def value_id(name: str) -> int:
        if name not in defs:
            return interned.setdefault(("scalar",), len(interned))
        if name not in ids:
            ids[name] = intern(defs[name])
        return ids[name]

    return [intern(store) for store in stores]


def _launcher_marks_divisible(arg) -> bool:
    return native_specialize_impl(BaseBackend, arg, False, True, True)[1] == "D"


def test_tables_address_every_tensor_and_count_its_programs():
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    shared = torch.zeros(2 * per_program + 5000, dtype=torch.bfloat16)
    params = [
        shared[2000:3025],
        torch.zeros(1, dtype=torch.bfloat16),
        shared[7:2106],
        shared[4500 : 4500 + per_program + 1],
        shared[4500 + per_program + 3 : 4500 + 2 * per_program + 3],
    ]
    updates = [_update(p, seed) for p, seed in zip(params, (11, 22, 33, 44, 55), strict=True)]

    index, hparams, num_programs = _launch_tables(updates)
    rows = index.tolist()

    programs = [1, 1, 1, 2, 1]
    assert [triton.cdiv(triton.cdiv(p.numel(), SR_BLOCK_SIZE), _BLOCKS_PER_PROGRAM) for p in params] == programs
    assert num_programs == sum(programs)
    assert rows[_ROW_FIRST_PROGRAM] == [sum(programs[:i]) for i in range(len(programs))]
    assert rows[_ROW_NUMEL] == [p.numel() for p in params]
    assert rows[_ROW_SEED] == [11, 22, 33, 44, 55]
    for row, role in zip(_ROLE_ROWS, range(4), strict=True):
        base = updates[0].tensors[role]
        for update, offset in zip(updates, rows[row], strict=True):
            tensor = update.tensors[role]
            assert base.data_ptr() + offset * tensor.element_size() == tensor.data_ptr()
    assert rows[_ROLE_ROWS[0]][2] < 0, "the third param sits before the base: a negative offset"
    expected = torch.tensor([[torch.tensor(h, dtype=torch.float32).item()] * len(updates) for h in _HPARAMS])
    assert hparams.dtype == torch.float32 and torch.equal(hparams, expected)


def test_tables_keep_per_tensor_scalars_and_seeds():
    """Params at different steps (a resumed run) share a launch."""
    first = _update(torch.zeros(4, dtype=torch.bfloat16), 5, hparams=(0.9, 0.999, 0.5, 0.25, 1e-8, 1.0, 0.1, 0.001))
    second = _update(torch.zeros(4, dtype=torch.bfloat16), 6, hparams=(0.8, 0.99, 0.125, 0.75, 1e-6, 0.9, 0.2, 0.01))

    index, hparams, _ = _launch_tables([first, second])

    assert index.tolist()[_ROW_SEED] == [5, 6]
    assert torch.equal(hparams[:, 0], torch.tensor(first.hparams, dtype=torch.float32))
    assert torch.equal(hparams[:, 1], torch.tensor(second.hparams, dtype=torch.float32))


@pytest.mark.parametrize(
    "grad",
    [
        torch.zeros(8, 4, dtype=torch.bfloat16).t(),  # Strided: the kernel indexes flat storage.
        torch.zeros(64, dtype=torch.bfloat16)[::2],  # Viewable as 1-D, yet not contiguous.
        torch.zeros(31, dtype=torch.bfloat16),
    ],
)
def test_tables_refuse_tensors_the_kernel_would_misread(grad):
    p = torch.zeros(4, 8, dtype=torch.bfloat16)
    good = _update(torch.zeros(3, dtype=torch.bfloat16), 1)
    with pytest.raises(ValueError, match="contiguous, element-aligned local shards"):
        _launch_tables([good, _update(p, 2, grad=grad)])


@pytest.mark.parametrize("table_size", [2, 3], ids=["smaller", "not_a_power_of_two"])
def test_launch_refuses_a_table_its_lookup_cannot_cover(table_size):
    """The lookup halves a power-of-two table to one slot, so a tensor past it would resolve to another tensor's
    slot."""
    updates = [_update(torch.zeros(4, dtype=torch.bfloat16), seed) for seed in range(3)]
    index, hparams, num_programs = _launch_tables(updates)
    with pytest.raises(ValueError, match=f"got a table of {table_size} for 3 tensors"):
        _launch_fused(updates, index, hparams, num_programs, None, None, table_size)


def test_group_key_separates_what_one_launch_cannot_mix():
    p = torch.zeros(4, dtype=torch.bfloat16)
    assert _update(p, 1).group_key == _update(torch.zeros(9, dtype=torch.bfloat16), 2).group_key
    assert _update(p, 1).group_key != _update(p, 1, grad=torch.zeros(4)).group_key
    aligned = _update(torch.zeros(32, dtype=torch.bfloat16), 1)
    assert all(aligned.divisible) and aligned.group_key != _update(p, 1).group_key
    buffer = torch.zeros(64, dtype=torch.bfloat16)
    shifted_grad = _update(torch.zeros(32, dtype=torch.bfloat16), 1, grad=buffer.narrow(0, 4, 32))
    assert shifted_grad.group_key != aligned.group_key, "one role's alignment alone keys a launch apart"


def test_divisibility_is_each_tensors_launch_specialization():
    bf16 = torch.zeros(4096, dtype=torch.bfloat16)
    fp32 = torch.zeros(4096)
    updates = [
        _update(bf16.narrow(0, 64, 1024), 1),
        _update(bf16.narrow(0, 64, 1032), 1),
        _update(bf16.narrow(0, 68, 1024), 1),
        _update(bf16.narrow(0, 64, 1024), 1, grad=bf16.narrow(0, 2049, 1024)),
        _update(bf16.narrow(0, 64, 1024), 1, grad=fp32.narrow(0, 4, 1024)),
        _update(bf16.narrow(0, 64, 1024), 1, grad=fp32.narrow(0, 2, 1024)),
        _update(bf16.narrow(0, 65, 1), 1),
    ]
    for update in updates:
        launcher = (update.tensors[0].numel(), *update.tensors)
        assert update.divisible == tuple(map(_launcher_marks_divisible, launcher)), update.divisible
    assert [update.divisible for update in updates] == [
        (True, True, True, True, True),
        (False, True, True, True, True),
        (True, False, True, True, True),
        (True, True, False, True, True),
        (True, True, True, True, True),
        (True, True, False, True, True),
        (False, False, True, True, True),
    ]
    p = torch.zeros(16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one specialization"):
        _specialization((_update(p, 1).divisible, _update(p, 1, grad=bf16.narrow(0, 1, 16)).divisible))


def test_fused_update_carries_its_param_step_scalars_and_seed():
    params = {f"w{i}": nn.Parameter(torch.zeros(32, dtype=torch.bfloat16)) for i in range(4)}
    groups = [
        {"params": [params["w0"], params["w1"]], "param_names": ["w0", "w1"], "weight_decay": 0.1},
        {
            "params": [params["w2"], params["w3"]],
            "param_names": ["w2", "w3"],
            "weight_decay": 0.0,
            "lr": 3e-3,
            "betas": (0.8, 0.95),
            "eps": 1e-6,
        },
    ]
    optimizer = AdamWBF16(groups, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    steps = {"w0": 1, "w1": 7, "w2": 2, "w3": 40}
    checked = 0
    for group in optimizer.param_groups:
        beta1, beta2 = group["betas"]
        lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
        for p, name in zip(group["params"], group["param_names"], strict=True):
            p.grad = torch.zeros_like(p)
            state = {"step": steps[name], "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
            update = _fused_update(p, name, state, group)
            step = steps[name]
            assert update.param is p
            assert [t.data_ptr() for t in update.tensors] == [
                t.data_ptr() for t in (p, p.grad, state["exp_avg"], state["exp_avg_sq"])
            ]
            assert update.hparams == (
                beta1,
                beta2,
                lr / (1.0 - beta1**step),
                math.sqrt(1.0 - beta2**step),
                eps,
                1.0 - lr * wd,
                1.0 - beta1,
                1.0 - beta2,
            ), name
            assert update.seed == sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0], name
            checked += 1
    assert checked == 4


@pytest.mark.parametrize("major_minor", _CAPABILITIES, ids=lambda c: f"sm{c[0]}{c[1]}")
def test_supported_capabilities_launch_many_tensors_at_once(capability, major_minor):
    capability(major_minor)
    expected = _MAX_TENSORS_PER_LAUNCH if major_minor in {(9, 0), (10, 0), (10, 3)} else 1
    assert _tensors_per_launch(torch.device("cuda", 0)) == expected


@pytest.mark.parametrize(
    ("parameter", "major_minor", "named_step"),
    [
        (_CudaParameter, (10, 3), f"(SR, fused Triton step, up to {_MAX_TENSORS_PER_LAUNCH} per launch)"),
        (_CudaParameter, (9, 0), f"(SR, fused Triton step, up to {_MAX_TENSORS_PER_LAUNCH} per launch)"),
        (_CudaParameter, (8, 0), "(SR, fused Triton step, up to 1 per launch)"),
        (nn.Parameter, (10, 3), "(SR, eager step)"),
    ],
    ids=["sm103", "sm90", "sm80", "off_cuda"],
)
def test_the_build_line_names_the_step_the_bf16_params_take(capability, caplog, parameter, major_minor, named_step):
    """The launch width moves step time between GPUs."""
    capability(major_minor)
    model = nn.Module()
    model.weight = parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with caplog.at_level("INFO", logger=adamw_bf16.logger.name):
        adamw_bf16_optimizer_from_args(model, args, ["weight"])
    (line,) = [record.getMessage() for record in caplog.records if "AdamWBF16 optimizer" in record.getMessage()]
    assert named_step in line, line


@pytest.mark.parametrize("major_minor", [(10, 0), (9, 0), (8, 0)], ids=["sm100", "sm90", "sm80"])
def test_step_launches_full_chunks_from_each_steps_tensors(monkeypatch, capability, major_minor):
    """Grads reallocated between steps (an FSDP2 reshard) are addressed where they now live."""
    capability(major_minor)
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, _, __, scale, ___, table_size: launches.append((updates[:], index, scale, table_size)),
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    # Two full launches of the aligned key go out mid-step and leave it empty; the odd-sized key ends partial.
    sizes = [32] * 250 + [33] * 5 + [0] + [32] * 262 + [33] * 5
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)

    for step in (1, 2):
        # Allocated while the previous grads still live, so every grad moves.
        grads = [torch.randn(n).bfloat16() for n in sizes]
        moved = [
            p.grad is None or p.grad.data_ptr() != g.data_ptr()
            for p, g in zip(params, grads, strict=True)
            if g.numel()
        ]
        assert all(moved), "a grad kept its storage, so a stale table would go unseen"
        for p, grad in zip(params, grads, strict=True):
            p.grad = grad
        versions = [p._version for p in params]
        scale = torch.tensor(0.5) if step == 2 else None
        if scale is not None:
            optimizer.defer_grad_scale(scale)
        launches.clear()
        optimizer.step()

        aligned = [id(p) for p, n in zip(params, sizes, strict=True) if n == 32]
        odd = [id(p) for p, n in zip(params, sizes, strict=True) if n == 33]
        multi = major_minor in _MULTI_TENSOR_LAUNCH_CAPABILITIES
        if multi:
            cap = _MAX_TENSORS_PER_LAUNCH
            expected = [aligned[:cap], aligned[cap : 2 * cap], odd]
        else:
            expected = [[id(p)] for p, n in zip(params, sizes, strict=True) if n]
        assert [[id(update.param) for update in updates] for updates, _, _, _ in launches] == expected, step
        width = _MAX_TENSORS_PER_LAUNCH if multi else 1
        assert {table_size for *_, table_size in launches} == {width}, "every launch searches the device's full table"
        assert all(
            launched is None if scale is None else torch.equal(launched, scale) for _, _, launched, _ in launches
        ), "every launch, the ones sent mid-step included, takes the step's deferred scale"
        assert [p._version for p in params] == [v + 1 for v in versions], "every fused param's version moves"
        for updates, index, _, _ in launches:
            rows = index.tolist()
            assert rows[_ROW_SEED] == [update.seed for update in updates]
            for row, role in zip(_ROLE_ROWS, range(4), strict=True):
                base = updates[0].tensors[role]
                for update, offset in zip(updates, rows[row], strict=True):
                    tensor = update.tensors[role]
                    assert base.data_ptr() + offset * tensor.element_size() == tensor.data_ptr()
            assert [update.tensors[1].data_ptr() for update in updates] == [
                update.param.grad.data_ptr() for update in updates
            ]


@pytest.mark.parametrize("deferred", [False, True], ids=["plain", "clip_and_guard"])
def test_a_changing_set_of_gradients_compiles_one_variant_per_specialization(monkeypatch, capability, deferred):
    """An EP rank whose local experts get no tokens holds no gradient, so the count moves per step. Run on sm_103;
    elsewhere every launch steps one tensor."""
    capability((10, 3))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    kernel = adamw_bf16._adam_bf16_sr_kernel
    bind = create_function_from_signature(kernel.signature, kernel.params, BaseBackend)
    count_arg = kernel.arg_names.index("num_tensors")
    launches: list[tuple[int, int, tuple]] = []
    step = 0

    class _Launcher:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                _, specialization, options = bind(*args, **kwargs)
                launches.append((step, args[count_arg], (tuple(specialization), tuple(sorted(options.items())))))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _Launcher())
    sizes = [32] * 300 + [33] * 5
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    # The 32-element key steps 300, 272, 257, 300 and 200 tensors, the 33-element key 5, 5, 5, 1 and 2.
    with_grads = [range(305), range(28, 305), range(43, 305), range(301), [*range(100, 300), 303, 304]]
    for step, indices in enumerate(with_grads, start=1):
        for p in params:
            p.grad = None
        for i in indices:
            params[i].grad = torch.ones_like(params[i])
        if deferred:
            optimizer.defer_grad_scale(torch.tensor(0.5))
            optimizer.skip_next_step_if(torch.tensor(False))
        optimizer.step()
        if deferred:
            optimizer.settle_step(False)

    counts = [sorted(n for at, n, _ in launches if at == s) for s in range(1, len(with_grads) + 1)]
    assert len({tuple(c) for c in counts}) == len(with_grads), f"the launches did not change between steps: {counts}"
    first = {key for at, _, key in launches if at == 1}
    later = {key for at, _, key in launches if at > 1} - first
    assert len(first) == 2 and not later, (
        f"{len(first)} variants for the step's 2 specializations, and later steps key {len(later)} more"
    )


@pytest.mark.parametrize(
    ("grad_dtype", "has_scale", "divisible", "has_skip", "target"),
    _COMPILED_CELLS,
    ids=[
        f"{g}-{'scale' if s else 'no_scale'}-{''.join(str(int(f)) for f in d)}-{'skip' if k else 'no_skip'}-sm{t.arch}"
        for g, s, d, k, t in _COMPILED_CELLS
    ],
)
def test_compiled_kernel_matches_a_lone_tensor_launch(grad_dtype, has_scale, divisible, has_skip, target):
    """The PTX schedule may place ops around the table loads and block loop; the skip flag adds its one read and
    changes nothing else."""
    scale_ptr = "*fp32" if has_scale else f"*{grad_dtype}"
    oracle_signature = {
        "p_ptr": "*bf16",
        "grad_ptr": f"*{grad_dtype}",
        **dict.fromkeys(("ea_ptr", "easq_ptr"), "*bf16"),
        **dict.fromkeys(
            ("beta1", "beta2", "step_size", "bc2_sqrt", "eps", "wd_factor", "one_minus_beta1", "one_minus_beta2"),
            "fp32",
        ),
        "n_elements": "i32",
        "seed": "i32",
        "grad_scale_ptr": scale_ptr,
        "HAS_GRAD_SCALE": "constexpr",
        "BLOCK_SIZE": "constexpr",
    }
    roles = [name for name, flag in zip(("p", "grad", "ea", "easq"), divisible[1:], strict=True) if flag]
    oracle = _compiled_asm(
        _per_parameter_kernel,
        target,
        oracle_signature,
        {"HAS_GRAD_SCALE": has_scale, "BLOCK_SIZE": SR_BLOCK_SIZE},
        (*(f"{role}_ptr" for role in roles), "grad_scale_ptr", *(("n_elements",) if divisible[0] else ())),
    )
    specialization = _specialization([divisible])
    fused_signature = {
        "p_base": "*bf16",
        "grad_base": f"*{grad_dtype}",
        **dict.fromkeys(("ea_base", "easq_base"), "*bf16"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": scale_ptr,
        "skip_ptr": "*i1",
        **dict.fromkeys(
            ("HAS_GRAD_SCALE", "HAS_SKIP", *specialization, "TABLE_SIZE", "BLOCKS_PER_PROGRAM", "BLOCK_SIZE"),
            "constexpr",
        ),
    }
    # The launcher marks each base by the launch's first tensor of that role, which shares the role's flag.
    fused = _compiled_asm(
        _adam_bf16_sr_kernel,
        target,
        fused_signature,
        {
            "HAS_GRAD_SCALE": has_scale,
            "HAS_SKIP": has_skip,
            "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH
            if divmod(target.arch, 10) in _MULTI_TENSOR_LAUNCH_CAPABILITIES
            else 1,
            "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            **specialization,
        },
        (*(f"{role}_base" for role in roles), "index_table", "hparam_table", "grad_scale_ptr"),
        maxnreg=_ADAM_MAX_REGISTERS,
    )

    def data_accesses(ptx: str) -> collections.Counter:
        return collections.Counter(
            op for op in _GLOBAL_ACCESS.findall(ptx) if op not in _TABLE_LOADS and op != _SKIP_FLAG_LOAD
        )

    def float_ops(ptx: str) -> collections.Counter:
        return collections.Counter(op for op in _FLOAT_OP.findall(ptx) if ".f32" in op or ".bf16" in op)

    expected = data_accesses(oracle["ptx"])
    vectorized = divisible[0] and any(divisible[1:])
    assert any(".v" in op for op in expected) == vectorized, f"the oracle's specialization did not hold: {expected}"
    interned: dict = {}
    assert _store_dataflow(fused["ttgir"], interned) == _store_dataflow(oracle["ttgir"], interned)
    assert data_accesses(fused["ptx"]) == expected
    assert float_ops(fused["ptx"]) == float_ops(oracle["ptx"])
    assert _GLOBAL_ACCESS.findall(fused["ptx"]).count(_SKIP_FLAG_LOAD) == int(has_skip)


def test_lookup_matches_the_block_scan_interpreted():
    assert probe_findings(_LOOKUP_PROBE, _LOOKUP_MARKER) == []


def test_fused_kernel_matches_per_parameter_kernel_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


def test_fused_first_step_lands_where_float64_adamw_does_interpreted():
    """At beta2 0.999 and 0.9999: ``p = -lr`` under a negative gradient lands on 0 after step 1."""
    assert probe_findings(_CANCELLATION_PROBE, _FIRST_STEP_MARKER) == []


def test_fused_first_step_matches_the_eager_step_interpreted():
    """At beta2 0.99999, against the eager step, which takes 1 - beta from the float64 betas."""
    assert probe_findings(_FUSED_VS_EAGER_PROBE, _FIRST_STEP_MARKER) == []


def test_fused_fp32_update_carries_reciprocal_bc2_sqrt_and_step_scalars():
    p = nn.Parameter(torch.zeros(32, dtype=torch.float32))
    p.grad = torch.zeros_like(p)
    state = {"step": 5, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
    group = {"lr": torch.tensor(2e-3), "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.1}
    update = _fused_fp32_update(p, state, group)
    lr = float(group["lr"])
    beta1, beta2 = group["betas"]
    assert update.param is p
    assert update.seed == 0
    assert update.hparams == (
        beta1,
        beta2,
        lr / (1.0 - beta1**5),
        1.0 / math.sqrt(1.0 - beta2**5),
        1e-8,
        1.0 - lr * 0.1,
        1.0 - beta1,
        1.0 - beta2,
    )


@pytest.mark.parametrize("major_minor", [(10, 0), (9, 0), (8, 0)], ids=["sm100", "sm90", "sm80"])
def test_fp32_step_launches_multi_tensor_chunks_and_bumps_versions(monkeypatch, capability, major_minor):
    """FP32 CUDA params pack into multi-tensor launches, advance ``_version`` via ``fused_params``, skip ``None``
    grads, and fall back to eager for non-contiguous grads."""
    capability(major_minor)
    bf16_launches, fp32_launches = [], []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, _, __, scale, ___, table_size: bf16_launches.append((updates[:], scale, table_size)),
    )
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused_fp32",
        lambda updates, index, _, __, scale, ___, table_size: fp32_launches.append((updates[:], scale, table_size)),
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    bf16_p = _CudaParameter(torch.ones(32, dtype=torch.bfloat16))
    fp32_sizes = [32] * 260 + [17] * 3 + [0]
    fp32_params = [_CudaParameter(torch.ones(n, dtype=torch.float32)) for n in fp32_sizes]
    no_grad_p = _CudaParameter(torch.ones(32, dtype=torch.float32))
    strided_p = _CudaParameter(torch.ones(4, 8, dtype=torch.float32))
    named = [
        ("bf16", bf16_p),
        *((f"f{i}", p) for i, p in enumerate(fp32_params)),
        ("no_grad", no_grad_p),
        ("strided", strided_p),
    ]
    optimizer = AdamWBF16(named, lr=1e-2, weight_decay=0.1)

    bf16_p.grad = torch.ones_like(bf16_p)
    for p in fp32_params:
        p.grad = torch.ones_like(p)
    no_grad_p.grad = None
    strided_p.grad = torch.ones(8, 4, dtype=torch.float32).t()
    assert not _supports_fused_fp32(
        strided_p, {"exp_avg": torch.zeros_like(strided_p), "exp_avg_sq": torch.zeros_like(strided_p)}
    )

    versions_before = [p._version for p in fp32_params]
    no_grad_version = no_grad_p._version
    strided_before = strided_p.detach().clone()
    scale = torch.tensor(0.5)
    optimizer.defer_grad_scale(scale)
    optimizer.step()

    assert len(bf16_launches) == 1
    multi = major_minor in _MULTI_TENSOR_LAUNCH_CAPABILITIES
    width = _MAX_TENSORS_PER_LAUNCH if multi else 1
    expected_fp32_launches = 3 if multi else 263  # 256 + 4 aligned + 3 odd, or 1 per non-empty tensor
    assert len(fp32_launches) == expected_fp32_launches
    assert {table_size for _, _, table_size in fp32_launches} == {width}
    assert all(launched is not None and torch.equal(launched, scale) for _, launched, _ in fp32_launches)
    assert [p._version for p in fp32_params] == [v + 1 for v in versions_before]
    assert no_grad_p._version == no_grad_version
    assert not torch.equal(strided_p.detach(), strided_before), "non-contiguous fp32 param did not take eager fallback"


def test_launch_fused_fp32_refuses_bad_table_size():
    p = torch.zeros(16, dtype=torch.float32)
    p.grad = torch.zeros_like(p)
    state = {"step": 1, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
    group = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
    updates = [_fused_fp32_update(p, state, group) for _ in range(3)]
    index, hparams, num_programs = _launch_tables(updates)
    with pytest.raises(ValueError, match="got a table of 2 for 3 tensors"):
        _launch_fused_fp32(updates, index, hparams, num_programs, None, None, 2)


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm{t.arch}")
@pytest.mark.parametrize(
    ("grad_dtype", "has_scale", "has_skip"),
    [("fp32", False, False), ("fp32", True, True), ("bf16", True, False)],
    ids=["fp32-plain", "fp32-scale-skip", "bf16-scale"],
)
def test_compiled_fp32_kernel_uses_ieee_rn_ops_with_zero_local_spills(target, grad_dtype, has_scale, has_skip):
    """The fused fp32 kernel must lower to exact IEEE ``sqrt.rn``/``div.rn``/``fma.rn``, never approximate ops, and
    compile with zero local memory spills on SM90/SM100/SM103."""
    specialization = _specialization([(True, True, True, True, True)])
    scale_ptr = "*fp32" if has_scale else f"*{grad_dtype}"
    signature = {
        "p_base": "*fp32",
        "grad_base": f"*{grad_dtype}",
        "ea_base": "*fp32",
        "easq_base": "*fp32",
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": scale_ptr,
        "skip_ptr": "*i1",
        **dict.fromkeys(
            ("HAS_GRAD_SCALE", "HAS_SKIP", *specialization, "TABLE_SIZE", "BLOCKS_PER_PROGRAM", "BLOCK_SIZE"),
            "constexpr",
        ),
    }
    asm = _compiled_asm(
        _adam_fp32_kernel,
        target,
        signature,
        {
            "HAS_GRAD_SCALE": has_scale,
            "HAS_SKIP": has_skip,
            "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH,
            "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
            **specialization,
        },
        ("p_base", "grad_base", "ea_base", "easq_base", "index_table", "hparam_table", "grad_scale_ptr"),
        enable_fp_fusion=False,
    )
    ptx = asm["ptx"]
    assert "sqrt.rn.f32" in ptx
    assert "div.rn.f32" in ptx
    assert "fma.rn.f32" in ptx
    assert "sqrt.approx" not in ptx
    assert "div.approx" not in ptx
    assert "st.local" not in ptx and "ld.local" not in ptx
    assert _GLOBAL_ACCESS.findall(ptx).count(_SKIP_FLAG_LOAD) == int(has_skip)
    _assert_zero_ptxas_spills(ptx, sm=target.arch)


def _assert_zero_ptxas_spills(ptx: str, *, sm: int) -> None:
    """Verify real physical register allocation via ``ptxas -v`` when bundled with Triton."""
    ptxas = None
    try:
        nvidia_compiler = importlib.import_module("triton.backends.nvidia.compiler")
        ptxas = nvidia_compiler.path_to_ptxas()[0]
    except Exception:
        ptxas = shutil.which("ptxas")
    if not ptxas:
        return
    target_match = re.search(r"\.target\s+(sm_\w+)", ptx)
    arch = target_match.group(1) if target_match else f"sm_{sm}"
    with tempfile.TemporaryDirectory() as tmp:
        ptx_path = Path(tmp) / "kernel.ptx"
        cubin_path = Path(tmp) / "kernel.cubin"
        ptx_path.write_text(ptx, encoding="utf-8")
        proc = subprocess.run(
            [ptxas, "-v", f"--gpu-name={arch}", str(ptx_path), "-o", str(cubin_path)],
            capture_output=True,
            text=True,
            check=True,
        )
    output = proc.stdout + proc.stderr
    match = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", output)
    if match:
        stores, loads = int(match.group(1)), int(match.group(2))
        assert stores == 0 and loads == 0, f"sm_{sm} ptxas spilled registers: {output}"


def test_fused_fp32_kernel_matches_reference_interpreted():
    assert probe_findings(_FP32_PROBE, _FP32_MARKER) == []


def test_pack_and_upload_tables_reuses_pinned_slots_and_preserves_alignment(monkeypatch):
    """Packed CUDA table staging reuses completed slots (both pinned and device buffers) BEFORE growing the pool,
    preserves 16-byte alignment across odd/even tensor counts, and synchronizes the oldest slot once saturated."""
    fake_device = torch.device("cuda", 0)
    real_empty = torch.empty
    pinned_allocs = 0
    dev_allocs = 0
    sync_calls = 0
    events: list = []

    class _FakeEvent:
        def __init__(self):
            self.done = False
            self.records = 0
            events.append(self)

        def query(self) -> bool:
            return self.done

        def record(self, _stream) -> None:
            self.done = False
            self.records += 1

        def synchronize(self) -> None:
            nonlocal sync_calls
            sync_calls += 1
            self.done = True

    def _fake_empty(*size, dtype=None, device=None, pin_memory=False, **kwargs):
        nonlocal pinned_allocs, dev_allocs
        if pin_memory:
            pinned_allocs += 1
        if device == fake_device:
            dev_allocs += 1
            device = "cpu"
        return real_empty(*size, dtype=dtype, device=device, **kwargs)

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _staging_pools.pop(fake_device, None)

    try:
        # Odd and even counts exercise both padded (7*N odd -> +8 B pad) and unpadded hparams offsets.
        for n_tensors in (1, 2, 3, 215, 256):
            updates = [_update(torch.zeros(32, dtype=torch.bfloat16), seed) for seed in range(n_tensors)]
            index, hparams, _ = _launch_tables(updates)
            for ev in events:
                ev.done = True
            dev_index, dev_hparams, slot = _stage_launch_tables(fake_device, index, hparams)
            assert slot is not None
            _finish_staging_slot(slot, fake_device)
            assert dev_index.is_contiguous() and dev_hparams.is_contiguous()
            assert dev_index.shape == (7, n_tensors) and dev_hparams.shape == (8, n_tensors)
            assert torch.equal(dev_index, index) and torch.equal(dev_hparams, hparams)
            assert (dev_hparams.data_ptr() - dev_index.data_ptr()) % 16 == 0

        # Reusing completed slots allocates only 1 pinned + 1 device buffer across all 5 sequential launches.
        assert pinned_allocs == 1
        assert dev_allocs == 1
        assert sync_calls == 0

        # Concurrent in-flight launches (done=False) grow up to _STAGING_POOL_SLOTS, then sync & reuse oldest slot.
        updates = [_update(torch.zeros(32, dtype=torch.bfloat16), 7)]
        index, hparams, _ = _launch_tables(updates)
        for _ in range(_STAGING_POOL_SLOTS - 1):
            _, _, slot = _stage_launch_tables(fake_device, index, hparams)
            _finish_staging_slot(slot, fake_device)
        assert pinned_allocs == _STAGING_POOL_SLOTS
        assert dev_allocs == _STAGING_POOL_SLOTS
        assert sync_calls == 0

        dev_index, dev_hparams, slot = _stage_launch_tables(fake_device, index, hparams)
        _finish_staging_slot(slot, fake_device)
        assert torch.equal(dev_index, index) and torch.equal(dev_hparams, hparams)
        assert pinned_allocs == _STAGING_POOL_SLOTS
        assert dev_allocs == _STAGING_POOL_SLOTS
        assert sync_calls == 1
        assert _cached_sr_param_index("model.layers.0.lora_A") == sr_param_index("model.layers.0.lora_A")
    finally:
        _staging_pools.pop(fake_device, None)


def test_step_cached_hparams_and_seeds_match_per_param_builders(monkeypatch, capability):
    """Per-group hoisted hyperparameters and step-mixed SR seeds match ``_fused_update`` / ``_fused_fp32_update``
    bit-for-bit across both uniform and mixed-step (resumed) parameter groups."""
    capability((9, 0))
    bf16_updates: list[_FusedUpdate] = []
    fp32_updates: list[_FusedUpdate] = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, *_: bf16_updates.extend(updates),
    )
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused_fp32",
        lambda updates, *_: fp32_updates.extend(updates),
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    bf16_params = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(12)]
    fp32_params = [_CudaParameter(torch.zeros(32, dtype=torch.float32)) for _ in range(6)]
    groups = [
        {
            "params": bf16_params[:6],
            "param_names": [f"b{i}" for i in range(6)],
            "weight_decay": 0.1,
            "lr": 1e-3,
        },
        {
            "params": bf16_params[6:] + fp32_params,
            "param_names": [f"b{i}" for i in range(6, 12)] + [f"f{i}" for i in range(6)],
            "weight_decay": 0.0,
            "lr": torch.tensor(3e-4),
            "betas": (0.85, 0.98),
            "eps": 1e-6,
        },
    ]
    optimizer = AdamWBF16(groups)
    for p in bf16_params + fp32_params:
        p.grad = torch.ones_like(p)
    optimizer.step()

    # Simulate resumed checkpoint with distinct per-parameter steps inside the same group.
    optimizer.state[bf16_params[1]]["step"] = 17
    optimizer.state[bf16_params[8]]["step"] = 42
    optimizer.state[fp32_params[2]]["step"] = 9
    bf16_updates.clear()
    fp32_updates.clear()
    optimizer.step()

    by_param = {u.param: u for u in bf16_updates + fp32_updates}
    assert len(by_param) == len(bf16_params) + len(fp32_params)
    for group in optimizer.param_groups:
        for p, name in zip(group["params"], group["param_names"], strict=True):
            got = by_param[p]
            ref = (
                _fused_update(p, name, optimizer.state[p], group)
                if p.dtype == torch.bfloat16
                else _fused_fp32_update(p, optimizer.state[p], group)
            )
            assert got.seed == ref.seed, name
            assert got.hparams == ref.hparams, name
            assert got.divisible == ref.divisible, name
            assert got.group_key == ref.group_key, name


def test_adamw_static_cuda_graph_capture_replay_hparams_seeds_and_invalidation(monkeypatch, capability):
    """Persistent static-pointer CUDA graph captures after 2 stable steps WITHOUT double-stepping the capture step,
    replays with updated dynamic LR ``hparams``, bit-exact ``bf16`` SR ``seeds``, ``grad_scale``, ``skip``, and
    ``_version`` bumps, invalidates cleanly on grad-pointer move / ``settle_step(True)`` / ``load_state_dict``,
    and honors ``HALO_ADAMW_CUDA_GRAPH=0``."""
    capability((9, 0))
    monkeypatch.setenv("HALO_ADAMW_CUDA_GRAPH", "1")
    monkeypatch.setattr(adamw_bf16, "_PLAIN_TENSOR_TYPES", (torch.Tensor, nn.Parameter, _CudaParameter))

    fake_cuda = torch.device("cuda", 0)
    real_to = torch.Tensor.to
    real_empty = torch.empty

    class _FakeCudaParam(_CudaParameter):
        @property
        def device(self):
            return fake_cuda

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self):
            return fake_cuda

    monkeypatch.setattr(
        adamw_bf16,
        "_PLAIN_TENSOR_TYPES",
        (torch.Tensor, nn.Parameter, _CudaParameter, _FakeCudaParam, _FakeCudaTensor),
    )

    def _to_cpu_when_fake(self, *args, **kwargs):
        if args and args[0] == fake_cuda:
            args = (torch.device("cpu"), *args[1:])
        if kwargs.get("device") == fake_cuda:
            kwargs["device"] = torch.device("cpu")
        return real_to(self, *args, **kwargs)

    def _fake_empty(*size, pin_memory=False, device=None, **kwargs):
        if device == fake_cuda:
            device = "cpu"
        return real_empty(*size, device=device, **kwargs)

    def _fake_zeros_like(t, *args, **kwargs):
        out = torch.zeros(t.shape, dtype=t.dtype)
        return out.as_subclass(_FakeCudaTensor) if isinstance(t, (_FakeCudaParam, _FakeCudaTensor)) else out

    class _FakeEvent:
        def __init__(self):
            self.recorded = 0

        def query(self) -> bool:
            return True

        def record(self, _stream) -> None:
            self.recorded += 1

        def synchronize(self) -> None:
            pass

    captured_graphs: list = []
    recorded_launches: list[
        tuple[str, list[_FusedUpdate], torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    ] = []
    in_capture = [False]
    capture_closures: list = []

    class _FakeGraph:
        def __init__(self):
            self.ops: list = []
            self.replays = 0
            captured_graphs.append(self)

        def replay(self) -> None:
            self.replays += 1
            for op in self.ops:
                op()

    class _FakeGraphCtx:
        def __init__(self, graph, stream=None):
            self._graph = graph

        def __enter__(self):
            in_capture[0] = True
            capture_closures.clear()
            return self

        def __exit__(self, *_exc):
            in_capture[0] = False
            self._graph.ops = list(capture_closures)
            capture_closures.clear()
            return False

    def _mock_launch_bf16(updates, dev_idx, dev_hp, _nprog, scale, skip, _cap):
        def _exec():
            recorded_launches.append(
                (
                    "bf16",
                    updates[:],
                    dev_idx.detach().clone(),
                    dev_hp.detach().clone(),
                    scale.detach().clone() if scale is not None else None,
                    skip.detach().clone() if skip is not None else None,
                )
            )

        if in_capture[0]:
            capture_closures.append(_exec)
        else:
            _exec()

    def _mock_launch_fp32(updates, dev_idx, dev_hp, _nprog, scale, skip, _cap):
        def _exec():
            recorded_launches.append(
                (
                    "fp32",
                    updates[:],
                    dev_idx.detach().clone(),
                    dev_hp.detach().clone(),
                    scale.detach().clone() if scale is not None else None,
                    skip.detach().clone() if skip is not None else None,
                )
            )

        if in_capture[0]:
            capture_closures.append(_exec)
        else:
            _exec()

    monkeypatch.setattr(torch.Tensor, "to", _to_cpu_when_fake)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch, "zeros_like", _fake_zeros_like)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: object())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _FakeGraphCtx)
    monkeypatch.setattr(adamw_bf16, "_launch_fused", _mock_launch_bf16)
    monkeypatch.setattr(adamw_bf16, "_launch_fused_fp32", _mock_launch_fp32)

    bf16_params = [_FakeCudaParam(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(4)]
    fp32_params = [_FakeCudaParam(torch.zeros(32, dtype=torch.float32)) for _ in range(2)]
    all_params = bf16_params + fp32_params
    names = [f"lora_{i}" for i in range(4)] + [f"norm_{i}" for i in range(2)]
    opt = AdamWBF16(
        [
            {"params": bf16_params, "param_names": names[:4], "lr": 1e-3, "weight_decay": 0.1},
            {"params": fp32_params, "param_names": names[4:], "lr": 5e-4, "weight_decay": 0.0},
        ]
    )
    # Assign stable persistent gradient tensors (as produced by a static-shape CUDA Graph backbone).
    for p in all_params:
        p.grad = torch.ones(32, dtype=p.dtype).as_subclass(_FakeCudaTensor)

    # Step 1: initializes optimizer state (eager fused launch, no signature yet).
    opt.defer_grad_scale(torch.tensor(0.75))
    opt.skip_next_step_if(torch.tensor(False))
    opt.step()
    opt.settle_step(False)
    assert opt._graph_plan is None and len(captured_graphs) == 0

    # Step 2: first stable-pointer observation (eager fused launch).
    opt.defer_grad_scale(torch.tensor(0.50))
    opt.skip_next_step_if(torch.tensor(False))
    opt.step()
    opt.settle_step(False)
    assert opt._graph_plan is None and len(captured_graphs) == 0

    # Step 3: 2nd consecutive stable step -> captures ONCE and executes Step 3 ONCE via replay (zero double-step!).
    recorded_launches.clear()
    versions_before = [p._version for p in all_params]
    opt.param_groups[0]["lr"] = 2e-3
    opt.defer_grad_scale(torch.tensor(0.25))
    opt.skip_next_step_if(torch.tensor(False))
    opt.step()
    opt.settle_step(False)
    assert opt._graph_plan is not None and len(captured_graphs) == 1
    assert captured_graphs[0].replays == 1
    assert len(recorded_launches) == 2  # 1 bf16 chunk + 1 fp32 chunk executed ONCE (not twice!)
    assert all(opt.state[p]["step"] == 3 for p in all_params)
    assert [p._version for p in all_params] == [v + 1 for v in versions_before]

    # Step 4: replay with dynamically decayed LR, new scale, and new SR seeds matching _fused_update bit-for-bit!
    recorded_launches.clear()
    opt.param_groups[0]["lr"] = 1.25e-3
    opt.param_groups[1]["lr"] = 2.5e-4
    opt.defer_grad_scale(torch.tensor(0.9))
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    assert captured_graphs[0].replays == 2
    assert all(opt.state[p]["step"] == 4 for p in all_params)
    bf16_rec = next(rec for rec in recorded_launches if rec[0] == "bf16")
    fp32_rec = next(rec for rec in recorded_launches if rec[0] == "fp32")
    assert torch.equal(bf16_rec[4], torch.tensor(0.9))
    assert bool(bf16_rec[5].item()) is True
    for i, p in enumerate(bf16_params):
        ref = _fused_update(p, names[i], opt.state[p], opt.param_groups[0])
        assert bf16_rec[2][_ROW_SEED.value, i].item() == ref.seed
        torch.testing.assert_close(
            bf16_rec[3][:, i], torch.tensor(ref.hparams, dtype=torch.float32), atol=0.0, rtol=0.0
        )
    for i, p in enumerate(fp32_params):
        ref = _fused_fp32_update(p, opt.state[p], opt.param_groups[1])
        torch.testing.assert_close(
            fp32_rec[3][:, i], torch.tensor(ref.hparams, dtype=torch.float32), atol=0.0, rtol=0.0
        )

    # settle_step(skipped=True) rolls back state dicts and invalidates the captured graph cleanly.
    opt.settle_step(True)
    assert opt._graph_plan is None
    assert all(opt.state[p]["step"] == 3 for p in all_params)

    # Re-capture after 2 stable steps, then verify grad pointer move invalidates without error.
    for _ in range(2):
        opt.defer_grad_scale(torch.tensor(1.0))
        opt.skip_next_step_if(torch.tensor(False))
        opt.step()
        opt.settle_step(False)
    assert opt._graph_plan is not None and len(captured_graphs) == 2

    # Move grad pointer -> invalidates cleanly and steps eager.
    moved_grad = torch.ones(32, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    assert moved_grad.data_ptr() != bf16_params[0].grad.data_ptr()
    bf16_params[0].grad = moved_grad
    opt.defer_grad_scale(torch.tensor(1.0))
    opt.skip_next_step_if(torch.tensor(False))
    opt.step()
    opt.settle_step(False)
    assert opt._graph_plan is None

    # HALO_ADAMW_CUDA_GRAPH=0 disables capture completely.
    monkeypatch.setenv("HALO_ADAMW_CUDA_GRAPH", "0")
    assert adamw_bf16.adamw_cuda_graph_enabled() is False
    opt_off = AdamWBF16([(names[0], bf16_params[0])], lr=1e-3)
    for _ in range(4):
        opt_off.step()
    assert opt_off._graph_plan is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
