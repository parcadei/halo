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
    AdamWBF16,
    _adam_bf16_sr_kernel,
    _adam_fp32_kernel,
    _divisibility,
    _fused_fp32_update,
    _fused_update,
    _FusedUpdate,
    _launch_fused,
    _launch_fused_fp32,
    _launch_tables,
    _specialization,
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


def test_staging_pool_reuses_bounded_slots_and_syncs_pending_events(monkeypatch):
    """_LaunchStagingPool caps pinned+device allocations at _STAGING_POOL_SLOTS and synchronizes busy slots on wrap."""
    created_slots = []

    class _FakeEvent:
        def __init__(self):
            self.ready = False
            self.synced = 0

        def query(self):
            return self.ready

        def synchronize(self):
            self.synced += 1
            self.ready = True

        def record(self, stream):
            self.ready = False

    class _FakeSlot:
        def __init__(self, device, capacity):
            self.capacity = capacity
            self.pinned_index = torch.empty(adamw_bf16._INDEX_ROWS * capacity, dtype=torch.int64)
            self.pinned_hparams = torch.empty(adamw_bf16._HPARAM_ROWS * capacity, dtype=torch.float32)
            self.dev_index = torch.empty(adamw_bf16._INDEX_ROWS * capacity, dtype=torch.int64)
            self.dev_hparams = torch.empty(adamw_bf16._HPARAM_ROWS * capacity, dtype=torch.float32)
            self.event = _FakeEvent()
            self.used = False
            created_slots.append(self)

    monkeypatch.setattr(adamw_bf16, "_LaunchStagingSlot", _FakeSlot)
    pool = adamw_bf16._LaunchStagingPool(torch.device("cpu"))
    ring_size = adamw_bf16._STAGING_POOL_SLOTS
    acquired = []
    for _ in range(ring_size):
        slot = pool.acquire(16)
        slot.used = True
        acquired.append(slot)
    assert len(created_slots) == ring_size

    # Wrapping back to slot 0 while its event is still busy triggers synchronize without allocating a new slot.
    reused = pool.acquire(16)
    assert reused is acquired[0]
    assert reused.event.synced == 1
    assert len(created_slots) == ring_size


def test_adamw_bf16_sm_capped_pipeline_launch_and_env_override(monkeypatch):
    """Pipelined opt_stream launches cap grid CTAs via _pipe_max_programs while preserving uncapped fallthrough."""
    fake_dev = torch.device("cuda", 0)
    monkeypatch.delenv("HALO_ADAMW_PIPE_MAX_PROGRAMS", raising=False)
    assert adamw_bf16._pipe_max_programs(fake_dev) == 0

    monkeypatch.setenv("HALO_ADAMW_PIPE_MAX_PROGRAMS", "32")
    assert adamw_bf16._pipe_max_programs(fake_dev) == 32

    monkeypatch.setenv("HALO_ADAMW_PIPE_MAX_PROGRAMS", "0")
    assert adamw_bf16._pipe_max_programs(fake_dev) == 0

    # Verify _launch_fused_capped and _launch_fused_fp32_capped cap grid=(max_programs,) and pass total_programs.
    bf16_calls = []
    fp32_calls = []

    class _MockKernel:
        def __init__(self, log):
            self._log = log

        def __getitem__(self, grid):
            def _invoke(*args, **kwargs):
                self._log.append((grid, args, kwargs))

            return _invoke

    monkeypatch.setattr(adamw_bf16, "_use_streaming_bf16_kernel", lambda _dev: True)
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_streaming_capped_kernel", _MockKernel(bf16_calls))
    monkeypatch.setattr(adamw_bf16, "_adam_fp32_capped_kernel", _MockKernel(fp32_calls))

    p_bf = torch.randn(4096, dtype=torch.bfloat16)
    g_bf = torch.randn(4096, dtype=torch.bfloat16)
    ea_bf = torch.zeros_like(p_bf)
    easq_bf = torch.zeros_like(p_bf)
    u_bf = _FusedUpdate(p_bf, (p_bf, g_bf, ea_bf, easq_bf), _HPARAMS, 123, _divisibility((p_bf, g_bf, ea_bf, easq_bf)))
    idx_bf, hp_bf, _ = _launch_tables([u_bf])

    adamw_bf16._launch_fused_capped([u_bf], idx_bf, hp_bf, 200, 44, None, None, 256)
    assert len(bf16_calls) == 1
    assert bf16_calls[0][0] == (44,)
    assert bf16_calls[0][1][7] == 200  # total_programs passed to capped grid-stride loop

    p_f32 = torch.randn(4096, dtype=torch.float32)
    g_f32 = torch.randn(4096, dtype=torch.float32)
    ea_f32 = torch.zeros_like(p_f32)
    easq_f32 = torch.zeros_like(p_f32)
    u_f32 = _FusedUpdate(
        p_f32, (p_f32, g_f32, ea_f32, easq_f32), _HPARAMS, 0, _divisibility((p_f32, g_f32, ea_f32, easq_f32))
    )
    idx_f32, hp_f32, _ = _launch_tables([u_f32])

    adamw_bf16._launch_fused_fp32_capped([u_f32], idx_f32, hp_f32, 180, 44, None, None, 256)
    assert len(fp32_calls) == 1
    assert fp32_calls[0][0] == (44,)
    assert fp32_calls[0][1][7] == 180

    # When max_programs <= 0 or num_programs <= max_programs, fall through to the uncapped launch path.
    uncapped = []
    monkeypatch.setattr(adamw_bf16, "_launch_fused", lambda *a: uncapped.append(("bf16", a[3])))
    monkeypatch.setattr(adamw_bf16, "_launch_fused_fp32", lambda *a: uncapped.append(("fp32", a[3])))
    adamw_bf16._launch_fused_capped([u_bf], idx_bf, hp_bf, 20, 44, None, None, 256)
    adamw_bf16._launch_fused_fp32_capped([u_f32], idx_f32, hp_f32, 20, 0, None, None, 256)
    assert uncapped == [("bf16", 20), ("fp32", 20)]


def test_adamw_bf16_peak_vram_guard_in_flight_pool_and_mixed_group_packing(monkeypatch):
    """Peak-VRAM (max_memory_allocated) gates opt_stream pipelining for tight long-context steps, in_flight
    prevents consecutive staging-slot aliasing, and _StaticChunkLayout packs mixed param groups with zero allocs."""
    gib = 1024**3

    class _FourLayerMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            for _ in range(5):
                lyr = nn.Module()
                lyr.dense = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
                lyr.experts = nn.Module()
                lyr.experts.gate_up_proj = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
                self.layers.append(lyr)

    model = _FourLayerMoE()
    named = list(model.named_parameters())
    opt = AdamWBF16(
        [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}],
        lr=1e-2,
        weight_decay=0.01,
        use_triton=False,
    )
    assert opt.configure_expert_pipeline(model, min_layer_idx=1, min_step_to_pipeline=1) == 4

    def _run_step_with_vram(cur_alloc_gib: int, peak_alloc_gib: int) -> int:
        for p in model.parameters():
            p.grad = torch.ones_like(p) * 0.1
        # Simulate CUDA VRAM telemetry while keeping actual parameter tensors on CPU so the step executes cleanly.
        orig_is_cuda = torch.Tensor.is_cuda
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(adamw_bf16, "_cached_total_device_memory", lambda _d: 140 * gib)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: cur_alloc_gib * gib)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d: peak_alloc_gib * gib)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
        try:
            opt.step()
        finally:
            monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda)
        pending = len(opt._pending_pipelined)
        opt.flush_pipelined_steps(sync_host=False)
        return pending

    # 1. Tight 32K profile: post-backward cur_alloc=85 GiB looks roomy, but peak_alloc=121 GiB (free=19 GiB < 24 GiB)
    #    MUST disable pipelining completely so opt_stream never fragments VRAM.
    assert _run_step_with_vram(cur_alloc_gib=85, peak_alloc_gib=121) == 0

    # 2. Moderate headroom (peak=113 GiB -> free=27 GiB in [24, 30) GiB): pipelines only the first half (2/4 layers).
    assert _run_step_with_vram(cur_alloc_gib=85, peak_alloc_gib=113) == 2

    # 3. Ample headroom (peak=102 GiB -> free=38 GiB >= 30 GiB): pipelines all 4 layers.
    assert _run_step_with_vram(cur_alloc_gib=85, peak_alloc_gib=102) == 4

    # 4. Explicit set_model_expert_pipeline_enabled(model, False) overrides even ample VRAM; True re-enables.
    adamw_bf16.set_model_expert_pipeline_enabled(model, False)
    assert _run_step_with_vram(cur_alloc_gib=85, peak_alloc_gib=102) == 0
    adamw_bf16.set_model_expert_pipeline_enabled(model, True)
    assert _run_step_with_vram(cur_alloc_gib=85, peak_alloc_gib=102) == 4

    # 5. _LaunchStagingPool.in_flight prevents two back-to-back acquires before _finish_staging_slot from aliasing.
    class _DoneEvent:
        def __init__(self):
            self.recorded = 0

        def query(self):
            return True

        def synchronize(self):
            return None

        def record(self, _stream):
            self.recorded += 1

    class _TrackedSlot:
        def __init__(self, _dev, cap):
            self.capacity = cap
            self.event = _DoneEvent()
            self.used = False
            self.in_flight = False

    monkeypatch.setattr(adamw_bf16, "_LaunchStagingSlot", _TrackedSlot)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: None)
    pool = adamw_bf16._LaunchStagingPool(torch.device("cpu"))
    s1 = pool.acquire(16)
    s2 = pool.acquire(16)
    assert s1 is not s2
    assert s1.in_flight is True and s2.in_flight is True
    # Finishing s1 releases it for reuse while s2 remains protected in_flight.
    adamw_bf16._finish_staging_slot(s1, torch.device("cpu"))
    assert s1.in_flight is False and s1.used is True and s1.event.recorded == 1
    s3 = pool.acquire(16)
    assert s3 is s1 and s3 is not s2 and s2.in_flight is True

    # 6. _StaticChunkLayout packs mixed param-group hparams (different weight_decay) directly with zero torch.tensor().
    p0 = torch.randn(32, dtype=torch.bfloat16)
    p1 = torch.randn(32, dtype=torch.bfloat16)
    g0 = torch.randn(32, dtype=torch.bfloat16)
    g1 = torch.randn(32, dtype=torch.bfloat16)
    ea0, easq0 = torch.zeros_like(p0), torch.zeros_like(p0)
    ea1, easq1 = torch.zeros_like(p1), torch.zeros_like(p1)
    hp_decay = (0.9, 0.999, 1e-3, 0.0316, 1e-8, 0.99999, 0.1, 0.001)
    hp_nodecay = (0.9, 0.999, 1e-3, 0.0316, 1e-8, 1.0, 0.1, 0.001)
    u0 = _FusedUpdate(p0, (p0, g0, ea0, easq0), hp_decay, 11, _divisibility((p0, g0, ea0, easq0)))
    u1 = _FusedUpdate(p1, (p1, g1, ea1, easq1), hp_nodecay, 22, _divisibility((p1, g1, ea1, easq1)))
    idx0, hpt0, nprog0 = _launch_tables([u0, u1])
    layout = adamw_bf16._StaticChunkLayout([u0, u1], idx0, hpt0, nprog0)

    hp_decay_2 = (0.9, 0.999, 2e-3, 0.0447, 1e-8, 0.99998, 0.1, 0.001)
    hp_nodecay_2 = (0.9, 0.999, 2e-3, 0.0447, 1e-8, 1.0, 0.1, 0.001)
    g0_2 = torch.randn(32, dtype=torch.bfloat16)
    g1_2 = torch.randn(32, dtype=torch.bfloat16)
    u0_2 = _FusedUpdate(p0, (p0, g0_2, ea0, easq0), hp_decay_2, 33, _divisibility((p0, g0_2, ea0, easq0)))
    u1_2 = _FusedUpdate(p1, (p1, g1_2, ea1, easq1), hp_nodecay_2, 44, _divisibility((p1, g1_2, ea1, easq1)))
    exp_idx, exp_hp, exp_nprog = _launch_tables([u0_2, u1_2])

    tensor_calls = []
    orig_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: (tensor_calls.append(1), orig_tensor(*a, **kw))[1])
    refreshed = layout.try_refresh([u0_2, u1_2])
    assert refreshed is not None
    got_idx, got_hp, got_nprog, _ = refreshed
    assert tensor_calls == []
    assert got_nprog == exp_nprog
    assert torch.equal(got_idx, exp_idx)
    assert torch.equal(got_hp, exp_hp)


def test_static_launch_plan_gate_and_dynamic_row_refresh(monkeypatch):
    params = (torch.zeros(128, dtype=torch.bfloat16), torch.zeros(128, dtype=torch.bfloat16))
    moments = tuple((torch.zeros_like(p), torch.zeros_like(p)) for p in params)
    grads = torch.zeros(512, dtype=torch.bfloat16)

    def update(i, offset, seed):
        tensors = (params[i], grads[offset : offset + 128], *moments[i])
        return _FusedUpdate(params[i], tensors, _HPARAMS, seed, _divisibility(tensors))

    cache = {}
    updates = [update(0, 0, 11), update(1, 128, 12)]
    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "0")
    adamw_bf16._resolve_chunk_tables(updates, cache, ("bf16",), torch.device("cpu"))
    layout = cache[("bf16",)]
    pack_row = layout._pack_row_i64
    packed_rows = []

    def record_pack(buf, offset, *values):
        packed_rows.append(offset)
        pack_row(buf, offset, *values)

    monkeypatch.setattr(layout, "_pack_row_i64", record_pack)
    layout.try_refresh(updates)
    assert len(packed_rows) == 2

    monkeypatch.setenv("HALO_ADAMW_STABLE_LAUNCH_PLAN", "1")
    packed_rows.clear()
    shifted = [update(0, 128, 11), update(1, 256, 12)]
    assert layout.try_refresh(shifted) is not None
    assert packed_rows == []

    changed = [shifted[0], update(1, 384, 13)]
    index, hparams, programs, _ = layout.try_refresh(changed)
    ref_index, ref_hparams, ref_programs = _launch_tables(changed)
    assert len(packed_rows) == 2
    assert torch.equal(index, ref_index)
    assert torch.equal(hparams, ref_hparams)
    assert programs == ref_programs


_CAPPED_MARKER = "CAPPED_ADAMW_MISMATCHES:"
_CAPPED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers import adamw_bf16

mismatches = []
gen = torch.Generator().manual_seed(907)
per_prog = adamw_bf16._PER_PROGRAM
specs = ((per_prog + 17, 111), (1025, 222), (777, 333), (259, 444))
hp_bf = (0.9, 0.999, 2e-3, 0.5, 1e-8, 0.999, 0.1, 0.001)
hp_f32 = (0.9, 0.999, 2e-3, 2.0, 1e-8, 0.999, 0.1, 0.001)
scale = torch.tensor(0.375, dtype=torch.float32)

# 1. BF16 streaming capped (max_programs=3) vs uncapped streaming full-grid (including skip=False & skip=True).
for skip_val in (False, True):
    skip_t = torch.tensor(skip_val, dtype=torch.bool)
    u_full, u_cap = [], []
    before_cap = []
    for n, seed in specs:
        p0 = torch.randn(n, generator=gen, dtype=torch.bfloat16)
        g0 = torch.randn(n, generator=gen, dtype=torch.bfloat16) * 0.5
        ea0 = torch.randn(n, generator=gen, dtype=torch.bfloat16) * 0.1
        easq0 = torch.rand(n, generator=gen, dtype=torch.bfloat16) * 0.05
        p1, g1, ea1, easq1 = p0.clone(), g0.clone(), ea0.clone(), easq0.clone()
        before_cap.append((p1.clone(), ea1.clone(), easq1.clone()))
        div0 = adamw_bf16._divisibility((p0, g0, ea0, easq0))
        div1 = adamw_bf16._divisibility((p1, g1, ea1, easq1))
        u_full.append(adamw_bf16._FusedUpdate(p0, (p0, g0, ea0, easq0), hp_bf, seed, div0))
        u_cap.append(adamw_bf16._FusedUpdate(p1, (p1, g1, ea1, easq1), hp_bf, seed, div1))
    idx_f, hp_f, nprog_f = adamw_bf16._launch_tables(u_full)
    idx_c, hp_c, nprog_c = adamw_bf16._launch_tables(u_cap)
    assert nprog_f == nprog_c and nprog_c > 3
    table_sz = 1 << (len(u_full) - 1).bit_length()
    spec_f = adamw_bf16._specialization(u.divisible for u in u_full)
    spec_c = adamw_bf16._specialization(u.divisible for u in u_cap)
    adamw_bf16._adam_bf16_sr_streaming_kernel[(nprog_f,)](
        *u_full[0].tensors, idx_f, hp_f, len(u_full), scale, skip_t,
        HAS_GRAD_SCALE=True, HAS_SKIP=True, NO_TAIL=False,
        TABLE_SIZE=table_sz, BLOCKS_PER_PROGRAM=adamw_bf16._BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=adamw_bf16.SR_BLOCK_SIZE, **spec_f,
    )
    adamw_bf16._adam_bf16_sr_streaming_capped_kernel[(3,)](
        *u_cap[0].tensors, idx_c, hp_c, len(u_cap), nprog_c, scale, skip_t,
        HAS_GRAD_SCALE=True, HAS_SKIP=True, NO_TAIL=False,
        TABLE_SIZE=table_sz, BLOCKS_PER_PROGRAM=adamw_bf16._BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=adamw_bf16.SR_BLOCK_SIZE, **spec_c,
    )
    for i, (uf, uc, (pb, eab, easqb)) in enumerate(zip(u_full, u_cap, before_cap)):
        for role_idx, role_name in ((0, "p"), (2, "ea"), (3, "easq")):
            if not torch.equal(uf.tensors[role_idx], uc.tensors[role_idx]):
                mismatches.append(f"bf16 skip={{skip_val}} t={{i}} {{role_name}}")
        if skip_val and not (torch.equal(uc.tensors[0], pb) and torch.equal(uc.tensors[2], eab) and torch.equal(uc.tensors[3], easqb)):
            mismatches.append(f"bf16 skip=True mutated t={{i}}")

# 2. FP32 capped (max_programs=3) vs uncapped fp32 full-grid (skip=False & skip=True).
for skip_val in (False, True):
    skip_t = torch.tensor(skip_val, dtype=torch.bool)
    u_full, u_cap = [], []
    before_cap = []
    for n, _ in specs:
        p0 = torch.randn(n, generator=gen, dtype=torch.float32)
        g0 = torch.randn(n, generator=gen, dtype=torch.float32) * 0.5
        ea0 = torch.randn(n, generator=gen, dtype=torch.float32) * 0.1
        easq0 = torch.rand(n, generator=gen, dtype=torch.float32) * 0.05
        p1, g1, ea1, easq1 = p0.clone(), g0.clone(), ea0.clone(), easq0.clone()
        before_cap.append((p1.clone(), ea1.clone(), easq1.clone()))
        div0 = adamw_bf16._divisibility((p0, g0, ea0, easq0))
        div1 = adamw_bf16._divisibility((p1, g1, ea1, easq1))
        u_full.append(adamw_bf16._FusedUpdate(p0, (p0, g0, ea0, easq0), hp_f32, 0, div0))
        u_cap.append(adamw_bf16._FusedUpdate(p1, (p1, g1, ea1, easq1), hp_f32, 0, div1))
    idx_f, hp_f, nprog_f = adamw_bf16._launch_tables(u_full)
    idx_c, hp_c, nprog_c = adamw_bf16._launch_tables(u_cap)
    table_sz = 1 << (len(u_full) - 1).bit_length()
    spec_f = adamw_bf16._specialization(u.divisible for u in u_full)
    spec_c = adamw_bf16._specialization(u.divisible for u in u_cap)
    adamw_bf16._adam_fp32_kernel[(nprog_f,)](
        *u_full[0].tensors, idx_f, hp_f, len(u_full), scale, skip_t,
        HAS_GRAD_SCALE=True, HAS_SKIP=True,
        TABLE_SIZE=table_sz, BLOCKS_PER_PROGRAM=adamw_bf16._BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=adamw_bf16.SR_BLOCK_SIZE, **spec_f,
    )
    adamw_bf16._adam_fp32_capped_kernel[(3,)](
        *u_cap[0].tensors, idx_c, hp_c, len(u_cap), nprog_c, scale, skip_t,
        HAS_GRAD_SCALE=True, HAS_SKIP=True,
        TABLE_SIZE=table_sz, BLOCKS_PER_PROGRAM=adamw_bf16._BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=adamw_bf16.SR_BLOCK_SIZE, **spec_c,
    )
    for i, (uf, uc, (pb, eab, easqb)) in enumerate(zip(u_full, u_cap, before_cap)):
        for role_idx, role_name in ((0, "p"), (2, "ea"), (3, "easq")):
            if not torch.equal(uf.tensors[role_idx], uc.tensors[role_idx]):
                mismatches.append(f"fp32 skip={{skip_val}} t={{i}} {{role_name}}")
        if skip_val and not (torch.equal(uc.tensors[0], pb) and torch.equal(uc.tensors[2], eab) and torch.equal(uc.tensors[3], easqb)):
            mismatches.append(f"fp32 skip=True mutated t={{i}}")

print({_CAPPED_MARKER!r} + "|".join(mismatches))
"""


def test_adamw_bf16_capped_kernels_match_full_grid_interpreted():
    """SM-capped persistent grid-stride bf16 streaming & fp32 kernels match full-grid bit-for-bit (incl. skip)."""
    assert probe_findings(_CAPPED_PROBE, _CAPPED_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
