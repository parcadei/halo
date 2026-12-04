"""CPU contracts for versioned parameter reader leases."""

import copy
from contextlib import ExitStack

import pytest
import torch
import torch.nn as nn

from halo.optimizers.fsdp_parameter_lease import ParameterLeaseBook


def _book() -> ParameterLeaseBook[str, int]:
    book = ParameterLeaseBook(enabled=True)
    book.register("weight", 0)
    book.register("bias", 1)
    return book


def test_accumulation_publishes_once_after_the_window() -> None:
    book = _book()
    for microstep in range(3):
        assert book.generation == 0
        assert book._current["weight"].value == 0
        if microstep == 2:
            assert book.commit({"weight": 3, "bias": 4}) == 1
    with book.reader("weight", expected_version=1, deadline=1) as lease:
        assert (lease.version, lease.value) == (1, 3)


def test_skip_step_keeps_values_and_generation() -> None:
    book = _book()
    assert book.commit({"weight": 9}, skipped=True) == 0
    assert book.generation == 0
    with book.reader("weight", expected_version=0, deadline=0) as lease:
        assert (lease.version, lease.value) == (0, 0)


def test_reader_retains_old_version_until_release() -> None:
    book = _book()
    with book.reader("weight", expected_version=0, deadline=0) as old:
        assert book.commit({"weight": 2}) == 1
        assert old.value == 0 and old.version == 0
        assert book.active_readers() == 1
        with book.reader("weight", expected_version=1, deadline=1) as current:
            assert (current.version, current.value) == (1, 2)
    assert book.active_readers() == 0
    assert book._retired == {}


def test_reader_deadline_requires_an_exact_version() -> None:
    book = _book()
    book.commit({"weight": 2})
    with pytest.raises(ValueError, match="requires an expected"):
        with book.reader("weight", deadline=1):
            pass
    with pytest.raises(RuntimeError, match="expected version 0"):
        with book.reader("weight", expected_version=0, deadline=1):
            pass


def test_reader_deadline_is_checked_against_other_group_commits() -> None:
    book = _book()
    book.commit({"bias": 2})
    with pytest.raises(RuntimeError, match="deadline 0 has passed"):
        with book.reader("weight", expected_version=0, deadline=0):
            pass


def test_retention_budget_fails_closed() -> None:
    book = _book()
    with book.reader("weight", expected_version=0) as _lease:
        book.commit({"weight": 2})
        with book.reader("weight", expected_version=1):
            with pytest.raises(RuntimeError, match="retention budget"):
                book.commit({"weight": 3})
        assert book.generation == 1
    assert book.commit({"weight": 3}) == 2


def test_ready_callback_runs_before_each_enabled_reader() -> None:
    seen: list[str] = []
    book = ParameterLeaseBook(enabled=True)
    book.register("weight", 0, ready=lambda: seen.append("ready"))
    with book.reader("weight", expected_version=0):
        assert seen == ["ready"]


def test_disabled_fallback_still_waits_for_ready_callback() -> None:
    seen: list[str] = []
    book = ParameterLeaseBook(enabled=False)
    book.register("weight", 0, ready=lambda: seen.append("ready"))
    with book.reader("weight", expected_version=0):
        assert seen == ["ready"]


def test_state_dict_ignores_transient_readers_and_round_trips() -> None:
    book = _book()
    book.commit({"weight": 7, "bias": 8})
    with book.reader("weight", expected_version=1):
        state = book.state_dict()
        assert state == {
            "generation": 1,
            "versions": {"weight": 1, "bias": 1},
            "max_retained_versions": 1,
        }
    restored = _book()
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    with restored.reader("weight", expected_version=1, deadline=1) as lease:
        assert (lease.version, lease.value) == (1, 0)


def test_state_restore_rejects_active_readers_and_mismatched_keys() -> None:
    book = _book()
    with book.reader("weight", expected_version=0):
        with pytest.raises(RuntimeError, match="readers are active"):
            book.load_state_dict(book.state_dict())
    with pytest.raises(ValueError, match="keys do not match"):
        book.load_state_dict({"generation": 0, "versions": {"other": 0}})


def _model_and_optimizer(state: dict[str, torch.Tensor] | None = None):
    model = nn.Sequential(
        nn.Linear(4, 4, bias=True, dtype=torch.bfloat16),
        nn.Linear(4, 2, bias=False, dtype=torch.bfloat16),
    )
    if state is not None:
        model.load_state_dict(state)
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [{"params": [param for _name, param in named], "param_names": [name for name, _param in named]}], lr=1e-2
    )
    return model, optimizer


def _book_for(model: nn.Module) -> ParameterLeaseBook[str, torch.Tensor]:
    book = ParameterLeaseBook(enabled=True)
    for name, param in model.named_parameters():
        book.register(name, param.detach().clone())
    return book


def _optimizer_state_equal(left: dict, right: dict) -> None:
    assert left["param_groups"] == right["param_groups"]
    assert left["state"].keys() == right["state"].keys()
    for key in left["state"]:
        assert left["state"][key].keys() == right["state"][key].keys()
        for field, value in left["state"][key].items():
            other = right["state"][key][field]
            if isinstance(value, torch.Tensor):
                assert torch.equal(
                    value.detach().reshape(-1).view(torch.uint8), other.detach().reshape(-1).view(torch.uint8)
                ), (key, field)
            else:
                assert value == other, (key, field)


def _window(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    book: ParameterLeaseBook[str, torch.Tensor] | None,
    *,
    skip: bool,
) -> None:
    optimizer.zero_grad()
    x = torch.tensor([[1, -2, 3, -4], [2, 1, -1, 2]], dtype=torch.bfloat16)
    target = torch.tensor([[1, -1], [0, 2]], dtype=torch.bfloat16)
    for microstep in range(2):
        with ExitStack() as stack:
            if book is not None:
                expected = book.generation
                for name, param in model.named_parameters():
                    lease = stack.enter_context(book.reader(name, expected_version=expected, deadline=expected))
                    assert torch.equal(
                        lease.value.detach().reshape(-1).view(torch.uint8),
                        param.detach().reshape(-1).view(torch.uint8),
                    )
            prediction = model(x + microstep).float()
            (prediction.sub(target).square().mean()).backward()
    if skip:
        next(model.parameters()).grad.fill_(float("inf"))
    nonfinite = any(not torch.isfinite(param.grad).all() for param in model.parameters())
    assert nonfinite is skip
    if not nonfinite:
        optimizer.step()
    if book is not None and not nonfinite:
        book.commit({name: param.detach().clone() for name, param in model.named_parameters()})
    elif book is not None:
        assert book.commit({}, skipped=True) == book.generation


def _model_state_equal(left: nn.Module, right: nn.Module) -> None:
    assert left.state_dict().keys() == right.state_dict().keys()
    for key, value in left.state_dict().items():
        assert torch.equal(
            value.detach().reshape(-1).view(torch.uint8),
            right.state_dict()[key].detach().reshape(-1).view(torch.uint8),
        ), key


def test_bf16_accumulation_skip_and_resume_match_with_versioned_leases() -> None:
    """Two backward passes, a nonfinite skipped step, and a reload keep all raw tensors and counters identical."""
    torch.manual_seed(19)
    reference, reference_optimizer = _model_and_optimizer()
    initial = copy.deepcopy(reference.state_dict())
    leased, leased_optimizer = _model_and_optimizer(initial)
    book = _book_for(leased)

    for skip in (False, True, False):
        _window(reference, reference_optimizer, None, skip=skip)
        _window(leased, leased_optimizer, book, skip=skip)
    _model_state_equal(reference, leased)
    _optimizer_state_equal(reference_optimizer.state_dict(), leased_optimizer.state_dict())
    assert book.generation == 2
    for name in book.state_dict()["versions"]:
        with book.reader(name, expected_version=2, deadline=2) as lease:
            assert torch.equal(
                lease.value.detach().reshape(-1).view(torch.uint8),
                dict(leased.named_parameters())[name].detach().reshape(-1).view(torch.uint8),
            )

    resumed, resumed_optimizer = _model_and_optimizer(initial)
    resumed_book = _book_for(resumed)
    _window(resumed, resumed_optimizer, resumed_book, skip=False)
    saved_model = copy.deepcopy(resumed.state_dict())
    saved_optimizer = copy.deepcopy(resumed_optimizer.state_dict())
    saved_book = copy.deepcopy(resumed_book.state_dict())
    resumed_fresh, resumed_optimizer_fresh = _model_and_optimizer(saved_model)
    resumed_optimizer_fresh.load_state_dict(saved_optimizer)
    resumed_book_fresh = _book_for(resumed_fresh)
    resumed_book_fresh.load_state_dict(saved_book)
    for skip in (True, False):
        _window(resumed_fresh, resumed_optimizer_fresh, resumed_book_fresh, skip=skip)
    _model_state_equal(leased, resumed_fresh)
    _optimizer_state_equal(leased_optimizer.state_dict(), resumed_optimizer_fresh.state_dict())
    assert resumed_book_fresh.state_dict() == book.state_dict()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
