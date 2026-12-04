"""Versioned parameter values with bounded reader leases for FSDP update overlap."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from halo.env import fsdp_parameter_lease_enabled


@dataclass
class _VersionedValue[Value]:
    version: int
    value: Value
    ready: Callable[[], None] | None
    retired: bool = False


@dataclass(frozen=True)
class ParameterLease[Key: Hashable, Value]:
    """A reader's stable view of one parameter version."""

    key: Key
    version: int
    value: Value
    deadline: int | None
    _release: Callable[[], None] | None

    def release(self) -> None:
        """Release the reader's version; the owner must retain its value until this call."""
        release = self._release
        if release is not None:
            object.__setattr__(self, "_release", None)
            release()


class ParameterLeaseBook[Key: Hashable, Value]:
    """Publish parameter versions after a step verdict and lease them until their readers finish.

    The book does not mutate parameters or perform collectives. A caller publishes only after clipping and skip
    decisions, and a reader callback can wait on the update's existing ready event. Set ``enabled=False`` to replace
    versions immediately, which is the synchronous fallback. Calls are serialized by the host scheduler thread; this
    book has no internal lock.
    """

    def __init__(self, *, enabled: bool | None = None, max_retained_versions: int = 1) -> None:
        if max_retained_versions < 1:
            raise ValueError("max_retained_versions must be positive")
        self.enabled = fsdp_parameter_lease_enabled() if enabled is None else enabled
        self.max_retained_versions = max_retained_versions
        self._generation = 0
        self._current: dict[Key, _VersionedValue[Value]] = {}
        self._retired: dict[tuple[Key, int], _VersionedValue[Value]] = {}
        self._readers: Counter[tuple[Key, int]] = Counter()

    @property
    def generation(self) -> int:
        """The last committed, non-skipped update generation."""
        return self._generation

    def register(self, key: Key, value: Value, *, ready: Callable[[], None] | None = None) -> int:
        """Register an initial value at generation zero, returning its version."""
        if key in self._current:
            raise ValueError(f"Parameter {key!r} is already registered")
        self._current[key] = _VersionedValue(0, value, ready)
        return 0

    def commit(
        self,
        updates: Mapping[Key, Value],
        *,
        skipped: bool = False,
        ready: Mapping[Key, Callable[[], None] | None] | None = None,
    ) -> int:
        """Publish one post-verdict update and return its generation.

        A skipped step leaves both the generation and every value unchanged. Updates must target registered keys and
        are published together, so readers never observe a partially committed step.
        """
        unknown = set(updates) - self._current.keys()
        if unknown:
            raise KeyError(f"Cannot update unregistered parameter(s): {sorted(map(repr, unknown))}")
        if skipped or not updates:
            return self._generation
        if self.enabled:
            retiring = {
                (key, current.version)
                for key, current in self._current.items()
                if key in updates and self._readers[(key, current.version)]
            }
            if len(self._retired) + len(retiring) > self.max_retained_versions:
                raise RuntimeError(
                    "Parameter lease retention budget is exhausted; wait for readers and use the synchronous path"
                )
        self._generation += 1
        callbacks = ready or {}
        for key, value in updates.items():
            previous = self._current[key]
            previous.retired = True
            if self.enabled and self._readers[(key, previous.version)]:
                self._retired[(key, previous.version)] = previous
            else:
                self._retired.pop((key, previous.version), None)
            self._current[key] = _VersionedValue(self._generation, value, callbacks.get(key))
        return self._generation

    @contextmanager
    def reader(
        self,
        key: Key,
        *,
        expected_version: int | None = None,
        deadline: int | None = None,
    ) -> Iterator[ParameterLease[Key, Value]]:
        """Lease the current value, waiting for its ready callback before yielding it.

        ``expected_version`` prevents a reader from accepting a stale value. ``deadline`` records the latest generation
        at which that exact version may be consumed and therefore requires ``expected_version``. The callback is
        invoked once per lease, at the same point a CUDA event wait would occur.
        """
        current = self._current[key]
        if deadline is not None and expected_version is None:
            raise ValueError("A reader deadline requires an expected parameter version")
        if deadline is not None and expected_version > deadline:
            raise ValueError("A reader's expected version is after its deadline")
        if deadline is not None and self._generation > deadline:
            raise RuntimeError(f"Reader deadline {deadline} has passed at generation {self._generation}")
        if expected_version is not None and current.version != expected_version:
            raise RuntimeError(f"Parameter {key!r} is version {current.version}, expected version {expected_version}")
        if current.ready is not None:
            current.ready()
        token = (key, current.version)
        if self.enabled:
            self._readers[token] += 1

        released = False

        def release() -> None:
            nonlocal released
            if released or not self.enabled:
                return
            released = True
            self._readers[token] -= 1
            if not self._readers[token]:
                del self._readers[token]
                if current.retired:
                    self._retired.pop(token, None)

        lease = ParameterLease(key, current.version, current.value, deadline, release)
        try:
            yield lease
        finally:
            lease.release()

    def state_dict(self) -> dict:
        """Return serializable lease metadata; active reader handles are intentionally not checkpoint state."""
        return {
            "generation": self._generation,
            "versions": {key: value.version for key, value in self._current.items()},
            "max_retained_versions": self.max_retained_versions,
        }

    def load_state_dict(self, state: Mapping) -> None:
        """Restore generation metadata while retaining the caller's live parameter values."""
        generation = state.get("generation")
        versions = state.get("versions")
        budget = state.get("max_retained_versions", self.max_retained_versions)
        if not isinstance(generation, int) or generation < 0 or not isinstance(versions, Mapping):
            raise ValueError("Invalid parameter lease state")
        if budget != self.max_retained_versions:
            raise ValueError("Parameter lease retention budget does not match the live optimizer")
        if set(versions) != set(self._current):
            raise ValueError("Parameter lease state keys do not match the live parameters")
        if any(not isinstance(version, int) or version < 0 for version in versions.values()):
            raise ValueError("Invalid parameter lease version")
        if any(version > generation for version in versions.values()):
            raise ValueError("Parameter lease version is newer than its generation")
        if self._readers:
            raise RuntimeError("Cannot restore parameter lease state while readers are active")
        self._generation = generation
        for key, version in versions.items():
            self._current[key].version = version
        self._retired.clear()

    def active_readers(self) -> int:
        """Return the number of held reader leases."""
        return sum(self._readers.values())
