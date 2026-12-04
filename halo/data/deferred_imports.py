"""On-demand exports for dependencies that local text data paths do not use."""

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any

from halo.env import env_flag


def defer_data_exports(namespace: dict[str, Any], exports: Mapping[str, str | None]) -> Callable[[str], Any]:
    """Resolve named exports on first access, keeping their original objects and patch points."""

    def resolve(name: str) -> Any:
        if name not in exports:
            raise AttributeError(f"module {namespace['__name__']!r} has no attribute {name!r}")
        module = exports[name]
        if module is None:
            try:
                value = import_module(name)
            except ImportError:
                value = None
        else:
            value = getattr(import_module(module), name)
        namespace[name] = value
        return value

    if not env_flag("HALO_TEXT_LAZY_IMPORTS", default=True):
        for name in exports:
            resolve(name)
    return resolve
