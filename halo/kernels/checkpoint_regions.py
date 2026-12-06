"""Thread-local activation checkpoint regions used by fused kernels."""

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from halo.models.tape_sac import TapeSACRegion

_regions = threading.local()


def active_tape_sac_region() -> "TapeSACRegion | None":
    """Return the innermost active region on this thread, if any."""
    stack = getattr(_regions, "stack", None)
    return stack[-1] if stack else None


def push_tape_sac_region(region: "TapeSACRegion") -> None:
    stack = getattr(_regions, "stack", None)
    if stack is None:
        stack = _regions.stack = []
    stack.append(region)


def pop_tape_sac_region(region: "TapeSACRegion") -> None:
    stack = getattr(_regions, "stack", None)
    if stack and stack[-1] is region:
        stack.pop()
