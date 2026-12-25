"""The research lab of v0.3.0. Internal and frozen: the reason map and the plugin do not use it.

It is kept because recorded benchmarks were run with it. It needs the ``lab`` extra.
"""

from __future__ import annotations

from typing import Any

__all__ = ["Lab", "compute_report"]


def __getattr__(name: str) -> Any:
    # Loaded on first use, so that the sandbox, which runs untrusted code, starts without the lab's core.
    if name in __all__:
        from hypotrek.lab import core

        return getattr(core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
