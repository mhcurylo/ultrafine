"""Strict keyword arguments for the framework adapters."""

from __future__ import annotations

from typing import Any


def reject_unknown_kwargs(where: str, kwargs: dict[str, Any], allowed: tuple[str, ...] = ()) -> None:
    """Raise ``TypeError`` for a keyword argument ``where`` does not honour.

    An option that would be silently ignored is a caller bug; failing early surfaces it.
    """
    unknown = sorted(k for k in kwargs if k not in allowed)
    if unknown:
        raise TypeError(f"{where} does not support {', '.join(map(repr, unknown))}")
