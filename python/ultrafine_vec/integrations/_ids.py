"""String ids of the framework adapters on top of the store's 128-bit record ids."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

from .._native import record_id_from_name
from ..types import RecordId, SearchHit, StoredRecord

ID_KEY = "__ultrafine_id__"
"""Payload key holding the caller's id when it is not the exact text of its record id."""

_MAX_DECIMAL_DIGITS = 20  # len(str(2**64 - 1))


def _parse(text: str) -> RecordId | None:
    """The record id whose ``str()`` is exactly `text`, if there is one."""
    if text.isascii() and text.isdigit() and len(text) <= _MAX_DECIMAL_DIGITS:
        number = int(text)
        return number if number < 2**64 and str(number) == text else None
    try:
        parsed = uuid.UUID(text)
    except ValueError:
        return None
    # A UUID below 2**64 is stored as a number, whose text differs.
    return parsed if parsed.int >= 2**64 and str(parsed) == text else None


def to_record_id(text: str) -> RecordId:
    """The record id of a caller's id: itself if `text` is one, else ``record_id_from_name``."""
    exact = _parse(text)
    return record_id_from_name(text) if exact is None else exact


def tag_payload(payload: Mapping[str, Any], text: str) -> dict[str, Any]:
    """A copy of `payload` from which `caller_id` recovers `text`.

    Raises ``ValueError`` if `payload` uses the reserved key.
    """
    if ID_KEY in payload:
        raise ValueError(f"{ID_KEY!r} is a reserved metadata key")
    out = dict(payload)
    if _parse(text) is None:
        out[ID_KEY] = text
    return out


def split_record(
    rec: StoredRecord | SearchHit,
) -> tuple[str, dict[str, Any]]:
    """The caller's id of `rec` and its payload without the reserved key."""
    payload: dict[str, Any] = dict(rec["payload"] or {})
    return str(payload.pop(ID_KEY, rec["id"])), payload
