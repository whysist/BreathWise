"""Tiny helpers shared by the data and rules modules."""
from __future__ import annotations

import math
from datetime import datetime
from typing import TypeGuard


def parse_time(value: object) -> datetime | None:
    """Parse an ISO-8601 string, or return None for anything else."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def is_number(value: object) -> TypeGuard[int | float]:
    """True for a finite int/float. Booleans are not numbers here."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
