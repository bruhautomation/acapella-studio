"""Short, human-readable, collision-resistant identifiers."""
from __future__ import annotations

import secrets

_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"  # no look-alikes


def new_id(prefix: str = "") -> str:
    body = "".join(secrets.choice(_ALPHABET) for _ in range(10))
    return f"{prefix}_{body}" if prefix else body
