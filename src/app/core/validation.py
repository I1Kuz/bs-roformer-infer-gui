from __future__ import annotations

import math
from collections.abc import Mapping
from typing import cast


class ContractValidationError(ValueError):
    """Raised when a contract schema, identifier, or parameter violates validation rules."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code: str = code
        self.message: str = message


def require_dict(val: object, context: str) -> dict[str, object]:
    if not isinstance(val, Mapping):
        raise ContractValidationError("INVALID_TYPE", f"{context} must be an object/mapping")
    raw = cast(Mapping[object, object], val)
    out: dict[str, object] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            raise ContractValidationError("INVALID_TYPE", f"{context} keys must be strings")
        out[k] = v
    return out


def reject_unknown_keys(data: Mapping[str, object], allowed: frozenset[str], context: str) -> None:
    unknown = set(data.keys()) - allowed
    if unknown:
        cols = ", ".join(sorted(unknown))
        raise ContractValidationError("UNKNOWN_FIELD", f"Unknown field(s) in {context}: {cols}")


def require_str(val: object, context: str, *, non_empty: bool = True) -> str:
    if not isinstance(val, str):
        raise ContractValidationError("INVALID_TYPE", f"{context} must be a string")
    if non_empty and not val.strip():
        raise ContractValidationError("INVALID_VALUE", f"{context} must not be empty")
    return val


def require_int(val: object, context: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ContractValidationError("INVALID_TYPE", f"{context} must be an integer")
    return val


def require_float(val: object, context: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ContractValidationError("INVALID_TYPE", f"{context} must be a number")
    fval = float(val)
    if not math.isfinite(fval):
        raise ContractValidationError("INVALID_VALUE", f"{context} must be finite")
    return fval


def require_bool(val: object, context: str) -> bool:
    if not isinstance(val, bool):
        raise ContractValidationError("INVALID_TYPE", f"{context} must be a boolean")
    return val
