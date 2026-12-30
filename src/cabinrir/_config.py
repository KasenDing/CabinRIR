"""Shared validation for configuration file readers."""

from typing import Any


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for name, value in pairs:
        if not isinstance(name, str):
            raise ValueError("field names must be strings")
        if name in result:
            raise ValueError(f"duplicate field: {name}")
        result[name] = value
    return result
