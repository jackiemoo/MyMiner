from __future__ import annotations

import os


def _current_name(name: str, current_name: str | None = None) -> str:
    if current_name is not None:
        return current_name
    return name


def get_env(
    name: str,
    default: str | None = None,
    current_name: str | None = None,
) -> str | None:
    resolved_current = _current_name(name, current_name)
    if resolved_current in os.environ:
        return os.getenv(resolved_current)
    return default


def env_name(
    name: str,
    current_name: str | None = None,
) -> str:
    return _current_name(name, current_name)


