"""Adapter registry: the `adapter:` key of a recipe names one of these."""

from __future__ import annotations

from typing import Any

from pitstop.adapters.nnunet import NnUNetAdapter

# name in configs/models/*.yaml -> adapter class; adding a framework means adding one line here
ADAPTERS: dict[str, type] = {
    "nnunet": NnUNetAdapter,
}


def get_adapter(name: str, **settings: Any) -> Any:
    """A new adapter for the framework called name; settings go to its constructor
    (environment settings such as device, never the model)."""
    try:
        adapter_class = ADAPTERS[name]
    except KeyError:
        raise ValueError(f"unknown adapter {name!r}; available: {sorted(ADAPTERS)}") from None
    return adapter_class(**settings)
