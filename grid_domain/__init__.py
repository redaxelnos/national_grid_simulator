"""Thin compatibility shim delegating ``grid_domain`` exports to ``ev_grid_shared`` and local submodules."""

from __future__ import annotations

from typing import Any

from grid_domain import capex, copy, dossier, html_briefs, iso, legends, metrics, payback

_SUBMODULES = (capex, copy, dossier, html_briefs, iso, legends, metrics, payback)


def __getattr__(name: str) -> Any:
    for module in _SUBMODULES:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module 'grid_domain' has no attribute {name!r}")


def __dir__() -> list[str]:
    names = set(globals())
    for module in _SUBMODULES:
        names.update(dir(module))
    return sorted(names)
