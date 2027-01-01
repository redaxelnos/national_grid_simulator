"""Thin lazy compatibility shim delegating ``grid_domain`` exports without eager import cycles."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any

# Leaf modules first so lightweight imports (e.g. grid_domain.iso or grid_domain.copy)
# never trigger heavy downstream modules (dossier, html_briefs) during startup or hot-reload.
_SUBMODULE_NAMES: tuple[str, ...] = (
    "capex",
    "copy",
    "iso",
    "legends",
    "metrics",
    "payback",
    "html_briefs",
    "federal_benchmarks",
    "dossier",
)
_OPTIONAL_SUBMODULES: frozenset[str] = frozenset({"federal_benchmarks"})


def _is_fully_loaded(module: Any) -> bool:
    if not isinstance(module, ModuleType):
        return False
    spec = getattr(module, "__spec__", None)
    return not bool(getattr(spec, "_initializing", False))


def _load_submodule(sub_name: str) -> ModuleType | None:
    full_name = f"{__name__}.{sub_name}"
    existing = sys.modules.get(full_name)
    if _is_fully_loaded(existing):
        return existing
    try:
        return importlib.import_module(full_name)
    except ImportError:
        if sub_name in _OPTIONAL_SUBMODULES:
            return None
        raise


def __getattr__(name: str) -> Any:
    if name == "_SUBMODULES":
        return tuple(
            module
            for module in (_load_submodule(sub_name) for sub_name in _SUBMODULE_NAMES)
            if module is not None
        )

    if name in _SUBMODULE_NAMES:
        return _load_submodule(name)

    # Fast path: check already-finished submodules first to avoid unnecessary imports.
    checked_finished: set[str] = set()
    for sub_name in _SUBMODULE_NAMES:
        loaded = sys.modules.get(f"{__name__}.{sub_name}")
        if _is_fully_loaded(loaded):
            checked_finished.add(sub_name)
            if hasattr(loaded, name):
                return getattr(loaded, name)

    # Lazy path: load remaining (or in-flight) submodules in leaf-first order.
    for sub_name in _SUBMODULE_NAMES:
        if sub_name in checked_finished:
            continue
        module = _load_submodule(sub_name)
        if module is not None and hasattr(module, name):
            return getattr(module, name)

    raise AttributeError(f"module '{__name__}' has no attribute {name!r}")


def __dir__() -> list[str]:
    names = set(globals()) | set(_SUBMODULE_NAMES)
    for sub_name in _SUBMODULE_NAMES:
        module = _load_submodule(sub_name)
        if module is not None:
            names.update(dir(module))
    return sorted(names)
