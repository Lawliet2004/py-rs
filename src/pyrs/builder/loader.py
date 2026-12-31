"""Dynamic loader for compiled native PyO3 extension modules."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path
from types import ModuleType

from pyrs.builder.cache import verify_cache_safety
from pyrs.errors import PyrsBuildError

_LOADED_MODULES: dict[tuple[str, Path], ModuleType] = {}


def load_extension(module_name: str, so_path: Path) -> ModuleType:
    """Load a compiled `.so`/`.pyd` PyO3 extension module and cache it in memory."""
    verify_cache_safety(so_path)
    resolved = so_path.resolve()
    key = (module_name, resolved)
    cached = _LOADED_MODULES.get(key)
    if cached is not None:
        return cached

    loader = importlib.machinery.ExtensionFileLoader(module_name, str(resolved))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None or spec.loader is None:
        raise PyrsBuildError(f"Could not create module spec for '{resolved}'")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LOADED_MODULES[key] = module
    return module
