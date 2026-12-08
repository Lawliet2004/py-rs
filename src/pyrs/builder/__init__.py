"""Build driver, content-addressed cache, and native extension loader."""

from pyrs.builder.cache import CachePaths, compute_cache_key, default_cache_dir
from pyrs.builder.cargo import CompiledArtifact, compile_module_ir, get_rustc_version
from pyrs.builder.loader import load_extension

__all__ = [
    "CachePaths",
    "CompiledArtifact",
    "compile_module_ir",
    "compute_cache_key",
    "default_cache_dir",
    "get_rustc_version",
    "load_extension",
]
