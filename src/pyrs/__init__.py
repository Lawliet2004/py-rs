"""py-rs: Strict typed Python-to-Rust transpiler backed by PyO3."""

from pyrs.builder.cache import clean_cache, default_cache_dir
from pyrs.builder.cargo import CompiledArtifact
from pyrs.decorator import build_file, get_artifact, inspect_rust, rust, transpile_source
from pyrs.errors import PyrsBuildError, PyrsCompileError, PyrsError

__version__ = "0.1.0"

__all__ = [
    "CompiledArtifact",
    "PyrsBuildError",
    "PyrsCompileError",
    "PyrsError",
    "__version__",
    "build_file",
    "clean_cache",
    "default_cache_dir",
    "get_artifact",
    "inspect_rust",
    "rust",
    "transpile_source",
]
