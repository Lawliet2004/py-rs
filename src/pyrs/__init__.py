"""py-rs: Strict typed Python-to-Rust transpiler backed by PyO3."""

from pyrs.builder.cache import clean_cache, default_cache_dir
from pyrs.builder.cargo import CompiledArtifact
from pyrs.decorator import build_file, get_artifact, inspect_rust, rust, transpile_source
from pyrs.errors import PyrsBuildError, PyrsCompileError, PyrsError

__version__ = "1.2.1"

from pyrs.builder.packaging import build_wheel, eject_crate
from pyrs.hybrid import AccelerationReport, accelerate, analyze_file
from pyrs.stubs import emit_stub
from pyrs.types import Array1, Array2

__all__ = [
    "AccelerationReport",
    "Array1",
    "Array2",
    "accelerate",
    "analyze_file",
    "build_wheel",
    "eject_crate",
    "emit_stub",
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
