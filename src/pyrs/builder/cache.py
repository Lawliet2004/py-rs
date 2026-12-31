"""Content-addressed disk cache layout for compiled py-rs modules."""

from __future__ import annotations

import ast
import hashlib
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

COMPILER_VERSION = "1.2.2"


@dataclass(frozen=True)
class CachePaths:
    root: Path
    target_dir: Path
    modules_dir: Path

    def module_dir(self, cache_key: str) -> Path:
        return self.modules_dir / cache_key

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self.modules_dir.mkdir(parents=True, exist_ok=True)


PACKAGE_DIR = Path(__file__).resolve().parents[1]

# Cargo sources shipped inside the package, so installed copies build exactly like a checkout.
RUNTIME_DIR = PACKAGE_DIR / "_runtime"


def find_repo_root() -> Path | None:
    """Locate the py-rs repository root if running from a source checkout."""
    root = PACKAGE_DIR.parents[1]
    if PACKAGE_DIR.parent.name == "src" and (root / "pyproject.toml").is_file():
        return root
    return None


def default_cache_dir() -> Path:
    """Resolve cache directory from PYRS_CACHE_DIR, local repo cache, or user cache."""
    env_dir = os.environ.get("PYRS_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    repo_root = find_repo_root()
    if repo_root is not None:
        return repo_root / ".pyrs_cache"

    return Path.home() / ".cache" / "pyrs"


def get_cache_paths(cache_dir: str | Path | None = None) -> CachePaths:
    root = Path(cache_dir).expanduser().resolve() if cache_dir is not None else default_cache_dir()
    return CachePaths(
        root=root,
        target_dir=root / "target",
        modules_dir=root / "modules",
    )


def _hash_files(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.relative_to(PACKAGE_DIR).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def _runtime_content_hash() -> str:
    """Hash runtime crate sources so edits invalidate cached compiled modules."""
    crate = RUNTIME_DIR / "pyrs_rt"
    template = RUNTIME_DIR / "pyrs_template"
    modules = [RUNTIME_DIR / "arrays.rs", RUNTIME_DIR / "bytes.rs"]
    return _hash_files(
        [crate / "Cargo.toml", *(crate / "src").rglob("*.rs"), template / "Cargo.lock", *modules]
    )


@lru_cache(maxsize=1)
def _compiler_content_hash() -> str:
    """Hash the compiler itself: a codegen fix must never be masked by an old cached binary."""
    files = [PACKAGE_DIR / "ir.py", PACKAGE_DIR / "builder" / "cargo.py"]
    for sub in ("frontend", "codegen"):
        files.extend((PACKAGE_DIR / sub).rglob("*.py"))
    return _hash_files(files)


def compute_cache_key(
    module_ast: ast.Module,
    *,
    checked_overflow: bool,
    rustc_version: str,
    profile: str = "release",
    use_runtime_crate: bool = False,
    source_locations: bool = False,
    compat_mode: str = "strict",
    source_name: str = "",
    exports: frozenset[str] | None = None,
    nogil_arrays: bool = False,
) -> str:
    """Hash normalized AST plus toolchain/ABI/runtime identity into a deterministic cache key."""
    # Line numbers and the file name end up in the binary only when locations are requested.
    normalized_ast = ast.dump(module_ast, include_attributes=source_locations)
    py_abi = sys.implementation.cache_tag or f"py{sys.version_info.major}{sys.version_info.minor}"
    rt_hash = _runtime_content_hash() if use_runtime_crate else "inline"
    payload = "\0".join(
        [
            f"compiler={COMPILER_VERSION}",
            f"compiler_hash={_compiler_content_hash()}",
            f"rustc={rustc_version}",
            f"py_abi={py_abi}",
            f"platform={sys.platform}-{platform.machine()}",
            f"profile={profile}",
            f"checked_overflow={int(checked_overflow)}",
            f"use_runtime_crate={int(use_runtime_crate)}",
            f"rt_hash={rt_hash}",
            f"source_locations={int(source_locations)}",
            f"nogil_arrays={int(nogil_arrays)}",
            f"compat_mode={compat_mode}",
            f"source_name={source_name if source_locations else ''}",
            f"exports={sorted(exports) if exports is not None else 'public'}",
            f"ast={normalized_ast}",
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def clean_cache(cache_dir: str | Path | None = None, *, keep_target: bool = True) -> None:
    """Remove cached compiled modules (and optionally the warm Cargo target directory)."""
    paths = get_cache_paths(cache_dir)
    if paths.modules_dir.exists():
        shutil.rmtree(paths.modules_dir)
    if not keep_target and paths.target_dir.exists():
        shutil.rmtree(paths.target_dir)
