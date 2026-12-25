"""Content-addressed disk cache layout for compiled py-rs modules."""

from __future__ import annotations

import ast
import hashlib
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

COMPILER_VERSION = "1.1.0"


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


def find_repo_root() -> Path | None:
    """Locate the py-rs repository root if running from a source checkout."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "runtime" / "pyrs_template" / "Cargo.toml").is_file():
            return parent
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


def compute_cache_key(
    module_ast: ast.Module,
    *,
    checked_overflow: bool,
    rustc_version: str,
    profile: str = "release",
) -> str:
    """Hash normalized AST plus toolchain/ABI identity into a deterministic cache key."""
    normalized_ast = ast.dump(module_ast, include_attributes=False)
    py_abi = sys.implementation.cache_tag or f"py{sys.version_info.major}{sys.version_info.minor}"
    payload = "\0".join(
        [
            f"compiler={COMPILER_VERSION}",
            f"rustc={rustc_version}",
            f"py_abi={py_abi}",
            f"platform={sys.platform}-{platform.machine()}",
            f"profile={profile}",
            f"checked_overflow={int(checked_overflow)}",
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
