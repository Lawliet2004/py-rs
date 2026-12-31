"""Content-addressed disk cache layout for compiled py-rs modules."""

from __future__ import annotations

import ast
import hashlib
import os
import platform
import shutil
import stat
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pyrs.errors import PyrsBuildError

COMPILER_VERSION = "1.2.2"


def _mkdir_secure(path: Path) -> None:
    existed = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not existed and os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


@dataclass(frozen=True)
class CachePaths:
    root: Path
    target_dir: Path
    modules_dir: Path
    prebuilt_dir: Path

    def module_dir(self, cache_key: str) -> Path:
        return self.modules_dir / cache_key

    def prebuilt_module_dir(self, prebuilt_key: str) -> Path:
        return self.prebuilt_dir / prebuilt_key

    def ensure_dirs(self) -> None:
        _mkdir_secure(self.root)
        _mkdir_secure(self.target_dir)
        _mkdir_secure(self.modules_dir)
        _mkdir_secure(self.prebuilt_dir)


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
        prebuilt_dir=root / "prebuilt",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(so_path: Path) -> Path:
    """Write a companion `.sha256` integrity digest next to `so_path` atomically."""
    digest = sha256_file(so_path)
    manifest = so_path.with_suffix(so_path.suffix + ".sha256")
    tmp = manifest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(f"{digest}\n", encoding="utf-8")
    if os.name == "posix":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, manifest)
    return manifest


def verify_cache_safety(so_path: Path) -> None:
    """Refuse to load native extensions from untrusted, symlinked, or tampered cache files."""
    if so_path.is_symlink():
        raise PyrsBuildError(f"Refusing to load symlinked native module '{so_path}'")
    try:
        st = os.lstat(so_path)
    except OSError as exc:
        raise PyrsBuildError(f"Cannot inspect native module '{so_path}': {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise PyrsBuildError(f"Refusing to load non-regular file '{so_path}'")
    if os.name == "posix":
        uid = os.geteuid()
        if st.st_uid not in (uid, 0):
            raise PyrsBuildError(
                f"Refusing to load native module '{so_path}' owned by uid {st.st_uid} "
                f"(expected {uid})"
            )
        if st.st_mode & 0o002:
            raise PyrsBuildError(
                f"Refusing to load world-writable native module '{so_path}' "
                f"(mode {oct(st.st_mode & 0o777)})"
            )
        parent = so_path.parent
        try:
            pst = os.lstat(parent)
        except OSError as exc:
            raise PyrsBuildError(f"Cannot inspect cache directory '{parent}': {exc}") from exc
        if pst.st_mode & 0o002 and not (pst.st_mode & stat.S_ISVTX):
            raise PyrsBuildError(
                f"Refusing to load native module from world-writable directory '{parent}' "
                f"(mode {oct(pst.st_mode & 0o777)})"
            )
    manifest = so_path.with_suffix(so_path.suffix + ".sha256")
    if manifest.is_file():
        if manifest.is_symlink():
            raise PyrsBuildError(f"Refusing symlinked integrity manifest '{manifest}'")
        expected = manifest.read_text(encoding="utf-8").strip()
        actual = sha256_file(so_path)
        if actual != expected:
            raise PyrsBuildError(
                f"Integrity check failed for cached native module '{so_path}': "
                f"expected SHA-256 {expected}, got {actual}"
            )


def find_prebuilt_so(
    prebuilt_key: str,
    module_name: str,
    suffix: str,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Locate a prebuilt extension without invoking `rustc`, checking PYRS_PREBUILT_DIR first."""
    candidates: list[Path] = []
    env_prebuilt = os.environ.get("PYRS_PREBUILT_DIR")
    if env_prebuilt:
        base = Path(env_prebuilt).expanduser().resolve()
        candidates.append(base / prebuilt_key / f"{module_name}{suffix}")
        candidates.append(base / f"{module_name}{suffix}")
    paths = get_cache_paths(cache_dir)
    candidates.append(paths.prebuilt_module_dir(prebuilt_key) / f"{module_name}{suffix}")
    for cand in candidates:
        if cand.is_file() or cand.is_symlink():
            verify_cache_safety(cand)
            return cand
    return None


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
    modules = [
        RUNTIME_DIR / "arrays.rs",
        RUNTIME_DIR / "bytes.rs",
        RUNTIME_DIR / "json_rt.rs",
        RUNTIME_DIR / "regex_rt.rs",
    ]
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


def compute_prebuilt_key(
    module_ast: ast.Module,
    *,
    checked_overflow: bool,
    profile: str = "release",
    use_runtime_crate: bool = False,
    source_locations: bool = False,
    compat_mode: str = "strict",
    source_name: str = "",
    exports: frozenset[str] | None = None,
    nogil_arrays: bool = False,
) -> str:
    """Toolchain-independent cache key for loading prebuilt modules without `rustc`."""
    return compute_cache_key(
        module_ast,
        checked_overflow=checked_overflow,
        rustc_version="prebuilt",
        profile=profile,
        use_runtime_crate=use_runtime_crate,
        source_locations=source_locations,
        compat_mode=compat_mode,
        source_name=source_name,
        exports=exports,
        nogil_arrays=nogil_arrays,
    )


def clean_cache(cache_dir: str | Path | None = None, *, keep_target: bool = True) -> None:
    """Remove cached compiled modules (and optionally the warm Cargo target directory)."""
    paths = get_cache_paths(cache_dir)
    if paths.modules_dir.exists():
        shutil.rmtree(paths.modules_dir)
    if paths.prebuilt_dir.exists():
        shutil.rmtree(paths.prebuilt_dir)
    if not keep_target and paths.target_dir.exists():
        shutil.rmtree(paths.target_dir)
