"""Cargo invocation and native extension packaging for py-rs."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

from pyrs.builder.cache import (
    RUNTIME_DIR,
    CachePaths,
    get_cache_paths,
    verify_cache_safety,
    write_sha256_manifest,
)
from pyrs.codegen.rust import emit_module
from pyrs.errors import PyrsBuildError
from pyrs.ir import ModuleIR


@dataclass(frozen=True)
class CompiledArtifact:
    """Metadata and paths for a compiled py-rs Rust extension module."""

    module_name: str
    cache_key: str
    rust_source: str
    crate_dir: Path
    so_path: Path
    cache_hit: bool
    build_time_ms: float
    py_func: Any = None


@lru_cache(maxsize=1)
def get_rustc_version() -> str:
    """Return the active rustc version string (cached per process)."""
    try:
        proc = subprocess.run(
            ["rustc", "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PyrsBuildError(
            "Failed to run 'rustc --version'. Ensure the Rust toolchain is installed and on PATH."
        ) from exc
    return proc.stdout.strip()


def extension_suffix() -> str:
    return ".pyd" if sys.platform == "win32" else ".so"


def _cargo_cdylib_filename(crate_name: str) -> str:
    if sys.platform == "win32":
        return f"{crate_name}.dll"
    if sys.platform == "darwin":
        return f"lib{crate_name}.dylib"
    return f"lib{crate_name}.so"


def _find_runtime_crate() -> Path | None:
    rt_dir = RUNTIME_DIR / "pyrs_rt"
    return rt_dir if (rt_dir / "Cargo.toml").is_file() else None


def _render_cargo_toml(
    crate_name: str,
    *,
    uses_numpy: bool = False,
    abi3: bool = False,
    optimize_release: bool = False,
    runtime_crate_path: Path | None = None,
    uses_indexmap: bool = True,
    uses_stacker: bool = False,
) -> str:
    features = ['"extension-module"']
    if uses_indexmap:
        features.append('"indexmap"')
    if abi3:
        features.append('"abi3-py311"')
    feat_str = ", ".join(features)
    deps = [f'pyo3 = {{ version = "0.30.0", features = [{feat_str}] }}']
    if runtime_crate_path is not None:
        escaped_rt = str(runtime_crate_path).replace("\\", "/")
        deps.append(f'pyrs_rt = {{ path = "{escaped_rt}" }}')
    if uses_indexmap:
        deps += ['indexmap = "2"', 'foldhash = "0.2"']
    if uses_stacker:
        deps.append('stacker = "0.1"')
    if uses_numpy:
        deps.append('numpy = "0.30.0"')
        deps.append('ndarray = "0.17"')
    deps_block = "\n".join(deps)
    profile_block = (
        '\n[profile.release]\nlto = "thin"\ncodegen-units = 1\n' if optimize_release else ""
    )
    return (
        "[package]\n"
        f'name = "{crate_name}"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n'
        "\n"
        "[lib]\n"
        f'name = "{crate_name}"\n'
        'crate-type = ["cdylib"]\n'
        "\n"
        "[dependencies]\n"
        f"{deps_block}\n"
        f"{profile_block}"
    )


# maturin passes these flags itself; a plain `cargo build` of an extension module needs them.
_MACOS_BUILD_SCRIPT = """fn main() {
    println!("cargo::rustc-cdylib-link-arg=-undefined");
    println!("cargo::rustc-cdylib-link-arg=dynamic_lookup");
}
"""


def _write_template_lockfile(crate_dir: Path, crate_name: str) -> bool:
    template_lock = RUNTIME_DIR / "pyrs_template" / "Cargo.lock"
    if not template_lock.is_file():
        return False
    lock_text = template_lock.read_text(encoding="utf-8")
    rewritten = lock_text.replace('name = "pyrs_template"', f'name = "{crate_name}"', 1)
    (crate_dir / "Cargo.lock").write_text(rewritten, encoding="utf-8")
    return True


def _run_cargo_build(
    crate_dir: Path,
    target_dir: Path,
    *,
    release: bool,
    offline: bool,
) -> subprocess.CompletedProcess[str]:
    cmd = ["cargo", "build", "--manifest-path", str(crate_dir / "Cargo.toml")]
    if release:
        cmd.append("--release")
    if offline:
        cmd.append("--offline")

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["PYO3_PYTHON"] = sys.executable
    if "musl" in (sysconfig.get_config_var("SOABI") or ""):
        # Alpine and others: rustup's toolchain links libc statically, which modules cannot do.
        dynamic = "-Ctarget-feature=-crt-static"
        if env.get("RUSTFLAGS"):
            env["RUSTFLAGS"] += f" {dynamic}"
        else:
            cfg = "target.'cfg(target_env = \"musl\")'.rustflags"
            cmd += ["--config", f'{cfg} = ["{dynamic}"]']

    return subprocess.run(
        cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process exclusive file lock guarding cache crate builds."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        elif msvcrt is not None:  # pragma: no cover - Windows
            # LK_LOCK gives up after ten seconds, which is shorter than a build.
            while True:
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            elif msvcrt is not None:  # pragma: no cover - Windows
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def _unique_crate_name(cache_key: str) -> str:
    """Crate name for one cache entry.

    All builds share a Cargo target directory, and Cargo names its output after the crate. Two
    modules with the same name would overwrite each other's library there, so the name must be
    derived from the cache key. The importable module name comes from `#[pymodule]` instead.
    """
    return f"pyrs_{hashlib.sha256(cache_key.encode('utf-8')).hexdigest()[:20]}"


def _prune_target(target_dir: Path, profile_dir: str, crate_name: str) -> None:
    """Drop intermediates of a finished crate; only shared dependencies are worth keeping."""
    base = target_dir / profile_dir
    for pattern in (
        f"*{crate_name}*",
        f"deps/*{crate_name}*",
        f".fingerprint/{crate_name}-*",
        f"incremental/{crate_name}-*",
    ):
        for path in base.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)


# Cargo messages that mean "a dependency is missing locally", as opposed to a compile error.
_OFFLINE_FAILURES = ("--offline", "offline", "no matching package", "failed to download")


def _no_build_mode() -> bool:
    return os.environ.get("PYRS_NO_BUILD", "").strip().lower() in ("1", "true", "yes")


def compile_module_ir(
    module_ir: ModuleIR,
    *,
    cache_key: str,
    prebuilt_key: str | None = None,
    cache_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    release: bool = True,
    source_locations: bool = False,
) -> CompiledArtifact:
    """Emit Rust for `module_ir`, build with Cargo (or hit cache), and return the `.so` artifact."""
    t0 = time.perf_counter()
    paths: CachePaths = get_cache_paths(cache_dir)
    paths.ensure_dirs()

    rt_path = _find_runtime_crate()
    use_rt = rt_path is not None
    rust_source = emit_module(
        module_ir,
        use_runtime_crate=use_rt,
        source_locations=source_locations,
    )
    crate_dir = paths.module_dir(cache_key)
    cached_so = crate_dir / f"{module_ir.name}{extension_suffix()}"

    if cached_so.is_file() or cached_so.is_symlink():
        verify_cache_safety(cached_so)
        if prebuilt_key is not None:
            _publish_prebuilt(cached_so, paths, prebuilt_key)
        final_so = _maybe_copy_output(cached_so, output_dir)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CompiledArtifact(
            module_name=module_ir.name,
            cache_key=cache_key,
            rust_source=rust_source,
            crate_dir=crate_dir,
            so_path=final_so,
            cache_hit=True,
            build_time_ms=elapsed_ms,
        )

    if _no_build_mode():
        raise PyrsBuildError(
            f"PYRS_NO_BUILD=1 is set and no prebuilt artifact was found in cache for "
            f"'{module_ir.name}' (expected {cached_so})"
        )

    lock_path = paths.modules_dir / f".{cache_key}.lock"
    with _file_lock(lock_path):
        if cached_so.is_file() or cached_so.is_symlink():
            verify_cache_safety(cached_so)
            if prebuilt_key is not None:
                _publish_prebuilt(cached_so, paths, prebuilt_key)
            final_so = _maybe_copy_output(cached_so, output_dir)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CompiledArtifact(
                module_name=module_ir.name,
                cache_key=cache_key,
                rust_source=rust_source,
                crate_dir=crate_dir,
                so_path=final_so,
                cache_hit=True,
                build_time_ms=elapsed_ms,
            )

        crate_name = _unique_crate_name(cache_key)
        src_dir = crate_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            try:
                os.chmod(crate_dir, 0o700)
            except OSError:
                pass
        (crate_dir / "Cargo.toml").write_text(
            _render_cargo_toml(
                crate_name,
                uses_numpy=module_ir.uses_numpy,
                runtime_crate_path=rt_path,
            ),
            encoding="utf-8",
        )
        (src_dir / "lib.rs").write_text(rust_source, encoding="utf-8")
        if sys.platform == "darwin":
            (crate_dir / "build.rs").write_text(_MACOS_BUILD_SCRIPT, encoding="utf-8")
        has_lock = _write_template_lockfile(crate_dir, crate_name)

        proc = _run_cargo_build(crate_dir, paths.target_dir, release=release, offline=has_lock)
        if (
            proc.returncode != 0
            and has_lock
            and "could not compile" not in proc.stderr
            and any(msg in proc.stderr for msg in _OFFLINE_FAILURES)
        ):
            # Retry online in case the crate registry cache is not pre-populated.
            proc = _run_cargo_build(crate_dir, paths.target_dir, release=release, offline=False)

        if proc.returncode != 0:
            raise PyrsBuildError(
                f"Cargo build failed for module '{module_ir.name}' (crate: {crate_dir})",
                stdout=proc.stdout,
                stderr=proc.stderr,
            )

        profile_dir = "release" if release else "debug"
        built_cdylib = paths.target_dir / profile_dir / _cargo_cdylib_filename(crate_name)
        if not built_cdylib.is_file():
            raise PyrsBuildError(
                f"Expected compiled artifact '{built_cdylib}' was not produced by Cargo",
                stdout=proc.stdout,
                stderr=proc.stderr,
            )

        tmp_so = crate_dir / f".{module_ir.name}.{os.getpid()}.tmp{extension_suffix()}"
        shutil.copy2(built_cdylib, tmp_so)
        if os.name == "posix":
            try:
                os.chmod(tmp_so, 0o700)
            except OSError:
                pass
        os.replace(tmp_so, cached_so)
        write_sha256_manifest(cached_so)
        if prebuilt_key is not None:
            _publish_prebuilt(cached_so, paths, prebuilt_key)
        _prune_target(paths.target_dir, profile_dir, crate_name)

    final_so = _maybe_copy_output(cached_so, output_dir)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CompiledArtifact(
        module_name=module_ir.name,
        cache_key=cache_key,
        rust_source=rust_source,
        crate_dir=crate_dir,
        so_path=final_so,
        cache_hit=False,
        build_time_ms=elapsed_ms,
    )


def _publish_prebuilt(cached_so: Path, paths: CachePaths, prebuilt_key: str) -> None:
    """Copy `cached_so` into the toolchain-independent prebuilt directory with a SHA-256 digest."""
    dest_dir = paths.prebuilt_module_dir(prebuilt_key)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(dest_dir, 0o700)
        except OSError:
            pass
    dest = dest_dir / cached_so.name
    if dest.is_file():
        return
    tmp = dest_dir / f".{cached_so.name}.{os.getpid()}.tmp"
    shutil.copy2(cached_so, tmp)
    if os.name == "posix":
        try:
            os.chmod(tmp, 0o700)
        except OSError:
            pass
    os.replace(tmp, dest)
    write_sha256_manifest(dest)


def _maybe_copy_output(cached_so: Path, output_dir: str | Path | None) -> Path:
    if output_dir is None:
        return cached_so
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    dest = out_path / cached_so.name
    tmp = out_path / f".{cached_so.name}.{os.getpid()}.tmp"
    shutil.copy2(cached_so, tmp)
    os.replace(tmp, dest)
    return dest
