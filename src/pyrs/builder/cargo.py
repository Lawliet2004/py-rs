"""Cargo invocation and native extension packaging for py-rs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from pyrs.builder.cache import CachePaths, find_repo_root, get_cache_paths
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


def _render_cargo_toml(crate_name: str) -> str:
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
        'pyo3 = { version = "0.29.0", features = ["extension-module"] }\n'
    )


def _write_template_lockfile(crate_dir: Path, crate_name: str) -> bool:
    repo_root = find_repo_root()
    if repo_root is None:
        return False
    template_lock = repo_root / "runtime" / "pyrs_template" / "Cargo.lock"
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

    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def compile_module_ir(
    module_ir: ModuleIR,
    *,
    cache_key: str,
    cache_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    release: bool = True,
) -> CompiledArtifact:
    """Emit Rust for `module_ir`, build with Cargo (or hit cache), and return the `.so` artifact."""
    t0 = time.perf_counter()
    paths: CachePaths = get_cache_paths(cache_dir)
    paths.ensure_dirs()

    rust_source = emit_module(module_ir)
    crate_dir = paths.module_dir(cache_key)
    cached_so = crate_dir / f"{module_ir.name}{extension_suffix()}"

    if cached_so.is_file():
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

    src_dir = crate_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(_render_cargo_toml(module_ir.name), encoding="utf-8")
    (src_dir / "lib.rs").write_text(rust_source, encoding="utf-8")
    has_lock = _write_template_lockfile(crate_dir, module_ir.name)

    proc = _run_cargo_build(crate_dir, paths.target_dir, release=release, offline=has_lock)
    if proc.returncode != 0 and has_lock:
        # Retry online in case the crate registry cache is not pre-populated.
        proc = _run_cargo_build(crate_dir, paths.target_dir, release=release, offline=False)

    if proc.returncode != 0:
        raise PyrsBuildError(
            f"Cargo build failed for module '{module_ir.name}'",
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    profile_dir = "release" if release else "debug"
    built_cdylib = paths.target_dir / profile_dir / _cargo_cdylib_filename(module_ir.name)
    if not built_cdylib.is_file():
        raise PyrsBuildError(
            f"Expected compiled artifact '{built_cdylib}' was not produced by Cargo",
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    tmp_so = crate_dir / f".{module_ir.name}.{os.getpid()}.tmp{extension_suffix()}"
    shutil.copy2(built_cdylib, tmp_so)
    os.replace(tmp_so, cached_so)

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
