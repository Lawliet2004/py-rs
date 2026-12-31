"""Standalone maturin crate ejection (`pyrs eject`) and abi3 wheel building (`pyrs wheel`)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pyrs.builder.cache import get_cache_paths
from pyrs.builder.cargo import _render_cargo_toml, _write_template_lockfile
from pyrs.codegen.rust import emit_module
from pyrs.errors import PyrsBuildError
from pyrs.ir import ModuleIR
from pyrs.stubs import emit_stub


def _render_maturin_pyproject(module_name: str, *, uses_numpy: bool) -> str:
    deps = 'dependencies = ["numpy>=1.26"]\n' if uses_numpy else "dependencies = []\n"
    return (
        "[build-system]\n"
        'requires = ["maturin>=1.7,<2.0"]\n'
        'build-backend = "maturin"\n'
        "\n"
        "[project]\n"
        f'name = "{module_name}"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.11"\n'
        f"{deps}"
        "\n"
        "[tool.maturin]\n"
        f'module-name = "{module_name}.{module_name}"\n'
        'python-source = "python"\n'
    )


def eject_crate(
    module_ir: ModuleIR,
    output_dir: str | Path,
    *,
    abi3: bool = True,
) -> Path:
    """Write a complete, standalone maturin/PyO3 crate + `.pyi` stub to `output_dir`."""
    out = Path(output_dir).expanduser().resolve()
    src_dir = out / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    rust_src = emit_module(module_ir)
    stub_src = emit_stub(module_ir)

    (out / "Cargo.toml").write_text(
        _render_cargo_toml(
            module_ir.name,
            uses_numpy=module_ir.uses_numpy,
            abi3=abi3,
            optimize_release=True,
            uses_indexmap="indexmap::" in rust_src,
            uses_stacker="stacker::" in rust_src,
        ),
        encoding="utf-8",
    )
    (out / "pyproject.toml").write_text(
        _render_maturin_pyproject(module_ir.name, uses_numpy=module_ir.uses_numpy),
        encoding="utf-8",
    )
    (src_dir / "lib.rs").write_text(rust_src, encoding="utf-8")
    (out / f"{module_ir.name}.pyi").write_text(stub_src, encoding="utf-8")
    pkg_dir = out / "python" / module_ir.name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text(
        f"from .{module_ir.name} import *  # noqa: F403\n",
        encoding="utf-8",
    )
    (pkg_dir / "__init__.pyi").write_text(stub_src, encoding="utf-8")
    (pkg_dir / "py.typed").write_text("", encoding="utf-8")
    _write_template_lockfile(out, module_ir.name)
    return out


def build_wheel(
    module_ir: ModuleIR,
    output_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
    release: bool = True,
    abi3: bool = True,
) -> Path:
    """Build a distributable `.whl` using maturin and return the wheel path."""
    # A virtual environment's scripts may not be on PATH when `python -m pyrs` is used.
    maturin_bin = shutil.which("maturin") or shutil.which(
        "maturin", path=str(Path(sys.executable).parent)
    )
    if maturin_bin is None:
        raise PyrsBuildError(
            "maturin is required for 'pyrs wheel' (install with: pip install maturin)"
        )

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_paths = get_cache_paths(cache_dir)
    cache_paths.ensure_dirs()

    with tempfile.TemporaryDirectory(prefix=f"pyrs_wheel_{module_ir.name}_") as tmp:
        crate_dir = eject_crate(module_ir, Path(tmp) / module_ir.name, abi3=abi3)
        cmd = [
            maturin_bin,
            "build",
            "--manifest-path",
            str(crate_dir / "Cargo.toml"),
            "--out",
            str(out_dir),
            "--interpreter",
            sys.executable,
        ]
        if release:
            cmd.append("--release")

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(cache_paths.target_dir)
        env["PYO3_PYTHON"] = sys.executable

        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if proc.returncode != 0:
            raise PyrsBuildError(
                f"maturin wheel build failed for '{module_ir.name}'",
                stdout=proc.stdout,
                stderr=proc.stderr,
            )

    wheels = sorted(out_dir.glob(f"{module_ir.name}-*.whl"), key=lambda p: p.stat().st_mtime)
    if not wheels:
        raise PyrsBuildError(f"maturin succeeded but no wheel was found in {out_dir}")
    return wheels[-1]
