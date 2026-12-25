"""End-to-end tests for Milestone 6: stubs, check --explain, eject, wheel + fresh venv, clippy."""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

from pyrs.builder.cache import default_cache_dir, find_repo_root
from pyrs.cli import main as cli_main
from pyrs.frontend.parser import parse_file
from pyrs.frontend.typecheck import lower_module
from pyrs.stubs import emit_stub

REPO_ROOT = Path(__file__).resolve().parents[2]
NBODY_PATH = REPO_ROOT / "examples" / "nbody.py"


def test_check_explain_and_stub_generation(capsys):
    rc = cli_main(["check", "--explain", str(NBODY_PATH)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dataclass Body" in out
    assert "pub fn simulate_energy" in out

    mod_ir = lower_module(parse_file(NBODY_PATH), module_name="nbody")
    stub = emit_stub(mod_ir)
    assert "class Body:" in stub
    assert "def simulate_energy(steps: int, dt: float) -> float: ..." in stub


def test_eject_and_cargo_clippy_deny_warnings(tmp_path: Path):
    crate_dir = tmp_path / "nbody_crate"
    rc = cli_main(["eject", str(NBODY_PATH), "-o", str(crate_dir), "--no-abi3"])
    assert rc == 0
    assert (crate_dir / "Cargo.toml").is_file()
    assert (crate_dir / "pyproject.toml").is_file()
    assert (crate_dir / "src" / "lib.rs").is_file()
    assert (crate_dir / "nbody.pyi").is_file()

    # Verify zero `unsafe` in generated Rust
    rust_code = (crate_dir / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "unsafe" not in rust_code or "#![forbid(unsafe_code)]" in rust_code

    # Run cargo clippy with -D warnings (skip gracefully only if clippy isn't installed)
    probe = subprocess.run(["cargo", "clippy", "--version"], capture_output=True, text=True)
    if probe.returncode == 0:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(default_cache_dir() / "target")
        env["PYO3_PYTHON"] = sys.executable
        cmd = ["cargo", "clippy", "--manifest-path", str(crate_dir / "Cargo.toml")]
        if find_repo_root() is not None and (crate_dir / "Cargo.lock").is_file():
            cmd.append("--offline")
        cmd.extend(["--", "-D", "warnings"])
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"cargo clippy failed:\n{proc.stderr}"


def test_wheel_build_and_install_in_fresh_venv(tmp_path: Path):
    wheel_dir = tmp_path / "wheels"
    rc = cli_main(["wheel", str(NBODY_PATH), "-o", str(wheel_dir)])
    assert rc == 0
    wheels = list(wheel_dir.glob("nbody-*.whl"))
    assert len(wheels) == 1
    whl = wheels[0]
    assert "abi3" in whl.name

    # Install wheel into a clean venv (no pip needed: unpack or use pip --no-deps)
    fresh_venv = tmp_path / "fresh_venv"
    venv.create(fresh_venv, with_pip=True)
    v_py = fresh_venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    inst = subprocess.run(
        [str(v_py), "-m", "pip", "install", "--no-deps", "--quiet", str(whl)],
        capture_output=True,
        text=True,
    )
    assert inst.returncode == 0, f"pip install wheel failed:\n{inst.stderr}"

    check = subprocess.run(
        [
            str(v_py),
            "-c",
            "import nbody; b = nbody.Body(1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0); "
            "e = nbody.simulate_energy(100, 0.01); print(b.x, round(e, 4))",
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, f"fresh venv import failed:\n{check.stderr}"
    assert check.stdout.strip().startswith("1.0 ")
