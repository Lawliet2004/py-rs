"""Tests for loading prebuilt modules without `rustc` and build cache security hardening."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest

import pyrs
from pyrs.builder import cargo
from pyrs.builder.cache import verify_cache_safety, write_sha256_manifest
from pyrs.builder.loader import _LOADED_MODULES, load_extension
from pyrs.errors import PyrsBuildError

SOURCE = """
def triple(n: int) -> int:
    return n * 3
"""


def _load(folder: Path, name: str, source: str) -> ModuleType:
    path = folder / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_load_prebuilt_without_rustc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build_cache = tmp_path / "build_cache"
    prebuilt_bundle = tmp_path / "prebuilt_bundle"
    fresh_cache = tmp_path / "fresh_cache"

    # 1. Build once with rustc into `build_cache`.
    monkeypatch.setenv("PYRS_CACHE_DIR", str(build_cache))
    m1 = _load(tmp_path, "prebuilt_mod", SOURCE)
    report1 = pyrs.accelerate(m1, strict=True)
    assert report1.skipped == {}
    assert m1.triple.__pyrs_compiled__(7) == 21

    # Copy ONLY the prebuilt/ directory to simulate a deployment without rustc or Cargo target.
    shutil.copytree(build_cache / "prebuilt", prebuilt_bundle)
    if os.name == "posix":
        os.chmod(prebuilt_bundle, 0o700)
        for p in prebuilt_bundle.rglob("*"):
            os.chmod(p, 0o700 if p.is_dir() else 0o600 if p.suffix == ".sha256" else 0o700)

    # 2. Simulate a machine with NO rustc and an empty cache, pointing PYRS_PREBUILT_DIR to bundle.
    _LOADED_MODULES.clear()
    monkeypatch.setenv("PYRS_CACHE_DIR", str(fresh_cache))
    monkeypatch.setenv("PYRS_PREBUILT_DIR", str(prebuilt_bundle))

    def _no_rustc() -> str:
        raise PyrsBuildError("rustc is not installed")

    monkeypatch.setattr(cargo, "get_rustc_version", _no_rustc)
    monkeypatch.setattr("pyrs.decorator.get_rustc_version", _no_rustc)

    m2 = _load(tmp_path, "prebuilt_mod", SOURCE)
    report2 = pyrs.accelerate(m2, strict=True)
    assert report2.skipped == {}
    assert m2.triple.__pyrs_compiled__(9) == 27


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission checks")
def test_cache_security_checks(tmp_path: Path) -> None:
    safe_dir = tmp_path / "safe"
    safe_dir.mkdir(mode=0o700)
    os.chmod(safe_dir, 0o700)

    so = safe_dir / "mod.so"
    so.write_bytes(b"fake-elf")
    os.chmod(so, 0o700)
    write_sha256_manifest(so)

    # Clean file passes verification.
    verify_cache_safety(so)

    # Tampering with bytes fails SHA-256 integrity check.
    so.write_bytes(b"tampered!")
    with pytest.raises(PyrsBuildError, match="Integrity check failed"):
        verify_cache_safety(so)

    # Re-sign, then test symlink rejection.
    write_sha256_manifest(so)
    link = safe_dir / "link.so"
    link.symlink_to(so)
    with pytest.raises(PyrsBuildError, match="symlinked"):
        load_extension("link", link)

    # World-writable .so is refused.
    os.chmod(so, 0o666)
    with pytest.raises(PyrsBuildError, match="world-writable"):
        verify_cache_safety(so)
    os.chmod(so, 0o700)

    # World-writable cache directory is refused.
    os.chmod(safe_dir, 0o777)
    with pytest.raises(PyrsBuildError, match="world-writable directory"):
        verify_cache_safety(so)
    os.chmod(safe_dir, 0o700)
