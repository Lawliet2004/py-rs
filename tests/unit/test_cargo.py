"""How Cargo is started."""

from __future__ import annotations

import subprocess
import sysconfig
from pathlib import Path
from typing import Any

import pytest

from pyrs.builder import cargo


@pytest.mark.parametrize(
    "abi, given, flags, configured",
    [
        ("cpython-312-x86_64-linux-gnu", None, None, False),
        ("cpython-312-x86_64-linux-gnu", "-Cfoo", "-Cfoo", False),
        ("cpython-312-x86_64-linux-musl", None, None, True),
        ("cpython-312-x86_64-linux-musl", "-Cfoo", "-Cfoo -Ctarget-feature=-crt-static", False),
        (None, None, None, False),
    ],
)
def test_libc_is_not_linked_statically(
    monkeypatch: pytest.MonkeyPatch,
    abi: str | None,
    given: str | None,
    flags: str | None,
    configured: bool,
) -> None:
    started: list[tuple[list[str], dict[str, str]]] = []

    def run(cmd: list[str], *, env: dict[str, str], **_: Any) -> subprocess.CompletedProcess[str]:
        started.append((cmd, env))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(sysconfig, "get_config_var", {"SOABI": abi}.get)
    if given is None:
        monkeypatch.delenv("RUSTFLAGS", raising=False)
    else:
        monkeypatch.setenv("RUSTFLAGS", given)
    cargo._run_cargo_build(Path("crate"), Path("target"), release=True, offline=True)
    cmd, env = started[0]
    assert env.get("RUSTFLAGS") == flags
    assert ("--config" in cmd) is configured
