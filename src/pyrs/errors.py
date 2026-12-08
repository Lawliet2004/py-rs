"""Structured error types for py-rs."""

from __future__ import annotations


class PyrsError(Exception):
    """Base error for all py-rs failures."""


class PyrsCompileError(PyrsError):
    """Raised when Python source violates py-rs's typed subset or syntax rules."""

    def __init__(
        self,
        message: str,
        *,
        filename: str | None = None,
        lineno: int | None = None,
        col_offset: int | None = None,
        hint: str | None = None,
    ) -> None:
        self.message = message
        self.filename = filename
        self.lineno = lineno
        self.col_offset = col_offset
        self.hint = hint
        super().__init__(self._format())

    def _format(self) -> str:
        loc_parts: list[str] = []
        if self.filename:
            loc_parts.append(self.filename)
        if self.lineno is not None:
            loc_parts.append(str(self.lineno))
            if self.col_offset is not None:
                loc_parts.append(str(self.col_offset))
        prefix = f"{':'.join(loc_parts)}: " if loc_parts else ""
        suffix = f" (hint: {self.hint})" if self.hint else ""
        return f"{prefix}{self.message}{suffix}"


class PyrsBuildError(PyrsError):
    """Raised when Rust compilation or extension loading fails."""

    def __init__(self, message: str, *, stdout: str = "", stderr: str = "") -> None:
        self.message = message
        self.stdout = stdout
        self.stderr = stderr
        details = stderr.strip() or stdout.strip()
        full = f"{message}\n{details}" if details else message
        super().__init__(full)
