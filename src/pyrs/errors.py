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
        end_col_offset: int | None = None,
        source_line: str | None = None,
        hint: str | None = None,
    ) -> None:
        self.message = message
        self.filename = filename
        self.lineno = lineno
        self.col_offset = col_offset
        self.end_col_offset = end_col_offset
        self.source_line = source_line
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
        header = f"{prefix}{self.message}{suffix}"
        if self.source_line is None or self.lineno is None:
            return header

        line_str = str(self.lineno)
        gutter = " " * len(line_str)
        lines = [header, f"  {line_str} | {self.source_line}"]
        if self.col_offset is not None:
            col = max(0, self.col_offset)
            width = 1
            if self.end_col_offset is not None and self.end_col_offset > col:
                width = self.end_col_offset - col
            pointer = " " * col + "^" * width
            lines.append(f"  {gutter} | {pointer}")
        return "\n".join(lines)


def _without_warnings(cargo_output: str) -> str:
    """Cargo's messages, which blank lines separate, minus warnings about the generated code."""
    kept = [
        part
        for part in cargo_output.split("\n\n")
        if not part.lstrip().startswith("warning") or "\nerror" in part
    ]
    return "\n\n".join(kept)


class ArgumentMismatch(TypeError):
    """An argument that compiled code cannot take exactly as it is. Nothing has run yet."""


class PyrsBuildError(PyrsError):
    """Raised when Rust compilation or extension loading fails."""

    def __init__(self, message: str, *, stdout: str = "", stderr: str = "") -> None:
        self.message = message
        self.stdout = stdout
        self.stderr = stderr
        details = _without_warnings(stderr).strip() or stdout.strip()
        full = f"{message}\n{details}" if details else message
        super().__init__(full)
