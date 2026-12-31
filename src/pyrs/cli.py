"""Command-line interface for py-rs."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from pyrs.builder.cache import clean_cache
from pyrs.builder.packaging import build_wheel, eject_crate
from pyrs.codegen.rust import emit_module
from pyrs.decorator import build_file
from pyrs.errors import PyrsError
from pyrs.frontend.linker import load_project_file
from pyrs.frontend.typecheck import lower_module
from pyrs.hybrid import analyze_file
from pyrs.ir import ModuleIR


def _format_explain(module_ir: ModuleIR) -> str:
    lines: list[str] = [f"module {module_ir.name} (uses_numpy={module_ir.uses_numpy})"]
    for c in module_ir.constants:
        lines.append(f"  const {c.name}: {c.ty}")
    for exc in module_ir.exceptions:
        lines.append(f"  exception {exc.name}({exc.base}) [id={exc.exc_id}]")
    for cls in module_ir.classes:
        flags = []
        if cls.frozen:
            flags.append("frozen")
        if cls.order:
            flags.append("order")
        flag_str = f" ({', '.join(flags)})" if flags else ""
        fields_str = ", ".join(
            f"{f.name}: {f.ty}{'[boxed]' if f.is_boxed else ''}" for f in cls.fields
        )
        lines.append(f"  dataclass {cls.name}{flag_str}: {{ {fields_str} }}")
        for m in cls.methods:
            self_str = "&mut self" if m.self_mut else ("&self" if m.kind != "staticmethod" else "")
            lines.append(f"    method {m.name} [{m.kind}] ({self_str}) -> {m.return_ty}")
    for fn in module_ir.functions:
        vis = "private" if fn.is_private else "pub"
        ps = ", ".join(f"{p.name}: {p.ty} [{p.mode.value}]" for p in fn.params)
        lines.append(f"  {vis} fn {fn.name}({ps}) -> {fn.return_ty}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyrs",
        description="Compile strict typed Python modules into safe native Rust extensions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Compile a Python file into a native .so/.pyd module")
    p_build.add_argument("file", type=Path, help="Path to typed Python source file")
    p_build.add_argument("-o", "--output-dir", type=Path, default=None, help="Output directory")
    p_build.add_argument("--name", default=None, help="Override compiled module name")
    p_build.add_argument("--cache-dir", type=Path, default=None, help="Override cache directory")
    p_build.add_argument(
        "--checked-overflow",
        action="store_true",
        help="Emit checked integer arithmetic (now the default in v1.1+)",
    )
    p_build.add_argument(
        "--wrapping-overflow",
        action="store_true",
        help="Opt out of checked integer overflow for maximum wrapping loop speed",
    )
    p_build.add_argument("--debug", action="store_true", help="Build unoptimized debug binary")
    p_build.add_argument("--timings", action="store_true", help="Print compilation phase timings")

    p_emit = sub.add_parser("emit", help="Print generated Rust + PyO3 code without compiling")
    p_emit.add_argument("file", type=Path, help="Path to typed Python source file")
    p_emit.add_argument("--name", default=None, help="Override module name in generated Rust")
    p_emit.add_argument("--checked-overflow", action="store_true")
    p_emit.add_argument("--wrapping-overflow", action="store_true")

    p_check = sub.add_parser(
        "check",
        help="Validate and typecheck a typed Python file without invoking Cargo",
    )
    p_check.add_argument("file", type=Path, help="Path to typed Python source file")
    p_check.add_argument("--checked-overflow", action="store_true")
    p_check.add_argument("--wrapping-overflow", action="store_true")
    p_check.add_argument(
        "--explain",
        action="store_true",
        help="Print inferred move/borrow parameter modes and class layouts",
    )

    p_report = sub.add_parser(
        "report",
        help="List which functions of a Python file can be compiled, and why the others cannot",
    )
    p_report.add_argument("file", type=Path, help="Path to any Python source file")

    p_eject = sub.add_parser(
        "eject",
        help="Export a standalone maturin/PyO3 Rust crate and .pyi stub",
    )
    p_eject.add_argument("file", type=Path, help="Path to typed Python source file")
    p_eject.add_argument("-o", "--output-dir", type=Path, required=True, help="Crate output dir")
    p_eject.add_argument("--name", default=None, help="Override crate/module name")
    p_eject.add_argument("--checked-overflow", action="store_true")
    p_eject.add_argument("--wrapping-overflow", action="store_true")
    p_eject.add_argument("--no-abi3", action="store_true", help="Disable abi3-py311 feature")

    p_wheel = sub.add_parser(
        "wheel",
        help="Build a distributable abi3 Python wheel (.whl) via maturin",
    )
    p_wheel.add_argument("file", type=Path, help="Path to typed Python source file")
    p_wheel.add_argument("-o", "--output-dir", type=Path, default=Path("dist"), help="Wheel dir")
    p_wheel.add_argument("--name", default=None, help="Override module name")
    p_wheel.add_argument("--cache-dir", type=Path, default=None, help="Override cache directory")
    p_wheel.add_argument("--checked-overflow", action="store_true")
    p_wheel.add_argument("--wrapping-overflow", action="store_true")
    p_wheel.add_argument("--debug", action="store_true")
    p_wheel.add_argument("--no-abi3", action="store_true", help="Disable abi3-py311 feature")

    for command in (p_build, p_emit, p_eject, p_wheel):
        command.add_argument(
            "--nogil-arrays",
            action="store_true",
            help="Release the GIL in functions with NumPy arguments. No other thread may change "
            "the arrays meanwhile",
        )

    p_clean = sub.add_parser("clean-cache", help="Clear cached compiled modules")
    p_clean.add_argument("--cache-dir", type=Path, default=None, help="Override cache directory")
    p_clean.add_argument(
        "--all",
        action="store_true",
        help="Also delete the shared Cargo target directory (next build will recompile PyO3)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "build":
            t0 = time.perf_counter()
            artifact = build_file(
                args.file,
                output_dir=args.output_dir,
                module_name=args.name,
                cache_dir=args.cache_dir,
                checked_overflow=not args.wrapping_overflow,
                release=not args.debug,
                nogil_arrays=args.nogil_arrays,
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            status = "cache hit" if artifact.cache_hit else "compiled"
            print(
                f"pyrs: {status} '{artifact.module_name}' -> {artifact.so_path} "
                f"({artifact.build_time_ms:.1f} ms)"
            )
            if args.timings:
                print(
                    f"  timings: total={total_ms:.1f} ms, cargo={artifact.build_time_ms:.1f} ms, "
                    f"frontend={(total_ms - artifact.build_time_ms):.1f} ms"
                )
            return 0

        if args.command == "emit":
            parsed = load_project_file(args.file)
            mod_name = args.name or args.file.stem
            module_ir = lower_module(
                parsed,
                module_name=mod_name,
                checked_overflow=not args.wrapping_overflow,
            )
            print(emit_module(replace(module_ir, nogil_arrays=args.nogil_arrays)), end="")
            return 0

        if args.command == "check":
            t0 = time.perf_counter()
            parsed = load_project_file(args.file)
            module_ir = lower_module(
                parsed,
                module_name=args.file.stem,
                checked_overflow=not args.wrapping_overflow,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            n_fns = len(module_ir.functions)
            n_cls = len(module_ir.classes)
            noun = "function" if n_fns == 1 else "functions"
            extra = f", {n_cls} class(es)" if n_cls else ""
            print(f"pyrs: ok ({args.file} — {n_fns} {noun}{extra} checked, {elapsed_ms:.1f} ms)")
            if args.explain:
                print(_format_explain(module_ir))
            return 0

        if args.command == "report":
            print(analyze_file(args.file))
            return 0

        if args.command == "eject":
            parsed = load_project_file(args.file)
            mod_name = args.name or args.file.stem
            module_ir = lower_module(
                parsed,
                module_name=mod_name,
                checked_overflow=not args.wrapping_overflow,
            )
            module_ir = replace(module_ir, nogil_arrays=args.nogil_arrays)
            out = eject_crate(module_ir, args.output_dir, abi3=not args.no_abi3)
            print(f"pyrs: ejected crate '{mod_name}' -> {out}")
            return 0

        if args.command == "wheel":
            t0 = time.perf_counter()
            parsed = load_project_file(args.file)
            mod_name = args.name or args.file.stem
            module_ir = lower_module(
                parsed,
                module_name=mod_name,
                checked_overflow=not args.wrapping_overflow,
            )
            module_ir = replace(module_ir, nogil_arrays=args.nogil_arrays)
            whl = build_wheel(
                module_ir,
                args.output_dir,
                cache_dir=args.cache_dir,
                release=not args.debug,
                abi3=not args.no_abi3,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            print(f"pyrs: built wheel '{mod_name}' -> {whl} ({elapsed_ms:.1f} ms)")
            return 0

        if args.command == "clean-cache":
            clean_cache(args.cache_dir, keep_target=not args.all)
            print("pyrs: cache cleared")
            return 0
    except (PyrsError, OSError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
