"""Command-line interface for py-rs (`build`, `emit`, `check`, `clean-cache`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pyrs.builder.cache import clean_cache
from pyrs.codegen.rust import emit_module
from pyrs.decorator import build_file
from pyrs.errors import PyrsError
from pyrs.frontend.parser import parse_file
from pyrs.frontend.typecheck import lower_module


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
        help="Emit checked integer arithmetic that raises OverflowError",
    )
    p_build.add_argument("--debug", action="store_true", help="Build unoptimized debug binary")

    p_emit = sub.add_parser("emit", help="Print generated Rust + PyO3 code without compiling")
    p_emit.add_argument("file", type=Path, help="Path to typed Python source file")
    p_emit.add_argument("--name", default=None, help="Override module name in generated Rust")
    p_emit.add_argument("--checked-overflow", action="store_true")

    p_check = sub.add_parser(
        "check",
        help="Validate and typecheck a typed Python file without invoking Cargo",
    )
    p_check.add_argument("file", type=Path, help="Path to typed Python source file")
    p_check.add_argument("--checked-overflow", action="store_true")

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
            artifact = build_file(
                args.file,
                output_dir=args.output_dir,
                module_name=args.name,
                cache_dir=args.cache_dir,
                checked_overflow=args.checked_overflow,
                release=not args.debug,
            )
            status = "cache hit" if artifact.cache_hit else "compiled"
            print(
                f"pyrs: {status} '{artifact.module_name}' -> {artifact.so_path} "
                f"({artifact.build_time_ms:.1f} ms)"
            )
            return 0

        if args.command == "emit":
            parsed = parse_file(args.file)
            mod_name = args.name or args.file.stem
            module_ir = lower_module(
                parsed,
                module_name=mod_name,
                checked_overflow=args.checked_overflow,
            )
            print(emit_module(module_ir), end="")
            return 0

        if args.command == "check":
            t0 = time.perf_counter()
            parsed = parse_file(args.file)
            module_ir = lower_module(
                parsed,
                module_name=args.file.stem,
                checked_overflow=args.checked_overflow,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            n_fns = len(module_ir.functions)
            noun = "function" if n_fns == 1 else "functions"
            print(f"pyrs: ok ({args.file} — {n_fns} {noun} checked, {elapsed_ms:.1f} ms)")
            return 0

        if args.command == "clean-cache":
            clean_cache(args.cache_dir, keep_target=not args.all)
            print("pyrs: cache cleared")
            return 0
    except PyrsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
