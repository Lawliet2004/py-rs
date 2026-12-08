"""Public `@rust` decorator and module-level compilation helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, overload

from pyrs.builder.cache import compute_cache_key
from pyrs.builder.cargo import CompiledArtifact, compile_module_ir, get_rustc_version
from pyrs.builder.loader import load_extension
from pyrs.codegen.rust import emit_module
from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_file, parse_function, parse_source
from pyrs.frontend.typecheck import lower_module

_ARTIFACT_REGISTRY: dict[int, CompiledArtifact] = {}


def get_artifact(fn: Any) -> CompiledArtifact:
    """Return compilation metadata (Rust source, cache path, hit status) for a `@rust` function."""
    artifact = _ARTIFACT_REGISTRY.get(id(fn))
    if artifact is None:
        raise KeyError("Function was not compiled by @rust in this process")
    return artifact


def inspect_rust(fn: Any) -> str:
    """Return the generated Rust source code for a `@rust`-compiled function."""
    return get_artifact(fn).rust_source


def transpile_source(
    source: str,
    *,
    module_name: str = "pyrs_module",
    filename: str = "<string>",
    checked_overflow: bool = False,
) -> str:
    """Transpile Python source code directly into safe Rust + PyO3 source without invoking Cargo."""
    parsed = parse_source(source, filename=filename)
    module_ir = lower_module(parsed, module_name=module_name, checked_overflow=checked_overflow)
    return emit_module(module_ir)


def build_file(
    source_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    module_name: str | None = None,
    cache_dir: str | Path | None = None,
    checked_overflow: bool = False,
    release: bool = True,
) -> CompiledArtifact:
    """Compile an entire typed Python file into a single native `.so`/`.pyd` extension module."""
    path = Path(source_path).resolve()
    mod_name = module_name or path.stem
    if not mod_name.isidentifier():
        raise PyrsCompileError(
            f"Invalid module name '{mod_name}' derived from '{path.name}'",
            hint="Use a valid Python identifier for the file name or pass --name",
        )

    parsed = parse_file(path)
    module_ir = lower_module(parsed, module_name=mod_name, checked_overflow=checked_overflow)
    rustc_ver = get_rustc_version()
    cache_key = compute_cache_key(
        parsed.module,
        checked_overflow=checked_overflow,
        rustc_version=rustc_ver,
        profile="release" if release else "debug",
    )
    # Include module_name in the key so building the same file under different names stays distinct.
    scoped_key = f"{mod_name}_{cache_key[:24]}"
    return compile_module_ir(
        module_ir,
        cache_key=scoped_key,
        cache_dir=cache_dir,
        output_dir=output_dir if output_dir is not None else path.parent,
        release=release,
    )


def _compile_decorated(
    fn: Callable[..., Any],
    *,
    checked_overflow: bool,
    cache_dir: str | Path | None,
    release: bool,
) -> Callable[..., Any]:
    parsed = parse_function(fn)
    rustc_ver = get_rustc_version()
    cache_key = compute_cache_key(
        parsed.module,
        checked_overflow=checked_overflow,
        rustc_version=rustc_ver,
        profile="release" if release else "debug",
    )
    module_name = f"pyrs_fn_{cache_key[:16]}"
    module_ir = lower_module(parsed, module_name=module_name, checked_overflow=checked_overflow)
    artifact = compile_module_ir(
        module_ir,
        cache_key=cache_key,
        cache_dir=cache_dir,
        release=release,
    )
    mod = load_extension(module_name, artifact.so_path)
    compiled_fn = getattr(mod, fn.__name__)
    _ARTIFACT_REGISTRY[id(compiled_fn)] = CompiledArtifact(
        module_name=artifact.module_name,
        cache_key=artifact.cache_key,
        rust_source=artifact.rust_source,
        crate_dir=artifact.crate_dir,
        so_path=artifact.so_path,
        cache_hit=artifact.cache_hit,
        build_time_ms=artifact.build_time_ms,
        py_func=fn,
    )
    return compiled_fn


@overload
def rust(fn: Callable[..., Any], /) -> Callable[..., Any]: ...


@overload
def rust(
    fn: None = None,
    /,
    *,
    checked_overflow: bool = False,
    cache_dir: str | Path | None = None,
    release: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...


def rust(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    checked_overflow: bool = False,
    cache_dir: str | Path | None = None,
    release: bool = True,
) -> Any:
    """Compile a strict typed Python function to safe Rust via PyO3 with disk caching."""
    if fn is not None:
        return _compile_decorated(
            fn,
            checked_overflow=checked_overflow,
            cache_dir=cache_dir,
            release=release,
        )

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        return _compile_decorated(
            target,
            checked_overflow=checked_overflow,
            cache_dir=cache_dir,
            release=release,
        )

    return decorator
