"""Public `@rust` decorator and module-level compilation helpers."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, overload

from pyrs.builder.cache import (
    compute_cache_key,
    compute_prebuilt_key,
    find_prebuilt_so,
)
from pyrs.builder.cargo import (
    CompiledArtifact,
    _find_runtime_crate,
    _no_build_mode,
    compile_module_ir,
    extension_suffix,
    get_rustc_version,
)
from pyrs.builder.loader import load_extension
from pyrs.codegen.rust import emit_module
from pyrs.context import check_classes, parse_decorated
from pyrs.errors import PyrsBuildError, PyrsCompileError
from pyrs.frontend.linker import load_project_file
from pyrs.frontend.parser import ParsedSource, parse_source
from pyrs.frontend.typecheck import lower_module
from pyrs.hybrid import functions_with_output, functions_with_random, with_fallback
from pyrs.ir import ModuleIR

_ARTIFACT_REGISTRY: dict[int, CompiledArtifact] = {}
_REGISTERED: list[Any] = []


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
    checked_overflow: bool = True,
    wrapping_overflow: bool = False,
) -> str:
    """Transpile Python source code directly into safe Rust + PyO3 source without invoking Cargo."""
    effective_checked = False if wrapping_overflow else checked_overflow
    parsed = parse_source(source, filename=filename)
    module_ir = lower_module(parsed, module_name=module_name, checked_overflow=effective_checked)
    return emit_module(module_ir)


def build_file(
    source_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    module_name: str | None = None,
    cache_dir: str | Path | None = None,
    checked_overflow: bool = True,
    wrapping_overflow: bool = False,
    release: bool = True,
    nogil_arrays: bool = False,
) -> CompiledArtifact:
    """Compile an entire typed Python file into a single native `.so`/`.pyd` extension module."""
    effective_checked = False if wrapping_overflow else checked_overflow
    path = Path(source_path).resolve()
    mod_name = module_name or path.stem
    if not mod_name.isidentifier():
        raise PyrsCompileError(
            f"Invalid module name '{mod_name}' derived from '{path.name}'",
            hint="Use a valid Python identifier for the file name or pass --name",
        )

    parsed = load_project_file(path)
    module_ir = lower_module(parsed, module_name=mod_name, checked_overflow=effective_checked)
    module_ir = replace(module_ir, nogil_arrays=nogil_arrays)
    rustc_ver = get_rustc_version()
    cache_key = compute_cache_key(
        parsed.module,
        checked_overflow=effective_checked,
        rustc_version=rustc_ver,
        profile="release" if release else "debug",
        use_runtime_crate=_find_runtime_crate() is not None,
        source_locations=_env_source_locations(),
        source_name=str(path),
        nogil_arrays=nogil_arrays,
    )
    # Include module_name in the key so building the same file under different names stays distinct.
    scoped_key = f"{mod_name}_{cache_key[:24]}"
    return compile_module_ir(
        module_ir,
        cache_key=scoped_key,
        cache_dir=cache_dir,
        output_dir=output_dir if output_dir is not None else path.parent,
        release=release,
        source_locations=_env_source_locations(),
    )


def _env_source_locations() -> bool:
    return os.environ.get("PYRS_SOURCE_LOCATIONS", "").strip().lower() in ("1", "true", "yes")


def _compile_decorated(
    fn: Callable[..., Any],
    *,
    checked_overflow: bool,
    cache_dir: str | Path | None,
    release: bool,
    fallback: bool = False,
    source_locations: bool = False,
    nogil_arrays: bool = False,
) -> Callable[..., Any]:
    try:
        parsed, name = parse_decorated(fn)
        mod, module_ir, artifact = _build_and_load(
            parsed,
            exports=frozenset({name}),
            checked_overflow=checked_overflow,
            cache_dir=cache_dir,
            release=release,
            source_locations=source_locations or _env_source_locations(),
            decorated=name,
            home=fn.__module__,
            exact_arguments=fallback and checked_overflow,
            nogil_arrays=nogil_arrays,
        )
    except (PyrsCompileError, PyrsBuildError, OSError) as exc:
        if fallback:
            warnings.warn(
                f"pyrs: falling back to pure Python for '{fn.__name__}': {exc}",
                RuntimeWarning,
                stacklevel=3,
            )
            return fn
        raise
    compiled_fn = getattr(mod, name)
    if fallback and checked_overflow:
        compiled_fn = with_fallback(
            compiled_fn,
            fn,
            next(f for f in module_ir.functions if f.name == name),
            has_output=name in functions_with_output(module_ir),
            uses_random=name in functions_with_random(module_ir),
        )
    _ARTIFACT_REGISTRY[id(compiled_fn)] = replace(artifact, py_func=fn)
    # Ids are only unique among live objects, so keep the registered function alive.
    _REGISTERED.append(compiled_fn)
    return compiled_fn  # type: ignore[no-any-return]


def _build_and_load(
    parsed: ParsedSource,
    *,
    exports: frozenset[str],
    checked_overflow: bool,
    cache_dir: str | Path | None,
    release: bool,
    source_locations: bool,
    decorated: str | None = None,
    home: str | None = None,
    exact_arguments: bool = False,
    nogil_arrays: bool = False,
) -> tuple[ModuleType, ModuleIR, CompiledArtifact]:
    """Compile a parsed module into an extension named after its content and import it."""
    variant = {f"exceptions from {home}"} if home is not None else set()
    variant |= {"exact arguments"} if exact_arguments else set()
    use_rt = _find_runtime_crate() is not None
    profile = "release" if release else "debug"
    prebuilt_key = compute_prebuilt_key(
        parsed.module,
        checked_overflow=checked_overflow,
        profile=profile,
        use_runtime_crate=use_rt,
        source_locations=source_locations,
        source_name=parsed.filename,
        exports=exports | variant,
        nogil_arrays=nogil_arrays,
    )
    module_name = f"pyrs_fn_{prebuilt_key[:16]}"
    module_ir = lower_module(
        parsed,
        module_name=module_name,
        checked_overflow=checked_overflow,
        exports=exports,
        home=home,
        exact_numbers=exact_arguments,
    )
    module_ir = replace(module_ir, exact_arguments=exact_arguments, nogil_arrays=nogil_arrays)
    if decorated is not None:
        check_classes(module_ir, decorated, parsed.filename)

    prebuilt_so = find_prebuilt_so(prebuilt_key, module_name, extension_suffix(), cache_dir)
    if prebuilt_so is not None:
        artifact = CompiledArtifact(
            module_name=module_name,
            cache_key=prebuilt_key,
            rust_source=emit_module(
                module_ir, use_runtime_crate=use_rt, source_locations=source_locations
            ),
            crate_dir=prebuilt_so.parent,
            so_path=prebuilt_so,
            cache_hit=True,
            build_time_ms=0.0,
        )
    else:
        if _no_build_mode():
            from pyrs.errors import PyrsBuildError

            raise PyrsBuildError(
                f"PYRS_NO_BUILD=1 is set and no prebuilt artifact was found in cache for "
                f"'{module_name}'"
            )
        cache_key = compute_cache_key(
            parsed.module,
            checked_overflow=checked_overflow,
            rustc_version=get_rustc_version(),
            profile=profile,
            use_runtime_crate=use_rt,
            source_locations=source_locations,
            source_name=parsed.filename,
            exports=exports | variant,
            nogil_arrays=nogil_arrays,
        )
        artifact = compile_module_ir(
            module_ir,
            cache_key=cache_key,
            prebuilt_key=prebuilt_key,
            cache_dir=cache_dir,
            release=release,
            source_locations=source_locations,
        )
    module = load_extension(module_name, artifact.so_path)
    if any(c.home is not None for c in module_ir.classes):
        module.__pyrs_forget_classes()  # the module that defines them may have been loaded again
    return module, module_ir, artifact


def build_parsed(
    parsed: ParsedSource,
    *,
    exports: frozenset[str],
    cache_dir: str | Path | None = None,
    home: str | None = None,
    nogil_arrays: bool = False,
) -> tuple[ModuleType, ModuleIR]:
    """Compile and load `parsed`, exposing the functions named in `exports`."""
    mod, module_ir, _ = _build_and_load(
        parsed,
        exports=exports,
        checked_overflow=True,
        cache_dir=cache_dir,
        release=True,
        source_locations=_env_source_locations(),
        home=home,
        exact_arguments=True,
        nogil_arrays=nogil_arrays,
    )
    return mod, module_ir


@overload
def rust(fn: Callable[..., Any], /) -> Callable[..., Any]: ...


@overload
def rust(
    fn: None = None,
    /,
    *,
    checked_overflow: bool = True,
    wrapping_overflow: bool = False,
    cache_dir: str | Path | None = None,
    release: bool = True,
    fallback: bool = False,
    source_locations: bool = False,
    nogil_arrays: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...


def rust(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    checked_overflow: bool = True,
    wrapping_overflow: bool = False,
    cache_dir: str | Path | None = None,
    release: bool = True,
    fallback: bool = False,
    source_locations: bool = False,
    nogil_arrays: bool = False,
) -> Any:
    """Compile a strict typed Python function to safe Rust via PyO3 with disk caching.

    With `fallback=True` the original function stays available: it is used when compilation is not
    possible, and for calls whose arguments or results Rust cannot represent (such as integers
    beyond 64 bits).

    Functions that take NumPy arrays hold the GIL, as another thread could change the array. With
    `nogil_arrays=True` they run in parallel, and keeping other threads away is up to the caller.
    """
    effective_checked = False if wrapping_overflow else checked_overflow
    if fn is not None:
        return _compile_decorated(
            fn,
            checked_overflow=effective_checked,
            cache_dir=cache_dir,
            release=release,
            fallback=fallback,
            source_locations=source_locations,
            nogil_arrays=nogil_arrays,
        )

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        return _compile_decorated(
            target,
            checked_overflow=effective_checked,
            cache_dir=cache_dir,
            release=release,
            fallback=fallback,
            source_locations=source_locations,
            nogil_arrays=nogil_arrays,
        )

    return decorator
