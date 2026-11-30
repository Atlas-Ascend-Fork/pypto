#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""On-disk kernel cache for ``JitCallableWrapper.build_kernel``.

Implements design sections 4.1-4.7 (directory layout, cache key, payload, flock
protocol, probe support, statistics) and the explicit clear entry. The directory
identity includes the PyPTO build (wheel build metadata, or compiled-extension and
Python fingerprints for source trees) and the CANN/bisheng version, so a framework
or toolchain change cannot reuse an older kernel. Only LiteNPU builds cache today:
the payload contract requires the ``.json`` sidecar ``GenConfigJson`` emits, so a
cloud build compiles every time and records a ``no_sidecar`` degrade instead of
storing an unusable entry.

Compilation itself is not serialized across processes: the writer lock is taken
only while a finished payload is published. Concurrent cold starts may therefore
compile the same key twice; the first publisher wins and later writers keep it.

LiteNPU builds use the cache by default. The cache root is
``~/.cache/cann/pypto``. A failure in any cache operation degrades to a normal
compile; it must not fail the build.
"""

import ast
import enum
import errno
import fcntl
from functools import lru_cache
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any, Optional

_LAYOUT_VERSION = "2"
# The writer lock now covers payload publication only; keep _build_online's bound for a stuck writer.
_FLOCK_TIMEOUT = 300.0
_POLL_INTERVAL = 1.0
_LOCK_NAME = ".lock"
# Roots whose source and constants are already identified by the version / CANN directory layers.
_IGNORED_MODULE_ROOTS = frozenset({"pypto", "torch", "torch_npu", "numpy", "builtins"})


class CacheKey:
    """Identity of one cache entry. ``digest`` names the entry directory."""

    __slots__ = ("digest", "func_name", "soc")

    def __init__(self, digest: str, func_name: str, soc: str) -> None:
        self.digest = digest
        self.func_name = func_name
        self.soc = soc


class CacheClaim:
    """Exclusive-lock ownership for one payload publication.

    ``reuse_path`` is set when another process finished the same entry while this
    one was waiting: the caller keeps that path and does not publish.
    ``holds_lock`` means this process must publish, then ``store`` or ``abort``.
    """

    __slots__ = ("reuse_path", "_fd", "_entry", "_func_name", "_released")

    def __init__(self) -> None:
        self.reuse_path: Optional[Path] = None
        self._fd: Optional[int] = None
        self._entry: Optional[Path] = None
        self._func_name = ""
        self._released = True

    def holds_lock(self) -> bool:
        return self._fd is not None and not self._released


class CacheSession:
    """One ``build_kernel`` cache decision.

    ``path`` is set when the artifact comes from the cache. Otherwise ``key`` is
    set and this process compiles; :func:`cache_insert` publishes the result under
    the entry lock, so compilation itself does not hold a cross-process lock.
    """

    __slots__ = ("path", "key")

    def __init__(self) -> None:
        self.path: Optional[Path] = None
        self.key: Optional[CacheKey] = None

    def __bool__(self) -> bool:
        return self.path is not None


class _UncacheableError(Exception):
    """A referenced value is outside the serialization whitelist."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class _ScopeFrame:
    __slots__ = ("assigned", "imports", "globals")

    def __init__(
        self,
        assigned: set[str],
        imports: dict[str, tuple],
        globals_: set[str],
    ) -> None:
        self.assigned = assigned
        self.imports = imports
        self.globals = globals_


def _cache_applicable() -> bool:
    """Only LiteNPU builds emit the ``.json`` sidecar the payload contract needs."""
    try:
        from pypto.operator import is_lite_npu

        return is_lite_npu()
    except Exception:
        return False


def _log_debug(message: str) -> None:
    try:
        from pypto.logging import log_debug
        log_debug(message)
    except Exception:
        return


def _log_warn(message: str) -> None:
    try:
        from pypto.logging import log_warn
        log_warn(message)
    except Exception:
        return


_STATS_LOCK = threading.Lock()
_STATS = {"hit": 0, "miss": 0, "degrade": 0, "degrade_reasons": {}}


def _reset_stats() -> None:
    with _STATS_LOCK:
        _STATS["hit"] = 0
        _STATS["miss"] = 0
        _STATS["degrade"] = 0
        _STATS["degrade_reasons"] = {}


def _record_hit() -> None:
    with _STATS_LOCK:
        _STATS["hit"] += 1


def _record_miss() -> None:
    with _STATS_LOCK:
        _STATS["miss"] += 1


def _record_degrade(reason: str) -> None:
    with _STATS_LOCK:
        _STATS["degrade"] += 1
        reasons = _STATS["degrade_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1


def _degrade(func_name: str, reason: str, exc: Optional[BaseException] = None) -> None:
    detail = f" ({exc})" if exc is not None else ""
    _log_warn(f"kernel disk cache degraded for {func_name}: reason={reason}{detail}")
    _record_degrade(reason)


def _segment(text: str) -> str:
    cleaned = []
    for char in text:
        if char.isalnum() or char in "._-":
            cleaned.append(char)
        else:
            cleaned.append("_")
    segment = "".join(cleaned).strip("._")
    return segment[:80] or "unknown"


@lru_cache(maxsize=1)
def _dist_identity() -> tuple[str, str, str]:
    """Return ``(pypto_version, run_version, build_timestamp)`` from installed metadata."""
    try:
        version = importlib.metadata.version("pypto")
        meta = importlib.metadata.metadata("pypto")
        run_version = str(meta.get("X-Run-Version") or "")
        build_timestamp = str(meta.get("X-Build-Timestamp") or "")
    except Exception:
        return "unknown", "", ""
    return version, run_version, build_timestamp


def _distribution_package_dir() -> Optional[Path]:
    """Directory of the installed ``pypto`` package, or ``None`` when metadata is absent."""
    try:
        located = Path(importlib.metadata.distribution("pypto").locate_file("pypto")).resolve()
    except Exception:
        return None
    return located if located.is_dir() else None


def _is_editable_install() -> bool:
    """True for PEP 660 editable installs, whose wheel metadata predates local edits."""
    try:
        raw = importlib.metadata.distribution("pypto").read_text("direct_url.json")
    except Exception:
        return False
    if not raw:
        return False
    try:
        return bool(json.loads(raw).get("dir_info", {}).get("editable"))
    except (TypeError, ValueError):
        return False


@lru_cache(maxsize=1)
def _extension_fingerprint(pkg_dir: Path) -> str:
    for path in sorted(pkg_dir.glob("pypto_impl*")):
        try:
            stat = path.stat()
        except OSError:
            continue
        return hashlib.sha1(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:8]
    return "noext"


@lru_cache(maxsize=1)
def _python_fingerprint(pkg_dir: Path) -> str:
    """Cheap fingerprint of every Python file in the framework tree.

    Uses size and nanosecond mtime rather than content: this runs once per process and
    only needs to change when an editable checkout changes, not to identify a build.
    """
    digest = hashlib.sha1()
    for path in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(f"{path.relative_to(pkg_dir)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:8]


@lru_cache(maxsize=1)
def _pypto_build_segment() -> str:
    """Build identity that changes when the framework, not just the kernel, changes.

    Installed wheels carry ``X-Run-Version`` / ``X-Build-Timestamp``. Editable or
    source-tree imports do not, and their static package version would otherwise let a
    Pass/CodeGen change reuse an old kernel. For those, use the compiled-extension
    fingerprint and a small hash of the Python files that drive lowering.
    """
    try:
        _version, run_version, build_timestamp = _dist_identity()
        pkg_dir = Path(__file__).resolve().parents[1]
        dist_dir = _distribution_package_dir()
        installed = dist_dir is not None and dist_dir == pkg_dir and not _is_editable_install()
        if installed and run_version and build_timestamp:
            return f"build_{run_version}_{build_timestamp}"
        return f"src_{_extension_fingerprint(pkg_dir)}_{_python_fingerprint(pkg_dir)}"
    except Exception:
        return "unknown"


@lru_cache(maxsize=1)
def _bisheng_identity() -> tuple[str, str]:
    """Return ``(path digest, version digest)`` for the compiler on PATH."""
    executable = shutil.which("bisheng")
    if not executable:
        return "none", "none"
    path = Path(executable).resolve()
    path_digest = hashlib.md5(str(path).encode("utf-8")).hexdigest()[:8]
    try:
        result = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=2.0)
    except (OSError, subprocess.SubprocessError):
        return path_digest, "none"
    output = (result.stdout or "") + (result.stderr or "")
    if not output.strip():
        return path_digest, "none"
    return path_digest, hashlib.sha1(output.encode("utf-8")).hexdigest()[:8]


def _ascend_segment() -> str:
    path_digest, version_digest = _bisheng_identity()
    if path_digest == "none":
        return "ascend_none"
    return f"ascend_{path_digest}_{version_digest}"


def _cache_root() -> Path:
    """Fixed per-user cache root; no environment variable selects it."""
    return Path.home() / ".cache" / "cann" / "pypto"


def entry_directory(key: CacheKey) -> Path:
    """4.1 layout. Version and platform are directories, not part of the key hash."""
    path = _cache_root() / "kernels" / _LAYOUT_VERSION
    version, _run_version, _build_timestamp = _dist_identity()
    path /= _segment(version)
    path /= _segment(_pypto_build_segment())
    path /= _ascend_segment()
    path /= _segment(key.soc)
    path /= key.digest
    return path


def _canonical(obj: Any) -> str:
    """Stable text for a whitelist-tagged structure. Process-independent, unlike hash()."""
    if isinstance(obj, tuple):
        return "(" + ",".join(_canonical(part) for part in obj) + ")"
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return str(obj)
    raise TypeError(f"cannot canonicalize {type(obj)!r}")


def _tag(obj: Any, where: str) -> tuple:
    """Type-tagged whitelist form. ``1`` and ``\"1\"`` cannot collide.

    Dict keys are sorted by their canonical tagged form. Anything outside the
    whitelist raises ``_UncacheableError`` so the caller skips the cache entirely.
    """
    if obj is None:
        return ("none",)
    obj_type = type(obj)
    if obj_type is bool:
        return ("bool", obj)
    if obj_type is int:
        return ("int", obj)
    if obj_type is float:
        return ("float", obj.hex())
    if obj_type is str:
        return ("str", obj)
    if obj_type is bytes:
        return ("bytes", obj.hex())
    if isinstance(obj, enum.Enum):
        return ("enum", _enum_identity(obj), _tag(obj.value, where))
    # pybind11 enums (DataType, TileOpFormat, CompStage) are not enum.Enum subclasses.
    bound = _pybind_enum_value(obj)
    if bound is not None:
        return ("enum", _enum_identity(obj), _tag(bound, where))
    if obj_type is list or obj_type is tuple:
        kind = "list" if obj_type is list else "tuple"
        items = tuple(_tag(item, where) for item in obj)
        return (kind, items)
    if obj_type is dict:
        tagged_items = []
        for key, value in obj.items():
            key_where = f"{where}.{key}" if isinstance(key, str) else where
            tagged_items.append((_tag(key, key_where), _tag(value, key_where)))
        tagged_items.sort(key=lambda item: _canonical(item[0]))
        return ("dict", tuple(tagged_items))
    if obj_type is frozenset:
        tagged_items = [_tag(item, where) for item in obj]
        tagged_items.sort(key=_canonical)
        return ("frozenset", tuple(tagged_items))
    raise _UncacheableError(where)


def _enum_identity(obj: Any) -> str:
    """Module-qualified name, so same-named enums from different modules cannot collide."""
    obj_type = type(obj)
    return f"{getattr(obj_type, '__module__', '')}.{getattr(obj_type, '__qualname__', '')}"


def _pybind_enum_value(obj: Any) -> Optional[Any]:
    """Return the primitive value of a pybind11 enum member, or None."""
    cls = type(obj)
    module = getattr(cls, "__module__", "") or ""
    if module != "pypto_impl" and not module.startswith("pypto"):
        return None
    name = getattr(obj, "name", None)
    value = getattr(obj, "value", None)
    if not isinstance(name, str) or type(value) not in (bool, int, str):
        return None
    if not hasattr(cls, name):
        return None
    return value


def _strip_docstrings(node: ast.AST) -> None:
    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        body = getattr(node, "body", None)
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            rest = body[1:]
            node.body = rest if rest else [ast.Pass()]
    for child in ast.iter_child_nodes(node):
        _strip_docstrings(child)


def _parse_function_source(source: str, qualname: str) -> tuple[ast.AST, str]:
    """Parse one function and return its node plus normalized source.

    The same parse feeds both the source digest and the reference walk, so the
    function source is read and parsed once per function.
    """
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError as exc:
        raise _UncacheableError(qualname) from exc
    func_node = next(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if func_node is None:
        raise _UncacheableError(qualname)
    _strip_docstrings(tree)
    return func_node, ast.unparse(tree)


def _module_name(obj: Any) -> str:
    if inspect.ismodule(obj):
        return getattr(obj, "__name__", "") or ""
    return getattr(obj, "__module__", "") or ""


def _is_ignored(obj: Any) -> bool:
    if inspect.isbuiltin(obj):
        return True
    module_name = _module_name(obj)
    root = module_name.split(".", 1)[0]
    if root in _IGNORED_MODULE_ROOTS:
        return True
    if root in sys.builtin_module_names:
        return True
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    return root in stdlib_names or module_name in stdlib_names


def _as_function(obj: Any) -> Optional[Any]:
    """Return the Python function behind a nested-function marker or jit wrapper."""
    seen: set[int] = set()
    current = obj
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if inspect.isfunction(current):
            return current
        nxt = getattr(current, "_original_func", None)
        if nxt is None:
            return None
        current = nxt
    return None


def _resolve_import_module(package: str, module: Optional[str], level: int) -> Optional[str]:
    if level == 0:
        return module
    parts = package.split(".") if package else []
    drop = level - 1
    if drop > len(parts):
        return None
    base = parts[:len(parts) - drop] if drop else list(parts)
    if module:
        base.extend(module.split("."))
    if not base:
        return None
    return ".".join(base)


def _function_args(node: ast.AST) -> set[str]:
    names: set[str] = set()
    args = getattr(node, "args", None)
    if args is None:
        return names
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        names.add(arg.arg)
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


class _Binder(ast.NodeVisitor):
    """Names bound by one function, not including names bound only inside nested functions."""

    def __init__(self) -> None:
        self.assigned: set[str] = set()
        self.imports: dict[str, tuple] = {}
        self.explicit_global: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.assigned.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.assigned.add(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self.assigned.add(node.id)

    def visit_Global(self, node: ast.Global) -> None:
        self.explicit_global.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.explicit_global.update(node.names)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[0]
            module_name = alias.name if alias.asname else alias.name.split(".")[0]
            self.imports[local] = (module_name, None, 0)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                # A star import hides which names the body depends on.
                raise _UncacheableError(f"import * from {node.module}")
            local = alias.asname or alias.name
            self.imports[local] = (node.module, alias.name, node.level)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.assigned.add(node.name)
        self.generic_visit(node)

    def _visit_comp(self, node: ast.AST) -> None:
        # Comprehension targets are local to the comprehension, not the function.
        # The iteration expression is evaluated in the enclosing scope.
        for generator in node.generators:
            self.visit(generator.iter)
            for filter_expr in generator.ifs:
                self.visit(filter_expr)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node)


def _scope_frame(node: ast.AST) -> _ScopeFrame:
    binder = _Binder()
    binder.assigned.update(_function_args(node))
    for stmt in getattr(node, "body", []):
        binder.visit(stmt)
    assigned = binder.assigned - binder.explicit_global
    imports = {
        name: spec
        for name, spec in binder.imports.items()
        if name not in assigned and name not in binder.explicit_global
    }
    return _ScopeFrame(assigned, imports, set(binder.explicit_global))


def _attr_chain(node: ast.AST) -> Optional[list[str]]:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name) or not isinstance(current.ctx, ast.Load):
        return None
    parts.append(current.id)
    parts.reverse()
    return parts


class _RefCollector(ast.NodeVisitor):
    """Global functions and constants a function body actually references."""

    def __init__(self, namespace: dict[str, Any], package: str) -> None:
        self.namespace = namespace
        self.package = package
        self.frames: list[_ScopeFrame] = []
        self.refs: list[tuple[str, Any]] = []
        self.handled_roots: set[str] = set()
        self._seen_dotted: set[str] = set()

    def walk_function(self, node: ast.AST) -> None:
        self.frames.append(_scope_frame(node))
        self._visit_signature(node)
        for stmt in getattr(node, "body", []):
            self.visit(stmt)
        self.frames.pop()

    def _visit_signature(self, node: ast.AST) -> None:
        """Annotations and defaults can name the constants that decide the kernel."""
        args = getattr(node, "args", None)
        if args is None:
            return
        nodes = [arg.annotation for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
        if args.vararg is not None:
            nodes.append(args.vararg.annotation)
        if args.kwarg is not None:
            nodes.append(args.kwarg.annotation)
        nodes.append(getattr(node, "returns", None))
        nodes.extend(args.defaults)
        nodes.extend(args.kw_defaults)
        for item in nodes:
            if item is not None:
                self.visit(item)

    def _resolution(self, name: str) -> str:
        """Innermost scope wins, so an inner ``global`` is not hidden by an outer local."""
        for frame in reversed(self.frames):
            if name in frame.assigned:
                return "local"
            if name in frame.globals:
                return "global"
            if name in frame.imports:
                return "import"
        return "global"

    def _import_binding(self, name: str) -> Optional[tuple]:
        for frame in reversed(self.frames):
            if name in frame.imports:
                return frame.imports[name]
        return None

    def _add(self, dotted: str, obj: Any) -> None:
        if dotted in self._seen_dotted or inspect.ismodule(obj):
            return
        self._seen_dotted.add(dotted)
        self.refs.append((dotted, obj))

    def _load_module(self, module_name: str, where: str) -> Any:
        module = sys.modules.get(module_name)
        if module is None:
            raise _UncacheableError(where)
        return module

    def _consider_global(self, parts: list[str]) -> None:
        root = parts[0]
        self.handled_roots.add(root)
        if root not in self.namespace:
            return
        obj = self.namespace[root]
        if _is_ignored(obj):
            return
        for part in parts[1:]:
            if _is_ignored(obj):
                return
            try:
                obj = getattr(obj, part)
            except Exception as exc:
                raise _UncacheableError(".".join(parts)) from exc
        self._add(".".join(parts), obj)

    def _consider_import(self, local: str, binding: tuple, extra: list[str]) -> None:
        module_text, attr, level = binding
        self.handled_roots.add(local)
        module_name = _resolve_import_module(self.package, module_text, level)
        where = ".".join([local, *extra])
        if module_name is None:
            raise _UncacheableError(where)
        obj = self._load_module(module_name, where)
        if _is_ignored(obj):
            return
        if attr is not None:
            try:
                obj = getattr(obj, attr)
            except Exception as exc:
                raise _UncacheableError(where) from exc
        for part in extra:
            if _is_ignored(obj):
                return
            try:
                obj = getattr(obj, part)
            except Exception as exc:
                raise _UncacheableError(where) from exc
        self._add(where, obj)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.walk_function(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for stmt in node.body:
            self.visit(stmt)

    def visit_Name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            return
        kind = self._resolution(node.id)
        if kind == "local":
            return
        if kind == "import":
            binding = self._import_binding(node.id)
            if binding is not None:
                self._consider_import(node.id, binding, [])
            return
        self._consider_global([node.id])

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not isinstance(node.ctx, ast.Load):
            self.generic_visit(node)
            return
        chain = _attr_chain(node)
        if chain is None:
            self.generic_visit(node)
            return
        kind = self._resolution(chain[0])
        if kind == "local":
            return
        if kind == "import":
            binding = self._import_binding(chain[0])
            if binding is not None:
                self._consider_import(chain[0], binding, chain[1:])
            return
        self._consider_global(chain)

    def _visit_comprehension(self, node: ast.AST) -> None:
        # Targets are local to the comprehension. The iter expression is not.
        for generator in node.generators:
            self.visit(generator.iter)
        assigned: set[str] = set()
        for generator in node.generators:
            for child in ast.walk(generator.target):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                    assigned.add(child.id)
        self.frames.append(_ScopeFrame(assigned, {}, set()))
        for generator in node.generators:
            for filter_expr in generator.ifs:
                self.visit(filter_expr)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.frames.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node)


def _namespace(func: Any, captured_locals: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Resolution order matches the parser: globals, then closure cells, then the jit frame.

    The jit frame is the whole caller ``f_locals``. Only names the body actually
    references are read back out of it, so the module dict is not hashed wholesale.
    """
    namespace = dict(getattr(func, "__globals__", {}))
    closure = getattr(func, "__closure__", None)
    freevars = getattr(func.__code__, "co_freevars", ())
    if closure:
        for name, cell in zip(freevars, closure):
            try:
                namespace[name] = cell.cell_contents
            except ValueError:
                continue
    if captured_locals:
        namespace.update(captured_locals)
    return namespace


def _referenced(
    func: Any,
    namespace: dict[str, Any],
    func_node: ast.AST,
) -> tuple[list[tuple[str, Any]], set[str]]:
    package = getattr(func, "__package__", None) or getattr(func, "__module__", "") or ""
    collector = _RefCollector(namespace, package)
    collector.walk_function(func_node)
    return collector.refs, collector.handled_roots


def _trace_source(func: Any, captured_locals: Optional[dict[str, Any]]) -> tuple:
    """Normalized source of ``func`` plus the user functions and constants it reaches."""
    parts: list[tuple] = []
    seen_funcs: set[int] = set()

    def visit(fn: Any, frame_locals: Optional[dict[str, Any]]) -> None:
        target = _as_function(fn)
        if target is None or id(target) in seen_funcs or _is_ignored(target):
            return
        seen_funcs.add(id(target))
        try:
            source = inspect.getsource(target)
        except (OSError, TypeError) as exc:
            raise _UncacheableError(getattr(target, "__qualname__", "<func>")) from exc
        qualname = f"{getattr(target, '__module__', '')}:{getattr(target, '__qualname__', '')}"
        func_node, normalized = _parse_function_source(source, getattr(target, "__qualname__", "<func>"))
        parts.append(("func", qualname, normalized))
        namespace = _namespace(target, frame_locals)
        refs, handled = _referenced(target, namespace, func_node)
        for dotted, obj in refs:
            inner = _as_function(obj)
            if inner is not None:
                visit(inner, None)
                continue
            if _is_ignored(obj):
                continue
            parts.append(("const", f"{qualname}.{dotted}", _tag(obj, where=dotted)))
        _backstop(target, namespace, handled, qualname, visit, parts)
        _append_defaults(target, qualname, visit, parts)

    visit(func, captured_locals)
    return tuple(parts)


def _backstop(
    func: Any,
    namespace: dict[str, Any],
    handled_roots: set[str],
    qualname: str,
    visit: Any,
    parts: list[tuple],
) -> None:
    """Catch a global ``co_names`` entry the AST walk did not record.

    Attribute-only strings that are not namespace keys are ignored. A user object
    that cannot be tagged aborts caching rather than risk a silent hit.
    """
    for name in func.__code__.co_names:
        if name in handled_roots or name not in namespace:
            continue
        obj = namespace[name]
        if _is_ignored(obj) or inspect.ismodule(obj):
            continue
        inner = _as_function(obj)
        if inner is not None:
            visit(inner, None)
            continue
        parts.append(("const", f"{qualname}.{name}", _tag(obj, where=name)))


def _append_defaults(func: Any, qualname: str, visit: Any, parts: list[tuple]) -> None:
    positional = func.__defaults__ or ()
    for index, value in enumerate(positional):
        _append_default(qualname, index, value, visit, parts)
    for name, value in sorted((func.__kwdefaults__ or {}).items()):
        _append_default(qualname, name, value, visit, parts)


def _append_default(qualname: str, slot: Any, value: Any, visit: Any, parts: list[tuple]) -> None:
    inner = _as_function(value)
    if inner is not None:
        visit(inner, None)
        return
    if _is_ignored(value):
        return
    where = f"{qualname} default {slot}"
    parts.append(("default", where, _tag(value, where=where)))


def _tensor_meta(in_tensors: list, tensor_defs: list) -> tuple:
    """Concrete shape, dtype, and format of every tensor argument, including outputs."""
    if len(in_tensors) != len(tensor_defs):
        raise _UncacheableError("tensors")
    rows = []
    for index, (tensor, definition) in enumerate(zip(in_tensors, tensor_defs)):
        try:
            shape = tuple(int(dim) for dim in tensor.shape)
        except (TypeError, ValueError) as exc:
            raise _UncacheableError(f"tensor[{index}].shape") from exc
        explicit_format = getattr(definition, "explicit_format", None)
        if explicit_format is None:
            fmt: tuple = ("implicit",)
        else:
            fmt = _tag(explicit_format, where=f"tensor[{index}].format")
        # ``_convert_tensors_with_metadata`` pins ``explicit_dtype`` over the torch dtype when set,
        # so both the runtime value and the override belong in the key.
        explicit_dtype = getattr(definition, "explicit_dtype", None)
        dtype_tag: tuple = (
            ("none",) if explicit_dtype is None else _tag(explicit_dtype, where=f"tensor[{index}].dtype")
        )
        name = str(getattr(definition, "name", "") or "")
        rows.append(("tensor", index, name, shape, str(tensor.dtype), dtype_tag, fmt))
    return tuple(rows)


def _option_snapshot() -> dict[str, Any]:
    """Effective options. Must run inside ``jit_scope`` after ``_set_config_option``."""
    import pypto
    from pypto.config import get_current_scope

    snapshot = {
        "pass": pypto.get_pass_options(),
        "host": pypto.get_host_options(),
        "codegen": pypto.get_codegen_options(),
        "verify": pypto.get_verify_options(),
        "debug": pypto.get_debug_options(),
        # No module-level getter; runtime options live only on the scope object.
        "runtime": get_current_scope().get_runtime_options(),
    }
    generic_getter = getattr(pypto, "get_generic_options", None)
    if generic_getter is not None:
        snapshot["generic"] = generic_getter()
    # ``_set_config_option`` writes this global, and it changes both passes and dynamic encoding.
    # A missing value (unit-test doubles) simply leaves the key without that dimension.
    global_getter = getattr(pypto, "get_global_config", None)
    if global_getter is not None:
        try:
            determinism = global_getter("compute_determinism_level")
        except Exception:
            determinism = None
        if isinstance(determinism, (bool, int, float, str)):
            snapshot["determinism"] = determinism
    return snapshot


def _soc_segment(codegen: Any) -> str:
    raw = codegen.get("soc_version") if isinstance(codegen, dict) else None
    if raw is None or raw == "":
        return "unknown"
    return _segment(str(raw))


def compute_key(
    wrapper: Any,
    in_tensors: list,
    input_tensor_defs: list,
    non_tensor_values: dict[str, Any],
) -> Optional[CacheKey]:
    """Build the cache key digest.

    The digest is ``hashlib.sha256`` over ``_canonical(material)`` encoded as
    UTF-8. ``material`` is:

    - the domain separator ``"kernel-cache-v1"``;
    - ``_trace_source``: normalized source of the kernel function, every user
      helper it calls, the constants it reads, and its defaults. Comments,
      docstrings, and insignificant whitespace are removed with ``ast.unparse``;
    - ``_tensor_meta``: for every tensor argument, including outputs, its index,
      declared name, concrete shape, torch dtype, explicit dtype override, and
      explicit format;
    - ``_tag(_option_snapshot())``: effective pass, host, codegen, verify, debug,
      runtime, and generic options plus the compute determinism level;
    - ``_tag(non_tensor_values)``: non-tensor argument names and values.

    ``_canonical`` is process-independent (not Python's randomized ``hash()``):
    strings are JSON-quoted, integers decimal, booleans ``true``/``false``, tuples
    keep order, and dict entries are sorted by their tagged key. Values outside
    the whitelist abort caching instead of producing a collision-prone key.

    ``CacheKey.digest`` is the hexadecimal SHA-256 and names the entry directory.
    The layout/build/toolchain/soc layers are directory identity, not part of
    this digest. ``None`` means this call must not touch the cache.
    """
    func = wrapper._original_func
    func_name = getattr(func, "__name__", "<kernel>")
    try:
        source_parts = _trace_source(func, getattr(wrapper, "_captured_locals", None))
        options = _option_snapshot()
        material = (
            "kernel-cache-v1",
            source_parts,
            _tensor_meta(in_tensors, input_tensor_defs),
            _tag(options, where="options"),
            _tag(non_tensor_values, where="non_tensor"),
        )
        digest = hashlib.sha256(_canonical(material).encode("utf-8")).hexdigest()
        return CacheKey(digest, func_name, _soc_segment(options.get("codegen")))
    except _UncacheableError as exc:
        _log_debug(
            f"kernel disk cache miss for {func_name}: key=none, reason=degraded, name={exc.name}"
        )
        _record_degrade("whitelist")
        return None
    except Exception as exc:
        _degrade(func_name, "key", exc)
        return None


def _payload_object(entry: Path) -> Optional[Path]:
    """The single ``.o`` whose same-stem ``.json`` is present. Dotfiles are not payload."""
    found: list[Path] = []
    try:
        candidates = list(entry.iterdir())
    except OSError:
        return None
    for path in candidates:
        if not path.is_file() or path.name.startswith(".") or path.suffix != ".o":
            continue
        try:
            if path.stat().st_size <= 0:
                continue
        except OSError:
            continue
        found.append(path)
    if len(found) != 1:
        return None
    sidecar = found[0].with_suffix(".json")
    try:
        if sidecar.is_file() and sidecar.stat().st_size > 0:
            return found[0]
    except OSError:
        return None
    return None


def _flock_nb(fd: int, operation: int) -> bool:
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            return False
        raise
    return True


def _wait_lock(fd: int, operation: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        if _flock_nb(fd, operation):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_INTERVAL)


def _release(claim: CacheClaim) -> None:
    """Unlock and close. The lock file stays on disk so readers keep the same inode."""
    if claim._fd is None or claim._released:
        return
    try:
        fcntl.flock(claim._fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(claim._fd)
    except OSError:
        pass
    claim._released = True


def _hit_message(key: CacheKey, entry: Path) -> str:
    return (
        f"kernel disk cache hit for {key.func_name}: key={key.digest[:8]}, "
        f"entry={entry}, skipped=pass+codegen+cce"
    )


def lookup(key: Optional[CacheKey]) -> Optional[Path]:
    """Non-blocking shared-lock read. ``None`` if the entry is absent, incomplete, or busy."""
    if key is None:
        return None
    try:
        entry = entry_directory(key)
    except Exception as exc:
        _degrade(key.func_name, "layout", exc)
        return None
    lock_path = entry / _LOCK_NAME
    if not lock_path.is_file():
        return None
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        return None
    try:
        if not _flock_nb(fd, fcntl.LOCK_SH):
            return None
        try:
            hit = _payload_object(entry)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        if hit is not None:
            _log_debug(_hit_message(key, entry))
            _record_hit()
        return hit
    finally:
        os.close(fd)


def _take_existing_or_compile(claim: CacheClaim, key: CacheKey) -> CacheClaim:
    """Caller holds the exclusive lock. Reuse a finished entry, otherwise keep the lock."""
    entry = claim._entry
    assert entry is not None
    hit = _payload_object(entry)
    if hit is not None:
        _log_debug(_hit_message(key, entry))
        claim.reuse_path = hit
        _record_hit()
        _release(claim)
        return claim
    _log_debug(
        f"kernel disk cache miss for {key.func_name}: key={key.digest[:8]}, reason=absent"
    )
    _record_miss()
    return claim


def begin_compile(key: Optional[CacheKey]) -> CacheClaim:
    """Become this entry's publisher, or wait and reuse a finished payload.

    Callers compile first; this only guards payload installation. The lock file is
    created here and never removed. Deleting it while held would let a reader open
    a new inode and miss the writer's lock.
    """
    claim = CacheClaim()
    if key is None:
        return claim
    claim._func_name = key.func_name
    try:
        entry = entry_directory(key)
    except Exception as exc:
        _degrade(key.func_name, "layout", exc)
        return claim
    try:
        entry.mkdir(parents=True, exist_ok=True)
        # O_CREAT without O_TRUNC, and never unlinked. See design 4.4.
        fd = os.open(entry / _LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        _degrade(key.func_name, "cache_dir", exc)
        return claim
    claim._fd = fd
    claim._entry = entry
    claim._released = False
    try:
        if _flock_nb(fd, fcntl.LOCK_EX):
            return _take_existing_or_compile(claim, key)
        if not _wait_lock(fd, fcntl.LOCK_SH, _FLOCK_TIMEOUT):
            _degrade(key.func_name, "lock_timeout", None)
            _release(claim)
            return claim
        hit = _payload_object(entry)
        if hit is not None:
            _log_debug(_hit_message(key, entry))
            claim.reuse_path = hit
            _record_hit()
            _release(claim)
            return claim
        # Previous writer died or stored nothing. Take over the entry.
        fcntl.flock(fd, fcntl.LOCK_UN)
        if not _wait_lock(fd, fcntl.LOCK_EX, _FLOCK_TIMEOUT):
            _degrade(key.func_name, "lock_timeout", None)
            _release(claim)
            return claim
        return _take_existing_or_compile(claim, key)
    except Exception as exc:
        _degrade(key.func_name, "claim", exc)
        _release(claim)
        return claim


def _install_payload(entry: Path, obj_path: Path) -> None:
    """Copy ``.o`` and same-stem ``.json`` under their original names."""
    obj_path = Path(obj_path)
    json_path = obj_path.with_suffix(".json")
    if obj_path.suffix != ".o" or not obj_path.is_file():
        raise OSError(f"kernel object is missing: {obj_path}")
    if not json_path.is_file():
        raise OSError(f"kernel json is missing: {json_path}")
    tmp_obj = entry / f".{obj_path.name}.tmp"
    tmp_json = entry / f".{json_path.name}.tmp"
    final_obj = entry / obj_path.name
    final_json = entry / json_path.name
    try:
        shutil.copyfile(obj_path, tmp_obj)
        shutil.copyfile(json_path, tmp_json)
        os.replace(tmp_obj, final_obj)
        os.replace(tmp_json, final_json)
    finally:
        for tmp in (tmp_obj, tmp_json):
            try:
                tmp.unlink()
            except OSError:
                pass
    # A compile-visible change the key cannot see (e.g. a CodeGen change under the same pypto
    # version) yields a different object stem. Leaving the old pair behind would make
    # ``_payload_object`` see two objects and treat the entry as permanently corrupt.
    keep = {final_obj.name, final_json.name}
    for stale in entry.iterdir():
        if stale.name in keep or stale.name.startswith(".") or stale.suffix not in (".o", ".json"):
            continue
        try:
            stale.unlink()
        except OSError as exc:
            _log_warn(f"kernel disk cache could not remove stale payload {stale}: {exc}")


def store(claim: Optional[CacheClaim], obj_path: Path) -> None:
    """Copy the payload and release the writer lock. Failures are logged, not raised."""
    if claim is None or not claim.holds_lock() or claim._entry is None:
        return
    try:
        obj_path = Path(obj_path)
        if not obj_path.with_suffix(".json").is_file():
            # Cloud builds emit only the object, while the deploy consumer needs the sidecar.
            # This is a known non-applicable build, not a cache failure worth a warning.
            _log_debug(
                f"kernel disk cache not stored for {claim._func_name}: reason=no_sidecar "
                f"(object={obj_path.name})"
            )
            _record_degrade("no_sidecar")
            return
        _install_payload(claim._entry, obj_path)
    except Exception as exc:
        _degrade(claim._func_name, "store", exc)
    finally:
        _release(claim)


def abort(claim: Optional[CacheClaim]) -> None:
    """Release the writer lock without publishing a payload."""
    if claim is None:
        return
    _release(claim)


def cache_hit(
    wrapper: Any,
    in_tensors: list,
    input_tensor_defs: list,
    non_tensor_values: dict[str, Any],
) -> CacheSession:
    """Resolve a cached artifact, or record the key for :func:`cache_insert`.

    A truthy session means the artifact is available through :func:`cache_get`.
    A falsy session with ``key`` set means this process must compile; the writer
    lock is only taken later, when :func:`cache_insert` publishes the result.
    """
    session = CacheSession()
    if not _cache_applicable():
        return session
    key = compute_key(wrapper, in_tensors, input_tensor_defs, non_tensor_values)
    if key is None:
        return session
    hit = lookup(key)
    if hit is not None:
        session.path = hit
    else:
        session.key = key
    return session


def cache_get(session: CacheSession) -> Path:
    """Artifact path recorded by :func:`cache_hit`."""
    assert session.path is not None
    return session.path


def cache_insert(session: CacheSession, obj_path: Path) -> None:
    """Publish ``obj_path`` under the entry lock, keeping an existing payload.

    Compilation runs without the cross-process lock, so two cold starts may both
    build the same key. This method serializes only publication: the first writer
    installs its payload; later writers see ``reuse_path`` and keep it.
    """
    if session.key is None:
        return
    claim = begin_compile(session.key)
    try:
        if claim.reuse_path is not None:
            return
        store(claim, obj_path)
    finally:
        abort(claim)


def kernel_cache_stats() -> dict[str, Any]:
    """Process-local hit / miss / degrade counters (design 4.7)."""
    with _STATS_LOCK:
        return {
            "hit": _STATS["hit"],
            "miss": _STATS["miss"],
            "degrade": _STATS["degrade"],
            "degrade_reasons": dict(_STATS["degrade_reasons"]),
        }


def clear_kernel_cache() -> None:
    """Remove every on-disk entry and reset the process-local counters.

    This is an explicit maintenance entry, not safe against another process compiling
    into the same root concurrently: removing a held ``.lock`` breaks the inode-based
    flock protocol. Call it only when no other process is building.
    """
    root = _cache_root() / "kernels"
    try:
        if root.exists():
            shutil.rmtree(root)
    except OSError as exc:
        _log_warn(f"kernel disk cache clear failed for {root}: {exc}")
        raise
    _reset_stats()
