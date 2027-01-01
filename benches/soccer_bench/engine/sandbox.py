"""Strict deterministic sandbox for AI-submitted pure-Python soccer controllers.

Enforces:
- Zero imports outside `math`
- No file/network/OS access, no exec/eval, no dunder attribute escape
- Per-tick wall-clock timeout (plus SIGALRM guard on main thread)
"""

from __future__ import annotations

import ast
import copy
import math
import signal
import threading
import time
from typing import Any, Callable, Dict, List


class SandboxError(Exception):
    """Base error for sandbox failures."""


class SandboxViolation(SandboxError):
    """Raised when controller source violates static security rules."""


class SandboxTimeout(SandboxError):
    """Raised when a controller tick exceeds its time budget."""


ALLOWED_IMPORTS = {"math"}

FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
    "memoryview",
    "type",
    "object",
}

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


def _safe_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level != 0 or name not in ALLOWED_IMPORTS:
        raise SandboxViolation(f"Import of {name!r} is forbidden; only 'math' is allowed.")
    return math


def validate_controller_source(source: str) -> ast.Module:
    """Parse and statically audit controller source code."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise SandboxViolation(f"Syntax error in controller: {exc}") from exc

    has_decide = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "decide":
            has_decide = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    raise SandboxViolation(f"Forbidden import: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or node.module not in ALLOWED_IMPORTS:
                raise SandboxViolation(f"Forbidden from-import: {node.module!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise SandboxViolation(f"Forbidden dunder attribute access: {node.attr!r}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                raise SandboxViolation(f"Forbidden dunder identifier: {node.id!r}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise SandboxViolation(f"Forbidden builtin call: {node.func.id!r}")

    if not has_decide:
        raise SandboxViolation("Controller must define a top-level `decide(obs)` function.")
    return tree


class SandboxedController:
    """Wraps a validated pure-Python `decide(obs)` controller with timeout & fault isolation."""

    def __init__(self, source: str, name: str = "bot", timeout_ms: float = 25.0) -> None:
        self.name = name
        self.timeout_s = max(0.002, timeout_ms / 1000.0)
        self.faults = 0
        self.timeouts = 0
        self.total_ticks = 0
        self.total_cpu_ms = 0.0

        tree = validate_controller_source(source)
        safe_builtins = dict(SAFE_BUILTINS)
        safe_builtins["__import__"] = _safe_import
        namespace: Dict[str, Any] = {"__builtins__": safe_builtins, "math": math}
        code = compile(tree, filename=f"<controller:{name}>", mode="exec")
        exec(code, namespace, namespace)  # noqa: S102 (audited AST + restricted builtins)
        fn = namespace.get("decide")
        if not callable(fn):
            raise SandboxViolation("`decide` is not callable.")
        self._decide: Callable[[Dict[str, Any]], Any] = fn

    def __call__(self, obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.total_ticks += 1
        obs_copy = copy.deepcopy(obs)
        use_alarm = (
            hasattr(signal, "setitimer")
            and threading.current_thread() is threading.main_thread()
        )

        def _alarm_handler(_signum: int, _frame: Any) -> None:
            raise SandboxTimeout(f"Controller {self.name!r} exceeded {self.timeout_s * 1000:.1f}ms tick limit")

        t0 = time.perf_counter()
        prev_handler = None
        try:
            if use_alarm:
                prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
                signal.setitimer(signal.ITIMER_REAL, self.timeout_s)
            result = self._decide(obs_copy)
        except SandboxTimeout:
            self.timeouts += 1
            self.faults += 1
            return []
        except Exception:
            self.faults += 1
            return []
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                if prev_handler is not None:
                    signal.signal(signal.SIGALRM, prev_handler)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.total_cpu_ms += elapsed_ms

        if not isinstance(result, list):
            self.faults += 1
            return []
        return result
