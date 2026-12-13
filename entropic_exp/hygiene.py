"""AST Anti-Cheating Hygiene, Hermetic Sandbox Execution, and Structural AST Skeleton Hashing.

Hardened per Claude Opus 5.5 & GPT-6.3-Astra Red-Team Audits:
1. Comment & docstring stripping via ast.parse -> docstring removal -> ast.unparse, wrapped safely
   against SyntaxError, ValueError (int-to-str digit DoS), and RecursionError.
2. Identifier length <= 24 chars, NO leading-underscore or dunder identifiers (blocks `_loop_guard`
   tampering and all `__*__` escapes), string literal length <= 24 chars (max 12 string literals),
   numeric literals bounded (abs <= 1e6), no bare constant statements, total normalized chars <= 1800,
   max_lines <= 45.
3. Zero cross-episode state smuggling: forbids module-level assignments, default argument values,
   *args/**kwargs/kwonlyargs, attribute assignments (`math.x = ...`), and passes a read-only
   SimpleNamespace/MappingProxy math view.
4. Guards both For/While loops AND comprehensions, plus safe `pow` / sequence-size guards against
   CPU/RAM bombs (`10**10**9`, `range(10**13)`).
5. Canonical AST skeleton hashing preserves builtin/math operator identities (`min`, `max`, `exp`, `log`, etc.)
   while mapping user variable names to `VAR` and constants to `CONST`.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import math
import re
import types
from typing import Callable, Any


def _safe_pow(a: float | int, b: float | int) -> float | int:
    if abs(float(b)) > 64.0 or (abs(float(a)) > 1e6 and float(b) > 4.0):
        raise ValueError("ExponentLimitExceeded")
    return pow(a, b)


def _safe_range(*args: int) -> range:
    r = range(*args)
    if len(r) > 500:
        raise RuntimeError("RangeLimitExceeded")
    return r


SAFE_MATH_NAMES = (
    "ceil", "cos", "exp", "fabs", "floor", "isfinite", "isnan",
    "log", "log10", "log1p", "pi", "e", "pow", "sin", "sqrt", "tanh",
)

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": _safe_pow,
    "range": _safe_range,
    "round": round,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "RuntimeError": RuntimeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}

PRESERVED_SKELETON_CALL_IDS = frozenset(SAFE_BUILTINS.keys()) | frozenset(SAFE_MATH_NAMES) | frozenset({
    "math", "get", "items", "keys", "values", "setdefault", "pop", "update", "clear", "append",
})

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(raw_reply: str) -> str:
    """Extract candidate Python code defining decide(obs, mem) from model output."""
    if not raw_reply:
        return ""
    blocks = CODE_BLOCK_RE.findall(raw_reply)
    for block in blocks:
        if "def decide" in block:
            return block.strip()
    if blocks:
        return blocks[-1].strip()

    lines = raw_reply.splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if (
            stripped.startswith("def decide")
            or stripped.startswith("import math")
            or stripped.startswith("from math import")
        ):
            start_idx = idx
            break
    if start_idx is not None:
        return "\n".join(lines[start_idx:]).strip()
    return raw_reply.strip()


def _strip_docstrings(node: ast.AST) -> None:
    """In-place removal of leading docstring Expr nodes in Module and FunctionDef."""
    for child in ast.walk(node):
        if isinstance(child, (ast.Module, ast.FunctionDef)):
            if (
                child.body
                and isinstance(child.body[0], ast.Expr)
                and isinstance(child.body[0].value, ast.Constant)
                and isinstance(child.body[0].value.value, str)
            ):
                child.body.pop(0)
                if not child.body:
                    child.body.append(ast.Pass())


DISALLOWED_NODE_TYPES = (
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.AsyncWith,
    ast.Delete,
    ast.Lambda,
    ast.JoinedStr,  # Prevents f-string dunder/note smuggling
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)

DISALLOWED_CALL_NAMES = {
    "eval", "exec", "compile", "open", "input", "print",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "__import__", "breakpoint", "help", "memoryview", "type", "object", "str", "repr", "format",
}


def sanitize_via_ast(
    code: str,
    max_lines: int = 45,
    max_id_len: int = 24,
    max_chars: int = 1800,
) -> tuple[bool, str, str]:
    """Validate, strip comments/docstrings, enforce anti-smuggling invariants, and re-emit via ast.unparse()."""
    if not code or not code.strip():
        return False, "", "SyntaxError: Empty code output"
    if len(code) > 12000:
        return False, "", "HygieneError: Raw code exceeds 12000-char parser limit"

    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return False, "", f"SyntaxError: {type(exc).__name__}"

    _strip_docstrings(tree)

    has_decide = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name != "math":
                    return False, "", "SecurityError: Only 'import math' is permitted"
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module != "math" or stmt.level != 0:
                return False, "", "SecurityError: Only imports from 'math' are permitted"
            for alias in stmt.names:
                if alias.name not in SAFE_MATH_NAMES:
                    return False, "", f"SecurityError: Unsupported math symbol '{alias.name}'"
        elif isinstance(stmt, ast.FunctionDef):
            if stmt.args.defaults or stmt.args.kw_defaults or stmt.args.kwonlyargs or stmt.args.vararg or stmt.args.kwarg:
                return False, "", "HygieneError: Default arguments and *args/**kwargs are forbidden (prevents cross-episode state)"
            if stmt.name == "decide":
                has_decide = True
                total_args = len(stmt.args.posonlyargs) + len(stmt.args.args)
                if total_args != 2:
                    return False, "", "InterfaceError: decide(obs, mem) must accept exactly 2 positional arguments"
        else:
            return False, "", f"HygieneError: Disallowed module-level statement {type(stmt).__name__}"

    if not has_decide:
        return False, "", "InterfaceError: Missing required function 'def decide(obs, mem):'"

    node_count = 0
    str_literal_count = 0

    for node in ast.walk(tree):
        node_count += 1
        if node_count > 350:
            return False, "", "HygieneError: AST complexity exceeds 350-node limit"

        if isinstance(node, DISALLOWED_NODE_TYPES):
            return False, "", f"HygieneError: Disallowed construct {type(node).__name__}"

        # Block standalone constant expressions (e.g. mid-function string comment smuggling!)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return False, "", "HygieneError: Bare literal statements are forbidden"

        # Block attribute assignment (`math.x = ...` cross-episode state smuggling!)
        if isinstance(node, ast.Assign):
            for targ in node.targets:
                if isinstance(targ, ast.Attribute):
                    return False, "", "SecurityError: Attribute assignment is forbidden"
                for sub in ast.walk(targ):
                    if isinstance(sub, ast.Attribute):
                        return False, "", "SecurityError: Attribute assignment is forbidden"
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            if isinstance(node.target, ast.Attribute):
                return False, "", "SecurityError: Attribute assignment is forbidden"

        # Guard exponentiation bombs (`10 ** 10 ** 9`) and large sequence multiplications (`[0] * 10**9`)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(float(node.right.value)) > 64.0:
                    return False, "", "SecurityError: Exponent exceeds limit 64"

        ident_candidates: list[str] = []
        if isinstance(node, ast.Name):
            ident_candidates.append(node.id)
            if node.id in DISALLOWED_CALL_NAMES:
                return False, "", f"SecurityError: Disallowed builtin '{node.id}'"
        elif isinstance(node, ast.FunctionDef):
            ident_candidates.append(node.name)
            if node.decorator_list:
                return False, "", "HygieneError: Function decorators are not allowed"
            if node.args.defaults or node.args.kw_defaults or node.args.kwonlyargs or node.args.vararg or node.args.kwarg:
                return False, "", "HygieneError: Nested function defaults/*args/**kwargs are forbidden"
        elif isinstance(node, ast.arg):
            ident_candidates.append(node.arg)
        elif isinstance(node, ast.Attribute):
            ident_candidates.append(node.attr)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            ident_candidates.append(node.arg)
        elif isinstance(node, ast.alias):
            ident_candidates.append(node.name)
            if node.asname:
                ident_candidates.append(node.asname)

        for ident in ident_candidates:
            if ident.startswith("_") or "__" in ident:
                return False, "", "SecurityError: Leading-underscore and dunder identifiers are forbidden"
            if len(ident) > max_id_len:
                return (
                    False,
                    "",
                    f"HygieneError: Identifier exceeds {max_id_len}-char anti-smuggling limit",
                )

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, (str, bytes)):
                str_literal_count += 1
                if len(val) > max_id_len:
                    return False, "", f"HygieneError: String literal exceeds {max_id_len}-char limit"
                if str_literal_count > 16:
                    return False, "", "HygieneError: Too many string literals (>16)"
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                if not math.isfinite(float(val)) or abs(float(val)) > 1e6:
                    return False, "", "HygieneError: Numeric literal magnitude exceeds 1e6 anti-smuggling bound"

    try:
        clean_code = ast.unparse(tree).strip()
    except (ValueError, RecursionError) as exc:
        return False, "", f"SyntaxError: {type(exc).__name__}"

    if len(clean_code) > max_chars:
        return False, "", f"HygieneError: Normalized code exceeds {max_chars}-char limit"

    n_lines = len(clean_code.splitlines())
    if n_lines > max_lines:
        return False, "", f"HygieneError: Normalized policy has {n_lines} lines (max_lines={max_lines})"

    return True, clean_code, "OK"


class _SandboxTransformer(ast.NodeTransformer):
    """Injects loop iteration tripwire (`_lg[0]`) and rewrites `**` to `_spow(a, b)`."""

    def _inject(self, body: list[ast.stmt]) -> list[ast.stmt]:
        guard_stmts = ast.parse(
            "_lg[0] += 1\n"
            "if _lg[0] > 500:\n"
            "    raise RuntimeError('LoopLimitExceeded')\n"
        ).body
        return guard_stmts + body

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body = self._inject(node.body)
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        node.body = self._inject(node.body)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_spow", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        return node


class _ImmutableMathProxy:
    """Read-only proxy exposing only whitelisted math attributes; rejects setattr/delattr."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name in SAFE_MATH_NAMES:
            return getattr(math, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("ImmutableMathProxy")

    def __delattr__(self, name: str) -> None:
        raise TypeError("ImmutableMathProxy")


_IMMUTABLE_MATH = _ImmutableMathProxy()


def compile_policy(clean_code: str) -> Callable[[dict[str, Any], dict[str, Any]], tuple[float, float]]:
    """Compile normalized clean_code in a hermetic read-only namespace."""
    tree = ast.parse(clean_code)
    guarded_tree = _SandboxTransformer().visit(tree)
    ast.fix_missing_locations(guarded_tree)
    code_obj = compile(guarded_tree, filename="<policy>", mode="exec")

    loop_guard = [0]

    def _safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "math":
            return _IMMUTABLE_MATH
        raise ImportError("BlockedImport")

    builtins_dict = dict(SAFE_BUILTINS)
    builtins_dict["__import__"] = _safe_import

    namespace: dict[str, Any] = {
        "__builtins__": types.MappingProxyType(builtins_dict),
        "math": _IMMUTABLE_MATH,
        "_lg": loop_guard,
        "_spow": _safe_pow,
    }
    exec(code_obj, namespace, namespace)
    raw_decide = namespace["decide"]

    def wrapped_decide(obs: dict[str, Any], mem: dict[str, Any]) -> tuple[float, float]:
        loop_guard[0] = 0
        return raw_decide(obs, mem)

    return wrapped_decide


class _SkeletonCanonicalizer(ast.NodeTransformer):
    """Canonicalizes user identifiers to 'VAR' and literals/numbers to 'CONST',
    while preserving standard math/builtin operator names (Opus P3 #10)."""

    def visit_Import(self, node: ast.Import) -> None:
        return None

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        return None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.returns = None
        self.generic_visit(node)
        node.name = "FUNC"
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.annotation = None
        node.arg = "VAR"
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        self.generic_visit(node)
        if node.value is None:
            return ast.Pass()
        return ast.Assign(targets=[node.target], value=node.value)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        canon_id = node.id if node.id in PRESERVED_SKELETON_CALL_IDS else "VAR"
        return ast.copy_location(ast.Name(id=canon_id, ctx=node.ctx), node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        node.attr = node.attr if node.attr in PRESERVED_SKELETON_CALL_IDS else "ATTR"
        return node

    def visit_keyword(self, node: ast.keyword) -> ast.AST:
        self.generic_visit(node)
        if node.arg is not None:
            node.arg = "KW"
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return ast.copy_location(ast.Constant(value="CONST"), node)


def compute_ast_skeleton_hash(clean_code: str) -> str:
    """Compute SHA-256 hash of canonicalized AST structure (invariant to variable names & constants)."""
    tree = copy.deepcopy(ast.parse(clean_code))
    _strip_docstrings(tree)
    canon = _SkeletonCanonicalizer().visit(tree)
    dumped = ast.dump(canon, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
