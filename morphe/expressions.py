"""Safe arithmetic expressions over named parameters.

An expression is what a designer types into a CAD dimension box: numbers, parameter
names, ``+ - * / **``, parentheses, and a few functions. Trigonometric functions take
and return degrees, matching the ANGLE constraint. Nothing else is accepted, so a sketch
file can never run code.
"""

import ast
import math
import re
from collections.abc import Callable, Mapping

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sin": lambda a: math.sin(math.radians(a)),
    "cos": lambda a: math.cos(math.radians(a)),
    "tan": lambda a: math.tan(math.radians(a)),
    "asin": lambda v: math.degrees(math.asin(v)),
    "acos": lambda v: math.degrees(math.acos(v)),
    "atan": lambda v: math.degrees(math.atan(v)),
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
}
_CONSTANTS = {"pi": math.pi}
RESERVED_NAMES = frozenset(_FUNCTIONS) | frozenset(_CONSTANTS)
_BINARY: dict[type, Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}


class ExpressionError(ValueError):
    """The expression is malformed, uses an unknown name, or has no finite value."""


def is_valid_parameter_name(name: str) -> bool:
    """Letters, digits and underscores, starting with a letter, and not a function name."""
    return bool(_NAME.match(name)) and name not in RESERVED_NAMES


def _parse(expression: str) -> ast.expr:
    if len(expression) > 1000:
        raise ExpressionError("expression longer than 1000 characters")
    try:
        return ast.parse(expression.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise ExpressionError(f"cannot parse {expression!r}: {e}") from e


def parameter_names(expression: str) -> set[str]:
    """Names of the parameters an expression depends on."""
    return {
        n.id for n in ast.walk(_parse(expression)) if isinstance(n, ast.Name)
    } - RESERVED_NAMES


def evaluate(expression: str, parameters: Mapping[str, float] | None = None) -> float:
    """Evaluate an expression. Raises ExpressionError rather than returning a non-finite value."""
    values = parameters or {}

    def ev(n: ast.AST) -> float:
        if (
            isinstance(n, ast.Constant)
            and isinstance(n.value, int | float)
            and not isinstance(n.value, bool)
        ):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in _CONSTANTS:
                return _CONSTANTS[n.id]
            if n.id in values:
                return float(values[n.id])
            raise ExpressionError(f"unknown parameter {n.id!r} in {expression!r}")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub | ast.UAdd):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and type(n.op) in _BINARY:
            return float(_BINARY[type(n.op)](ev(n.left), ev(n.right)))
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in _FUNCTIONS
            and not n.keywords
        ):
            return float(_FUNCTIONS[n.func.id](*[ev(a) for a in n.args]))
        raise ExpressionError(f"{type(n).__name__} is not allowed in {expression!r}")

    try:
        v = ev(_parse(expression))
    except ExpressionError:
        raise
    except (ArithmeticError, ValueError, TypeError, RecursionError) as e:
        raise ExpressionError(f"cannot evaluate {expression!r}: {e}") from e
    if isinstance(v, complex) or not math.isfinite(v):
        raise ExpressionError(f"{expression!r} has no finite real value")
    return v
