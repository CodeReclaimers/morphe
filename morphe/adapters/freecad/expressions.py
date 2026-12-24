"""Translate Morphe expressions into FreeCAD's expression language.

Morphe expressions are plain numbers: lengths in the sketch unit, angles in degrees.
FreeCAD's are quantities with units, and it refuses to add a length to a bare number. So
``width/2 + 5`` becomes ``(P.width / 2) + 5 mm``. The dimension of every sub-expression is
tracked, and a unit is attached or divided out only where the two sides disagree.

This module does not import FreeCAD.
"""

import ast
from collections.abc import Mapping
from dataclasses import dataclass

from morphe.expressions import _CONSTANTS, _FUNCTIONS, ExpressionError, _parse

LENGTH, ANGLE, NUMBER = (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)
DIMENSIONS = {"length": LENGTH, "angle": ANGLE, "number": NUMBER}


@dataclass(frozen=True)
class NativeName:
    """What a parameter is called in FreeCAD (``Params.width``) and what it measures."""

    text: str
    dimension: str = "length"  # "length", "angle" or "number"


def _unit(dim: tuple[float, float], length_unit: str) -> str:
    parts = []
    for power, unit in zip(dim, (length_unit, "deg"), strict=True):
        if power:
            parts.append(f"1 {unit}" if power == 1 else f"(1 {unit})^({power:g})")
    return " * ".join(parts)


def _coerce(
    text: str, have: tuple[float, float], want: tuple[float, float], length_unit: str
) -> str:
    if have == want:
        return text
    if have == NUMBER and want in (LENGTH, ANGLE):
        try:  # a plain number simply gets its unit
            return f"{float(text)!r} {length_unit if want == LENGTH else 'deg'}"
        except ValueError:
            pass
    if have != NUMBER:
        text = f"({text} / ({_unit(have, length_unit)}))"
    if want != NUMBER:
        text = f"({text} * {_unit(want, length_unit)})"
    return text


def _translate(
    expression: str, names: Mapping[str, NativeName], length_unit: str
) -> tuple[str, tuple[float, float]]:
    """FreeCAD text and the dimension it comes out with."""

    def go(n: ast.AST) -> tuple[str, tuple[float, float]]:
        if (
            isinstance(n, ast.Constant)
            and isinstance(n.value, int | float)
            and not isinstance(n.value, bool)
        ):
            return repr(float(n.value)), NUMBER
        if isinstance(n, ast.Name):
            if n.id in _CONSTANTS:
                return repr(_CONSTANTS[n.id]), NUMBER
            if n.id not in names:
                raise ExpressionError(f"unknown parameter {n.id!r} in {expression!r}")
            return names[n.id].text, DIMENSIONS[names[n.id].dimension]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub | ast.UAdd):
            t, d = go(n.operand)
            return (f"(-1 * {t})", d) if isinstance(n.op, ast.USub) else (t, d)
        if isinstance(n, ast.BinOp):
            a, da = go(n.left)
            b, db = go(n.right)
            if isinstance(n.op, ast.Add | ast.Sub):
                want = da if da != NUMBER else db
                a, b = (_coerce(t, d, want, length_unit) for t, d in ((a, da), (b, db)))
                return f"({a} {'+' if isinstance(n.op, ast.Add) else '-'} {b})", want
            if isinstance(n.op, ast.Mult):
                return f"({a} * {b})", (da[0] + db[0], da[1] + db[1])
            if isinstance(n.op, ast.Div):
                return f"({a} / {b})", (da[0] - db[0], da[1] - db[1])
            if isinstance(n.op, ast.Pow):
                # FreeCAD only takes unit-less powers reliably
                a, b = _coerce(a, da, NUMBER, length_unit), _coerce(b, db, NUMBER, length_unit)
                return f"({a} ^ {b})", NUMBER
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in _FUNCTIONS
            and not n.keywords
        ):
            args = [go(a) for a in n.args]
            f = n.func.id
            if f in ("sin", "cos", "tan"):
                want, result = ANGLE, NUMBER
            elif f in ("asin", "acos", "atan"):
                want, result = NUMBER, ANGLE
            elif f == "sqrt":
                want = result = NUMBER
            else:  # abs, min, max keep the dimension
                want = result = next((d for _, d in args if d != NUMBER), NUMBER)
            inner = "; ".join(_coerce(t, d, want, length_unit) for t, d in args)
            return f"{f}({inner})", result
        raise ExpressionError(f"{type(n).__name__} is not allowed in {expression!r}")

    return go(_parse(expression))


def natural_dimension(expression: str, names: Mapping[str, NativeName]) -> str:
    """What an expression measures, judged by its parameters: "length", "angle" or "number"."""
    dim = _translate(expression, names, "mm")[1]
    return next((k for k, v in DIMENSIONS.items() if v == dim), "number")


def to_freecad(
    expression: str,
    names: Mapping[str, NativeName],
    dimension: str = "length",
    length_unit: str = "mm",
) -> str:
    """FreeCAD text for a Morphe expression whose result is a ``dimension``.

    ``length_unit`` is the unit in which the Morphe numbers are meant, normally ``mm``.
    """
    text, have = _translate(expression, names, length_unit)
    return _coerce(text, have, DIMENSIONS[dimension], length_unit)
