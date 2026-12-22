"""Expressions, parameters and the planegcs solver backend."""

import math

import pytest

from morphe import (
    Angle,
    Arc,
    Circle,
    Coincident,
    Collinear,
    Concentric,
    ConstraintType,
    Diameter,
    Distance,
    DistanceX,
    DistanceY,
    Equal,
    ExpressionError,
    Fixed,
    Horizontal,
    Length,
    Line,
    MidpointConstraint,
    Parallel,
    Perpendicular,
    Point,
    Point2D,
    PointOn,
    PointRef,
    PointType,
    Radius,
    SketchConstraint,
    SketchDocument,
    SolverStatus,
    Spline,
    Symmetric,
    Tangent,
    Vertical,
    evaluate,
    parameter_names,
    validate_sketch,
)
from morphe.adapter import ConstraintError

pytest.importorskip("planegcs")
from morphe.solver import change_parameters, solve_sketch  # noqa: E402

S, E, C, M = PointType.START, PointType.END, PointType.CENTER, PointType.MIDPOINT


def P(e, t=C, i=None):
    return PointRef(e, t, index=i)


# --- expressions -----------------------------------------------------------


@pytest.mark.parametrize("text, want", [
    ("w/2 - 1", 9.0), ("-w", -20.0), ("2*(w+h)", 60.0), ("w**2", 400.0), ("sin(30)", 0.5),
    ("atan(1)", 45.0), ("max(w, h, 3)", 20.0), ("pi", math.pi), ("1e-3", 1e-3),
])
def test_evaluate(text, want):
    assert evaluate(text, {"w": 20, "h": 10}) == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("text", [
    "", "w +", "q", "__import__('os')", "w.real", "[1]", "w if h else 1", "1/0", "sqrt(-1)",
    "(-1)**0.5", "1e308*10", "'a'", "True", "sin(w, h)", "lambda: 1", "9**9**9**9", "sin",
    "(" * 500 + "1" + ")" * 500,
])
def test_evaluate_rejects(text):
    with pytest.raises(ExpressionError):
        evaluate(text, {"w": 20, "h": 10})


def test_parameter_names():
    assert parameter_names("max(w, 2*h) + pi") == {"w", "h"}


def test_set_parameters_is_all_or_nothing():
    d = SketchDocument()
    d.add_primitive(Circle(radius=1))
    d.add_constraint(Radius("C0", 5, expression="d/2"))
    d.set_parameters(d=12)
    assert d.constraints[0].value == 6
    assert validate_sketch(d).is_valid
    with pytest.raises(ExpressionError):
        d.set_parameters(sin=3)
    d.constraints[0].expression = "d/k"
    with pytest.raises(ExpressionError):
        d.set_parameters(d=20)
    assert d.parameters == {"d": 12.0} and d.constraints[0].value == 6
    assert not validate_sketch(d).is_valid


def test_validation_flags_a_stale_value():
    d = SketchDocument(parameters={"d": 12.0})
    d.add_primitive(Circle(radius=1))
    d.add_constraint(Radius("C0", 5, expression="d/2"))
    assert [i.code for i in validate_sketch(d).errors] == ["CONST_STALE_VALUE"]


# --- solver ----------------------------------------------------------------


def rectangle(w=38.0, h=21.0, skew=0.7):
    """A crudely drawn rectangle whose lower left corner belongs at the origin."""
    q = [Point2D(0.3, -0.2), Point2D(w, skew), Point2D(w + skew, h), Point2D(-skew, h + 0.4)]
    d = SketchDocument(parameters={"w": 40.0, "h": 20.0})
    for i in range(4):
        d.add_primitive(Line(start=q[i], end=q[(i + 1) % 4]))
    for i in range(4):
        d.add_constraint(Coincident(P(f"L{i}", E), P(f"L{(i + 1) % 4}", S)))
    d.add_constraint(Horizontal("L0"))
    d.add_constraint(Horizontal("L2"))
    d.add_constraint(Vertical("L1"))
    d.add_constraint(Vertical("L3"))
    d.add_constraint(DistanceX(P("L0", S), 0))
    d.add_constraint(DistanceY(P("L0", S), 0))
    d.add_constraint(Length("L0", 40, expression="w", id="width"))
    d.add_constraint(Length("L1", 20, expression="h", id="height"))
    return d


def test_rectangle_fully_constrained():
    d = rectangle()
    before = d.primitives["L0"].end
    r = solve_sketch(d)
    print(r.status, r.degrees_of_freedom, r.max_residual, r.max_move)
    assert r.status == SolverStatus.FULLY_CONSTRAINED and r.free == []
    e = r.document.primitives["L1"].end
    assert (e.x, e.y) == pytest.approx((40, 20), abs=1e-9)
    assert d.primitives["L0"].end == before  # input untouched


def test_free_coordinates_are_named():
    d = rectangle()
    d.remove_constraint("height")
    r = solve_sketch(d)
    assert r.degrees_of_freedom == 1 and r.status == SolverStatus.UNDER_CONSTRAINED
    assert set(r.free) == {"L1.end.y", "L2.start.y", "L2.end.y", "L3.start.y"}


def test_redundant_and_conflicting():
    d = rectangle()
    d.add_constraint(Length("L2", 40, id="again"))
    r = solve_sketch(d)
    assert r.converged and r.status == SolverStatus.OVER_CONSTRAINED and r.redundant
    d.get_constraint("again").value = 45
    r = solve_sketch(d)
    assert not r.converged and r.status == SolverStatus.INCONSISTENT and r.unsatisfied


def test_redundancy_is_not_blamed_on_fixed_reference_geometry():
    """A line symmetric about a fixed vertical axis is horizontal already."""
    d = SketchDocument()
    d.add_primitive(Line(start=Point2D(0, 0), end=Point2D(0, 10), construction=True))
    d.add_primitive(Line(start=Point2D(-4, 1), end=Point2D(5, 1)))
    for c in (Fixed("L0", id="axis"), Symmetric(P("L1", S), P("L1", E), "L0", id="sym"),
              Horizontal("L1", id="hor"), Length("L1", 8, id="len"), DistanceY(P("L1", S), 2)):
        d.add_constraint(c)
    r = solve_sketch(d)
    print(r.status, r.redundant)
    assert r.converged and r.degrees_of_freedom == 0 and r.redundant
    assert set(r.redundant) <= {"sym", "hor"}


def test_fixed_arc_and_contradictory_fixes():
    d = SketchDocument()
    d.add_primitive(Arc(center=Point2D(1, 1), start_point=Point2D(4, 1), end_point=Point2D(1, 4)))
    d.add_constraint(Fixed("A0"))
    r = solve_sketch(d)
    assert r.status == SolverStatus.FULLY_CONSTRAINED and r.max_move < 1e-9
    d.add_primitive(Point(position=Point2D(0, 0)))
    d.add_primitive(Point(position=Point2D(1, 0)))
    for c in (Fixed("P0"), Fixed("P1"), Coincident(P("P0"), P("P1"))):
        d.add_constraint(c)
    with pytest.raises(ConstraintError, match="different places"):
        solve_sketch(d)


def test_change_parameters_walks_there():
    r = change_parameters(solve_sketch(rectangle()).document, w=5, h=200)
    e = r.document.primitives["L1"].end
    assert r.converged and (e.x, e.y) == pytest.approx((5, 200), abs=1e-8)


@pytest.mark.parametrize("ccw", [True, False])
def test_slot_with_tangent_ends(ccw):
    """Dimensions: overall length 30, width 8. End arcs must stay on the outside."""
    f = 1 if ccw else -1  # drawn counter-clockwise or clockwise
    d = SketchDocument()
    d.add_primitive(Line(start=Point2D(-10, -4.3 * f), end=Point2D(10, -4 * f)))
    d.add_primitive(Arc(center=Point2D(11, 0), start_point=Point2D(11, -4 * f),
                        end_point=Point2D(11, 4 * f), ccw=ccw))
    d.add_primitive(Line(start=Point2D(10, 4 * f), end=Point2D(-10, 4 * f)))
    d.add_primitive(Arc(center=Point2D(-10.5, 0), start_point=Point2D(-10.5, 4 * f),
                        end_point=Point2D(-10.5, -4 * f), ccw=ccw))
    ring = ["L0", "A0", "L1", "A1"]
    for i in range(4):
        a, b = ring[i], ring[(i + 1) % 4]
        d.add_constraint(Coincident(P(a, E), P(b, S)))
        d.add_constraint(Tangent(a, b))
    d.add_constraint(Horizontal("L0"))
    d.add_constraint(Radius("A0", 4))
    d.add_constraint(DistanceY(P("A0"), 0))
    d.add_constraint(DistanceX(P("A0"), 11))
    d.add_constraint(DistanceX(P("A1"), -11))
    r = solve_sketch(d)
    assert r.degrees_of_freedom == 1 and "A1.radius" in r.free  # it can still taper
    d.add_constraint(Equal("A0", "A1"))
    r = solve_sketch(d)
    print("ccw", ccw, r.status, r.degrees_of_freedom, r.free, r.redundant)
    a = r.document.primitives["A0"]
    assert r.status == SolverStatus.FULLY_CONSTRAINED
    assert a.midpoint.x == pytest.approx(15, abs=1e-7) and a.radius == pytest.approx(4)
    assert abs(a.sweep_angle) == pytest.approx(math.pi, abs=1e-7)


def test_point_to_line_distance_point_on_and_angle():
    d = SketchDocument()
    d.add_primitive(Line(start=Point2D(0, 0), end=Point2D(20, 0)))
    d.add_primitive(Line(start=Point2D(0, 0), end=Point2D(15, 9)))
    d.add_primitive(Circle(center=Point2D(8, 11), radius=2))
    d.add_primitive(Point(position=Point2D(10, 11)))
    for c in (Fixed("L0"), Coincident(P("L0", S), P("L1", S)), Angle("L0", "L1", 30),
              Length("L1", 20), Distance(P("C0"), "L1", 5), DistanceX(P("C0"), 8),
              Diameter("C0", 4), PointOn(P("P0"), "C0"), DistanceY(P("P0"), 0, P("C0"))):
        d.add_constraint(c)
    r = solve_sketch(d)
    q = r.document.primitives
    assert r.status == SolverStatus.FULLY_CONSTRAINED, (r.free, r.redundant)
    assert (q["L1"].end.x, q["L1"].end.y) == pytest.approx((20 * math.cos(math.pi / 6), 10))
    u = q["L1"].direction.normalized()
    assert abs(u.cross(q["C0"].center - q["L1"].start)) == pytest.approx(5)
    assert q["P0"].position.x == pytest.approx(10)
    d.get_constraint([c.id for c in d.constraints if c.value == 30][0]).value = -30
    e = solve_sketch(d).document.primitives["L1"].end
    assert e.y == pytest.approx(-10)  # negative = clockwise


def test_symmetric_elements_pair_the_right_ends():
    d = SketchDocument()
    d.add_primitive(Line(start=Point2D(0, -5), end=Point2D(0, 5), construction=True))
    d.add_primitive(Line(start=Point2D(3, 0), end=Point2D(8, 4)))
    d.add_primitive(Line(start=Point2D(-7, 4), end=Point2D(-3, 1)))  # drawn the other way round
    d.add_primitive(Circle(center=Point2D(4, -3), radius=1))
    d.add_primitive(Circle(center=Point2D(-4.4, -3), radius=1.3))
    for c in (Fixed("L0"), Fixed("L1"), Fixed("C0"), Symmetric("L1", "L2", "L0"),
              Symmetric("C0", "C1", "L0")):
        d.add_constraint(c)
    r = solve_sketch(d)
    q = r.document.primitives
    assert r.status == SolverStatus.FULLY_CONSTRAINED, (r.free, r.redundant)
    assert (q["L2"].start.x, q["L2"].start.y) == pytest.approx((-8, 4))
    assert (q["C1"].center.x, q["C1"].radius) == pytest.approx((-4, 1))


@pytest.mark.parametrize("gap, want", [(9.0, 10.0), (4.5, 4.0)])
def test_circle_tangency_follows_the_drawing(gap, want):
    d = SketchDocument()
    d.add_primitive(Circle(center=Point2D(0, 0), radius=7))
    d.add_primitive(Circle(center=Point2D(gap, 0), radius=3))
    for c in (Fixed("C0"), Radius("C1", 3), DistanceY(P("C1"), 0), Tangent("C0", "C1")):
        d.add_constraint(c)
    r = solve_sketch(d)
    assert r.converged and r.document.primitives["C1"].center.x == pytest.approx(want)


def test_remaining_constraint_types_and_spline():
    d = SketchDocument()
    d.add_primitive(Line(start=Point2D(0, 0), end=Point2D(10, 0)))  # L0 fixed
    d.add_primitive(Line(start=Point2D(12, .4), end=Point2D(17, .3)))  # L1 collinear, equal
    d.add_primitive(Line(start=Point2D(0, 0), end=Point2D(.5, 6)))  # L2 perpendicular
    d.add_primitive(Line(start=Point2D(1, 6), end=Point2D(8, 6.5)))  # L3 parallel
    d.add_primitive(Point(position=Point2D(4, 1)))  # P0 midpoint of L0
    d.add_primitive(Circle(center=Point2D(5, 1), radius=2))  # C0 centred on the midpoint of L0
    d.add_primitive(Arc(center=Point2D(5, 0), start_point=Point2D(8, 0),
                        end_point=Point2D(5, 3), ccw=True))  # A0 concentric with C0
    d.add_primitive(Spline(control_points=[Point2D(10, 0), Point2D(12, 1), Point2D(14, 3),
                                           Point2D(15, 6)], knots=[0, 0, 0, 0, 1, 1, 1, 1]))
    for c in (Fixed("L0"), Collinear("L0", "L1"), Equal("L0", "L1"), DistanceX(P("L1", S), 12),
              Coincident(P("L2", S), P("L0", S)), Perpendicular("L0", "L2"), Length("L2", 6),
              Coincident(P("L3", S), P("L2", E)), Parallel("L3", "L0"), Length("L3", 7),
              MidpointConstraint(P("P0"), "L0"), Coincident(P("C0"), P("L0", M)), Radius("C0", 2),
              Concentric("C0", "A0"), Radius("A0", 3), DistanceY(P("A0", S), 0),
              DistanceX(P("A0", E), 5), Coincident(P("S0", S), P("L0", E)),
              Tangent("L0", "S0"), DistanceX(P("S0", PointType.CONTROL, 1), 12),
              DistanceX(P("S0", PointType.CONTROL, 2), 14), DistanceX(P("S0", E), 15),
              DistanceY(P("S0", PointType.CONTROL, 2), 3), DistanceY(P("S0", E), 6)):
        d.add_constraint(c)
    r = solve_sketch(d)
    q = r.document.primitives
    print(r.status, r.free, r.redundant)
    assert r.converged and r.degrees_of_freedom == 0
    assert (q["L1"].end.x, q["L1"].end.y) == pytest.approx((22, 0), abs=1e-8)
    assert (q["L3"].end.x, q["L3"].end.y) == pytest.approx((7, 6), abs=1e-8)
    assert q["P0"].position.x == pytest.approx(5) and q["C0"].center.x == pytest.approx(5)
    assert q["S0"].control_points[1].y == pytest.approx(0, abs=1e-8)


def test_every_constraint_type_is_handled():
    """A new ConstraintType must be added to the solver, not silently ignored."""
    import inspect

    from morphe import solver
    src = inspect.getsource(solver)
    missing = [t.name for t in ConstraintType if f"CT.{t.name}" not in src]
    assert missing == []


def test_errors_name_the_constraint():
    d = rectangle()
    d.constraints.append(SketchConstraint("bad", ConstraintType.RADIUS, ["L0"], 3))
    with pytest.raises(ConstraintError, match="bad.*L0 is a Line"):
        solve_sketch(d)
