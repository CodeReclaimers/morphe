"""Parametric transfer to FreeCAD: equations, datums, end tangency, arc direction, mirroring."""

import pytest

from morphe import (
    Arc,
    Circle,
    Coincident,
    Collinear,
    Concentric,
    Diameter,
    DistanceX,
    DistanceY,
    Fixed,
    Horizontal,
    Length,
    Line,
    Point,
    Point2D,
    PointOn,
    PointRef,
    PointType,
    Radius,
    SketchDocument,
    Spline,
    Symmetric,
    Tangent,
    evaluate,
    sketch_to_json,
)
from morphe.adapters.freecad.expressions import NativeName, natural_dimension, to_freecad
from tests.test_freecad_roundtrip import FREECAD_AVAILABLE, run_in_freecad

needs_freecad = pytest.mark.skipif(not FREECAD_AVAILABLE, reason="FreeCAD is not installed")
S, E, C = PointType.START, PointType.END, PointType.CENTER

NAMES = {
    "w": NativeName("P.w"), "h": NativeName("P.h_"), "a": NativeName("P.a", "angle"),
    "n": NativeName("P.n", "number"),
}
VALUES = {"w": 12.5, "h": 3.0, "a": 30.0, "n": 5.0}
EXPRESSIONS = [
    ("w", "length"), ("w/2 + 5", "length"), ("5 - w/2", "length"), ("-w", "length"),
    ("w + h*2 - (1 + 2)", "length"), ("n*w/pi", "length"), ("sqrt(w**2 + h**2)", "length"),
    ("w*sin(a) + h*cos(90 - a)", "length"), ("max(w, h, 4)", "length"), ("abs(h - w)", "length"),
    ("w*h/(w + h)", "length"), ("2", "length"), ("n + 1", "length"), ("w*h", "length"),
    ("atan(h/w)", "angle"), ("90 + a", "angle"), ("360/n", "angle"), ("a*(n - 1)/2", "angle"),
    ("2**(n - 1) - 0.5", "number"), ("w/h", "number"), ("w + a", "number"), ("-2**2", "number"),
]


def seg(p, q, **k):
    return Line(start=p, end=q, **k)


def in_freecad(body: str, sketch: SketchDocument | None = None) -> dict:
    head = "import json, FreeCAD as App\n" "from morphe import sketch_from_json, evaluate\n" \
        "from morphe.adapters.freecad import FreeCADAdapter\n" \
        "from morphe.adapters.freecad.expressions import NativeName, to_freecad\n"
    if sketch is not None:
        head += f"doc = sketch_from_json({sketch_to_json(sketch)!r})\n"
    return run_in_freecad(head + body)


def test_units_are_attached_where_needed():
    assert to_freecad("w/2 + 5", NAMES) == "((P.w / 2.0) + 5.0 mm)"
    assert to_freecad("90 + a", NAMES, "angle") == "(90.0 deg + P.a)"
    assert to_freecad("w", NAMES, "length", "in") == "P.w"
    assert to_freecad("w + 1", NAMES, "length", "in") == "(P.w + 1.0 in)"
    kinds = {"w/2 + 5": "length", "360/n": "number", "a*n": "angle", "atan(h/w)": "angle", "w*h": "number"}
    assert {k: natural_dimension(k, NAMES) for k in kinds} == kinds


@needs_freecad
@pytest.mark.parametrize("unit,scale", [("mm", 1.0), ("in", 25.4)])
def test_expressions_mean_the_same_in_freecad(unit, scale):
    """Same numbers, whether the lengths are meant in millimetres or inches."""
    jobs = [(to_freecad(e, NAMES, d, unit), d) for e, d in EXPRESSIONS]
    got = in_freecad(f"""
d = App.newDocument('t'); P = d.addObject('App::VarSet', 'P'); R = d.addObject('App::VarSet', 'R')
for k, t, v in (('w', 'Length', '12.5 {unit}'), ('h_', 'Length', '3 {unit}'), ('a', 'Angle', '30 deg'), ('n', 'Integer', 5)):
    P.addProperty('App::Property' + t, k); setattr(P, k, v)
out = []
for i, (text, dim) in enumerate({jobs!r}):
    k = 'r%d' % i; R.addProperty(dict(length='App::PropertyDistance', angle='App::PropertyAngle', number='App::PropertyFloat')[dim], k)
    R.setExpression(k, text); d.recompute(); v = getattr(R, k); out.append(float(getattr(v, 'Value', v)))
print(json.dumps(dict(v=out)))
""")["v"]
    for (e, dim), v in zip(EXPRESSIONS, got, strict=True):
        want = evaluate(e, VALUES) * (scale if dim == "length" else 1)
        print(f"{e:28} {dim:7} FreeCAD {v:.9g} Morphe {want:.9g}")
        assert v == pytest.approx(want, rel=1e-12)


def slot(ccw: bool) -> SketchDocument:
    """A slot off the axes: tangent ends, a datum origin and x axis, everything driven."""
    d = SketchDocument(name="slot", parameters={"w": 12.5, "half": 3.0})
    o = d.add_primitive(Point(position=Point2D(0, 0), construction=True))
    x = d.add_primitive(seg(Point2D(0, 0), Point2D(10, 0), construction=True))
    a = d.add_primitive(seg(Point2D(5, -3), Point2D(17.5, -3)))
    b = d.add_primitive(seg(Point2D(17.5, 3), Point2D(5, 3)))
    ends = [
        ((17.5, 0), (17.5, -3), (17.5, 3), a, b), ((5, 0), (5, 3), (5, -3), b, a),
    ]
    arcs = []
    for c, p, q, before, after in ends:
        if not ccw:
            p, q = q, p
        k = d.add_primitive(Arc(center=Point2D(*c), start_point=Point2D(*p), end_point=Point2D(*q), ccw=ccw))
        s, e = (S, E) if ccw else (E, S)
        d.constraints += [Coincident(PointRef(before, E), PointRef(k, s)), Coincident(PointRef(k, e), PointRef(after, S)),
                          Tangent(before, k), Tangent(k, after)]
        arcs.append(k)
    d.constraints += [Fixed(o), Fixed(x), Horizontal(a)]
    size = Radius(arcs[0], 3.0)
    size.expression = "half"
    length = DistanceX(PointRef(arcs[1], C), 12.5, PointRef(arcs[0], C))
    length.expression = "w"
    at = DistanceX(PointRef(o, C), 5, PointRef(arcs[1], C))
    d.constraints += [size, length, at, PointOn(PointRef(arcs[1], C), x), PointOn(PointRef(arcs[0], C), x)]
    return d


LOAD = """
D = App.newDocument('t'); P = D.addObject('App::VarSet', 'P')
for k, v in doc.parameters.items(): P.addProperty('App::PropertyLength', k); setattr(P, k, v)
a = FreeCADAdapter(D); a.create_sketch('s'); names = {k: NativeName('P.' + k) for k in doc.parameters}
a.load_sketch(doc, reference=REF, equation=lambda e, dim: to_freecad(e, names, dim)); s = a._sketch
def state():
    D.recompute(); st, dof = a.get_solver_status()
    return dict(status=st.name, dof=dof, redundant=list(s.RedundantConstraints), box=[round(getattr(s.Shape.BoundBox, k), 7) for k in ('XMin', 'YMin', 'XMax', 'YMax')], closed=len(s.Shape.Wires) == 1 and s.Shape.Wires[0].isClosed(), n=len(s.Geometry), length=s.Shape.Length)
"""


@needs_freecad
@pytest.mark.parametrize("ccw", [True, False])
def test_parametric_slot(ccw):
    """Fully constrained without redundancy, for both arc directions, and it follows its parameters."""
    r = in_freecad(LOAD.replace("REF", "dict(origin=[p.id for p in doc.primitives.values() if p.construction][0], xaxis=[p.id for p in doc.primitives.values() if p.construction][1])") + """
one = state(); P.w = 20; P.half = 4.5; two = state()
back = a.export_sketch(); kinds = [c.constraint_type.value for c in back.constraints]
print(json.dumps(dict(one=one, two=two, kinds=kinds)))
""", slot(ccw))
    print(r)
    for k, box in (("one", [2, -3, 20.5, 3]), ("two", [.5, -4.5, 29.5, 4.5])):
        assert (r[k]["status"], r[k]["dof"], r[k]["redundant"], r[k]["n"], r[k]["closed"]) == ("FULLY_CONSTRAINED", 0, [], 4, True)
        assert r[k]["box"] == pytest.approx(box)
    assert r["kinds"].count("tangent") == 4 == r["kinds"].count("coincident")  # nothing lost on the way back


@needs_freecad
def test_joins_through_a_chain_and_shared_centres():
    """Coincidences that follow from others, and collinear lines that meet, stay free of redundancy."""
    d = SketchDocument(name="t")
    a = d.add_primitive(seg(Point2D(0, 0), Point2D(4, 0)))
    b = d.add_primitive(seg(Point2D(4, 0), Point2D(9, 0)))
    c = d.add_primitive(Circle(center=Point2D(4, 0), radius=1))
    e = d.add_primitive(Circle(center=Point2D(4, 0), radius=2))
    p = d.add_primitive(Point(position=Point2D(4, 0)))
    d.constraints = [
        Coincident(PointRef(a, E), PointRef(p, C)), Coincident(PointRef(p, C), PointRef(b, S)),
        Coincident(PointRef(a, E), PointRef(b, S)), Coincident(PointRef(c, C), PointRef(p, C)),
        Coincident(PointRef(e, C), PointRef(p, C)), Concentric(c, e), Collinear(a, b), Horizontal(a),
        Length(a, 4), Length(b, 5), Diameter(c, 2), Diameter(e, 4),
    ]
    r = in_freecad(LOAD.replace("REF", "{}") + "print(json.dumps(state()))", d)
    print(r)
    assert r["dof"] == 2 and r["redundant"] == []  # the whole thing can still slide


@needs_freecad
@pytest.mark.parametrize("kind", ["line", "crossed", "arc", "circle", "point"])
def test_mirrored_elements(kind):
    """Element symmetry about a slanted line; the free copy must land on the mirror image."""
    ax = seg(Point2D(1, 0), Point2D(4, 4), construction=True)
    u = Point2D(.6, .8)

    def m(p, off=0.0):
        x, y = p[0] - 1, p[1]
        k = x * u.x + y * u.y
        return Point2D(1 + 2 * k * u.x - x + off, 2 * k * u.y - y + off)
    d = SketchDocument(name="t")
    if kind in ("line", "crossed"):
        p, q = (6, 1), (8, 2.5)
        g = seg(Point2D(*p), Point2D(*q))
        f = seg(m(p, .05), m(q, .05)) if kind == "line" else seg(m(q, .05), m(p, .05))
        want = [m(p), m(q)]
    elif kind == "arc":
        g = Arc(center=Point2D(6, 1), start_point=Point2D(8, 1), end_point=Point2D(6, 3), ccw=True)
        f = Arc(center=m((6, 1), .05), start_point=m((8, 1), .05), end_point=m((6, 3), .05), ccw=False)
        want = [m((6, 1)), m((8, 1)), m((6, 3))]
    elif kind == "circle":
        g, f = Circle(center=Point2D(6, 1), radius=2), Circle(center=m((6, 1), .05), radius=2.1)
        want = [m((6, 1))]
    else:
        g, f = Point(position=Point2D(6, 1)), Point(position=m((6, 1), .05))
        want = [m((6, 1))]
    x, i, j = (d.add_primitive(k) for k in (ax, g, f))
    d.constraints = [Fixed(x), Fixed(i), Symmetric(i, j, x)]
    r = in_freecad(LOAD.replace("REF", "{}") + """
r = state(); r['pts'] = [[p.x, p.y] for k in (1, 2, 3) for p in [s.getPoint(2, k)] ] if KIND in ('line', 'arc') else [[s.getPoint(2, POS).x, s.getPoint(2, POS).y]]
print(json.dumps(r))
""".replace("KIND", repr("line" if kind == "crossed" else kind)).replace("(1, 2, 3)", "(1, 2, 3)" if kind == "arc" else "(1, 2)").replace("POS", "3" if kind == "circle" else "1"), d)
    print(r)
    assert r["dof"] == 0 and r["redundant"] == []
    for w in want:
        assert min(Point2D(*k).distance_to(w) for k in r["pts"]) < 1e-7


@needs_freecad
@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
def test_plane_axes_match_freecads_own(plane):
    r = in_freecad(f"""
D = App.newDocument('t'); a = FreeCADAdapter(D); a.create_sketch('s', {plane!r}); R = a._sketch.Placement.Rotation
b = D.addObject('PartDesign::Body', 'B'); q = b.newObject('Sketcher::SketchObject', 'q'); q.AttachmentSupport = [([o for o in b.Origin.OriginFeatures if o.Name.startswith({plane!r})][0], '')]; q.MapMode = 'FlatFace'; D.recompute()
f = lambda R: [list(R.multVec(App.Vector(*v))) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
print(json.dumps(dict(ours=f(R), theirs=f(q.Placement.Rotation))))
""")
    print(r)
    for o, t in zip(r["ours"], r["theirs"], strict=True):
        assert o == pytest.approx(t, abs=1e-12)


@needs_freecad
def test_remaining_freedom_is_reported():
    d = SketchDocument(name="t")
    k = d.add_primitive(seg(Point2D(0, 0), Point2D(4, 1)))
    d.constraints = [Length(k, 4)]
    r = in_freecad(LOAD.replace("REF", "{}") + "print(json.dumps(state()))", d)
    assert (r["status"], r["dof"]) == ("UNDER_CONSTRAINED", 3)


@needs_freecad
def test_middle_of_a_line():
    """FreeCAD has no index for it; two constraints on one middle must share one helper point."""
    M = PointType.MIDPOINT
    d = SketchDocument(name="t")
    k = d.add_primitive(seg(Point2D(1, 2), Point2D(5, 4)))
    c = d.add_primitive(Circle(center=Point2D(3, 3), radius=1))
    d.constraints = [
        DistanceX(PointRef(k, M), 7), DistanceY(PointRef(k, M), -3), Length(k, 5), Horizontal(k),
        Coincident(PointRef(c, C), PointRef(k, M)), Diameter(c, 2),
    ]
    r = in_freecad(LOAD.replace("REF", "{}") + """
r = state(); r['pts'] = [[p.x, p.y] for g, k in ((0, 1), (0, 2), (1, 3)) for p in [s.getPoint(g, k)]]; r['geometry'] = len(s.Geometry)
print(json.dumps(r))
""", d)
    print(r)
    assert r["dof"] == 0 and r["redundant"] == [] and r["geometry"] == 3
    a, b, m = (Point2D(*q) for q in r["pts"])
    assert m.distance_to(Point2D(7, -3)) < 1e-7 and abs(a.distance_to(b) - 5) < 1e-7
    assert m.distance_to(Point2D((a.x + b.x) / 2, (a.y + b.y) / 2)) < 1e-7


@needs_freecad
def test_control_points_can_be_constrained():
    """Every pole is moved by its constraints, ends as well as inner ones, and the curve follows."""
    d = SketchDocument(name="t")
    first = [Point2D(0, 0), Point2D(1, 3), Point2D(4, 3), Point2D(5, 1)]
    want = [Point2D(.5, -1), Point2D(1.5, 2), Point2D(4, 4), Point2D(6, 0)]
    k = d.add_primitive(Spline(degree=3, control_points=first, knots=[0.0] * 4 + [1.0] * 4))
    other = d.add_primitive(Circle(center=Point2D(9, 9), radius=1))  # indices must not get mixed up
    P = [PointRef(k, PointType.CONTROL, index=i) for i in range(4)]
    d.constraints = [Fixed(other)]
    for i, (p, w) in enumerate(zip(P, want, strict=True)):
        if i % 2:  # relative to the point before
            v = want[i - 1]
            d.constraints += [DistanceX(P[i - 1], w.x - v.x, p), DistanceY(P[i - 1], w.y - v.y, p)]
        else:
            d.constraints += [DistanceX(p, w.x), DistanceY(p, w.y)]
    r = in_freecad(LOAD.replace("REF", "{}") + """
r = state(); r['poles'] = [[p.x, p.y] for p in s.Geometry[0].getPoles()]; r['weights'] = s.Geometry[0].getWeights()
print(json.dumps(r))
""", d)
    print(r)
    assert r["dof"] == 0 and r["redundant"] == [] and r["weights"] == pytest.approx([1] * 4)
    for p, w in zip(r["poles"], want, strict=True):
        assert Point2D(*p).distance_to(w) < 1e-7
