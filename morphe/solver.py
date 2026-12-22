"""Solve a SketchDocument with planegcs, the constraint solver used by FreeCAD's Sketcher.

Optional: needs ``pip install morphe-sketch[solver]``. No CAD system is involved.

    result = solve_sketch(doc)
    result.document             # new document with solved geometry
    result.degrees_of_freedom   # 0 = fully constrained
    result.free                 # what can still move, e.g. ["L3.end.x", "C0.radius"]

Points joined by COINCIDENT or CONCENTRIC are merged into one unknown, and tangency at a
shared endpoint is imposed as an angle there; imposing it as a line-to-centre distance is
singular at the solution (distance is stationary), which hides degrees of freedom.

Not supported (ConstraintError): ellipses, elliptical arcs, arc midpoints, and tangency
with a spline except at the shared end of a line and a clamped spline.
"""

import copy
import math
from dataclasses import dataclass, field
from typing import Any

from .adapter import ConstraintError
from .constraints import ConstraintType, SketchConstraint
from .document import SketchDocument, SolverStatus
from .primitives import Arc, Circle, Line, Point, SketchPrimitive, Spline
from .types import Point2D, PointRef, PointType

CT = ConstraintType
_CURVES = (Line, Arc, Circle)


@dataclass
class SolveResult:
    """Outcome of a solve. `document` holds the input geometry when `converged` is False."""

    document: SketchDocument
    converged: bool
    status: SolverStatus
    degrees_of_freedom: int
    max_residual: float = math.inf  # Largest constraint error, mm or radians
    max_move: float = 0.0  # Largest distance any defining point travelled
    redundant: list[str] = field(default_factory=list)  # Constraint IDs
    conflicting: list[str] = field(default_factory=list)  # Constraint IDs
    unsatisfied: list[str] = field(default_factory=list)  # Constraint IDs
    free: list[str] = field(default_factory=list)  # e.g. "L0.start.x", "C1.radius"


def _key(prim: SketchPrimitive, pt: PointType, index: int | None = None) -> tuple:
    if isinstance(prim, Spline) and not prim.periodic:
        if pt == PointType.START:
            return (prim.id, PointType.CONTROL, 0)
        if pt == PointType.END:
            return (prim.id, PointType.CONTROL, len(prim.control_points) - 1)
    return (prim.id, pt, index)


def _defining_points(p: SketchPrimitive) -> dict[tuple, Point2D]:
    if isinstance(p, Line):
        return {_key(p, PointType.START): p.start, _key(p, PointType.END): p.end}
    if isinstance(p, Arc):
        return {
            _key(p, PointType.CENTER): p.center,
            _key(p, PointType.START): p.start_point,
            _key(p, PointType.END): p.end_point,
        }
    if isinstance(p, Circle):
        return {_key(p, PointType.CENTER): p.center}
    if isinstance(p, Point):
        return {_key(p, PointType.CENTER): p.position}
    if isinstance(p, Spline):
        return {_key(p, PointType.CONTROL, i): q for i, q in enumerate(p.control_points)}
    raise ConstraintError(f"solver does not support {type(p).__name__} ({p.id})")


class _System:
    """One planegcs system built from a document."""

    def __init__(self, doc: SketchDocument):
        try:
            from planegcs import Sketch
        except ImportError as e:
            raise ImportError("morphe.solver needs: pip install morphe-sketch[solver]") from e
        self.doc, self.s = doc, Sketch()
        self.points: dict[tuple, Point2D] = {}
        for p in doc.primitives.values():
            self.points.update(_defining_points(p))
        self._parent = {k: k for k in self.points}
        self.redundant: list[str] = []
        self.tags: dict[int, str] = {}
        for c in doc.constraints:
            if c.constraint_type == CT.COINCIDENT:
                ka, kb = (self._ref_key(r) for r in c.references)
                if ka is not None and kb is not None:
                    self._merge(ka, kb, c)
            elif c.constraint_type == CT.CONCENTRIC:
                a, b = (_key(doc.primitives[str(r)], PointType.CENTER) for r in c.references)
                self._merge(a, b, c)
        # FIXED elements become constants rather than constrained unknowns. Otherwise a
        # redundancy between other constraints may be blamed on the reference geometry.
        # (Arcs are the exception: their internal rules need unknowns to act on.)
        self.constant: set[str] = set()
        at: dict[tuple, tuple[Point2D, str]] = {}
        for c in doc.constraints:
            if c.constraint_type == CT.FIXED:
                p = self._prim(c.references[0], *_CURVES, Point, Spline)
                if p.id in self.constant:
                    self.redundant.append(c.id)
                if isinstance(p, Arc) or p.id in self.constant:
                    continue
                self.constant.add(p.id)
                for k, q in _defining_points(p).items():
                    other, name = at.setdefault(self._find(k), (q, p.id))
                    if other.distance_to(q) > 1e-7:
                        raise ConstraintError(
                            f"{c.id}: {p.id} and {name} are fixed at different places but joined"
                        )
        self.pid: dict[tuple, Any] = {}
        for k in self.points:
            root = self._find(k)
            if root not in self.pid:
                if root in at:
                    q = at[root][0]
                    x, y = (self.s.add_param(v, fixed=True) for v in (q.x, q.y))
                    self.pid[root] = self.s.add_point_from_params(x, y)
                else:
                    self.pid[root] = self.s.add_point(self.points[root].x, self.points[root].y)
            self.pid[k] = self.pid[root]
        self.ent: dict[str, Any] = {}
        self.radius: dict[str, Any] = {}
        for p in doc.primitives.values():
            self._add_entity(p)
        for c in doc.constraints:
            for t in self._add_constraint(c):
                self.tags[int(t)] = c.id

    # -- merged points -------------------------------------------------------

    def _find(self, k: tuple) -> tuple:
        while self._parent[k] != k:
            k = self._parent[k]
        return k

    def _merge(self, a: tuple, b: tuple, c: SketchConstraint) -> None:
        ra, rb = self._find(a), self._find(b)
        if ra == rb:
            self.redundant.append(c.id)
        else:
            self._parent[rb] = ra

    def _ref_key(self, r: str | PointRef) -> tuple | None:
        """Key of a defining point, or None for a derived point (a midpoint)."""
        if not isinstance(r, PointRef):
            raise ConstraintError(f"expected a point reference, got {r!r}")
        k = _key(self.doc.primitives[r.element_id], r.point_type, r.index)
        if k in self.points:
            return k
        if r.point_type == PointType.MIDPOINT:
            return None
        raise ConstraintError(f"{r} is not a point the solver knows")

    def _pt(self, r: str | PointRef, tags: list) -> Any:
        k = self._ref_key(r)
        if k is not None:
            return self.pid[k]
        assert isinstance(r, PointRef)
        p = self.doc.primitives[r.element_id]
        if not isinstance(p, Line):
            raise ConstraintError(f"midpoint of {type(p).__name__} {p.id} is not supported")
        m = self.s.add_point(p.midpoint.x, p.midpoint.y)
        a, b = self._ends(p)
        tags.append(self.s.symmetric_point(a, b, m))
        return m

    def _ends(self, p: SketchPrimitive) -> tuple[Any, Any]:
        return self.pid[_key(p, PointType.START)], self.pid[_key(p, PointType.END)]

    # -- entities ------------------------------------------------------------

    def _add_entity(self, p: SketchPrimitive) -> None:
        s = self.s
        if isinstance(p, Line):
            a, b = self._ends(p)
            if a == b:
                raise ConstraintError(f"both ends of line {p.id} are constrained together")
            self.ent[p.id] = s.add_line(a, b)
        elif isinstance(p, Circle):
            self.radius[p.id] = s.add_param(p.radius, fixed=p.id in self.constant)
            c = self.pid[_key(p, PointType.CENTER)]
            self.ent[p.id] = s.add_circle(c, self.radius[p.id])
        elif isinstance(p, Arc):
            a, b = self._ends(p)
            self.radius[p.id] = s.add_param(p.radius)
            a0 = s.add_param(p.start_angle)
            a1 = s.add_param(p.start_angle + p.sweep_angle)
            c = self.pid[_key(p, PointType.CENTER)]
            self.ent[p.id] = s.add_arc(c, a, b, self.radius[p.id], a0, a1)

    def _prim(self, r: str | PointRef, *types: type) -> SketchPrimitive:
        p = self.doc.primitives[r if isinstance(r, str) else r.element_id]
        if not isinstance(p, types):
            names = " or ".join(t.__name__ for t in types)
            raise ConstraintError(f"{p.id} is a {type(p).__name__}; expected {names}")
        return p

    # -- constraints ---------------------------------------------------------

    def _add_constraint(self, c: SketchConstraint) -> list:
        try:
            return self._constraint(c)
        except KeyError as e:
            raise ConstraintError(f"{c.id}: unknown element {e}") from e
        except ConstraintError as e:
            raise ConstraintError(f"{c.id} ({c.constraint_type.value}): {e}") from e

    def _constraint(self, c: SketchConstraint) -> list:
        s, t, r = self.s, c.constraint_type, c.references
        tags: list = []
        v = 0.0 if c.value is None else c.value

        def line(i: int) -> Any:
            return self.ent[self._prim(r[i], Line).id]

        def fixed(value: float) -> Any:
            return s.add_param(value, fixed=True)

        if t == CT.COINCIDENT:
            keys = [self._ref_key(q) for q in r]
            if None in keys:
                tags.append(s.coincident(self._pt(r[0], tags), self._pt(r[1], tags)))
        elif t == CT.CONCENTRIC:
            pass  # merged
        elif t == CT.TANGENT:
            tags.append(self._tangent(c))
        elif t == CT.PERPENDICULAR:
            tags.append(s.perpendicular(line(0), line(1)))
        elif t == CT.PARALLEL:
            tags.append(s.parallel(line(0), line(1)))
        elif t == CT.EQUAL:
            tags += [self._equal(r[i], r[i + 1]) for i in range(len(r) - 1)]
        elif t == CT.COLLINEAR:
            for i in range(1, len(r)):
                tags += [s.point_on_line(q, line(0)) for q in self._ends(self._prim(r[i], Line))]
        elif t == CT.HORIZONTAL:
            tags.append(s.horizontal(line(0)))
        elif t == CT.VERTICAL:
            tags.append(s.vertical(line(0)))
        elif t == CT.FIXED:
            p = self._prim(r[0], *_CURVES, Point, Spline)
            if isinstance(p, Arc):  # everything else is already constant
                for k, q in _defining_points(p).items():
                    tags.append(s.coordinate_x(self.pid[k], fixed(q.x)))
                    if k[1] != PointType.END:
                        tags.append(s.coordinate_y(self.pid[k], fixed(q.y)))
        elif t == CT.DISTANCE:
            if isinstance(r[1], str):
                tags.append(s.set_p2l_distance(self._pt(r[0], tags), line(1), v))
            else:
                a, b = self._pt(r[0], tags), self._pt(r[1], tags)
                tags.append(s.set_p2p_distance(a, b, v))
        elif t in (CT.DISTANCE_X, CT.DISTANCE_Y):
            i = 0 if t == CT.DISTANCE_X else 1
            pts = [self._pt(q, tags) for q in r]
            if len(pts) == 1:
                f = s.coordinate_x if i == 0 else s.coordinate_y
                tags.append(f(pts[0], fixed(v)))
            else:
                a, b = (s.get_point_param_ids(q)[i] for q in pts)
                tags.append(s.difference(a, b, fixed(v)))
        elif t == CT.LENGTH:
            tags.append(s.set_p2p_distance(*self._ends(self._prim(r[0], Line)), v))
        elif t in (CT.RADIUS, CT.DIAMETER):
            p = self._prim(r[0], Arc, Circle)
            rad = v if t == CT.RADIUS else v / 2
            if rad <= 0:
                raise ConstraintError(f"{t.value} must be positive, got {v}")
            f = s.set_circle_radius if isinstance(p, Circle) else s.set_arc_radius
            tags.append(f(self.ent[p.id], rad))
        elif t == CT.ANGLE:
            tags.append(s.set_l2l_angle(line(0), line(1), math.radians(v)))
        elif t == CT.MIDPOINT:
            mid, ln = (r[0], r[1]) if isinstance(r[0], PointRef) else (r[1], r[0])
            a, b = self._ends(self._prim(ln, Line))
            tags.append(s.symmetric_point(a, b, self._pt(mid, tags)))
        elif t == CT.POINT_ON:
            p, pt = self._prim(r[1], *_CURVES), self._pt(r[0], tags)
            g = self.ent[p.id]
            if isinstance(p, Line):
                tags.append(s.point_on_line(pt, g))
            elif isinstance(p, Circle):
                tags.append(s.point_on_circle(pt, g))
            else:
                tags.append(s.point_on_arc(pt, g))
        elif t == CT.SYMMETRIC:
            tags += self._symmetric(r, line(2))
        else:
            raise ConstraintError("not supported by the solver")
        return tags

    def _equal(self, a: str | PointRef, b: str | PointRef) -> Any:
        p, q = self._prim(a, *_CURVES), self._prim(b, *_CURVES)
        g, h, s = self.ent[p.id], self.ent[q.id], self.s
        if isinstance(p, Line) and isinstance(q, Line):
            return s.equal_length(g, h)
        if isinstance(p, Line) or isinstance(q, Line):
            raise ConstraintError(f"cannot make {p.id} and {q.id} equal")
        if isinstance(p, Circle) and isinstance(q, Circle):
            return s.equal_radius_cc(g, h)
        if isinstance(p, Arc) and isinstance(q, Arc):
            return s.equal_radius_aa(g, h)
        return s.equal_radius_ca(g, h) if isinstance(p, Circle) else s.equal_radius_ca(h, g)

    def _symmetric(self, r: list, axis: int) -> list:
        s = self.s
        tags: list = []
        if isinstance(r[0], PointRef) and isinstance(r[1], PointRef):
            return [s.symmetric_line(self._pt(r[0], tags), self._pt(r[1], tags), axis), *tags]
        p, q = self._prim(r[0], *_CURVES, Point), self._prim(r[1], *_CURVES, Point)
        if type(p) is not type(q):
            raise ConstraintError(f"{p.id} and {q.id} are different kinds of element")
        if isinstance(p, Circle | Point):
            k = [self.pid[_key(e, PointType.CENTER)] for e in (p, q)]
            tags.append(s.symmetric_line(k[0], k[1], axis))
            if isinstance(p, Circle):
                tags.append(self._equal(p.id, q.id))
            return tags
        # Which end mirrors which: the pairing closest to the drawn geometry
        ax = self._prim(r[2], Line)
        assert isinstance(ax, Line)
        d = ax.direction.normalized()

        def mirror(z: Point2D) -> Point2D:
            w = z - ax.start
            u, n = w.dot(d), w.cross(d)
            return Point2D(
                ax.start.x + u * d.dx - n * d.dy, ax.start.y + u * d.dy + n * d.dx
            )

        ps, pe = p.get_point(PointType.START), p.get_point(PointType.END)
        qs, qe = q.get_point(PointType.START), q.get_point(PointType.END)
        same = mirror(ps).distance_to(qs) + mirror(pe).distance_to(qe)
        swap = mirror(ps).distance_to(qe) + mirror(pe).distance_to(qs)
        (a, b), (e, f) = self._ends(p), self._ends(q)
        if swap < same:
            e, f = f, e
        tags += [s.symmetric_line(a, e, axis), s.symmetric_line(b, f, axis)]
        if isinstance(p, Arc):
            tags.append(self._equal(p.id, q.id))
        return tags

    def _tangent(self, c: SketchConstraint) -> Any:
        s = self.s
        p = self._prim(c.references[0], *_CURVES, Spline)
        q = self._prim(c.references[1], *_CURVES, Spline)
        if isinstance(p, Line) and isinstance(q, Line):
            raise ConstraintError("two lines cannot be tangent; use collinear")
        ends = [
            {self.pid[_key(e, x)]: x for x in (PointType.START, PointType.END)}
            if isinstance(e, Line | Arc) or (isinstance(e, Spline) and not e.periodic)
            else {}
            for e in (p, q)
        ]
        shared = [k for k in ends[0] if k in ends[1]]
        if c.connection_point is not None:
            k = self._ref_key(c.connection_point)
            if k is not None and self.pid[k] in shared:
                shared = [self.pid[k]]
        if isinstance(p, Spline) or isinstance(q, Spline):
            sp, other = (p, q) if isinstance(p, Spline) else (q, p)
            if not (isinstance(other, Line) and shared and isinstance(sp, Spline)):
                raise ConstraintError("a spline can only be tangent to a line sharing its end")
            at_start = self.pid[_key(sp, PointType.START)] == shared[0]
            leg = 1 if at_start else len(sp.control_points) - 2
            return s.point_on_line(self.pid[_key(sp, PointType.CONTROL, leg)], self.ent[other.id])
        g, h = self.ent[p.id], self.ent[q.id]
        if shared:
            now = s.calculate_angle_via_point(g, h, shared[0])
            return s.set_angle_via_point(g, h, shared[0], math.pi * round(now / math.pi))
        if isinstance(q, Line):
            p, q, g, h = q, p, h, g
        if isinstance(p, Line):
            f = s.tangent_line_circle if isinstance(q, Circle) else s.tangent_line_arc
            return f(g, h)
        # Internal or external contact: whichever the drawing is closer to
        (cp, rp), (cq, rq) = ((e.center, e.radius) for e in (p, q))  # type: ignore[attr-defined]
        gap = cp.distance_to(cq)
        kp, kq = (self.pid[_key(e, PointType.CENTER)] for e in (p, q))
        return s.tangent_circumf(
            kp, kq, self.radius[p.id], self.radius[q.id],
            internal=abs(gap - abs(rp - rq)) < abs(gap - (rp + rq)),
        )

    # -- results -------------------------------------------------------------

    def solve(self) -> bool:
        from planegcs import Algorithm, SolveStatus

        ok = (SolveStatus.Success, SolveStatus.Converged)
        for a in (Algorithm.DogLeg, Algorithm.LevenbergMarquardt, Algorithm.BFGS):
            if self.s.solve(a) in ok and not self.unsatisfied():
                return True
        return False

    def residuals(self) -> dict[str, float]:
        """Largest error per constraint ID."""
        out: dict[str, float] = {}
        for t, cid in self.tags.items():
            out[cid] = max(out.get(cid, 0.0), abs(self.s.constraint_error(t)))
        return out

    def unsatisfied(self, tol: float = 1e-7) -> list[str]:
        return [k for k, e in self.residuals().items() if not e < tol]

    def write_back(self) -> SketchDocument:
        out = copy.deepcopy(self.doc)

        def at(p: SketchPrimitive, pt: PointType, i: int | None = None) -> Point2D:
            q = self.s.get_point(self.pid[_key(p, pt, i)])
            return Point2D(q[0], q[1])

        for p in out.primitives.values():
            if isinstance(p, Line):
                p.start, p.end = at(p, PointType.START), at(p, PointType.END)
            elif isinstance(p, Arc):
                p.center = at(p, PointType.CENTER)
                p.start_point, p.end_point = at(p, PointType.START), at(p, PointType.END)
            elif isinstance(p, Circle):
                p.center = at(p, PointType.CENTER)
                p.radius = self.s.get_param(self.radius[p.id])
            elif isinstance(p, Point):
                p.position = at(p, PointType.CENTER)
            elif isinstance(p, Spline):
                n = range(len(p.control_points))
                p.control_points = [at(p, PointType.CONTROL, i) for i in n]
        return out

    def free(self, dof: int) -> list[str]:
        """Coordinates and radii that can still move, found by pinning each in turn."""
        out, done, s = [], {}, self.s

        def drops(pin) -> bool:
            t = pin()
            d = s.diagnose().dof
            s.clear_by_tag(t)
            return bool(d < dof)

        for k in self.points:
            i = self.pid[k]
            if i not in done:
                x, y = s.get_point(i)[:2]
                done[i] = [
                    n
                    for n, f, v in (("x", s.coordinate_x, x), ("y", s.coordinate_y, y))
                    if drops(lambda f=f, v=v, i=i: f(i, s.add_param(v, fixed=True)))
                ]
            name = f"{k[0]}.{k[1].value}" + (f"[{k[2]}]" if k[2] is not None else "")
            out += [f"{name}.{n}" for n in done[i]]
        for e, r in self.radius.items():
            f = (
                s.set_circle_radius
                if isinstance(self.doc.primitives[e], Circle)
                else s.set_arc_radius
            )
            if drops(lambda f=f, e=e, r=r: f(self.ent[e], s.get_param(r))):
                out.append(f"{e}.radius")
        return out


def _max_move(a: SketchDocument, b: SketchDocument) -> float:
    pa = {k: q for p in a.primitives.values() for k, q in _defining_points(p).items()}
    pb = {k: q for p in b.primitives.values() for k, q in _defining_points(p).items()}
    return max((pa[k].distance_to(pb[k]) for k in pa), default=0.0)


def solve_sketch(sketch: SketchDocument, find_free: bool = True) -> SolveResult:
    """
    Move the geometry the least it takes to satisfy the constraints, and count what is left free.

    The input is not modified. Constraint values are used as stored; call
    ``sketch.set_parameters(...)`` first to change parameters.

    Args:
        sketch: The sketch to solve; its geometry is the starting guess.
        find_free: List the free coordinates of an under-constrained sketch
            (costs one rank computation per coordinate).
    """
    system = _System(sketch)
    ok = system.solve()
    ids = system.tags
    diag = system.s.diagnose()
    redundant = {ids[int(t)] for t in diag.redundant if int(t) in ids} | set(system.redundant)
    conflicting = {ids[int(t)] for t in diag.conflicting if int(t) in ids}
    if ok:  # everything holds, so anything called conflicting is merely redundant
        redundant |= conflicting
        conflicting = set()
    order = [c.id for c in sketch.constraints]
    out = system.write_back() if ok else copy.deepcopy(sketch)
    if not ok:
        status = SolverStatus.INCONSISTENT
    elif redundant:
        status = SolverStatus.OVER_CONSTRAINED
    elif diag.dof:
        status = SolverStatus.UNDER_CONSTRAINED
    else:
        status = SolverStatus.FULLY_CONSTRAINED
    out.solver_status, out.degrees_of_freedom = status, diag.dof
    residuals = system.residuals()
    return SolveResult(
        document=out,
        converged=ok,
        status=status,
        degrees_of_freedom=diag.dof,
        max_residual=max(residuals.values(), default=0.0),
        max_move=_max_move(sketch, out),
        redundant=[i for i in order if i in redundant],
        conflicting=[i for i in order if i in conflicting],
        unsatisfied=[] if ok else system.unsatisfied(),
        free=system.free(diag.dof) if ok and find_free and diag.dof > 0 else [],
    )


def change_parameters(
    sketch: SketchDocument, max_step: float = 0.1, **values: float
) -> SolveResult:
    """
    Change parameters of an already solved sketch and re-solve in small steps.

    Several shapes usually satisfy the same dimensions; walking there from the current shape
    keeps the current one. `max_step` is the largest relative parameter change per solve.
    """
    start = {k: sketch.parameters[k] for k in values}
    span = max(
        (abs(v - start[k]) / max(abs(v), abs(start[k]), 1e-12) for k, v in values.items()),
        default=0.0,
    )
    n = max(1, math.ceil(span / max_step - 1e-9))
    doc = copy.deepcopy(sketch)
    for i in range(1, n + 1):
        w = i / n
        doc.set_parameters(**{k: start[k] * (1 - w) + v * w for k, v in values.items()})
        result = solve_sketch(doc, find_free=i == n)
        if not result.converged:
            break
        doc = result.document
    return result
