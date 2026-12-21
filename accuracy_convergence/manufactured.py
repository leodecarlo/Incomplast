"""Manufactured loads and independent accuracy checks for the unit square."""

import math

import firedrake as fd
import numpy as np
from FIAT.reference_element import UFCTriangle
from finat.point_set import PointSet
from finat.quadrature import QuadratureRule
from ufl import replace

ROW_NAMES = ("Fxx", "Fyy", "Fxy", "v", "q")


def load_rows(model, exact_e, quartic, tests):
    """Assemble the loads obtained by integrating the exact weak form by parts.

    The first three rows test the xx, yy and xy components of the strain.
    The last two test displacement (v) and the multiplier (q).
    """
    x, y = fd.SpatialCoordinate(model.mesh)
    normal = fd.FacetNormal(model.mesh)
    nx, ny = normal
    fxx, fyy, fxy, v, q = tests
    # w = d inc(E*). The quadratic control omits the quartic term in E*.
    w = (1+x+x*x)*(3+quartic*12*x*x)
    wx = 3+6*x + quartic*(24*x + 36*x*x + 48*x**3)
    wxx = 6 + quartic*(24 + 72*x + 144*x*x)
    div_e = fd.as_vector((x/2, y/2))
    en = fd.dot(exact_e, normal)
    # The xy row includes both off-diagonal entries of the symmetric tensor.
    return (
        6*y*y*fxx*model.dx + w*ny*fxx.dx(1)*model.ds,
        (6*(x*x+quartic*x**4)+wxx)*fyy*model.dx
        + (w*nx*fyy.dx(0) - wx*nx*fyy)*model.ds,
        6*x*y*fxy*model.dx + (-2*w*nx*fxy.dx(1) + 2*wx*ny*fxy)*model.ds,
        -6*fd.inner(div_e, v)*model.dx + 6*fd.inner(en, v)*model.ds,
        -fd.inner(div_e, q)*model.dx + fd.inner(en, q)*model.ds,
    )


def check_forms(model, exact_e, record):
    """Check the assembled loads against the weak form at (E*, 0, 0)."""
    arguments = model.a.arguments()
    exact_state = fd.as_vector((exact_e[0, 0], exact_e[1, 1], exact_e[0, 1], 0, 0, 0, 0))
    weak_action = replace(model.a, {arguments[1]: exact_state})
    loads = compare_dual_vectors(model.L, weak_action, atol=1e-12, rtol=2e-11)

    # The exact u=p=0 would hide absent or reversed stabilization terms.
    x, y = fd.SpatialCoordinate(model.mesh)
    u = fd.as_vector((1+x, 2*y-1))
    p = fd.as_vector((y-x, x+2*y))
    _, _, _, v, q = fd.TestFunctions(model.W)
    trial = fd.as_vector((0, 0, 0, u[0], u[1], p[0], p[1]))
    action = replace(model.a, {arguments[1]: trial})
    no_penalties = replace(action, {model.eps_u: fd.Constant(0.), model.eps_p: fd.Constant(0.)})
    expected = (1e-6*fd.inner(u, v) - 1e-6*fd.inner(p, q))*model.dx
    stabilization = compare_dual_vectors(action-no_penalties, expected, atol=1e-14, rtol=1e-8)
    coefficients = {"eps_u": float(model.eps_u), "eps_p": float(model.eps_p)}
    record["assembled_form_checks"] = {"manufactured_rhs": loads, "stabilization_action": stabilization,
                                       "actual_stabilization_coefficients": coefficients}
    record["checks"]["assembled_manufactured_rhs"] = all(row["passed"] for row in loads.values())
    record["checks"]["assembled_stabilization"] = (
        all(value == 1e-6 for value in coefficients.values())
        and all(row["passed"] for row in stabilization.values())
        and all(stabilization[name]["reference_l2"] > 0 for name in ("v", "q"))
    )


def compare_dual_vectors(observed, expected, *, atol, rtol):
    """Check every coefficient of each assembled finite-element test row."""
    observed, expected = fd.assemble(observed), fd.assemble(expected)
    checks = {}
    for name, actual, reference in zip(ROW_NAMES, observed.subfunctions, expected.subfunctions, strict=True):
        a = actual.dat.data_ro.ravel()
        b = reference.dat.data_ro.ravel()
        defect = float(np.linalg.norm(a-b))
        norm = float(np.linalg.norm(b))
        bound = atol + rtol*norm
        checks[name] = {"degrees_of_freedom": a.size, "difference_l2": defect, "reference_l2": norm,
                        "absolute_tolerance": bound, "passed": math.isfinite(defect) and defect <= bound}
    return checks


def l2(value, measure):
    return math.sqrt(float(fd.assemble(fd.inner(value, value)*measure)))


def split_degree12(mesh):
    """Seven Gauss points per Duffy coordinate integrate degree 12 on each piece."""
    roots, weights = np.polynomial.legendre.leggauss(7)
    roots, weights = (roots + 1) / 2, weights / 2
    corners = np.array(((0., 0.), (1., 0.), (0., 1.)))
    center = corners.mean(axis=0)
    points, combined = [], []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        jacobian = abs(np.linalg.det(np.column_stack((b-a, center-a))))
        for r, wr in zip(roots, weights):
            for s, ws in zip(roots, weights):
                points.append(a + r*(b-a) + (1-r)*s*(center-a))
                combined.append(jacobian * wr * ws * (1-r))
    if not math.isclose(sum(combined), 0.5, abs_tol=1e-14, rel_tol=0):
        raise ArithmeticError("Explicit HCT rule does not cover the reference triangle")
    rule = QuadratureRule(PointSet(np.asarray(points)), np.asarray(combined), ref_el=UFCTriangle())
    return fd.dx(domain=mesh, metadata={"quadrature_rule": rule})
