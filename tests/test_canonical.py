import pytest
import sympy as sp

from liesym.canonical import (canonical_coordinates, reduce_order,
                              solve_first_order_by_symmetry)

x, y = sp.symbols("x y")
y1 = sp.Symbol("y1")


def X(xi, eta, f):
    return xi * sp.diff(f, x) + eta * sp.diff(f, y)


@pytest.mark.parametrize("xi,eta", [
    (1, 0), (0, 1), (x, y), (x, 2 * y), (x**2, x * y), (1, x), (-y, x)])
def test_canonical_coordinates(xi, eta):
    r, s = canonical_coordinates(xi, eta, x, y)
    xp, yp = sp.symbols("xp yp", positive=True)
    assert sp.simplify(X(xi, eta, r).subs({x: xp, y: yp})) == 0
    assert sp.simplify(X(xi, eta, s).subs({x: xp, y: yp}) - 1) == 0


def test_autonomous_reduction():
    # y'' = -y, X = d/dx: r = y, s = x, v = 1/y', v' = r v^3
    out = reduce_order(-y, x, y, 2, 1, 0)
    v, r = sp.Function("v"), sp.Symbol("r")
    assert out["r"] == y and out["s"] == x
    assert sp.simplify(out["reduced"].rhs - r * v(r)**3) == 0


def test_reduced_equation_is_free_of_s():
    out = reduce_order(y**-3, x, y, 2, x, y / 2)
    assert not out["reduced"].has(sp.Symbol("S"))


def solves(implicit, rhs):
    """Does the implicit solution F(x, y) = C satisfy y' = rhs?"""
    F = implicit.lhs
    yprime = -sp.diff(F, x) / sp.diff(F, y)
    return sp.simplify(yprime - rhs) == 0


def test_first_order_linear():
    rhs = y / x + x**2
    assert solves(solve_first_order_by_symmetry(rhs, x, y, 0, x), rhs)


def test_first_order_homogeneous():
    rhs = (x**2 + y**2) / (x * y)
    assert solves(solve_first_order_by_symmetry(rhs, x, y, x, y), rhs)
