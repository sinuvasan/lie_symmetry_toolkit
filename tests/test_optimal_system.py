"""
Module 9: optimal systems of one-dimensional subalgebras.

KdV: the classes X4, X1, X2, X3, X1 + X3, X1 - X3 (X1 = d/dt, X2 = d/dx,
X3 = Galilean boost, X4 = scaling) are derived by hand in the book,
Chapter 9; here the code must find exactly these and prove them pairwise
inequivalent. Burgers: five classes, with explicit certificates for the
merged ones.
"""
import random

import sympy as sp

from liesym.algebra import LieAlgebra
from liesym.optimal_system import EPS, OptimalSystem

x, t, u = sp.symbols("x t u")

KDV = [(0, 1, 0), (1, 0, 0), (t, 0, 1), (x, 3 * t, -2 * u)]
BURGERS = [(0, 1, 0), (1, 0, 0), (t, 0, -1), (x, 2 * t, -u), (t * x, t**2, -t * u - x)]


def vectors(reps):
    return sorted(r["vector"] for r in reps)


def test_adjoint_table_kdv():
    O = OptimalSystem(LieAlgebra(KDV, [x, t, u]))
    T = O.adjoint_table()
    X1, X2, X3, X4 = O.L.symbols
    # Ad(exp(eps X1)) X4 = X4 - 3 eps X1
    assert sp.expand(T[0, 3] - (X4 - 3 * EPS * X1)) == 0
    # Ad(exp(eps X4)) X3 = exp(-2 eps) X3
    assert sp.simplify(T[3, 2] - sp.exp(-2 * EPS) * X3) == 0


def test_kdv_optimal_system_is_certified():
    O = OptimalSystem(LieAlgebra(KDV, [x, t, u]))
    reps = O.optimal_system_1d()
    assert vectors(reps) == sorted(["X1", "X2", "X3", "X4", "X1 + X3", "X1 - X3"])
    separated, unseparated = O.separate(reps)
    assert unseparated == [] and len(separated) == 15


def test_burgers_optimal_system():
    O = OptimalSystem(LieAlgebra(BURGERS, [x, t, u]))
    reps = O.optimal_system_1d()
    assert vectors(reps) == sorted(["X1", "X2", "X4", "X1 + X3", "X1 + X5"])
    separated, unseparated = O.separate(reps)
    # X1 vs X1 + X3 needs the hand argument of the book
    names = [r["vector"] for r in reps]
    assert [(names[p], names[q]) for p, q in unseparated] == [("X1", "X1 + X3")]


def test_equivalence_certificate_is_exact():
    O = OptimalSystem(LieAlgebra(BURGERS, [x, t, u]))
    v = sp.Matrix([0, 0, 0, 0, 1])   # X5
    w = sp.Matrix([1, 0, 0, 0, 0])   # X1
    y, eps, lam = O.find_equivalence(v, w)
    # apply the map again independently
    A = O.L.adjoint_action(y, eps)
    assert (A * v - lam * w).applyfunc(sp.simplify) == sp.zeros(5, 1)


def test_every_element_has_a_representative():
    rng = random.Random(3)
    for basis in (KDV, BURGERS):
        O = OptimalSystem(LieAlgebra(basis, [x, t, u]))
        reps = O.optimal_system_1d()
        for _ in range(10):
            v = [rng.choice([0, 1, -1, 2, sp.Rational(-1, 2)]) for _ in basis]
            if any(v):
                assert O.representative_of(v, reps) is not None


def test_semi_invariants_kdv():
    O = OptimalSystem(LieAlgebra(KDV, [x, t, u]))
    # on g'/g'' = <X1, X3> mod X2 the coordinates are semi-invariants
    I, J = O.L.derived_algebra(), O.L.derived_algebra(O.L.derived_algebra())
    degree_one = O.semi_invariants(I, J, 1)
    assert len(degree_one) == 2 and all(any(c != 0 for c in chi) for _, chi, _, _ in degree_one)
