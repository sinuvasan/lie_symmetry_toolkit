"""
Chapter 18: generalized Noether symmetries, the inverse problem, and
recursion operators derived from an ansatz -- checked against classical
results (KdV conservation laws, the Runge-Lenz vector, the damped
oscillator and Lane-Emden Lagrangians, the KdV, Burgers and mKdV
recursion operators).
"""
import pytest
import sympy as sp

from liesym.generalized import characteristic, is_generalized_symmetry, kind, order
from liesym.inverse import (find_lagrangians, is_euler_lagrange, lagrangian,
                            variational_multipliers)
from liesym.noether import (euler_lagrange, generalized_noether_symmetries,
                            is_generalized_variational)
from liesym.pde import Jet, PDESystem
from liesym.recursion import derive_recursion_operator, hierarchy, scaling_weights

x, t, u, v, y, k, q1, q2 = sp.symbols("x t u v y k q1 q2")


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


# ----------------------------------------------------------------------
# generalized Noether symmetries
# ----------------------------------------------------------------------
def test_potential_kdv_generalized_noether():
    S = PDESystem([x, t], [v])
    j = S.jet
    vx, vt, vxx = j.d(v, x), j.d(v, t), j.d(v, x, x)
    L = vx * vt / 2 + vx**3 / 6 - vxx**2 / 2
    S.set_equations({j.d(v, x, t): -vx * vxx - j.d(v, x, x, x, x)})
    variables = [j.sym(0, (n, 0)) for n in range(1, 6)]
    found, _ = generalized_noether_symmetries(S, L, variables=variables, degree=3)
    kinds = [r["kind"] for r in found]
    assert kinds.count("point") == 2 and kinds.count("generalized") == 2
    Q5 = next(r["characteristic"][0] for r in found if order(S, r["characteristic"]) == 5)
    # with u = v_x: the fifth-order KdV flow u_xxxx + 5/3 u u_xx + 5/6 u_x^2 + 5/18 u^3
    u_ = {j.sym(0, (n, 0)): sp.Symbol(f"U{n - 1}") for n in range(1, 6)}
    U = [sp.Symbol(f"U{n}") for n in range(5)]
    target = U[4] + sp.Rational(5, 3) * U[0] * U[2] + sp.Rational(5, 6) * U[1]**2 \
        + sp.Rational(5, 18) * U[0]**3
    ratio = sp.simplify(Q5.subs(u_) / target)
    assert ratio.is_number
    for r in found:
        P = r["current"]
        assert sp.simplify(sp.expand(j.total_derivative(P[0], 0) + j.total_derivative(P[1], 1)
                                     + r["characteristic"][0] * euler_lagrange(j, L)[0])) == 0


def test_runge_lenz_is_a_generalized_noether_symmetry():
    S = PDESystem([t], [q1, q2])
    j = S.jet
    r = sp.sqrt(q1**2 + q2**2)
    p1, p2 = j.d(q1, t), j.d(q2, t)
    L = (p1**2 + p2**2) / 2 + 1 / r
    S.set_equations({j.d(q1, t, t): -q1 / r**3, j.d(q2, t, t): -q2 / r**3})
    A1 = p2 * (q1 * p2 - q2 * p1) - q1 / r          # Laplace-Runge-Lenz
    lam = (sp.diff(A1, p1), sp.diff(A1, p2))
    Q = tuple(-c for c in lam)                        # E(L) = -Delta
    assert is_generalized_variational(j, L, Q)
    assert is_generalized_symmetry(S, Q)
    # its current is A1 itself: D_t A1 = Lambda . Delta identically
    deltas = [j.d(q1, t, t) + q1 / r**3, j.d(q2, t, t) + q2 / r**3]
    assert sp.simplify(j.total_derivative(A1, 0) - sum(a * b for a, b in zip(lam, deltas))) == 0
    # not the characteristic of a point symmetry (Q1 depends on q2_t)
    assert kind(S, Q) == "generalized"


# ----------------------------------------------------------------------
# the inverse problem
# ----------------------------------------------------------------------
def test_helmholtz_and_homotopy():
    J = Jet([x], [y])
    y1, y2 = J.d(y, x), J.d(y, x, x)
    assert is_euler_lagrange(J, y2 + y)
    assert sp.expand(lagrangian(J, y2 + y) - (y**2 - y1**2) / 2) == 0
    assert not is_euler_lagrange(J, y2 + k * y1 + y)
    # odd-order KdV is never variational in u
    J3 = Jet([x, t], [u])
    kdv = J3.d(u, t) + u * J3.d(u, x) + J3.d(u, x, x, x)
    assert not is_euler_lagrange(J3, kdv)
    assert variational_multipliers(J3, kdv)[0] == []


def test_multipliers_damped_oscillator_and_lane_emden():
    J = Jet([x], [y])
    y1, y2 = J.d(y, x), J.d(y, x, x)
    ((M, L),) = find_lagrangians(J, y2 + k * y1 + y)
    assert sp.simplify(M - sp.exp(k * x)) == 0
    assert sp.simplify(L - sp.exp(k * x) * (y**2 - y1**2) / 2) == 0
    ((M, L),) = find_lagrangians(J, y2 + 2 * y1 / x + y**5)
    assert M == x**2
    assert sp.simplify(euler_lagrange(J, L)[0] - x**2 * (y2 + 2 * y1 / x + y**5)) == 0


def test_potential_kdv_lagrangian_and_systems():
    J = Jet([x, t], [v])
    vx = J.d(v, x)
    F = J.d(v, x, t) + vx * J.d(v, x, x) + J.d(v, x, x, x, x)
    L = lagrangian(J, F)
    assert max(sum(J.info(s)[1]) for s in L.free_symbols if J.info(s)) == 2
    assert sp.expand(L + vx * J.d(v, t) / 2 + vx**3 / 6 - J.d(v, x, x)**2 / 2) == 0
    J2 = Jet([t], [q1, q2])
    assert is_euler_lagrange(J2, [J2.d(q1, t, t) + q2, J2.d(q2, t, t) + q1])
    assert not is_euler_lagrange(J2, [J2.d(q1, t, t) + q2, J2.d(q2, t, t) + 2 * q1])
    r = sp.sqrt(q1**2 + q2**2)
    kepler = [J2.d(q1, t, t) + q1 / r**3, J2.d(q2, t, t) + q2 / r**3]
    assert is_euler_lagrange(J2, kepler)
    with pytest.raises(ValueError):
        lagrangian(J2, kepler)          # singular at q = 0: homotopy fails


# ----------------------------------------------------------------------
# recursion operators from an ansatz
# ----------------------------------------------------------------------
def test_derive_kdv_burgers_mkdv():
    kdv = evolution(lambda j: -u * j.d(u, x) - j.d(u, x, x, x))
    assert scaling_weights(kdv) == (2, 5)
    R, free = derive_recursion_operator(kdv, 2)
    assert free == [] and R.local == {2: 1, 0: 2 * u / 3}
    assert R.nonlocal_terms == [(kdv.jet.d(u, x) / 3, 1)]
    assert [order(kdv, Q) for Q in hierarchy(kdv, R, kdv.jet.d(u, x), 3)] == [1, 3, 5, 7]
    # independent check: the Galilean symmetry (not a seed) is mapped to a symmetry
    assert is_generalized_symmetry(kdv, R(characteristic(kdv, (t, 0, 1))[0]))

    burgers = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
    R, free = derive_recursion_operator(burgers, 1)
    assert free == [] and R.local == {1: 1, 0: u / 2}

    mkdv = evolution(lambda j: j.d(u, x, x, x) + 6 * u**2 * j.d(u, x))
    R, free = derive_recursion_operator(mkdv, 2)
    assert R.local == {2: 1, 0: 4 * u**2}
    assert R.nonlocal_terms == [(4 * mkdv.jet.d(u, x), u)]
    assert [order(mkdv, Q) for Q in hierarchy(mkdv, R, mkdv.jet.d(u, x), 2)] == [1, 3, 5]


def test_no_recursion_operator_for_nonintegrable_gkdv():
    S = evolution(lambda j: j.d(u, x, x, x) + u**3 * j.d(u, x))
    assert scaling_weights(S) == (sp.Rational(2, 3), sp.Rational(11, 3))
    for n in (1, 2, 3):
        assert derive_recursion_operator(S, n) is None
