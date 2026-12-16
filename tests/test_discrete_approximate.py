"""
Module 15: discrete and approximate symmetries.

Known results used: KdV is invariant under (x, t) -> (-x, -t); the heat
equation under x -> -x, u -> -u and the Appell inversion
(x, t, u) -> (x/t, -1/t, sqrt(t) e^{x^2/4t} u); Burgers under (x, u) -> (-x, -u).
The automorphisms of the KdV algebra are diagonal up to inner ones, and
Hydon's equations with a linear ansatz give the scalings
(x, t, u) -> (b c x, b t, c u). For u_t = u_xx + eps u^2 only the
translations and the scaling x d_x + 2t d_t - 2u d_u survive; for
u_t = u_xx + eps u_x^2 (linearisable) all point symmetries survive with
O(eps) corrections.
"""
import sympy as sp

from liesym.algebra import LieAlgebra
from liesym.approximate import approximate_symmetries, is_approximate_symmetry
from liesym.discrete import (automorphisms, hydon_equations, inner_automorphism,
                             is_automorphism, is_discrete_symmetry, reflections,
                             solve_hydon_linear, transformed_equations)
from liesym.pde import PDESystem

x, t, u, eps = sp.symbols("x t u epsilon")


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


KDV = lambda j: -u * j.d(u, x) - j.d(u, x, x, x)
HEAT = [(1, 0, 0), (0, 1, 0), (0, 0, u), (x, 2 * t, 0), (2 * t, 0, -x * u),
        (4 * x * t, 4 * t**2, -(x**2 + 2 * t) * u)]


def test_reflections():
    assert reflections(evolution(KDV)) == [{x: -x, t: -t, u: u}]
    assert reflections(evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))) == [{x: -x, t: t, u: -u}]
    assert len(reflections(evolution(lambda j: j.d(u, x, x)))) == 3


def test_appell_inversion():
    heat = evolution(lambda j: j.d(u, x, x))
    good = {x: x / t, t: -1 / t, u: sp.sqrt(t) * sp.exp(x**2 / (4 * t)) * u}
    bad = {x: x / t, t: -1 / t, u: sp.sqrt(t) * sp.exp(-x**2 / (4 * t)) * u}
    assert is_discrete_symmetry(heat, good)
    assert not is_discrete_symmetry(heat, bad)


def test_kdv_automorphisms_and_hydon():
    L = LieAlgebra([(1, 0, 0), (0, 1, 0), (t, 0, 1), (x, 3 * t, -2 * u)], [x, t, u])
    (B,) = automorphisms(L)
    assert is_automorphism(L, B)
    assert is_automorphism(L, inner_automorphism(L, 3, sp.Symbol("e")))
    b22, b33 = sp.symbols("b22 b33")
    Bd = B.subs({s: 0 for s in B.free_symbols - {b22, b33}})
    ((mapping, params),) = solve_hydon_linear(L, Bd, (b22, b33))
    assert all(e == 0 for e in hydon_equations(L, Bd.subs(params), mapping))
    m22, m33 = sorted(set().union(*(v.free_symbols for v in mapping.values())) - {x, t, u}, key=str)
    assert mapping == {x: m22 * m33 * x, t: m22 * t, u: m33 * u}
    # the mapping is a symmetry of KdV iff m22^2 m33^3 = 1
    (cond,) = transformed_equations(evolution(KDV), mapping)
    assert sp.simplify(cond.subs({m22: -1, m33: 1})) == 0
    assert sp.simplify(cond.subs({m22: 2, m33: 1})) != 0


def test_approximate_heat_u_squared():
    heat = evolution(lambda j: j.d(u, x, x))
    res = approximate_symmetries(heat, u**2, eps, HEAT)
    X0s = [r["X0"] for r in res]
    assert X0s == [(1, 0, 0), (0, 1, 0), (x, 2 * t, -2 * u)]
    assert all(r["X1"] == (0, 0, 0) for r in res)


def test_approximate_heat_ux_squared_all_stable():
    heat = evolution(lambda j: j.d(u, x, x))
    K1 = heat.jet.d(u, x)**2
    res = approximate_symmetries(heat, K1, eps, HEAT)
    assert len(res) == 6
    for r in res:
        gen = [a + eps * b for a, b in zip(r["X0"], r["X1"])]
        assert is_approximate_symmetry(heat, K1, eps, gen)
    # u d_u needs a correction
    (r,) = [r for r in res if r["X0"] == (0, 0, u)]
    assert r["X1"] == (0, 0, -u**2 / 2)
    assert not is_approximate_symmetry(heat, K1, eps, (0, 0, u))


def test_kdv_burgers_loses_scaling():
    kdv = evolution(KDV)
    basis = [(1, 0, 0), (0, 1, 0), (t, 0, 1), (x, 3 * t, -2 * u)]
    res = approximate_symmetries(kdv, kdv.jet.d(u, x, x), eps, basis)
    assert [r["X0"] for r in res] == basis[:3]
