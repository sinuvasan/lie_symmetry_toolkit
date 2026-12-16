"""
Chapter 17 extensions: recursion operators, nonclassical symmetries with
general coefficients, automated Hydon method, higher-order approximate
symmetries, several potentials.

Known results used: the KdV recursion operator D^2 + 2u/3 + (u_x/3) D^{-1}
generates the KdV hierarchy from u_x (orders 3, 5, 7; the fifth-order flow
is u_5 + 5/3 u u_3 + 10/3 u_1 u_2 + 5/6 u^2 u_1) and maps the Galilean
characteristic to -1/3 times the scaling one; the Burgers operator
D + u/2 + (u_x/2) D^{-1} maps u_x to u_xx + u u_x; for heat, the
nonclassical branch xi = xi(x, t) is the Bluman-Cole system; for
u_t = u_xx + eps u_x^2 (linearised by w = e^{eps u}) the symmetry u d_u
extends as (1 - e^{-eps u})/eps d_u = (u - eps u^2/2 + eps^2 u^3/6 + ...) d_u.
"""
import pytest
import sympy as sp

from liesym.algebra import LieAlgebra
from liesym.approximate import approximate_symmetries, is_approximate_symmetry
from liesym.discrete import automorphisms, hydon_discrete_symmetries, reduce_by_inner
from liesym.generalized import characteristic, is_generalized_symmetry, order
from liesym.nonclassical import nonclassical_symmetries_general
from liesym.pde import PDESystem
from liesym.potential import multi_potential_symmetries
from liesym.recursion import (RecursionOperator, burgers_recursion_operator, hierarchy,
                              kdv_recursion_operator)

x, t, u, a, eps = sp.symbols("x t u a epsilon")
s2 = sp.sqrt(2)


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


KDV = lambda j: -u * j.d(u, x) - j.d(u, x, x, x)


def test_kdv_hierarchy():
    S = evolution(KDV)
    j = S.jet
    H = hierarchy(S, kdv_recursion_operator(S), j.d(u, x), 3)
    assert [order(S, Q) for Q in H] == [1, 3, 5, 7]
    u1, u2, u3, u5 = (j.d(u, *[x] * k) for k in (1, 2, 3, 5))
    assert sp.expand(H[2] - (u5 + sp.Rational(5, 3) * u * u3 + sp.Rational(10, 3) * u1 * u2
                             + sp.Rational(5, 6) * u**2 * u1)) == 0
    # Galilean boost -> -1/3 times the scaling
    R = kdv_recursion_operator(S)
    gal = characteristic(S, (t, 0, 1))
    scal = characteristic(S, (x, 3 * t, -2 * u))
    assert sp.expand(R(gal[0]) + scal[0] / 3) == 0


def test_burgers_hierarchy_and_nonlocal_error():
    S = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
    j = S.jet
    R = burgers_recursion_operator(S)
    H = hierarchy(S, R, j.d(u, x), 3)
    assert sp.expand(H[1] - (j.d(u, x, x) + u * j.d(u, x))) == 0
    assert all(is_generalized_symmetry(S, Q) for Q in H)
    with pytest.raises(ValueError):
        R(u)          # D_x^{-1}(u) is nonlocal


def test_wrong_operator_is_caught():
    S = evolution(KDV)
    bad = RecursionOperator(S, {2: 1, 0: u})      # wrong coefficient, no D^{-1} term
    with pytest.raises(RuntimeError):
        hierarchy(S, bad, S.jet.d(u, x), 2)


def test_nonclassical_general_nagumo_and_heat():
    S = evolution(lambda j: j.d(u, x, x) + u * (1 - u) * (u - a))
    res = nonclassical_symmetries_general(S)
    complete = [r for r in res if not r["remaining"]]
    assert len(complete) == 2 and all(r["classical"] is False for r in complete)
    assert any(sp.simplify(r["xi"] - s2 / 2 * (3 * u - 1 - a)) == 0 for r in complete)
    heat = evolution(lambda j: j.d(u, x, x))
    (r,) = nonclassical_symmetries_general(heat)
    assert len(r["remaining"]) == 3 and len(r["functions"]) == 3   # Bluman-Cole system


def test_hydon_automated():
    kdv = evolution(KDV)
    L = LieAlgebra([(1, 0, 0), (0, 1, 0), (t, 0, 1), (x, 3 * t, -2 * u)], [x, t, u])
    (B,) = automorphisms(L)
    Br = reduce_by_inner(L, B)
    assert sum(1 for e in Br if e == 0) > sum(1 for e in B if e == 0)
    assert hydon_discrete_symmetries(kdv, L) == [{x: -x, t: -t, u: u}]
    mkdv = evolution(lambda j: -u**2 * j.d(u, x) - j.d(u, x, x, x))
    L2 = LieAlgebra([(0, 1, 0), (1, 0, 0), (x, 3 * t, -u)], [x, t, u])
    found = hydon_discrete_symmetries(mkdv, L2)
    assert {x: x, t: t, u: -u} in found and {x: -x, t: -t, u: u} in found


def test_second_order_approximate():
    heat = evolution(lambda j: j.d(u, x, x))
    basis = [(1, 0, 0), (0, 1, 0), (0, 0, u), (x, 2 * t, 0), (2 * t, 0, -x * u),
             (4 * x * t, 4 * t**2, -(x**2 + 2 * t) * u)]
    K1 = heat.jet.d(u, x)**2
    res = approximate_symmetries(heat, K1, eps, basis, order=2)
    (r,) = [r for r in res if r["X0"] == (0, 0, u)]
    assert r["corrections"] == [(0, 0, -u**2 / 2), (0, 0, u**3 / 6)]
    gen = [p + eps * q + eps**2 * s for p, q, s in zip(r["X0"], *r["corrections"])]
    assert is_approximate_symmetry(heat, K1, eps, gen, order=2)
    first_only = [p + eps * q for p, q in zip(r["X0"], r["corrections"][0])]
    assert not is_approximate_symmetry(heat, K1, eps, first_only, order=2)


def test_two_potentials():
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t): j.total_derivative(u**-2 * j.d(u, x), 0)})
    laws = [(u, -u**-2 * j.d(u, x)), (x * u, -x * u**-2 * j.d(u, x) - 1 / u)]
    found, infinite, P = multi_potential_symmetries(S, laws)
    both = [f for f in found if len(f["uses"]) == 2]
    assert len(both) == 2
    v1, v2 = sp.symbols("v1 v2")
    assert any(sp.expand(f["generator"][0] - (v1 * x + v2)) == 0 for f in both)


def test_symbols_from_another_jet_are_recognised():
    # K1 built from a second copy of the equation: its u_x must not be
    # treated as a constant by the first system's jet
    heat1 = evolution(lambda j: j.d(u, x, x))
    heat2 = evolution(lambda j: j.d(u, x, x))
    ux = heat2.jet.d(u, x)
    assert heat1.jet.info(ux) == (0, (1, 0))
    (r,) = approximate_symmetries(heat1, ux**2, eps, [(0, 0, u)], order=2)
    assert r["corrections"] == [(0, 0, -u**2 / 2), (0, 0, u**3 / 6)]
    assert heat1.jet.info(sp.Symbol("u_q")) is None
    assert heat1.jet.info(sp.Symbol("v_x")) is None
