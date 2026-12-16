"""
Module 14: nonclassical symmetries.

Known results used: the Nagumo (FitzHugh-Nagumo) equation
u_t = u_xx + u(1 - u)(u - a) has, besides the classical x-translation, the
nonclassical symmetries xi = +-(sqrt2/2)(3u - 1 - a), phi = -(3/2)u(u - 1)(u - a)
(Nucci & Clarkson 1992); the two-front solution
u = (a e^th1 + e^th2)/(1 + e^th1 + e^th2), th1 = a x/sqrt2 + (a^2/2 - a)t,
th2 = x/sqrt2 + (1/2 - a)t, is invariant under the "+" one; the Fisher
equation has no new ones within the same ansatz.
"""
import pytest
import sympy as sp

from liesym.nonclassical import (is_invariant_solution, nonclassical_determining_equations,
                                 nonclassical_symmetries, polynomial_ansatz)
from liesym.pde import PDESystem

x, t, u, a = sp.symbols("x t u a")
s2 = sp.sqrt(2)


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


def ansatz():
    xi, cx = polynomial_ansatz(u, 1, "p")
    phi, cp = polynomial_ansatz(u, 3, "q")
    return xi, phi, cx + cp


def test_determining_equations_are_nonlinear():
    S = evolution(lambda j: j.d(u, x, x) + u * (1 - u) * (u - a))
    eqs = nonclassical_determining_equations(S)
    xi = sp.Function("xi")(x, t, u)
    assert sp.diff(xi, u, 2) in eqs
    # the term 2 xi xi_u makes them nonlinear
    assert any(e.has(xi * sp.diff(xi, u)) for e in eqs)


def test_nagumo_nonclassical():
    S = evolution(lambda j: j.d(u, x, x) + u * (1 - u) * (u - a))
    xi, phi, cs = ansatz()
    res = nonclassical_symmetries(S, xi, phi, cs)
    new = [r for r in res if not r["classical"]]
    assert len(new) == 2
    for sign in (1, -1):
        assert any(sp.simplify(r["xi"] - sign * s2 / 2 * (3 * u - 1 - a)) == 0 and
                   sp.simplify(r["phi"] + sp.Rational(3, 2) * u * (u - 1) * (u - a)) == 0
                   for r in new)
    assert any(r["classical"] for r in res)


def test_nagumo_two_front_solution():
    b = sp.Rational(1, 3)
    S = evolution(lambda j: j.d(u, x, x) + u * (1 - u) * (u - b))
    th1 = b * x / s2 + (b**2 / 2 - b) * t
    th2 = x / s2 + (sp.Rational(1, 2) - b) * t
    sol = (b * sp.exp(th1) + sp.exp(th2)) / (1 + sp.exp(th1) + sp.exp(th2))
    xi = s2 / 2 * (3 * u - 1 - b)
    phi = -sp.Rational(3, 2) * u * (u - 1) * (u - b)
    assert is_invariant_solution(S, sol, xi, phi)
    assert not is_invariant_solution(S, sol, -xi, phi)
    # not invariant under any travelling-wave (classical) symmetry c d_x + d_t
    c = sp.Symbol("c")
    assert sp.solve([(sp.diff(sol, t) + c * sp.diff(sol, x)).subs({x: 0, t: 0}),
                     (sp.diff(sol, t) + c * sp.diff(sol, x)).subs({x: 1, t: 0})], c) == []


def test_fisher_has_none_in_ansatz():
    S = evolution(lambda j: j.d(u, x, x) + u * (1 - u))
    xi, phi, cs = ansatz()
    assert all(r["classical"] for r in nonclassical_symmetries(S, xi, phi, cs))


def test_rejects_non_evolution():
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t, t): S.jet.d(u, x, x)})
    with pytest.raises(ValueError):
        nonclassical_determining_equations(S)
