"""
Module 7: group-invariant (similarity) solutions. Every solution is checked
by substituting it into the PDE (is_solution), independently of how it
was found.
"""
import pytest
import sympy as sp

from liesym.invariant_solutions import (invariant_form, invariant_solutions,
                                        is_solution, reduce_pde)
from liesym.pde import PDESystem

x, t, u, z = sp.symbols("x t u z")
c = sp.Symbol("c", positive=True)
F = sp.Function("F")


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


heat = evolution(lambda j: j.d(u, x, x))
burgers = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
kdv = evolution(lambda j: -u * j.d(u, x) - j.d(u, x, x, x))


def proportional(a, b):
    return sp.simplify(sp.expand(a) / sp.expand(b)).free_symbols <= set()


def test_heat_scaling_reduction():
    red = reduce_pde(heat, (x, 2 * t, 0), z=x / sp.sqrt(t))
    assert proportional(red["ode"], 2 * F(z).diff(z, 2) + z * F(z).diff(z))


def test_heat_kernel_from_galilean_boost():
    red, sols = invariant_solutions(heat, (2 * t, 0, -x * u))
    assert red["z"] == t
    assert len(sols) == 1
    u_sol, ok = sols[0]
    assert ok
    C1 = sp.Symbol("C1")
    assert sp.simplify(u_sol - C1 * sp.exp(-x**2 / (4 * t)) / sp.sqrt(t)) == 0


def test_projective_symmetry_solutions():
    _, sols = invariant_solutions(heat, (4 * x * t, 4 * t**2, -(x**2 + 2 * t) * u), z=x / t)
    assert sols and all(ok for _, ok in sols)


def test_prefactor():
    form = invariant_form(heat, (x, 2 * t, -u), z=x / sp.sqrt(t), prefactor=1 / sp.sqrt(t))
    assert form["ansatz"] == form["Fs"][0] / sp.sqrt(t)
    with pytest.raises(ValueError):
        invariant_form(heat, (x, 2 * t, -u), z=x / sp.sqrt(t), prefactor=t)


def test_travelling_waves():
    red = reduce_pde(kdv, (c, 1, 0), z=x - c * t)
    assert proportional(red["ode"], F(z).diff(z, 3) + F(z) * F(z).diff(z) - c * F(z).diff(z))
    assert is_solution(kdv, 3 * c * sp.sech(sp.sqrt(c) * (x - c * t) / 2)**2)
    assert is_solution(burgers, -c * (1 - sp.tanh(c * (x - c * t) / 2)))


def test_non_symmetry_is_rejected():
    with pytest.raises(ValueError):
        reduce_pde(heat, (x, t, 0), z=x / t)   # x d/dx + t d/dt is not a symmetry


def test_is_solution_rejects_wrong_answer():
    assert is_solution(heat, sp.exp(-x**2 / (4 * t))) is False
