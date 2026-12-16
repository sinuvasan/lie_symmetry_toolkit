"""
Module 12: potential symmetries.

Known results used: u_t = (u^{-2} u_x)_x has, through its potential system
v_x = u, v_t = u^{-2} u_x, the nonlocal symmetries
x v d_x - u(u x + v) d_u - 2t d_v and an infinite family
F(t, v) d_x - u^2 F_v d_u with F_t = F_vv (Bluman, Reid & Kumei 1988);
for Burgers' equation all finite potential symmetries project to point
symmetries and the only nonlocal ones are the Hopf-Cole family
exp(-v/2)(f d_v + (f_x - u f/2) d_u), f_t = f_xx; for KdV (law of mass) all
of them are point symmetries.
"""
import pytest
import sympy as sp

from liesym.pde import PDESystem
from liesym.potential import (check_law, lift, potential_equation,
                              potential_symmetries, potential_system)

x, t, u, v = sp.symbols("x t u v")


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


def burgers():
    S = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
    return S, u, -S.jet.d(u, x) - u**2 / 2


def nld():
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t): j.total_derivative(u**-2 * j.d(u, x), 0)})
    return S, u, -u**-2 * j.d(u, x)


def test_potential_equation_burgers():
    S, T, X = burgers()
    assert check_law(S, T, X)
    P, g = potential_equation(S, T, X)
    jp = P.jet
    assert g == jp.d(v, x)
    ((_, _), rhs), = P.equations.items()
    assert sp.simplify(rhs - jp.d(v, x, x) - jp.d(v, x)**2 / 2) == 0
    with pytest.raises(ValueError):
        potential_equation(S, u, S.jet.d(u, x))        # not a conservation law


def test_burgers_only_hopf_cole_is_nonlocal():
    S, T, X = burgers()
    found, infinite = potential_symmetries(S, T, X)
    kinds = sorted(f["kind"] for f in found)
    assert kinds == ["point"] * 5 + ["trivial"]
    assert infinite["kind"] == "potential"
    (f,) = infinite["functions"]
    xi, tau, phi, psi = infinite["generator"]
    assert xi == 0 and tau == 0
    assert sp.simplify(psi - f * sp.exp(-v / 2)) == 0
    assert sp.simplify(phi - (sp.diff(f, x) - u * f / 2) * sp.exp(-v / 2)) == 0


def test_nonlinear_diffusion_potential_symmetries():
    S, T, X = nld()
    found, infinite = potential_symmetries(S, T, X)
    gens = [f["generator"] for f in found if f["kind"] == "potential"]
    assert len(gens) == 2
    assert any(sp.simplify(g[0] - x * v) == 0 and g[1] == 0 and
               sp.simplify(g[2] + u * (u * x + v)) == 0 and g[3] == -2 * t for g in gens)
    (F,) = infinite["functions"]
    xi, tau, phi, psi = infinite["generator"]
    assert xi == F and tau == 0 and psi == 0
    assert sp.simplify(phi + u**2 * sp.diff(F, v)) == 0
    # the nonlocal generator is not a point symmetry of the equation itself
    assert not S.is_symmetry((x * v, 0, -u * (u * x + v)))
    assert potential_system(S, T, X).is_symmetry((x * v, 0, -u * (u * x + v), -2 * t))


def test_kdv_mass_law_gives_only_point_symmetries():
    S = evolution(lambda j: -u * j.d(u, x) - j.d(u, x, x, x))
    found, infinite = potential_symmetries(S, u, u**2 / 2 + S.jet.d(u, x, x))
    assert infinite is None
    assert sorted(f["kind"] for f in found) == ["point"] * 4 + ["trivial"]


def test_lift_projective_burgers():
    S, T, X = burgers()
    gen = lift(S, T, X, (t * x, t**2, -t - x**2 / 2))
    assert sp.simplify(gen[2] - (-t * u - x)) == 0
    assert S.is_symmetry(gen[:3])
