"""
Module 11: conservation laws by multipliers, and nonlinear self-adjointness.

Known results used: KdV has exactly the multipliers 1, u, u^2/2 + u_xx and
x - t u among those depending on (x, t, u, u_x, u_xx) (mass, momentum,
energy, Galilean law); the heat equation's multipliers are the solutions of
the adjoint equation f_t + f_xx = 0; Burgers' equation has only Lambda = 1
up to that order; KdV is strictly self-adjoint (phi = u), and Ibragimov's
construction gives trivial laws from the translations but mass and the u^2
law from the Galilean boost and the scaling.
"""
import pytest
import sympy as sp

from liesym.conservation_laws import (characteristic_of_density, conservation_law,
                                      density_flux, formal_adjoint, ibragimov_current,
                                      is_multiplier, is_trivial_density, multipliers,
                                      polynomial_multipliers, self_adjointness)
from liesym.noether import divergence
from liesym.pde import PDESystem

x, t, u, h, w = sp.symbols("x t u h w")


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


KDV = lambda j: -u * j.d(u, x) - j.d(u, x, x, x)


def test_kdv_multipliers_and_densities():
    kdv = evolution(KDV)
    j = kdv.jet
    basis, infinite = multipliers(kdv, order=2)
    assert infinite is None
    expected = [(1,), (u,), (t * u - x,), (u**2 / 2 + j.d(u, x, x),)]
    assert len(basis) == 4
    for m in expected:
        assert any(sp.simplify(m[0] - b[0]) == 0 for b in basis)
    for m in basis:
        T, X = density_flux(kdv, m)
        # the density's characteristic is the multiplier again
        assert sp.simplify(characteristic_of_density(kdv, T)[0] - m[0]) == 0


def test_current_is_exact_divergence():
    kdv = evolution(KDV)
    m = (u,)
    P = conservation_law(kdv, m)
    ((a, J0), rhs), = kdv.equations.items()
    Delta = kdv.jet.sym(a, J0) - rhs
    assert sp.simplify(divergence(kdv.jet, P) - u * Delta) == 0
    with pytest.raises(ValueError):
        conservation_law(kdv, (x,))


def test_heat_multipliers_solve_adjoint_equation():
    heat = evolution(lambda j: j.d(u, x, x))
    basis, infinite = multipliers(heat, order=1)
    assert basis == []
    (f,) = infinite["functions"]
    (c,) = infinite["constraints"]
    assert sp.simplify(c - (sp.diff(f, t) + sp.diff(f, x, 2))) == 0


def test_burgers_only_mass():
    burgers = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
    basis, infinite = multipliers(burgers, order=2)
    assert basis == [(1,)] and infinite is None


def test_wave_equation_polynomial_multipliers():
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t, t): j.d(u, x, x)})
    with pytest.raises(RuntimeError):
        multipliers(S, order=1)
    found = polynomial_multipliers(S, [x, t, u, j.d(u, x), j.d(u, t)], 2)
    assert (j.d(u, t),) in found and (j.d(u, x),) in found   # energy, momentum
    assert all(is_multiplier(S, m) for m in found)


def test_shallow_water_system():
    S = PDESystem([x, t], [h, w])
    J = S.jet
    S.set_equations({J.d(h, t): -(h * J.d(w, x) + w * J.d(h, x)),
                     J.d(w, t): -(w * J.d(w, x) + J.d(h, x))})
    found = polynomial_multipliers(S, [x, t, h, w], 2)
    assert len(found) == 5
    T, X = density_flux(S, (h + w**2 / 2, h * w))   # energy
    assert sp.simplify(T - h * (h + w**2) / 2) == 0


def test_kdv_self_adjointness_and_ibragimov():
    kdv = evolution(KDV)
    Fstar, J2, v = formal_adjoint(kdv)
    j = kdv.jet
    # F* = -(v_t + u v_x + v_xxx)
    assert sp.expand(Fstar + J2.d(v, t) + u * J2.d(v, x) + J2.d(v, x, x, x)) == 0
    phis, infinite = self_adjointness(kdv)
    assert infinite is None
    assert set(sp.simplify(p) for p in phis) == {u, t * u - x, 1}
    # translations: trivial; Galilean boost: mass; scaling: u^2
    T, _ = density_flux(kdv, P=ibragimov_current(kdv, (1, 0, 0), u))
    assert is_trivial_density(kdv, T)
    T, _ = density_flux(kdv, P=ibragimov_current(kdv, (t, 0, 1), u))
    assert characteristic_of_density(kdv, T) == (1,)
    T, _ = density_flux(kdv, P=ibragimov_current(kdv, (x, 3 * t, -2 * u), u))
    assert sp.simplify(characteristic_of_density(kdv, T)[0] / u).is_number


def test_heat_nonlinear_self_adjointness():
    heat = evolution(lambda j: j.d(u, x, x))
    phis, infinite = self_adjointness(heat)
    (c,) = infinite["constraints"]
    (f,) = infinite["functions"]
    assert sp.simplify(c - (sp.diff(f, t) + sp.diff(f, x, 2))) == 0
