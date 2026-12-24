"""Chapter 26: systems and space-fractional equations; Caputo with 1 < alpha < 2 (Ch. 23)."""
import pytest
import sympy as sp

from liesym.fractional import FractionalEquation, _is_zero, caputo_derivative, fractional_symmetries
from liesym.fractional_space import SpaceFractionalEquation
from liesym.fractional_systems import FractionalSystem

x, t, u, v = sp.symbols("x t u v")
al = sp.Symbol("alpha", positive=True)
be = sp.Symbol("beta", positive=True)


def test_coupled_burgers():
    S = FractionalSystem([x], t, [u, v], al)
    J = S.jet
    uvx = J.d(u, x) * v + u * J.d(v, x)
    S.set_rhs([J.d(u, x, x) + 2 * u * J.d(u, x) - uvx, J.d(v, x, x) + 2 * v * J.d(v, x) - uvx])
    assert S.symmetries() == ([(1, 0, 0, 0), (x, 2 * t / al, -u, -v)], None)


def test_linear_system_rotation_and_caputo_kernel():
    for d in ("RL", "caputo"):
        S = FractionalSystem([x], t, [u, v], al, d)
        J = S.jet
        S.set_rhs([-J.d(v, x, x), J.d(u, x, x)])
        basis, infinite = S.symmetries()
        assert (0, 0, v, -u) in basis and infinite is not None
        assert S.is_symmetry((0, 0, 1, 0)) == (d == "caputo")
        assert S.is_symmetry((0, 0, t**(al - 1), 0)) == (d == "RL")


def test_single_component_agrees_with_fractional_equation():
    S = FractionalSystem([x], t, [u], al)
    S.set_rhs([S.jet.d(u, x, x) + u**2])
    e = FractionalEquation([x], t, u, al)
    e.set_rhs(e.jet.d(u, x, x) + u**2)
    assert S.symmetries()[0] == e.symmetries()[0]


def test_space_fractional_diffusion():
    e = SpaceFractionalEquation(x, t, u, be)
    e.set_rhs(e.V)
    basis, infinite = e.symmetries()
    assert set(basis) == {(x, be * t, 0), (0, 1, 0), (0, 0, u)}
    assert infinite["constraint"][1] == sp.Derivative(infinite["constraint"][0], t)
    assert e.is_symmetry((0, 0, x**(be - 1)))          # the kernel of D_x^beta
    assert not e.is_symmetry((1, 0, 0))                # x = 0 must stay fixed


def test_space_fractional_nonlinear():
    e = SpaceFractionalEquation(x, t, u, be)
    e.set_rhs(-e.V + u**2)
    assert set(e.symmetries()[0]) == {(x, be * t, -be * u), (0, 1, 0)}


def test_caputo_between_one_and_two():
    T = sp.Symbol("t", positive=True)
    for a in (sp.Rational(3, 2), sp.Rational(7, 5)):
        assert caputo_derivative(3 + 2 * T, T, a) == 0
        for mu, nu in [(1, 0), (0, 1), (2, 3)]:
            uu = 1 + 2 * T + T**sp.Rational(7, 3)
            tau = mu * T + nu * T**2
            A = sp.Rational(1, 3) + (a - 1) * nu * T
            Q = sp.expand(A * uu - tau * sp.diff(uu, T))
            lhs = caputo_derivative(Q, T, a) + tau * sp.diff(caputo_derivative(uu, T, a), T)
            pred = (A - a * sp.diff(tau, T)) * caputo_derivative(uu, T, a) \
                - 2 * nu * T**(2 - a) * 2 / sp.gamma(2 - a)          # u_t(0) = 2
            assert _is_zero(lhs - pred)
    p = (1 + al) / (1 - al)
    assert len(fractional_symmetries([], t, u, al, u**p)[0]) == 2
    e = FractionalEquation([], t, u, al, "caputo", caputo_n=2)
    assert len(e.set_rhs(u**p).symmetries()[0]) == 1
    e = FractionalEquation([x], t, u, al, "caputo", caputo_n=2)
    e.set_rhs(e.jet.d(u, x, x))
    assert e.is_symmetry((0, 0, x * t)) and not e.is_symmetry((0, 0, t**(al - 2)))
    with pytest.raises(NotImplementedError):
        FractionalEquation([x], t, u, sp.Rational(5, 2), "caputo")
