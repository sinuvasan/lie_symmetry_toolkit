"""
Chapter 23: symmetries with the Caputo derivative (0 < alpha < 1). The
prolongation gains the term -tau'' t^(1-alpha) u(x, 0)/Gamma(1-alpha), checked
here on explicit functions, so the projective symmetry is lost; the
kernel of the derivative changes from t^(alpha-1) to constants.
"""
import pytest
import sympy as sp

from liesym.fractional import (FractionalEquation, _is_zero, caputo_derivative,
                               fractional_symmetries, rl_derivative)
from liesym.fractional_reduction import check_solution

x, t, u = sp.symbols("x t u")
al = sp.Symbol("alpha", positive=True)


def test_caputo_derivative_of_powers():
    assert caputo_derivative(5, t, al) == 0
    assert caputo_derivative(t**2, t, al) == rl_derivative(t**2, t, al)
    assert rl_derivative(1, t, al) == t**(-al) / sp.gamma(1 - al)
    with pytest.raises(NotImplementedError):
        caputo_derivative(t**(al - 1), t, al)


def test_prolongation_formula_on_explicit_functions():
    tt = sp.Symbol("t", positive=True)
    for mu, nu in [(1, 0), (0, 1), (2, 3)]:
        for uu in [1 + tt**sp.Rational(7, 3), 2 + 3 * tt + tt**sp.Rational(7, 3)]:
            tau = mu * tt + nu * tt**2
            a = (al - 1) * nu * tt
            Q = sp.expand(a * uu - tau * sp.diff(uu, tt))
            lhs = caputo_derivative(Q, tt, al) + tau * sp.diff(caputo_derivative(uu, tt, al), tt)
            pred = (a - al * sp.diff(tau, tt)) * caputo_derivative(uu, tt, al) \
                - nu * tt**(1 - al) * uu.subs(tt, 0) / sp.gamma(1 - al)
            assert _is_zero(lhs - pred)


def test_projective_symmetry_is_lost():
    p = (1 + al) / (1 - al)
    rl, _ = fractional_symmetries([], t, u, al, u**p)
    cap, _ = fractional_symmetries([], t, u, al, u**p, derivative="caputo")
    assert (t**2, t * u * (al - 1)) in rl and len(rl) == 2
    assert len(cap) == 1 and cap[0][0] != t**2


def test_diffusion_kernels_differ():
    gens = [(0, 0, 1), (0, 0, x), (0, 0, t**(al - 1))]
    cap = FractionalEquation([x], t, u, al, "caputo")
    cap.set_rhs(cap.jet.d(u, x, x))
    rl = FractionalEquation([x], t, u, al)
    rl.set_rhs(rl.jet.d(u, x, x))
    assert [cap.is_symmetry(g) for g in gens] == [True, True, False]
    assert [rl.is_symmetry(g) for g in gens] == [False, False, True]
    assert len(cap.symmetries()[0]) == 3
    # an exact Caputo solution that is not a Riemann-Liouville one
    sol = x**2 + 2 * t**al / sp.gamma(al + 1)
    assert check_solution(cap, sol) and not check_solution(rl, sol)


def test_same_results_without_t_squared_or_b():
    for rhs in [lambda J: -J.d(u, x, x, x) + 6 * u * J.d(u, x),
                lambda J: J.d(u, x, x) + u * J.d(u, x)]:
        out = []
        for d in ("RL", "caputo"):
            e = FractionalEquation([x], t, u, al, d)
            out.append(e.set_rhs(rhs(e.jet)).symmetries()[0])
        assert out[0] == out[1]


def test_errors():
    with pytest.raises(NotImplementedError):
        FractionalEquation([x], t, u, sp.Rational(5, 2), "caputo")
    with pytest.raises(ValueError):
        FractionalEquation([x], t, u, al, "grunwald")
