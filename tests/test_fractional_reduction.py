"""
Chapter 22: invariant solutions of time-fractional equations (Erdelyi-Kober
reductions). Every solution is checked in the original equation with the
Riemann-Liouville derivative of powers.
"""
import pytest
import sympy as sp

from liesym.fractional import FractionalEquation
from liesym.fractional_reduction import (ErdelyiKober, check_reduction_identity, check_solution,
                                         ek_multiplier, ek_numeric, power_solutions,
                                         series_solution, similarity_reduction)

x, t, u = sp.symbols("x t u")
al = sp.Symbol("alpha", positive=True)


def equation(rhs):
    eq = FractionalEquation([x], t, u, al)
    return eq.set_rhs(rhs(eq.jet))


def test_mellin_symbol_matches_the_integral_definition():
    for s, tau, a, d in [(0.7, 1.2, 0.4, 0.3), (-0.5, 0.9, 0.75, 0.5), (1.2, 1.5, 0.3, 1.0)]:
        num = ek_numeric(s, tau, a, d, z=1.3)
        exact = sp.N(ek_multiplier(s, tau, a, d) * sp.Float(1.3)**s, 25)
        assert abs(num - exact) < 1e-15


def test_diffusion_reduction():
    eq = equation(lambda J: J.d(u, x, x))
    g = sp.Symbol("gamma")
    red = similarity_reduction(eq, (x, 2 * t / al, g * u))
    assert red.kind == "erdelyi-kober"
    assert red.delta == al / 2 and sp.simplify(red.kappa - g * al / 2) == 0
    assert isinstance(red.lhs, ErdelyiKober)
    assert red.rhs == sp.Derivative(red.f(red.z), (red.z, 2))
    assert check_reduction_identity(red)
    with pytest.raises(ValueError):
        similarity_reduction(eq, (0, t, g * u))       # not a symmetry


def test_diffusion_series_terminating_and_infinite():
    eq = equation(lambda J: J.d(u, x, x))
    # kappa = 2 alpha - 1: s0 = 2, two terms, exact
    red = similarity_reduction(eq, (x, 2 * t / al, 2 * (2 * al - 1) / al * u))
    f, uu, finite = series_solution(red)
    assert finite
    expected = x**2 * t**(al - 1) + 2 * sp.gamma(al) / sp.gamma(2 * al) * t**(2 * al - 1)
    assert sp.simplify(uu - expected) == 0 and check_solution(eq, uu)
    # s0 = 1/2: infinite; the truncation leaves exactly its last term (checked inside)
    red = similarity_reduction(eq, (x, 2 * t / al, 2 / al * (al - 1 + al / 4) * u))
    f, uu, finite = series_solution(red, terms=4)
    assert not finite and len(sp.Add.make_args(f)) == 4


def test_power_solutions_of_burgers_kdv_and_reaction():
    cases = [(lambda J: J.d(u, x, x) + u * J.d(u, x), (x, 2 * t / al, -u), 1),
             (lambda J: -J.d(u, x, x, x) + 6 * u * J.d(u, x), (x, 3 * t / al, -2 * u),
              sp.Rational(1, 6)),
             (lambda J: J.d(u, x, x) + u**2, (x, 2 * t / al, -2 * u), None)]
    ratio = sp.gamma(1 - al) / sp.gamma(1 - 2 * al)
    for rhs, gen, c in cases:
        eq = equation(rhs)
        sols = power_solutions(similarity_reduction(eq, gen))
        assert len(sols) == 1
        uu = sols[0][1]
        assert check_solution(eq, uu)
        want = c * ratio * x * t**(-al) if c is not None else ratio * t**(-al)
        assert sp.simplify(uu - want) == 0


def test_translation_gives_a_fractional_ode():
    eq = equation(lambda J: J.d(u, x, x) + u**2)
    red = similarity_reduction(eq, (1, 0, 0))
    assert red.kind == "ode-t" and red.rhs == red.f(t)**2
    (f, uu), = power_solutions(red)
    assert sp.simplify(uu - sp.gamma(1 - al) / sp.gamma(1 - 2 * al) * t**(-al)) == 0
    eq = equation(lambda J: J.d(u, x, x))
    (f, uu), = power_solutions(similarity_reduction(eq, (1, 0, 0)))
    assert uu == sp.Symbol("C") * t**(al - 1)       # the kernel of D_t^alpha


def test_limits():
    eq = equation(lambda J: J.d(u, x, x))
    with pytest.raises(NotImplementedError):
        similarity_reduction(eq, (0, 0, t**(al - 1)))       # eta not gamma*u
    ep = FractionalEquation([], t, u, al).set_rhs(u**((1 + al) / (1 - al)))
    with pytest.raises(NotImplementedError):
        similarity_reduction(ep, (0, t**2, (al - 1) * t * u))   # no space variable


# ---- Wright functions and Caputo reductions ---------------------------------
from liesym.fractional_reduction import WrightW, check_wright_numeric, wright_numeric, wright_solutions


def test_wright_numeric_values():
    import mpmath as mp
    # W_{-1/2, 1/2}(-z) = exp(-z^2/4)/sqrt(pi)  (the M-Wright function of order 1/2)
    for zv in (0.5, 2.0, 6.0):
        assert abs(wright_numeric(-zv, -0.5, 0.5, 60) - mp.exp(-zv**2 / 4) / mp.sqrt(mp.pi)) < 1e-30


def test_wright_solution_of_fractional_diffusion():
    eq = FractionalEquation([x], t, u, al)
    eq.set_rhs(3 * eq.jet.d(u, x, x))
    red = similarity_reduction(eq, (x, 2 * t / al, sp.Rational(3, 5) / al * u))   # kappa = 3/10
    (w,) = wright_solutions(red)
    assert w.atoms(WrightW)
    assert check_wright_numeric(eq, w, 1.2, 0.9, sp.Rational(2, 5), dps=25) < 1e-12


def test_caputo_reduction_and_series():
    ec = FractionalEquation([x], t, u, al, "caputo").set_rhs(equation(lambda J: J.d(u, x, x)).rhs)
    red = similarity_reduction(ec, (x, 2 * t / al, 2 * u))          # kappa = alpha
    f, uu, finite = series_solution(red)
    assert finite and sp.simplify(uu - (x**2 + 2 * t**al / sp.gamma(al + 1))) == 0
    assert check_solution(ec, uu)
    eb = FractionalEquation([x], t, u, al, "caputo")
    eb.set_rhs(eb.jet.d(u, x, x) + u * eb.jet.d(u, x))
    assert power_solutions(similarity_reduction(eb, (x, 2 * t / al, -u))) == []   # x t^-alpha: no
