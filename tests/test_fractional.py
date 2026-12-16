"""
Chapter 19: Lie symmetries of time-fractional equations (Riemann-Liouville),
checked against Gazizov, Kasatkin & Lukashchuk (2009) for the fractional
diffusion equation and against scaling arguments for nonlinear equations.
"""
import pytest
import sympy as sp

from liesym.fractional import (FractionalEquation, fractional_symmetries, rl_derivative,
                               series_coefficients)

x, y, t, u, k = sp.symbols("x y t u k")
al = sp.Symbol("alpha", positive=True)


def equation(rhs, space=(x,), alpha=al):
    eq = FractionalEquation(list(space), t, u, alpha)
    return eq.set_rhs(rhs(eq.jet))


def span_contains(basis, gen):
    """Is gen a constant combination of the basis generators?"""
    cs = sp.symbols(f"c0:{len(basis)}")
    combo = [sum(c * g[i] for c, g in zip(cs, basis)) - gen[i] for i in range(len(gen))]
    eqs = []
    for e in combo:
        e = sp.expand(e)
        if e != 0:
            eqs.extend(sp.Poly(e, x, y, t, u).coeffs())
    return sp.linsolve(eqs, cs) != sp.EmptySet


def test_rl_derivative():
    assert sp.simplify(rl_derivative(t**2, t, sp.Rational(1, 2))
                       - 8 * t**sp.Rational(3, 2) / (3 * sp.sqrt(sp.pi))) == 0
    assert rl_derivative(t**(al - 1), t, al) == 0        # the "fractional constant"
    assert sp.simplify(rl_derivative(1, t, al) - t**-al / sp.gamma(1 - al)) == 0
    with pytest.raises(NotImplementedError):
        rl_derivative(sp.exp(t), t, al)


def test_series_conditions():
    # a_t = (alpha - 1)/2 tau'' with tau quadratic kills every term
    tau, a = t + t**2, (al - 1) * t
    assert all(c == 0 for c in series_coefficients(a, tau, t, al, 8))
    assert any(c != 0 for c in series_coefficients(0, t**3, t, al, 4))


def test_fractional_diffusion():
    eq = equation(lambda j: j.d(u, x, x))
    basis, inf = eq.symmetries()
    assert len(basis) == 3
    for g in [(1, 0, 0), (x, 2 * t / al, 0), (0, 0, u)]:
        assert span_contains(basis, g)
    b, Db = inf["constraint"]
    assert sp.simplify(Db - sp.diff(b, x, 2)) == 0       # D_t^alpha b = b_xx
    # no time translation (t = 0 is the lower limit), no Galilean boost
    assert not eq.is_symmetry((0, 1, 0))
    assert not eq.is_symmetry((2 * t, 0, -x * u))
    # an explicit member of the infinite family: b = t^(alpha - 1)
    assert eq.is_symmetry((0, 0, t**(al - 1)))
    # numeric alpha
    basis, _ = equation(lambda j: j.d(u, x, x), alpha=sp.Rational(1, 2)).symmetries()
    assert span_contains(basis, (x, 4 * t, 0))


def test_two_space_dimensions():
    basis, inf = equation(lambda j: j.d(u, x, x) + j.d(u, y, y), space=(x, y)).symmetries()
    assert len(basis) == 5
    for g in [(1, 0, 0, 0), (0, 1, 0, 0), (y, -x, 0, 0), (x, y, 2 * t / al, 0), (0, 0, 0, u)]:
        assert span_contains(basis, g)


@pytest.mark.parametrize("rhs, scaling", [
    (lambda j: j.d(u, x, x) + u * j.d(u, x), (x, 2 * t / al, -u)),        # Burgers
    (lambda j: -u * j.d(u, x) - j.d(u, x, x, x), (x, 3 * t / al, -2 * u)),  # KdV
    (lambda j: j.d(u, x, x) + u**2, (x, 2 * t / al, -2 * u)),
])
def test_nonlinear_two_dimensional(rhs, scaling):
    basis, inf = equation(rhs).symmetries()
    assert inf is None and len(basis) == 2
    assert span_contains(basis, (1, 0, 0)) and span_contains(basis, scaling)


def test_nonlinear_diffusion_symbolic_power():
    basis, _ = equation(lambda j: j.total_derivative(u**k * j.d(u, x), 0)).symmetries()
    assert len(basis) == 3
    eq = equation(lambda j: j.total_derivative(u**k * j.d(u, x), 0))
    assert eq.is_symmetry((0, t, -al * u / k))
    assert eq.is_symmetry((x, 0, 2 * u / k))


def test_linear_source_and_shortcut():
    basis, inf = fractional_symmetries([x], t, u, al,
                                       FractionalEquation([x], t, u, al).jet.d(u, x, x) + u)
    assert len(basis) == 2 and inf is not None      # the scaling is lost


def test_integer_alpha_rejected():
    with pytest.raises(ValueError):
        FractionalEquation([x], t, u, 1)
