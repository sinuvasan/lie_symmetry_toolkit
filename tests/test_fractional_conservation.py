"""
Chapter 20: conservation laws of time-fractional equations from their Lie
symmetries (Lukashchuk 2015). Each law is checked identically (Lagrange
identity) and, where an explicit solution is known, exactly on it.
"""
import pytest
import sympy as sp

from liesym.fractional import FractionalEquation
from liesym.fractional_conservation import (FracD, adjoint_equation, adjoint_substitutions,
                                            check_on_solution, conservation_laws,
                                            conserved_vector)

x, t, u, k = sp.symbols("x t u k")
al = sp.Symbol("alpha", positive=True)


def equation(rhs, alpha=al):
    eq = FractionalEquation([x], t, u, alpha)
    return eq.set_rhs(rhs(eq.jet))


def diffusion_solutions(a):
    """Exact solutions of D_t^a u = u_xx (t^(a-1) is annihilated by D_t^a)."""
    return [x**2 * t**(a - 1) / sp.gamma(a) + 2 * t**(2 * a - 1) / sp.gamma(2 * a),
            x**3 * t**(a - 1) / sp.gamma(a) + 6 * x * t**(2 * a - 1) / sp.gamma(2 * a)]


def test_adjoint_of_diffusion():
    eq = equation(lambda j: j.d(u, x, x))
    Fstar, v, cDv = adjoint_equation(eq)
    assert sp.expand(Fstar - cDv + sp.Symbol("v_xx")) == 0
    basis, inf = adjoint_substitutions(eq)
    assert basis == [1, x] and inf is None


def test_diffusion_laws_on_exact_solutions():
    eq = equation(lambda j: j.d(u, x, x))
    laws = conservation_laws(eq)
    assert len(laws) == 6                       # 3 symmetries x (phi = 1, x)
    for law in laws:
        assert law["Ct"].has(FracD)
        for sol in diffusion_solutions(al):
            assert check_on_solution(eq, law, sol)
    # the mass law: phi = 1, X = u d_u -> D_t(D_t^(alpha-1) u) - D_x(u_x) = 0
    mass = conserved_vector(eq, (0, 0, u), 1)
    assert mass["Ct"] == FracD(u, al - 1) and mass["Cx"] == [-eq.jet.d(u, x)]


def test_diffusion_wave_alpha_three_halves():
    a = sp.Rational(3, 2)
    eq = equation(lambda j: j.d(u, x, x), alpha=a)
    for law in conservation_laws(eq):
        for sol in diffusion_solutions(a):
            assert check_on_solution(eq, law, sol)


@pytest.mark.parametrize("rhs, sign", [
    (lambda j: j.d(u, x, x) + u * j.d(u, x), 1),          # Burgers
    (lambda j: -u * j.d(u, x) - j.d(u, x, x, x), -1),      # KdV
])
def test_burgers_kdv_on_self_similar_solution(rhs, sign):
    # u = c x t^(-alpha) with c = Gamma(1 - alpha)/Gamma(1 - 2 alpha)
    eq = equation(rhs)
    assert adjoint_substitutions(eq)[0] == [1]
    sol = sign * sp.gamma(1 - al) / sp.gamma(1 - 2 * al) * x * t**(-al)
    laws = conservation_laws(eq)
    assert len(laws) == 2
    assert all(check_on_solution(eq, law, sol) for law in laws)


def test_nonlinear_diffusion_symbolic_power():
    eq = equation(lambda j: j.total_derivative(u**k * j.d(u, x), 0))
    assert adjoint_substitutions(eq)[0] == [1, x]
    assert len(conservation_laws(eq)) == 6


def test_errors():
    eq = equation(lambda j: j.d(u, x, x))
    with pytest.raises(ValueError):
        conserved_vector(eq, (0, 1, 0), 1)                 # not a symmetry
    with pytest.raises(ValueError):
        conserved_vector(eq, (1, 0, 0), x**2)              # phi_xx != 0
    with pytest.raises(ValueError):
        conserved_vector(eq, (1, 0, 0), t)                 # phi(t) must be written with T
    T = sp.Symbol("T", positive=True)
    with pytest.raises(ValueError):
        conserved_vector(eq, (1, 0, 0), (T - t)**al)       # cD_{T-} phi != phi_xx
    with pytest.raises(ValueError):
        check_on_solution(eq, conserved_vector(eq, (1, 0, 0), 1), x**2)   # not a solution


# ---- phi depending on t, and Caputo equations ------------------------------
from liesym.fractional_conservation import (JTerm, J_numeric, adjoint_substitutions as _adj,
                                            check_on_solution as _check, conservation_laws as _laws,
                                            conserved_vector as _cv, right_integral)
from liesym.fractional import FractionalEquation as _FE


def _diffusion(d="RL"):
    xx, tt, uu = sp.symbols("x t u")
    a = sp.Symbol("alpha", positive=True)
    e = _FE([xx], tt, uu, a, d)
    return e.set_rhs(e.jet.d(uu, xx, xx)), xx, tt, uu, a


def test_phi_depending_on_t():
    e, xx, tt, uu, a = _diffusion()
    T = sp.Symbol("T", positive=True)
    basis, _ = _adj(e, levels=1, T=T)
    assert len(basis) == 2
    assert sp.simplify(basis[0] - (xx**2 * sp.gamma(a + 1) / 2 + (T - tt)**a)) == 0
    sol = xx**2 * tt**(a - 1) / sp.gamma(a) + 2 * tt**(2 * a - 1) / sp.gamma(2 * a)
    for phi in basis:
        for g in e.symmetries()[0]:
            law = _cv(e, g, phi)
            assert law["Ct"].atoms(JTerm) and _check(e, law, sol)
            bad = dict(law, Ct=law["Ct"].subs({j: 0 for j in law["Ct"].atoms(JTerm)}))
            if g == (0, 0, uu):
                assert not _check(e, bad, sol)          # the J term is needed


def test_derivative_of_J_numerically():
    a, T, t0 = 0.4, 2.0, 0.8
    f = lambda s_: s_**0.7
    g = lambda r: (T - r)**0.5
    h = 1e-4
    num = (J_numeric(f, g, t0 + h, T, a, 25) - J_numeric(f, g, t0 - h, T, a, 25)) / (2 * h)
    ts, Ts = sp.symbols("t T")
    form = (t0**0.7 * right_integral((Ts - ts)**sp.Rational(1, 2), ts, Ts, 1 - sp.Float(a))
            - (Ts - ts)**sp.Rational(1, 2) * sp.gamma(1.7) / sp.gamma(2.7 - a) * ts**(1.7 - a))
    assert abs(float(num) - float(form.subs({ts: t0, Ts: T}))) < 1e-7


def test_caputo_laws():
    e, xx, tt, uu, a = _diffusion("caputo")
    laws = _laws(e)
    assert len(laws) == 6
    sol = xx**2 + 2 * tt**a / sp.gamma(a + 1)
    assert all(_check(e, law, sol) for law in laws)
