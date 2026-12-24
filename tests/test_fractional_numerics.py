"""Chapter 25: the L1 solver and numerical checks of symbolic results."""
import numpy as np
import sympy as sp

from liesym.fractional import FractionalEquation
from liesym.fractional_conservation import conservation_laws
from liesym.fractional_numerics import (check_law_numerically, fractional_integral_grid,
                                        max_error, solve)
from liesym.fractional_reduction import wright_numeric

x, t, u = sp.symbols("x t u")
al = sp.Symbol("alpha", positive=True)
half = sp.Rational(1, 2)


def test_product_integration_is_exact_for_linear_and_close_for_t_squared():
    import math
    tt = np.linspace(0, 1, 51)
    I = fractional_integral_grid(tt, tt[1], 0.6)
    assert abs(I[-1] - 1 / math.gamma(2.6)) < 1e-12
    I = fractional_integral_grid(tt**2, tt[1], 0.6)
    assert abs(I[-1] - 2 / math.gamma(3.6)) < 2e-4


def test_l1_order_on_a_smooth_solution():
    e = FractionalEquation([x], t, u, al, "caputo")
    e.set_rhs(e.jet.d(u, x, x) - 2 + 2 * t**(2 - al) / sp.gamma(3 - al))
    errs = []
    for M in (10, 20, 40):
        X, T, U = solve(e, 0, 1, 1, 16, M, x**2, t**2, 1 + t**2, alpha_value=half)
        errs.append(max_error(X, T, U, x**2 + t**2, x, t))
    rates = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(1.3 < r < 1.7 for r in rates)                # 2 - alpha = 1.5


def test_numerical_solution_approaches_the_wright_solution():
    e = FractionalEquation([x], t, u, al, "caputo")
    e.set_rhs(e.jet.d(u, x, x))
    a = 0.5

    def W(xv, tv):
        return 0.0 if tv == 0 else float(tv**(-a / 2) * wright_numeric(-xv * tv**(-a / 2), -a / 4 * 2,
                                                                         1 - a / 2, 120))
    errs = []
    for N, M in [(20, 40), (40, 160)]:
        X, T, U = solve(e, 1, 3, 1, N, M, 0, lambda tv: W(1, tv), lambda tv: W(3, tv),
                        alpha_value=half)
        errs.append(max(abs(U[-1, i] - W(X[i], 1.0)) for i in range(len(X))))
    assert errs[1] < errs[0] / 10 and errs[1] < 1e-5


def test_conservation_laws_hold_numerically():
    e = FractionalEquation([x], t, u, al, "caputo")
    J = e.jet
    e.set_rhs(J.d(u, x)**2 + u * J.d(u, x, x))           # (u u_x)_x
    laws = conservation_laws(e)
    assert len(laws) == 6
    ratios = []
    for N in (20, 80):
        X, T, U = solve(e, 0, 1, 1, N, N, sp.sqrt(1 + 3 * x), 1 + t**2, 2 + t**2, alpha_value=half)
        ratios.append([check_law_numerically(e, law, X, T, U, alpha_value=half)[0] for law in laws])
    assert all(b < a / 2.5 for a, b in zip(*ratios))
