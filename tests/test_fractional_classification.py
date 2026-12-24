"""Chapter 24: group classification of D_t^alpha u = (K(u) u_x)_x."""
import sympy as sp

from liesym.fractional_classification import (classification_table, classify_parameter,
                                              classifying_equations, kernel, nonlinear_diffusion)

x, t, u = sp.symbols("x t u")
al = sp.Symbol("alpha", positive=True)
sg = sp.Symbol("sigma")


def table(K, derivative="RL"):
    cases = classify_parameter(lambda v: nonlinear_diffusion(K(v), [x], t, u, al, derivative), sg)
    return {row[0]: row for row in classification_table(cases, sg)}


def test_kernel_and_classifying_equations():
    K = sp.Function("K")(u)
    for d in ("RL", "caputo"):
        eq = nonlinear_diffusion(K, [x], t, u, al, d)
        assert set(kernel(eq, K)) == {(al * x, 2 * t, 0), (1, 0, 0)}
    sol, rem = classifying_equations(nonlinear_diffusion(K, [x], t, u, al), K)
    assert rem and all(e.has(K) for e in rem)


def test_power_law_riemann_liouville():
    rows = table(lambda v: u**v)
    assert rows[sg][1] == 3
    assert rows[sp.Rational(-4, 3)][3] == [(x**2, 0, -3 * u * x)]
    special = 2 * al / (1 - al)
    key = next(k for k in rows if k != sg and sp.simplify(k - special) == 0)
    assert rows[key][3] == [(0, t**2, t * u * (al - 1))]          # projective
    assert rows[0][2]                                             # linear: infinite
    assert rows[-1][3] == [] and rows[1][3] == []


def test_power_law_caputo_has_no_projective_case():
    rows = table(lambda v: u**v, "caputo")
    assert all(sp.simplify(k - 2 * al / (1 - al)) != 0 for k in rows if k != sg)
    assert rows[sp.Rational(-4, 3)][3] == [(x**2, 0, -3 * u * x)]


def test_exponential_extension_only_for_caputo():
    rl = classify_parameter(lambda v: nonlinear_diffusion(sp.exp(v * u), [x], t, u, al), sg)
    cap = classify_parameter(lambda v: nonlinear_diffusion(sp.exp(v * u), [x], t, u, al, "caputo"), sg)
    assert len(rl[sg][0]) == 2
    assert len(cap[sg][0]) == 3 and (x, 0, 2 / sg) in cap[sg][0]
