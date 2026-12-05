"""
Module 6: group classification, checked against Ovsiannikov's classical
classification of the nonlinear diffusion equation u_t = (K(u) u_x)_x
(see Bluman & Kumei 1989, sec. 4.2.4; Ibragimov's CRC Handbook vol. 1).
"""
import sympy as sp

from liesym.classification import (classification_table, classify_parameter,
                                   classifying_equations, extension, kernel)
from liesym.pde import PDESystem

x, t, u, sigma, n = sp.symbols("x t u sigma n")
Kf = sp.Function("K")(u)


def diffusion(K):
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t): K * j.d(u, x, x) + sp.diff(K, u) * j.d(u, x)**2})
    return S


def burgers_family(m):
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t): j.d(u, x, x) - u**m * j.d(u, x)})
    return S


def test_kernel_of_nonlinear_diffusion():
    ker = kernel(diffusion(Kf), Kf)
    assert len(ker) == 3
    S = diffusion(Kf)
    for g in ker:
        assert S.is_symmetry(g)


def test_classifying_equations_contain_K_prime():
    _, remaining = classifying_equations(diffusion(Kf), Kf)
    assert remaining
    assert all(e.has(Kf) for e in remaining)
    assert any(e.has(sp.Derivative(Kf, u)) for e in remaining)


def test_power_law_classification():
    cases = classify_parameter(lambda s: diffusion(u**s), sigma)
    rows = {r[0]: r for r in classification_table(cases, sigma)}
    assert rows[sigma][1] == 4                       # generic u**sigma
    assert rows[sp.Rational(-4, 3)][1:] == (5, False, True)
    assert rows[0][1:] == (6, True, True)            # heat equation


def test_exponential_extension():
    ker = kernel(diffusion(Kf), Kf)
    basis, _ = diffusion(sp.exp(u)).symmetries()
    extra = extension(basis, ker)
    assert len(extra) == 1
    assert diffusion(sp.exp(u)).is_symmetry(extra[0])


def test_generalised_burgers_family():
    cases = classify_parameter(burgers_family, n)
    table = classification_table(cases, n)
    genuine = {r[0]: r[1] for r in table if r[3]}
    assert dict(genuine) == {0: 6, 1: 5}
    assert table[0][1] == 3


def wave_family(k):
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t, t): u**k * j.d(u, x, x)
                     + k * u**(k - 1) * j.d(u, x)**2})
    return S


def test_nonlinear_wave_classification():
    # u_tt = (u**sigma u_x)_x. Generic 4, extensions at -4, -4/3 and 0 (linear);
    # every generator is also checked with is_symmetry. Literature source
    # (usually attributed to Ames, Lohner & Adams 1981) not yet verified.
    cases = classify_parameter(wave_family, sigma)
    table = classification_table(cases, sigma)
    assert table[0][1] == 4
    genuine = {r[0]: r[1:] for r in table if r[3]}
    assert genuine == {-4: (5, False, True), sp.Rational(-4, 3): (5, False, True),
                       0: (0, True, True)}


def test_no_spurious_generators_regression():
    # sigma = -1 once produced a generator that failed is_symmetry, because
    # integrating F(x)'' = g(t) gave F = x**2 g(t)/2
    S = wave_family(-1)
    basis, _ = S.symmetries()
    assert len(basis) == 4
    assert all(S.is_symmetry(g) for g in basis)
