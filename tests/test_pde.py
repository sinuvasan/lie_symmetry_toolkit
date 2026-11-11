"""
Module 5: Lie point symmetries of PDEs. Dimensions checked against the
standard tables (Olver 1986, ch. 2; Bluman & Kumei 1989, ch. 4;
Ibragimov's CRC Handbook vol. 1).
"""
import pytest
import sympy as sp

from liesym.pde import PDESystem

x, t, u, v, y = sp.symbols("x t u v y")


def system(X, U, eqs):
    S = PDESystem(X, U)
    S.set_equations(eqs(S.jet))
    return S


CASES = [
    # name, independent, dependent, equations, finite dimension, has infinite part
    ("heat", [x, t], [u], lambda j: {j.d(u, t): j.d(u, x, x)}, 6, True),
    ("Burgers", [x, t], [u],
     lambda j: {j.d(u, t): j.d(u, x, x) + u * j.d(u, x)}, 5, False),
    ("KdV", [x, t], [u],
     lambda j: {j.d(u, t): -u * j.d(u, x) - j.d(u, x, x, x)}, 4, False),
    ("mKdV", [x, t], [u],
     lambda j: {j.d(u, t): -u**2 * j.d(u, x) - j.d(u, x, x, x)}, 3, False),
    ("NLS as a real system", [x, t], [u, v],
     lambda j: {j.d(u, t): -j.d(v, x, x) - (u**2 + v**2) * v,
                j.d(v, t): j.d(u, x, x) + (u**2 + v**2) * u}, 5, False),
    # one independent variable: must agree with the ODE code of Module 4
    ("ODE y''=0 via PDE code", [x], [y], lambda j: {j.d(y, x, x): 0}, 8, False),
]


@pytest.mark.parametrize("name,X,U,eqs,dim,infinite", CASES,
                         ids=[c[0] for c in CASES])
def test_pde_symmetries(name, X, U, eqs, dim, infinite):
    S = system(X, U, eqs)
    basis, inf = S.symmetries()
    assert len(basis) == dim
    assert (inf is not None) == infinite
    for g in basis:
        assert S.is_symmetry(g), S.format_generator(g)


def test_heat_superposition():
    S = system([x, t], [u], lambda j: {j.d(u, t): j.d(u, x, x)})
    _, inf = S.symmetries()
    (f,) = inf["functions"]
    # X = f(x,t) d/du with f any solution of the heat equation
    assert inf["generator"] == (0, 0, f)
    assert inf["constraints"] == [sp.diff(f, t) - sp.diff(f, x, 2)]


def test_reduction_to_parametric_derivatives():
    S = system([x, t], [u], lambda j: {j.d(u, t): j.d(u, x, x)})
    j = S.jet
    assert S.reduce(j.d(u, x, t)) == j.d(u, x, x, x)
    assert S.reduce(j.d(u, t, t)) == j.d(u, x, x, x, x)


def test_prolongation_of_scaling():
    # X = x d/dx + 2t d/dt: phi^x = -u_x, phi^t = -2 u_t, phi^xx = -2 u_xx
    S = PDESystem([x, t], [u])
    j = S.jet
    pc = lambda J: sp.expand(S.prolonged_coefficient([x, 2 * t], [0], 0, J))
    assert pc((1, 0)) == -j.d(u, x)
    assert pc((0, 1)) == -2 * j.d(u, t)
    assert pc((2, 0)) == -2 * j.d(u, x, x)


def test_non_symmetry_rejected():
    S = system([x, t], [u], lambda j: {j.d(u, t): j.d(u, x, x)})
    assert not S.is_symmetry((x, t, 0))  # x d/dx + t d/dt: wrong scaling
