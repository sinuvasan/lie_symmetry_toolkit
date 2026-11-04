"""
Validate lie_point_symmetries against the dimensions of the symmetry
algebras known from the literature (Bluman & Kumei 1989; Olver 1986;
Ibragimov 1999), and check every generator independently with
is_symmetry (which uses the Module 2 prolongation code, not Module 3/4).
"""
import pytest
import sympy as sp

from liesym.solve_determining import is_symmetry, lie_point_symmetries

x, y = sp.symbols("x y")
y1, y2 = sp.symbols("y1 y2")

CASES = [
    # (name, rhs, order, dimension of the symmetry algebra)
    ("free particle y''=0", sp.Integer(0), 2, 8),
    ("harmonic oscillator y''=-y", -y, 2, 8),
    ("y''=y'^2/y (linearisable)", y1**2 / y, 2, 8),
    ("Ermakov-Pinney y''=y^-3", y**-3, 2, 3),
    ("Emden-Fowler y''=-y^5", -y**5, 2, 2),
    # cross-checked independently with a polynomial ansatz for xi, eta
    ("Lane-Emden n=5", -2 * y1 / x - y**5, 2, 1),
    ("y'''=0", sp.Integer(0), 3, 7),
    ("Blasius y'''=-y y''/2", -y * y2 / 2, 3, 2),
]


@pytest.mark.parametrize("name,rhs,order,dim", CASES, ids=[c[0] for c in CASES])
def test_symmetry_algebra(name, rhs, order, dim):
    basis = lie_point_symmetries(rhs, x, y, order)
    assert len(basis) == dim
    for xi, eta in basis:
        assert is_symmetry(xi, eta, rhs, x, y, order), (xi, eta)


def test_generators_are_independent():
    basis = lie_point_symmetries(sp.Integer(0), x, y, 2)
    # stack coefficients of the monomials in x, y: rank must be 8
    monomials = sorted({m for g in basis for c in g
                        for m in sp.Poly(c, x, y).monoms()})
    rows = []
    for xi, eta in basis:
        row = []
        for c in (xi, eta):
            p = sp.Poly(c, x, y)
            row += [p.coeff_monomial(m) for m in monomials]
        rows.append(row)
    assert sp.Matrix(rows).rank() == 8


def test_is_symmetry_rejects_non_symmetry():
    # x d/dx alone is not a symmetry of y'' = -y
    assert not is_symmetry(x, sp.Integer(0), -y, x, y, 2)


def test_first_order_is_underdetermined():
    with pytest.raises(RuntimeError):
        lie_point_symmetries(y, x, y, 1)
