"""
Module 13: contact and generalized symmetries.

Known results used: u''' = 0 has a 10-dimensional algebra of contact
symmetries, 7 of them point (Olver 1986, Ch. 4-5); KdV u_t + u u_x + u_xxx = 0
has the fifth-order symmetry u_5 + 5/3 u u_3 + 10/3 u_x u_2 + 5/6 u^2 u_x;
u_t = -1/u_xx is the Legendre transform of the heat equation, so heat
solutions give contact symmetries (e.g. Q = u_x^2 + 2t from y^2 + 2t);
Burgers has third-order generalized symmetries.
"""
import sympy as sp

from liesym.generalized import (characteristic, generalized_symmetries,
                                is_generalized_symmetry, kind, order, point_form,
                                polynomial_symmetries)
from liesym.pde import PDESystem

x, t, u = sp.symbols("x t u")


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


def test_third_order_ode_contact_algebra():
    S = PDESystem([x], [u])
    j = S.jet
    S.set_equations({j.d(u, x, x, x): 0})
    basis, infinite = generalized_symmetries(S, order=1)
    assert infinite is None and len(basis) == 10
    kinds = [kind(S, m) for m in basis]
    assert kinds.count("point") == 7 and kinds.count("contact") == 3
    assert "contact" == kind(S, (j.d(u, x)**2,))


def test_kdv_fifth_order_symmetry():
    S = evolution(lambda j: -u * j.d(u, x) - j.d(u, x, x, x))
    j = S.jet
    u1, u2, u3, u5 = (j.d(u, *[x] * k) for k in (1, 2, 3, 5))
    Q5 = u5 + sp.Rational(5, 3) * u * u3 + sp.Rational(10, 3) * u1 * u2 + sp.Rational(5, 6) * u**2 * u1
    assert is_generalized_symmetry(S, Q5)
    assert not is_generalized_symmetry(S, u5)
    assert kind(S, (Q5,)) == "generalized" and order(S, Q5) == 5
    found = polynomial_symmetries(S, [u, u1, u2, u3, j.d(u, x, x, x, x), u5], 3)
    assert len(found) == 3
    assert any(sp.simplify(m[0] / Q5).is_number for m in found)


def test_burgers_third_order():
    S = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
    basis, infinite = generalized_symmetries(S, order=3)
    kinds = [kind(S, m) for m in basis]
    assert kinds.count("point") == 5 and kinds.count("generalized") == 4
    assert all(is_generalized_symmetry(S, m) for m in basis)


def test_point_form_round_trip():
    S = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
    gen = (t * x, t**2, -t * u - x)        # projective symmetry of Burgers
    Q = characteristic(S, gen)
    assert is_generalized_symmetry(S, Q)
    back = point_form(S, Q)
    assert back is not None
    assert all(sp.simplify(a - b) == 0 for a, b in zip(back, gen))


def test_legendre_heat_contact_symmetries():
    S = evolution(lambda j: -1 / j.d(u, x, x))
    p = S.jet.d(u, x)
    found = polynomial_symmetries(S, [x, t, u, p], 3)
    kinds = [kind(S, m) for m in found]
    assert kinds.count("contact") == 3
    assert (p**2 + 2 * t,) in found
    assert kind(S, (p**2 + 2 * t,)) == "contact"


def test_heat_superposition_family():
    S = evolution(lambda j: j.d(u, x, x))
    basis, infinite = generalized_symmetries(S, order=1)
    (f,) = infinite["functions"]
    assert infinite["characteristic"] == (f,)
    (c,) = infinite["constraints"]
    assert sp.simplify(c - (sp.diff(f, t) - sp.diff(f, x, 2))) == 0
