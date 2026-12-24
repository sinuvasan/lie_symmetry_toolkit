"""
Chapter 21: Noether's theorem for fractional Lagrangians L(t, q, D^alpha q)
(Agrawal 2002; Frederico & Torres 2007). Each symmetry is checked against
the invariance condition, each law against the Noether identity, and each
law's alpha = 1 limit against the classical first integral.
"""
import pytest
import sympy as sp

from liesym.fractional_noether import FractionalLagrangian, RightD

t, q, q1, q2 = sp.symbols("t q q1 q2")
al = sp.Symbol("alpha", positive=True)


def lagrangian(qs, L):
    F = FractionalLagrangian(t, qs, al)
    return F.set_lagrangian(L(F))


def test_euler_lagrange():
    F = lagrangian([q], lambda F: F.D(q)**2 / 2 - q**2 / 2)
    (EL,) = F.euler_lagrange()
    assert EL == -q + RightD(F.D(q))


def test_free_particle_fractional_translation():
    F = lagrangian([q], lambda F: F.D(q)**2 / 2)
    basis, constraints = F.noether_symmetries()
    assert basis == [(t**(al - 1),)] and constraints == []
    assert not F.is_symmetry((1,))           # D^alpha 1 != 0: plain translation fails
    law = F.conservation_law((t**(al - 1),))
    assert law == -t**(al - 1) * RightD(F.D(q))
    assert F.classical_check((t**(al - 1),)) == sp.Symbol("q_t")   # momentum at alpha = 1


def test_kepler_rotation_gives_angular_momentum():
    r = sp.sqrt(q1**2 + q2**2)
    F = lagrangian([q1, q2], lambda F: (F.D(q1)**2 + F.D(q2)**2) / 2 + 1 / r)
    basis, _ = F.noether_symmetries()
    assert basis == [(-q2, q1)]
    law = F.conservation_law((-q2, q1))
    assert sp.expand(law - (q2 * RightD(F.D(q1)) - q1 * RightD(F.D(q2)))) == 0
    P = F.classical_check((-q2, q1))
    assert sp.expand(P - (q1 * sp.Symbol("q2_t") - q2 * sp.Symbol("q1_t"))) == 0


def test_free_particle_in_the_plane_and_hyperbolic_rotation():
    F = lagrangian([q1, q2], lambda F: (F.D(q1)**2 + F.D(q2)**2) / 2)
    basis, _ = F.noether_symmetries()
    assert set(basis) == {(-q2, q1), (t**(al - 1), 0), (0, t**(al - 1))}
    F = lagrangian([q1, q2], lambda F: F.D(q1) * F.D(q2) - q1 * q2)
    assert F.noether_symmetries()[0] == [(-q1, q2)]


def test_oscillator_has_none_and_errors():
    F = lagrangian([q], lambda F: F.D(q)**2 / 2 - q**2 / 2)
    assert F.noether_symmetries() == ([], [])
    with pytest.raises(ValueError):
        F.conservation_law((t**(al - 1),))
    with pytest.raises(NotImplementedError):
        lagrangian([q], lambda F: F.D(q)**2 / 2).is_symmetry((q**2,))
    with pytest.raises(ValueError):
        FractionalLagrangian(t, [q], sp.Rational(3, 2))


# ---- time scaling and gauge terms -------------------------------------------
def test_free_particle_time_scaling():
    F = lagrangian([q], lambda F: F.D(q)**2 / 2)
    gs = F.noether_symmetries_extended()
    assert {"tau": t, "xi": (q * (al - sp.Rational(1, 2)),), "F": 0} in gs
    g = next(g for g in gs if g["tau"] == t)
    P = F.classical_check_extended(g)
    qt = sp.Symbol("q_t")
    assert sp.expand(P - (q * qt / 2 - t * qt**2 / 2)) == 0


def test_gauge_term_and_special_alpha():
    F = lagrangian([q], lambda F: F.D(q)**2 / 2 + t**(al - 1) * q)
    (g,) = F.noether_symmetries_extended()
    assert g["xi"] == (t**(al - 1),) and sp.simplify(g["F"] - t**(2 * al - 1) / (2 * al - 1)) == 0
    assert F.classical_check_extended(g) == sp.Symbol("q_t") - t
    # q^4: time scaling only for alpha = 1/4
    assert lagrangian([q], lambda F: F.D(q)**2 / 2 - q**4).noether_symmetries_extended() == []
    F4 = FractionalLagrangian(t, [q], sp.Rational(1, 4))
    F4.set_lagrangian(F4.D(q)**2 / 2 - q**4)
    assert any(g["tau"] == t for g in F4.noether_symmetries_extended())
    assert lagrangian([q], lambda F: F.D(q)**2 / 2 - q**2 / 2).noether_symmetries_extended() == []
