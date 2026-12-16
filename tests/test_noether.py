"""
Module 10: Noether's theorem, checked against classical results:
the free particle has 5 variational symmetries among its 8 point symmetries
(and so 5 first integrals), as does the harmonic oscillator; translations of
the wave equation give energy and momentum; potential KdV gives the mass,
momentum, energy and Galilean conservation laws of KdV; the scaling of KdV
is not variational. Every current is checked as Div P = -Q.E(L)
identically, and as Div P = 0 on solutions.
"""
import random

import pytest
import sympy as sp

from liesym.noether import (divergence, euler_lagrange, euler_operator, invert_divergence,
                            is_conservation_law, is_divergence, is_variational,
                            noether_current, noether_symmetries, variational_subalgebra)
from liesym.pde import PDESystem

t, q, x, u, v, q1, q2 = sp.symbols("t q x u v q1 q2")


def ode(rhs, L):
    S = PDESystem([t], [q])
    j = S.jet
    S.set_equations({j.d(q, t, t): rhs})
    return S, j, L(j)


def test_euler_operator_annihilates_divergences():
    S = PDESystem([x, t], [u])
    j = S.jet
    assert euler_operator(j, j.total_derivative(u**3 * j.d(u, t), 0)) == 0
    assert euler_operator(j, j.d(u, x)**2 / 2) == -j.d(u, x, x)
    assert not is_divergence(j, u * j.d(u, x)**2)


def test_free_particle_five_noether_symmetries():
    S, j, L = ode(0, lambda j: j.d(q, t)**2 / 2)
    basis = S.symmetries()[0]
    assert len(basis) == 8
    assert len(variational_subalgebra(j, L, basis)) == 5
    # Galilean boost t d/dq: gauge B = q, first integral t q' - q
    c = noether_current(j, L, (0, t))
    assert c["B"] == [q]
    assert sp.expand(c["P"][0] - (t * j.d(q, t) - q)) == 0
    assert is_conservation_law(S, c["P"])


def test_harmonic_oscillator():
    S, j, L = ode(-q, lambda j: (j.d(q, t)**2 - q**2) / 2)
    basis = S.symmetries()[0]
    assert len(variational_subalgebra(j, L, basis)) == 5
    E = noether_current(j, L, (1, 0))["P"][0]
    assert sp.expand(E + (j.d(q, t)**2 + q**2) / 2) == 0   # minus the energy
    for g in [(0, sp.sin(t)), (0, sp.cos(t))]:
        assert is_conservation_law(S, noether_current(j, L, g)["P"])


def test_kepler_angular_momentum():
    S = PDESystem([t], [q1, q2])
    j = S.jet
    r = sp.sqrt(q1**2 + q2**2)
    L = (j.d(q1, t)**2 + j.d(q2, t)**2) / 2 + 1 / r
    S.set_equations({j.d(q1, t, t): -q1 / r**3, j.d(q2, t, t): -q2 / r**3})
    c = noether_current(j, L, (0, -q2, q1))
    assert sp.expand(c["P"][0] - (q1 * j.d(q2, t) - q2 * j.d(q1, t))) == 0
    assert is_conservation_law(S, c["P"])


def test_wave_equation_energy_momentum():
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t, t): j.d(u, x, x)})
    L = (j.d(u, t)**2 - j.d(u, x)**2) / 2
    P = noether_current(j, L, (0, 1, 0))["P"]   # time translation
    assert sp.expand(P[1] + (j.d(u, t)**2 + j.d(u, x)**2) / 2) == 0
    for g in [(1, 0, 0), (t, x, 0), (x, t, 0)]:
        assert is_conservation_law(S, noether_current(j, L, g)["P"])


def test_potential_kdv():
    S = PDESystem([x, t], [v])
    j = S.jet
    vx, vt, vxx = j.d(v, x), j.d(v, t), j.d(v, x, x)
    L = vx * vt / 2 + vx**3 / 6 - vxx**2 / 2
    (EL,) = euler_lagrange(j, L)
    assert sp.expand(EL + vx * vxx + j.d(v, x, t) + j.d(v, x, x, x, x)) == 0
    S.set_equations({j.d(v, x, t): -vx * vxx - j.d(v, x, x, x, x)})
    densities = {}
    for name, g in [("mass", (0, 0, 1)), ("momentum", (1, 0, 0)),
                    ("energy", (0, 1, 0)), ("galilean", (t, 0, x))]:
        c = noether_current(j, L, g)
        assert is_conservation_law(S, c["P"])
        densities[name] = c["P"][1]
    # with u = v_x: densities u/2, -u^2/2, u^3/6 - u_x^2/2
    assert sp.expand(densities["mass"] - vx / 2) == 0
    assert sp.expand(densities["momentum"] + vx**2 / 2) == 0
    assert sp.expand(densities["energy"] - (vx**3 / 6 - vxx**2 / 2)) == 0
    # the Galilean boost needs a gauge term
    assert noether_current(j, L, (t, 0, x))["B"] != [0, 0]
    # scaling is a symmetry but not variational
    assert not is_variational(j, L, (x, 3 * t, -v))
    with pytest.raises(ValueError):
        noether_current(j, L, (x, 3 * t, -v))


def test_nls_variational_subalgebra():
    S = PDESystem([x, t], [u, v])
    j = S.jet
    L = (u * j.d(v, t) - v * j.d(u, t)) / 2 - (j.d(u, x)**2 + j.d(v, x)**2) / 2 \
        + (u**2 + v**2)**2 / 4
    S.set_equations({j.d(u, t): j.d(v, x, x) + (u**2 + v**2) * v,
                     j.d(v, t): -j.d(u, x, x) - (u**2 + v**2) * u})
    basis = S.symmetries()[0]
    assert len(basis) == 5
    V = variational_subalgebra(j, L, basis)
    assert len(V) == 4          # all but the scaling
    charge = noether_current(j, L, (0, 0, -v, u))["P"]
    assert sp.expand(charge[1] - (u**2 + v**2) / 2) == 0
    assert is_conservation_law(S, charge)


def test_invert_divergence_random():
    rng = random.Random(0)
    S = PDESystem([x, t], [u])
    j = S.jet
    monos = [u * j.d(u, x), j.d(u, t)**2, x * u, t * j.d(u, x, x) * u, u**3,
             j.d(u, x, t) * j.d(u, x)]
    for _ in range(4):
        B = [sum(rng.randint(-2, 2) * m for m in monos) for _ in range(2)]
        R = divergence(j, B)
        Bb = invert_divergence(j, R)   # checks Div Bb == R itself
        assert sp.simplify(divergence(j, Bb) - R) == 0
    with pytest.raises(ValueError):
        invert_divergence(j, u * j.d(u, x)**2)


# ----------------------------------------------------------------------
# noether_symmetries: from the Lagrangian alone, with gauge terms
# ----------------------------------------------------------------------
def _gauges(found):
    return {tuple(r["generator"]): tuple(r["gauge"]) for r in found}


def test_noether_symmetries_free_particle():
    S, j, L = ode(0, lambda j: j.d(q, t)**2 / 2)
    found, infinite = noether_symmetries(j, L)
    assert infinite is None
    g = _gauges(found)
    assert len(g) == 5
    assert g[(0, t)] == (q,)                     # Galilean boost
    assert g[(t**2, q * t)] == (q**2 / 2,)       # projective
    for r in found:
        assert is_variational(j, L, r["generator"])
        c = noether_current(j, L, r["generator"], list(r["gauge"]))
        assert is_conservation_law(S, c["P"])


def test_noether_symmetries_oscillator_and_inverse_square():
    S, j, L = ode(-q, lambda j: (j.d(q, t)**2 - q**2) / 2)
    found, _ = noether_symmetries(j, L)
    assert len(found) == 5
    assert _gauges(found)[(0, sp.sin(t))] == (q * sp.cos(t),)
    S, j, L = ode(2 / q**3, lambda j: j.d(q, t)**2 / 2 - 1 / q**2)
    found, _ = noether_symmetries(j, L)
    assert len(found) == 3                       # the sl(2) of Ermakov
    assert all(r["generator"][0] != 0 for r in found)


def test_noether_symmetries_potential_kdv():
    S = PDESystem([x, t], [v])
    j = S.jet
    vx, vt, vxx = j.d(v, x), j.d(v, t), j.d(v, x, x)
    L = vx * vt / 2 + vx**3 / 6 - vxx**2 / 2
    found, infinite = noether_symmetries(j, L)
    g = _gauges(found)
    assert set(g) == {(1, 0, 0), (0, 1, 0), (t, 0, x)}
    assert sp.expand(g[(t, 0, x)][1] - v / 2) == 0 and g[(t, 0, x)][0] == 0
    # v -> v + f(t) (including the mass) is the infinite part
    assert infinite["generator"][:2] == (0, 0)
    assert infinite["generator"][2].func in {f.func for f in infinite["functions"]}
    # the scaling is not found: it is not variational
    assert (x, 3 * t, -v) not in g
