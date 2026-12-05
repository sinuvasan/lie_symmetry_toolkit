"""
Module 8: structure of symmetry algebras, checked against known results:
y'' = 0 has sl(3, R) (8-dim, semisimple); the heat algebra is
sl(2) semidirect Heisenberg (centre u d/du, radical of dimension 3);
KdV's 4-dim algebra is solvable but not nilpotent (Olver 1986, sec. 2.4
and 3.3).
"""
import sympy as sp
import pytest

from liesym.algebra import LieAlgebra, commutator, express_in_basis
from liesym.pde import PDESystem
from liesym.solve_determining import lie_point_symmetries

x, t, u, y = sp.symbols("x t u y")


def evolution(rhs):
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


def test_commutator_by_hand():
    # [d/dx, x d/dx + y d/dy] = d/dx
    assert commutator((1, 0), (x, y), [x, y]) == (1, 0)
    # rotation and scaling commute
    assert commutator((-y, x), (x, y), [x, y]) == (0, 0)


def test_express_in_basis():
    basis = [(1, 0), (0, 1), (x, y)]
    assert express_in_basis((3, -2), basis, [x, y]) == [3, -2, 0]
    assert express_in_basis((x**2, 0), basis, [x, y]) is None


def test_not_closed_raises():
    L = LieAlgebra([(1, 0), (x**2, 0)], [x, y])
    with pytest.raises(ValueError):
        L.structure_constants()


def test_sl3_from_y_double_prime():
    L = LieAlgebra(lie_point_symmetries(0, x, y, 2), [x, y])
    s = L.summary()
    assert s["dimension"] == 8
    assert s["semisimple"] and s["radical dimension"] == 0
    assert s["derived series"] == [8]
    assert L.check_jacobi()


def test_heat_algebra():
    heat = evolution(lambda j: j.d(u, x, x))
    basis, _ = heat.symmetries()
    L = LieAlgebra(basis, [x, t, u])
    assert L.check_jacobi()
    s = L.summary()
    assert s["dimension"] == 6 and not s["solvable"]
    assert s["centre dimension"] == 1 and s["radical dimension"] == 3
    # the centre is spanned by u d/du
    (c,) = L.center()
    assert sp.simplify(L.element(c)[2] / u).is_number
    # translations, Galilean boost and u d/du form a Heisenberg algebra:
    # an ideal, nilpotent, with [d/dx, boost] a multiple of u d/du
    idx = {b: i for i, b in enumerate(L.basis)}
    H = [L.unit(idx[(0, 0, u)]), L.unit(idx[(1, 0, 0)]),
         L.unit(idx[(t, 0, -u * x / 2)])]
    assert L.is_ideal(H)
    assert not L.is_ideal([L.unit(idx[(1, 0, 0)])])


def test_kdv_algebra_solvable_not_nilpotent():
    kdv = evolution(lambda j: -u * j.d(u, x) - j.d(u, x, x, x))
    L = LieAlgebra(kdv.symmetries()[0], [x, t, u])
    s = L.summary()
    assert s["derived series"] == [4, 3, 1, 0]
    assert s["solvable"] and not s["nilpotent"]
    assert s["centre dimension"] == 0


def test_burgers_contains_sl2():
    burgers = evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))
    L = LieAlgebra(burgers.symmetries()[0], [x, t, u])
    s = L.summary()
    assert s["dimension"] == 5 and s["radical dimension"] == 2
    # d/dt, scaling and the projective generator span sl(2)
    idx = {b: i for i, b in enumerate(L.basis)}
    sl2 = [L.unit(idx[(0, 1, 0)]), L.unit(idx[(x, 2 * t, -u)]),
           L.unit(idx[(t * x, t**2, -t * u - x)])]
    assert L.is_subalgebra(sl2)
    sub = LieAlgebra([L.element(v) for v in sl2], [x, t, u])
    assert sub.is_semisimple()


def test_adjoint_action_series():
    kdv = evolution(lambda j: -u * j.d(u, x) - j.d(u, x, x, x))
    L = LieAlgebra(kdv.symmetries()[0], [x, t, u])
    eps = sp.Symbol("epsilon")
    A = L.adjoint_action(2, eps)  # Galilean boost
    # Ad(exp(eps v)) w = w - eps [v, w] + ...
    for j in range(L.n):
        w = L.unit(j)
        first = w - eps * L.bracket(L.unit(2), w)
        diff = (A * w - first).applyfunc(sp.expand)
        assert all(e.coeff(eps, 0) == 0 and e.coeff(eps, 1) == 0 for e in diff)
    # Ad is a group action: Ad(exp(a v)) Ad(exp(b v)) = Ad(exp((a+b) v))
    a, b = sp.symbols("a b")
    assert (L.adjoint_action(3, a) * L.adjoint_action(3, b)
            - L.adjoint_action(3, a + b)).applyfunc(sp.simplify) == sp.zeros(L.n, L.n)
