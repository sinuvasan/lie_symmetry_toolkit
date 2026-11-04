import sympy as sp

from liesym.prolongation import prolong_ode_generator
from liesym.determining_equations import determining_equations

x, y = sp.symbols("x y")
y1, y2 = sp.symbols("y1 y2")


def test_translation_prolongs_trivially():
    _, etas = prolong_ode_generator(sp.Integer(1), sp.Integer(0), x, y, 2)
    assert etas[1] == 0 and etas[2] == 0


def test_scaling():
    # X = x d/dx + y d/dy: eta^(1) = 0, eta^(2) = -y2
    _, etas = prolong_ode_generator(x, y, x, y, 2)
    assert sp.simplify(etas[1]) == 0
    assert sp.simplify(etas[2] + y2) == 0


def test_rotation():
    # X = -y d/dx + x d/dy: eta^(1) = 1 + y1^2, eta^(2) = 3 y1 y2
    _, etas = prolong_ode_generator(-y, x, x, y, 2)
    assert sp.simplify(etas[1] - (1 + y1**2)) == 0
    assert sp.simplify(etas[2] - 3 * y1 * y2) == 0


def test_free_particle_has_four_determining_equations():
    assert len(determining_equations(sp.Integer(0), x, y, 2)) == 4
