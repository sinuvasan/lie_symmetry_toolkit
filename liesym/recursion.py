"""
Extensions (Chapter 17, part 1): recursion operators.

A *recursion operator* R of an evolution equation u_t = K maps generalized
symmetries to generalized symmetries: if Q is a characteristic, so is R Q
(Olver 1986, Ch. 5). Starting from a seed such as u_x, it generates a whole
hierarchy. Typical recursion operators are pseudo-differential:

    KdV  u_t + u u_x + u_xxx = 0 :  R = D_x^2 + (2/3) u + (1/3) u_x D_x^{-1}
    Burgers  u_t = u_xx + u u_x  :  R = D_x + u/2 + (1/2) u_x D_x^{-1}

Here an operator is given by its parts

    R Q = sum_k a_k D_x^k Q + sum_j b_j D_x^{-1}(c_j Q),

and D_x^{-1} is applied exactly when its argument is a total x-derivative
(with zero constant of integration); otherwise R Q is nonlocal and an error
is raised. `hierarchy` applies R repeatedly and checks every member with
`generalized.is_generalized_symmetry`.

Verifying that R is a recursion operator for *all* symmetries means checking
an operator identity (R_t = [K_*, R]); that is not done here -- the
hierarchy is checked member by member instead.
"""
from dataclasses import dataclass, field

import sympy as sp

from .conservation_laws import _integrate_direction
from .generalized import is_generalized_symmetry
from .noether import total_derivative


@dataclass
class RecursionOperator:
    """
    R Q = sum_k local[k] * D_x^k Q + sum_(b, c) in nonlocal: b * D_x^{-1}(c * Q).

    local    : dict {k: a_k}
    nonlocal : list of pairs (b, c)
    """
    system: object
    local: dict
    nonlocal_terms: list = field(default_factory=list)
    x_index: int = 0

    def inverse_dx(self, expr):
        """D_x^{-1}(expr), zero constant; ValueError if not a total x-derivative."""
        jet = self.system.jet
        expr = sp.expand(self.system.reduce(sp.expand(expr)))
        if expr == 0:
            return sp.Integer(0)
        B = _integrate_direction(jet, expr, self.x_index)
        if sp.expand(total_derivative(jet, B, self.x_index) - expr) != 0:
            raise ValueError(f"{expr} is not a total x-derivative")
        return B

    def __call__(self, Q):
        jet = self.system.jet
        Q = sp.sympify(Q)
        out = sp.Integer(0)
        for k, a in self.local.items():
            out += sp.sympify(a) * total_derivative(jet, Q, self.x_index, k)
        for b, c in self.nonlocal_terms:
            out += sp.sympify(b) * self.inverse_dx(sp.sympify(c) * Q)
        return sp.expand(self.system.reduce(sp.expand(out)))


def kdv_recursion_operator(system):
    """R = D^2 + 2u/3 + (u_x/3) D^{-1} for u_t + u u_x + u_xxx = 0."""
    jet = system.jet
    u = jet.U[0]
    x = jet.X[0]
    return RecursionOperator(system, {2: 1, 0: sp.Rational(2, 3) * u},
                             [(jet.d(u, x) / 3, 1)])


def burgers_recursion_operator(system):
    """R = D + u/2 + (u_x/2) D^{-1} for u_t = u_xx + u u_x."""
    jet = system.jet
    u = jet.U[0]
    x = jet.X[0]
    return RecursionOperator(system, {1: 1, 0: u / 2}, [(jet.d(u, x) / 2, 1)])


def hierarchy(system, R, seed, n, check=True):
    """
    [seed, R seed, R^2 seed, ...] (n + 1 characteristics). With check=True
    each is verified to be a generalized symmetry; a member whose
    D_x^{-1} is nonlocal stops the hierarchy (ValueError).
    """
    out = [sp.expand(sp.sympify(seed))]
    for _ in range(n):
        out.append(R(out[-1]))
    if check:
        for k, Q in enumerate(out):
            if not is_generalized_symmetry(system, Q):
                raise RuntimeError(f"member {k} of the hierarchy is not a symmetry: {Q}")
    return out
