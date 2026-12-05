"""
Core engine, Module 8: the structure of a symmetry algebra.

See Chapter 8 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

The Lie point symmetries of a differential equation form a Lie algebra under
the commutator of vector fields

    [X, Y] = X(Y) - Y(X),   i.e.   [X, Y]^i = X(eta_Y^i) - Y(eta_X^i).

For a finite basis X_1, ..., X_n the commutators are again combinations of
the basis,

    [X_i, X_j] = sum_k c_ij^k X_k ,

with constant *structure constants* c_ij^k. Everything about the algebra
(derived series, centre, Killing form, radical, adjoint action) is computed
from these numbers alone; the vector fields are only needed to find them.

Generators are tuples of components, in the order of `variables`, exactly as
`lie_point_symmetries` and `PDESystem.symmetries` return them:
(xi, eta) in (x, y) for an ODE, (xi, tau, phi) in (x, t, u) for a PDE.
"""

import random

import sympy as sp


def commutator(X, Y, variables):
    """[X, Y] = X(Y) - Y(X), component by component."""
    def apply(V, f):
        return sum(v * sp.diff(f, z) for v, z in zip(V, variables))
    return tuple(sp.simplify(apply(X, b) - apply(Y, a)) for a, b in zip(X, Y))


def express_in_basis(Z, basis, variables, samples=None, seed=0):
    """
    Constants c with Z = sum_k c_k basis[k], or None if Z is not in the
    span (with constant coefficients).

    The linear equations for c are obtained by evaluating all components at
    random rational points (positive, so that sqrt, log ... are defined),
    then the answer is checked symbolically.
    """
    n = len(basis)
    if all(sp.simplify(z) == 0 for z in Z):
        return [sp.Integer(0)] * n
    cs = sp.symbols(f"c0:{n}")
    rng = random.Random(seed)
    samples = samples or n + 4
    eqs = []
    for _ in range(samples):
        point = {v: sp.Rational(rng.randint(2, 40), rng.randint(2, 15)) for v in variables}
        for k, z in enumerate(Z):
            row = sp.sympify(z).subs(point) - sum(c * sp.sympify(B[k]).subs(point)
                                                 for c, B in zip(cs, basis))
            eqs.append(sp.nsimplify(row) if row.is_number else row)
    sol = sp.linsolve(eqs, cs)
    if not sol:
        return None
    (values,) = sol
    values = [v.subs({c: 0 for c in cs}) for v in values]  # free -> 0
    residual = [sp.simplify(z - sum(v * B[k] for v, B in zip(values, basis)))
                for k, z in enumerate(Z)]
    if any(r != 0 for r in residual):
        return None
    return [sp.nsimplify(v) for v in values]


def _span(vectors, n):
    """Row-reduced basis (list of column vectors) of the span of `vectors`."""
    vectors = [sp.Matrix(v) for v in vectors if any(x != 0 for x in v)]
    if not vectors:
        return []
    M = sp.Matrix.hstack(*vectors).T
    R, pivots = M.rref()
    return [R.row(i).T for i in range(len(pivots))]


class LieAlgebra:
    """
    A finite-dimensional Lie algebra given by a basis of vector fields.

    Parameters
    ----------
    basis : list of generators (tuples of components).
    variables : the coordinates the components refer to, e.g. [x, t, u].
    names : optional names for the basis elements (default X1, X2, ...).
    """

    def __init__(self, basis, variables, names=None):
        self.basis = [tuple(sp.sympify(c) for c in g) for g in basis]
        self.variables = list(variables)
        self.n = len(self.basis)
        self.names = list(names) if names else [f"X{i + 1}" for i in range(self.n)]
        self.symbols = sp.symbols(self.names)
        self._c = None

    # ------------------------------------------------------------------
    # structure constants
    # ------------------------------------------------------------------
    def structure_constants(self):
        """
        Dict {(i, j): [c_ij^1, ..., c_ij^n]} for i < j. Raises ValueError if
        some commutator is not in the span (the basis is not closed).
        """
        if self._c is None:
            c = {}
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    Z = commutator(self.basis[i], self.basis[j], self.variables)
                    coeffs = express_in_basis(Z, self.basis, self.variables)
                    if coeffs is None:
                        raise ValueError(
                            f"[{self.names[i]}, {self.names[j]}] = {Z} is not a "
                            "combination of the basis: not a Lie algebra")
                    c[(i, j)] = coeffs
            self._c = c
        return self._c

    def bracket(self, a, b):
        """Bracket of two elements given by coordinate vectors."""
        c = self.structure_constants()
        out = sp.zeros(self.n, 1)
        for i in range(self.n):
            for j in range(i + 1, self.n):
                w = a[i] * b[j] - a[j] * b[i]
                if w != 0:
                    out += w * sp.Matrix(c[(i, j)])
        return out.applyfunc(sp.expand)

    def unit(self, i):
        e = sp.zeros(self.n, 1)
        e[i] = 1
        return e

    def commutator_table(self):
        """n x n Matrix whose (i, j) entry is [X_i, X_j] in terms of X1..Xn."""
        T = sp.zeros(self.n, self.n)
        for i in range(self.n):
            for j in range(self.n):
                v = self.bracket(self.unit(i), self.unit(j))
                T[i, j] = sum(v[k] * self.symbols[k] for k in range(self.n))
        return T

    def table_string(self):
        """The commutator table as aligned text."""
        T = self.commutator_table()
        cells = [[""] + self.names] + [[self.names[i]] + [str(T[i, j]) for j in range(self.n)]
                                       for i in range(self.n)]
        width = max(len(c) for row in cells for c in row)
        return "\n".join("  ".join(c.rjust(width) for c in row) for row in cells)

    def element(self, v):
        """The vector field sum_k v_k X_k as a tuple of components."""
        return tuple(sp.simplify(sum(v[k] * self.basis[k][m] for k in range(self.n)))
                     for m in range(len(self.variables)))

    def check_jacobi(self):
        """True if the structure constants satisfy antisymmetry and Jacobi."""
        e = [self.unit(i) for i in range(self.n)]
        for i in range(self.n):
            for j in range(self.n):
                if self.bracket(e[i], e[j]) + self.bracket(e[j], e[i]) != sp.zeros(self.n, 1):
                    return False
                for k in range(self.n):
                    J = (self.bracket(e[i], self.bracket(e[j], e[k]))
                         + self.bracket(e[j], self.bracket(e[k], e[i]))
                         + self.bracket(e[k], self.bracket(e[i], e[j])))
                    if J.applyfunc(sp.simplify) != sp.zeros(self.n, 1):
                        return False
        return True

    # ------------------------------------------------------------------
    # subspaces (lists of coordinate column vectors)
    # ------------------------------------------------------------------
    def _all(self):
        return [self.unit(i) for i in range(self.n)]

    def bracket_span(self, A, B):
        """Span of [a, b] for a in A, b in B."""
        return _span([self.bracket(a, b) for a in A for b in B], self.n)

    def _contains(self, A, vectors):
        """True if every vector lies in span(A)."""
        r = len(_span(A, self.n))
        return all(len(_span(list(A) + [sp.Matrix(v)], self.n)) == r for v in vectors)

    def is_subalgebra(self, A):
        """Is span(A) closed under the bracket?"""
        return self._contains(A, [self.bracket(a, b) for a in A for b in A])

    def is_ideal(self, A):
        """Is [g, span(A)] contained in span(A)?"""
        return self._contains(A, [self.bracket(e, a) for e in self._all() for a in A])

    def derived_algebra(self, A=None):
        A = self._all() if A is None else A
        return self.bracket_span(A, A)

    def derived_series(self):
        """Dimensions of g, [g,g], [[g,g],[g,g]], ... until it stabilises."""
        A, dims = self._all(), [self.n]
        while True:
            B = self.derived_algebra(A)
            if len(B) == len(A):
                return dims
            dims.append(len(B))
            if not B:
                return dims
            A = B

    def lower_central_series(self):
        """Dimensions of g, [g,g], [g,[g,g]], ... until it stabilises."""
        g, A, dims = self._all(), self._all(), [self.n]
        while True:
            B = self.bracket_span(g, A)
            if len(B) == len(A):
                return dims
            dims.append(len(B))
            if not B:
                return dims
            A = B

    def is_abelian(self):
        return not self.derived_algebra()

    def is_solvable(self):
        return self.derived_series()[-1] == 0

    def is_nilpotent(self):
        return self.lower_central_series()[-1] == 0

    def center(self):
        """Basis of {v : [v, X_i] = 0 for all i}."""
        a = sp.symbols(f"a0:{self.n}")
        v = sp.Matrix(a)
        eqs = []
        for i in range(self.n):
            eqs.extend(self.bracket(v, self.unit(i)))
        M = sp.Matrix([[sp.diff(e, ak) for ak in a] for e in eqs])
        return _span(M.nullspace(), self.n)

    # ------------------------------------------------------------------
    # adjoint representation and Killing form
    # ------------------------------------------------------------------
    def ad(self, v):
        """Matrix of ad_v : w -> [v, w] in the basis X1..Xn."""
        v = sp.Matrix(v) if not isinstance(v, int) else self.unit(v)
        return sp.Matrix.hstack(*[self.bracket(v, self.unit(j)) for j in range(self.n)])

    def killing_form(self):
        """K_ij = trace(ad X_i ad X_j)."""
        ads = [self.ad(i) for i in range(self.n)]
        return sp.Matrix(self.n, self.n, lambda i, j: sp.expand((ads[i] * ads[j]).trace()))

    def is_semisimple(self):
        """Cartan's criterion: the Killing form is non-degenerate."""
        return self.killing_form().det() != 0

    def radical(self):
        """
        The largest solvable ideal. Over a field of characteristic 0 it is
        the orthogonal complement of [g, g] with respect to the Killing form.
        """
        D = self.derived_algebra()
        K = self.killing_form()
        if not D:
            return self._all()
        M = sp.Matrix.hstack(*D).T * K
        return _span(M.nullspace(), self.n)

    def adjoint_action(self, v, eps=None):
        """
        Matrix of Ad(exp(eps v)) on coordinate vectors, in Olver's
        convention  Ad(exp(eps v)) w = w - eps [v, w] + eps^2/2 [v, [v, w]] - ...
        i.e. exp(-eps ad_v). Used for the optimal systems of Module 9.
        """
        eps = sp.Symbol("epsilon") if eps is None else eps
        A = -eps * self.ad(v)
        # nilpotent ad_v: the series terminates
        term, total = sp.eye(self.n), sp.eye(self.n)
        for k in range(1, self.n + 1):
            term = term * A / k
            if term == sp.zeros(self.n, self.n):
                return total.applyfunc(sp.simplify)
            total += term
        return A.exp().applyfunc(sp.simplify)

    def summary(self):
        """Dictionary of the basic invariants of the algebra."""
        return {
            "dimension": self.n,
            "derived series": self.derived_series(),
            "lower central series": self.lower_central_series(),
            "centre dimension": len(self.center()),
            "radical dimension": len(self.radical()),
            "abelian": self.is_abelian(),
            "nilpotent": self.is_nilpotent(),
            "solvable": self.is_solvable(),
            "semisimple": self.is_semisimple(),
        }

    def format_vector(self, v):
        return str(sum(v[k] * self.symbols[k] for k in range(self.n)))
