"""
Core engine, Module 5: Lie point symmetries of PDEs and systems of PDEs.

See Chapter 5 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

Everything from Modules 2-4 carries over, with more bookkeeping.

Jet space
---------
Independent variables x^1, ..., x^p (e.g. x, t), dependent variables
u^1, ..., u^q (e.g. u, or u, v). A partial derivative of u^a is labelled by
a *multi-index* J = (j_1, ..., j_p): how many times we differentiate with
respect to each x^i. For readability these become plain symbols:

    u_x  = d u/dx          multi-index (1, 0)   in variables (x, t)
    u_xt = d^2 u/dx dt     multi-index (1, 1)
    u_xx = d^2 u/dx^2      multi-index (2, 0)

Total derivatives
-----------------
There is now one total derivative per independent variable:

    D_i = d/dx^i + sum_a u^a_i d/du^a + sum_{a, J} u^a_{J+i} d/du^a_J

Prolongation
------------
For X = sum_i xi^i(x, u) d/dx^i + sum_a phi^a(x, u) d/du^a, the coefficient
of d/du^a_J in the prolonged generator is built up one derivative at a time:

    phi^a_{J+i} = D_i(phi^a_J) - sum_j u^a_{J+j} D_i(xi^j),     phi^a_() = phi^a

(the ODE formula eta^(k) = D_x eta^(k-1) - y_k D_x xi, applied once per
independent variable).

Invariance and the solution manifold
------------------------------------
Each PDE is supplied solved for one derivative, e.g. u_t = u_xx. On the
solution manifold that derivative -- and every derivative of it (u_xt,
u_tt, ...) -- is not free: u_xt = D_x(u_xx) = u_xxx, and so on. These are
the *principal* derivatives; all others are *parametric* (free). The
invariance condition  pr X (Delta) = 0  is reduced to parametric
derivatives only, and then split as a polynomial in them, exactly as for
ODEs.
"""

import itertools

import sympy as sp
from sympy.core.function import AppliedUndef

from .solve_determining import solve_determining_equations


class Jet:
    """Jet-space coordinates for given independent/dependent variables."""

    def __init__(self, independent, dependent):
        self.X = list(independent)
        self.U = list(dependent)
        self._sym = {}      # (a, J) -> Symbol
        self._info = {}     # Symbol -> (a, J)

    def zero(self):
        return (0,) * len(self.X)

    def sym(self, a, J):
        """Symbol for derivative J of the a-th dependent variable."""
        J = tuple(J)
        if not any(J):
            return self.U[a]
        if (a, J) not in self._sym:
            suffix = "".join(str(x) * n for x, n in zip(self.X, J))
            s = sp.Symbol(f"{self.U[a]}_{suffix}")
            self._sym[(a, J)] = s
            self._info[s] = (a, J)
        return self._sym[(a, J)]

    def d(self, u, *xs):
        """Convenience: jet.d(u, x, x) -> the symbol u_xx."""
        a = self.U.index(u)
        J = [0] * len(self.X)
        for x in xs:
            J[self.X.index(x)] += 1
        return self.sym(a, J)

    def info(self, s):
        """(a, J) for a jet symbol (dependent variables themselves included)."""
        if s in self._info:
            return self._info[s]
        if s in self.U:
            return (self.U.index(s), self.zero())
        return self._parse(s)

    def _parse(self, s):
        """
        Recognise a derivative symbol made by another Jet with the same
        variables (SymPy symbols are equal by name, so e.g. u_x from a second
        PDESystem is the same Symbol): without this it would silently be
        treated as a constant. Returns (a, J) and registers it, or None.
        """
        if not isinstance(s, sp.Symbol):
            return None
        for a, ua in enumerate(self.U):
            prefix = f"{ua}_"
            if not s.name.startswith(prefix):
                continue
            rest = s.name[len(prefix):]
            J = []
            for xv in self.X:          # sym() writes x-names in this order
                name, n = str(xv), 0
                while name and rest.startswith(name):
                    rest = rest[len(name):]
                    n += 1
                J.append(n)
            if rest == "" and any(J) and self.sym(a, J) == s:
                return (a, tuple(J))
        return None

    @staticmethod
    def add(J, i, n=1):
        J = list(J)
        J[i] += n
        return tuple(J)

    def total_derivative(self, expr, i):
        """D_i expr, for expr built from x, u, jet symbols and functions of (x, u)."""
        out = sp.diff(expr, self.X[i])
        for s in expr.free_symbols:
            inf = self.info(s)
            if inf is None:
                continue
            a, J = inf
            out += self.sym(a, self.add(J, i)) * sp.diff(expr, s)
        return out


class PDESystem:
    """
    A system of PDEs, each solved for a leading derivative.

    Parameters
    ----------
    independent : list of Symbols, e.g. [x, t]
    dependent : list of Symbols, e.g. [u]
    equations : dict {leading jet symbol: right-hand side}, e.g.
        {jet.d(u, t): jet.d(u, x, x)}. Build the jet symbols with
        PDESystem.jet.d(...) -- or create the system first with
        equations=None and add them via `set_equations`.

    The leading derivatives must be chosen so that no right-hand side
    contains a leading derivative or any derivative of one (e.g. solve for
    the t-derivative of an evolution equation).
    """

    def __init__(self, independent, dependent, equations=None):
        self.jet = Jet(independent, dependent)
        self.equations = {}
        if equations:
            self.set_equations(equations)

    def set_equations(self, equations):
        self.equations = {}
        for lead, rhs in equations.items():
            a, J = self.jet.info(lead)
            self.equations[(a, J)] = sp.sympify(rhs)

    # -- the solution manifold ----------------------------------------------

    def _principal(self, a, J):
        """If u^a_J is a derivative of a leading derivative, return (lead J0, rest K)."""
        for (b, J0), rhs in self.equations.items():
            if b == a and all(j >= j0 for j, j0 in zip(J, J0)):
                return J0, tuple(j - j0 for j, j0 in zip(J, J0))
        return None

    def reduce(self, expr, max_rounds=50):
        """Replace every principal derivative by its value on the solution manifold."""
        cache = {}
        for _ in range(max_rounds):
            subs = {}
            for s in expr.free_symbols:
                inf = self.jet.info(s)
                if inf is None:
                    continue
                a, J = inf
                hit = self._principal(a, J)
                if hit is None:
                    continue
                if s not in cache:
                    J0, K = hit
                    value = self.equations[(a, J0)]
                    for i, k in enumerate(K):
                        for _ in range(k):
                            value = self.jet.total_derivative(value, i)
                    cache[s] = sp.expand(value)
                subs[s] = cache[s]
            if not subs:
                return expr
            expr = sp.expand(expr.subs(subs, simultaneous=True))
        raise RuntimeError("reduction to parametric derivatives did not terminate; "
                           "check the choice of leading derivatives")

    # -- prolongation and determining equations -----------------------------

    def unknowns(self):
        args = tuple(self.jet.X + self.jet.U)
        p = len(self.jet.X)
        xis = [sp.Function(f"xi{i + 1}" if p > 1 else "xi")(*args) for i in range(p)]
        q = len(self.jet.U)
        phis = [sp.Function(f"phi{a + 1}" if q > 1 else "phi")(*args) for a in range(q)]
        return xis, phis

    def prolonged_coefficient(self, xis, phis, a, J, _cache=None):
        """phi^a_J, the coefficient of d/du^a_J in pr X."""
        cache = {} if _cache is None else _cache
        xis = [sp.sympify(c) for c in xis]
        phis = [sp.sympify(c) for c in phis]
        J = tuple(J)
        if (a, J) in cache:
            return cache[(a, J)]
        if not any(J):
            result = phis[a]
        else:
            # peel off the last non-zero index: J = K + e_i
            i = max(k for k, j in enumerate(J) if j > 0)
            K = self.jet.add(J, i, -1)
            prev = self.prolonged_coefficient(xis, phis, a, K, cache)
            result = self.jet.total_derivative(prev, i)
            for j, xj in enumerate(xis):
                result -= self.jet.sym(a, self.jet.add(K, j)) * \
                    self.jet.total_derivative(xj, i)
            result = sp.expand(result)
        cache[(a, J)] = result
        return result

    def determining_equations(self, xis=None, phis=None):
        """
        The Lie point symmetry determining equations, as a list of
        expressions (each = 0) in the unknown functions xi^i(x, u), phi^a(x, u).
        """
        if xis is None:
            xis, phis = self.unknowns()
        cache = {}
        eqs = []
        for (a, J0), rhs in self.equations.items():
            Delta = self.jet.sym(a, J0) - rhs
            expr = sum(xi * sp.diff(Delta, x) for xi, x in zip(xis, self.jet.X))
            for s in Delta.free_symbols:
                inf = self.jet.info(s)
                if inf is None:
                    continue
                b, J = inf
                expr += self.prolonged_coefficient(xis, phis, b, J, cache) * \
                    sp.diff(Delta, s)
            expr = self.reduce(sp.expand(expr))
            expr = sp.expand(sp.numer(sp.together(expr)))
            jets = sorted((s for s in expr.free_symbols
                           if self.jet.info(s) is not None and s not in self.jet.U),
                          key=str)
            if jets:
                eqs += [c for c in sp.Poly(expr, *jets).coeffs()]
            else:
                eqs.append(expr)
        out = []
        for e in eqs:
            e = sp.expand(e)
            if e != 0 and e not in out and -e not in out:
                out.append(e)
        return out

    # -- symmetries ----------------------------------------------------------

    def symmetries(self, verbose=False):
        """
        Find the Lie point symmetries.

        Returns
        -------
        basis : list of generators, each a tuple
            (xi^1, ..., xi^p, phi^1, ..., phi^q): one per arbitrary constant.
        infinite : None, or a dict describing the infinite-dimensional part
            (typical for linear PDEs: the superposition symmetries
            X = f(x) d/du with f any solution of the equation):
              'generator'   : the tuple of coefficients that contain
                              arbitrary functions,
              'functions'   : the arbitrary functions,
              'constraints' : equations (= 0) they must satisfy.
        """
        xis, phis = self.unknowns()
        unknowns = xis + phis
        solution, constants, remaining = solve_determining_equations(
            self.determining_equations(xis, phis), unknowns,
            self.jet.X + self.jet.U, verbose=verbose)

        funcs = set().union(*(v.atoms(AppliedUndef) for v in solution.values()))
        leftover = set().union(*(e.atoms(AppliedUndef) for e in remaining)) if remaining else set()
        if leftover - funcs:
            raise RuntimeError("Could not solve all determining equations; left over:\n  "
                               + "\n  ".join(f"{e} = 0" for e in remaining))

        basis = []
        for c in constants:
            gen = tuple(sp.simplify(sp.diff(solution[u], c)) for u in unknowns)
            if all(g == 0 for g in gen):
                continue
            lead = next(g for g in gen if g != 0)
            scale = sp.factor_terms(lead).as_coeff_Mul()[0]
            basis.append(tuple(sp.simplify(g / scale) for g in gen))
        basis.sort(key=lambda g: (sum(sp.count_ops(c) for c in g), str(g)))

        infinite = None
        if funcs:
            zero_consts = {c: 0 for c in constants}
            infinite = {
                "generator": tuple(sp.simplify(solution[u].subs(zero_consts))
                                   for u in unknowns),
                "functions": sorted(funcs, key=str),
                "constraints": [sp.simplify(e) for e in remaining],
            }
        return basis, infinite

    def is_symmetry(self, generator):
        """Check a generator (xi^1..xi^p, phi^1..phi^q) directly on the PDEs."""
        p = len(self.jet.X)
        xis, phis = list(generator[:p]), list(generator[p:])
        xis = [sp.sympify(c) for c in xis]
        phis = [sp.sympify(c) for c in phis]
        cache = {}
        for (a, J0), rhs in self.equations.items():
            Delta = self.jet.sym(a, J0) - rhs
            expr = sum(xi * sp.diff(Delta, x) for xi, x in zip(xis, self.jet.X))
            for s in Delta.free_symbols:
                inf = self.jet.info(s)
                if inf is None:
                    continue
                b, J = inf
                expr += self.prolonged_coefficient(xis, phis, b, J, cache) * \
                    sp.diff(Delta, s)
            if sp.simplify(self.reduce(sp.expand(expr))) != 0:
                return False
        return True

    def format_generator(self, generator):
        """'(xi1) d/dx + (xi2) d/dt + (phi) d/du', omitting zero terms."""
        names = self.jet.X + self.jet.U
        terms = [f"({c}) d/d{n}" for c, n in zip(generator, names) if c != 0]
        return " + ".join(terms) if terms else "0"
