"""
Chapter 26 (first part): Lie symmetries of systems of time-fractional equations

    D_t^alpha u^i = F^i(x, t, u, u_x, u_xx, ...),     i = 1..m,

one order alpha for all components (Riemann-Liouville, or Caputo with
0 < alpha < 2). Generators

    X = xi(x) d_x + tau(t) d_t + sum_i (sum_j a_ij(x, t) u^j + b_i(x, t)) d_{u^i}.

By the generalized Leibniz rule, D_t^alpha (a_ij u^j) = sum_n binom(alpha, n)
(d_t^n a_ij) D_t^(alpha-n) u^j. For j != i the time transformation does not
contribute to the coefficient of D_t^(alpha-n) u^j, so d_t a_ij = 0; for
j = i the conditions are those of Chapter 19: tau''' = 0 and
d_t a_ii = (alpha - 1)/2 tau''. Then, with B_i standing for D_t^alpha b_i,

    eta^alpha_i = B_i + sum_j a_ij D_t^alpha u^j - alpha tau' D_t^alpha u^i,

and the invariance condition is eta^alpha_i = pr X(F^i) on solutions, split
in the jet monomials. As in Chapter 19: tau(0) = 0, D_t^alpha b_i = B_i is
imposed on the parts built from constants (arbitrary b_i are reported with
their constraint), Caputo adds tau'' = 0, and every generator is checked.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .fractional import (_caputo_n, _coefficients_in, _is_zero, _split_monomials,
                         caputo_derivative, rl_derivative, series_coefficients)
from .noether import _jet_symbols
from .pde import PDESystem
from .solve_determining import _System


class FractionalSystem:
    """
    sys = FractionalSystem([x], t, [u, v], alpha)
    J = sys.jet
    sys.set_rhs([J.d(u, x, x) + ..., J.d(v, x, x) + ...])
    sys.symmetries()
    """

    def __init__(self, space, t, us, alpha, derivative="RL", caputo_n=None):
        self.space, self.t, self.us = list(space), t, list(us)
        self.alpha = sp.sympify(alpha)
        if self.alpha.is_number and self.alpha.is_integer:
            raise ValueError("alpha must not be an integer")
        if derivative not in ("RL", "caputo"):
            raise ValueError("derivative must be 'RL' or 'caputo'")
        self.derivative = derivative
        self.caputo_n = _caputo_n(self.alpha, caputo_n)
        self._S = PDESystem(self.space, self.us)
        self.jet = self._S.jet
        self.rhs = None

    def set_rhs(self, rhs):
        self.rhs = [sp.sympify(r) for r in rhs]
        if len(self.rhs) != len(self.us):
            raise ValueError("one right side per component")
        return self

    def _D(self, f):
        if sp.sympify(f) == 0:
            return sp.Integer(0)
        if self.derivative == "caputo":
            return caputo_derivative(f, self.t, self.alpha, self.caputo_n)
        return rl_derivative(f, self.t, self.alpha)

    def _prolong(self, F, xis, tau, etas):
        out = sum(xi * sp.diff(F, xv) for xi, xv in zip(xis, self.space))
        out += tau * sp.diff(F, self.t)
        cache = {}
        for s in _jet_symbols(self.jet, F):
            a, J = self.jet.info(s)
            out += self._S.prolonged_coefficient(xis, etas, a, J, cache) * sp.diff(F, s)
        return sp.expand(out)

    def _conditions(self, xis, tau, A, b, Bs):
        al, m = self.alpha, len(self.us)
        etas = [sum(A[i][j] * self.us[j] for j in range(m)) + b[i] for i in range(m)]
        out = []
        for i in range(m):
            lhs = Bs[i] + sum(A[i][j] * self.rhs[j] for j in range(m)) \
                - al * sp.diff(tau, self.t) * self.rhs[i]
            out.append(sp.expand(lhs - self._prolong(self.rhs[i], xis, tau, etas)))
        return out

    def symmetries(self, verbose=False):
        """(basis, infinite) as FractionalEquation.symmetries; generators are
        (xi^1..xi^p, tau, eta^1..eta^m)."""
        X, t, al, m = self.space, self.t, self.alpha, len(self.us)
        xis = [sp.Function(f"xi{k + 1}" if len(X) > 1 else "xi")(*X) for k in range(len(X))]
        tau = sp.Function("tau")(t)
        A = [[sp.Function(f"a{i}{j}")(*X, t) for j in range(m)] for i in range(m)]
        b = [sp.Function(f"b{i}")(*X, t) for i in range(m)]
        Bs = [sp.Function(f"B{i}")(*X, t) for i in range(m)]
        eqs = []
        for c in self._conditions(xis, tau, A, b, Bs):
            eqs += _split_monomials(self.jet, c)
        eqs.append(sp.diff(tau, t, 3))
        for i in range(m):
            for j in range(m):
                eqs.append(sp.diff(A[i][j], t) - ((al - 1) / 2 * sp.diff(tau, t, 2) if i == j else 0))
        if self.derivative == "caputo":
            eqs.append(sp.diff(tau, t, 2))
        unknowns = xis + [tau] + [a for row in A for a in row] + b + Bs
        system = _System([sp.expand(e) for e in eqs if sp.expand(e) != 0], unknowns,
                         X + [t]).run(verbose=verbose)
        sol = {f: system.solution[f] for f in unknowns}
        used = set().union(*(v.free_symbols for v in sol.values()))
        constants = [c for c in system.constants if c in used]
        funcs = set().union(*(sol[f].atoms(AppliedUndef) for f in unknowns)) - set(Bs)
        if any(sol[f].has(f.func) for f in unknowns if f not in b + Bs):
            raise RuntimeError("could not solve the determining equations")
        # tau(0) = 0
        tau0 = sp.expand(sol[tau].subs(t, 0))
        if tau0 != 0:
            fix = sp.solve(tau0, [c for c in constants if tau0.has(c)], dict=True)
            if not fix:
                raise RuntimeError(f"cannot satisfy tau(0) = 0: {tau0}")
            sol = {k: sp.expand(v.subs(fix[0])) for k, v in sol.items()}
            constants = [c for c in constants if c not in fix[0]]
        # D^alpha b_i = B_i on the parts built from constants
        zero_f = {f: 0 for f in funcs}
        conds = []
        for i in range(m):
            bi = sp.expand(sol[b[i]].subs(zero_f).doit())
            Bi = sp.expand(sol[Bs[i]].subs(zero_f).doit())
            conds += _coefficients_in(sp.expand(self._D(bi) - Bi), X + [t])
        if conds:
            fix = sp.solve(conds, [c for c in constants if any(e.has(c) for e in conds)], dict=True)
            if not fix:
                raise RuntimeError("D^alpha b = B cannot hold")
            sol = {k: sp.expand(v.subs(fix[0])) for k, v in sol.items()}
            constants = [c for c in constants if c not in fix[0]]
        constants = [c for c in constants if any(sol[f].has(c) for f in unknowns)]
        etas = [sp.expand(sum(sol[A[i][j]] * self.us[j] for j in range(m)) + sol[b[i]])
                for i in range(m)]
        parts = [sol[f] for f in xis] + [sol[tau]] + etas
        basis = []
        for c in constants:
            pick = {k: (1 if k == c else 0) for k in constants}
            gen = tuple(sp.simplify(p.subs(pick).subs(zero_f).doit()) for p in parts)
            if all(g == 0 for g in gen):
                continue
            lead = next(g for g in gen if g != 0)
            scale = sp.factor_terms(sp.expand(lead)).as_coeff_Mul()[0]
            gen = tuple(sp.simplify(g / scale) for g in gen)
            if not self.is_symmetry(gen):
                raise RuntimeError(f"{gen} failed the check")
            basis.append(gen)
        infinite = None
        if funcs:
            zero = {k: 0 for k in constants}
            infinite = {"generator": tuple(sp.simplify(p.subs(zero)) for p in parts),
                        "functions": sorted(funcs, key=str),
                        "constraints": [(sp.simplify(sol[b[i]].subs(zero)),
                                         sp.simplify(sol[Bs[i]].subs(zero))) for i in range(m)]}
        return basis, infinite

    def is_symmetry(self, generator, terms=6):
        X, t, al, m = self.space, self.t, self.alpha, len(self.us)
        p = len(X)
        xis = [sp.sympify(g) for g in generator[:p]]
        tau = sp.sympify(generator[p])
        etas = [sp.expand(sp.sympify(g)) for g in generator[p + 1:]]
        if any(xi.has(t) or any(xi.has(u) for u in self.us) for xi in xis):
            return False
        if any(tau.has(v) for v in X + self.us) or sp.simplify(tau.subs(t, 0)) != 0:
            return False
        if self.derivative == "caputo" and sp.diff(tau, t, 2) != 0:
            return False
        A = [[sp.diff(etas[i], self.us[j]) for j in range(m)] for i in range(m)]
        if any(sp.diff(A[i][j], u) != 0 for i in range(m) for j in range(m) for u in self.us):
            return False
        b = [sp.expand(etas[i] - sum(A[i][j] * self.us[j] for j in range(m))) for i in range(m)]
        for i in range(m):
            for j in range(m):
                if i == j:
                    if any(c != 0 for c in series_coefficients(A[i][i], tau, t, al, terms)):
                        return False
                elif sp.diff(A[i][j], t) != 0:
                    return False
        try:
            Bs = [self._D(bi) for bi in b]
        except NotImplementedError:
            return False
        return all(_is_zero(c) for c in self._conditions(xis, tau, A, b, Bs))
