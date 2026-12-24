"""
Chapter 26 (second part): space-fractional evolution equations

    u_t = F(x, t, u, V, u_x, u_xx, ...),     V = D_x^beta u,

with D_x^beta the Riemann-Liouville derivative in x with lower limit x = 0
(beta > 0 not an integer). This mirrors Chapter 19 with the roles of x and
t exchanged: for

    X = xi(x) d_x + tau(t) d_t + (a(x, t) u + b(x, t)) d_u

the generalized Leibniz rule in x gives

    eta^beta = D_x^beta b + (a - beta xi') V
               + sum_{n>=1} [binom(beta, n) d_x^n a - binom(beta, n+1) xi^(n+1)] D_x^(beta-n) u,

so xi''' = 0 and a_x = (beta - 1)/2 xi'', and the lower limit must stay
fixed: xi(0) = 0. The time derivative is local, so tau(t) is free (time
translations are allowed). With B standing for D_x^beta b,

    a_t u + b_t + (a - tau') F = pr X(F),   pr X(V) = B + (a - beta xi') V,

split in u, V and the local derivatives. D_x^beta b = B is imposed on the
parts built from constants; arbitrary b are reported with the constraint.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .fractional import _coefficients_in, _is_zero, rl_derivative, series_coefficients
from .noether import _jet_symbols
from .pde import PDESystem
from .solve_determining import _System


class SpaceFractionalEquation:
    """
    eq = SpaceFractionalEquation(x, t, u, beta)
    eq.set_rhs(eq.V)                        # u_t = D_x^beta u
    eq.symmetries()
    Generators are (xi, tau, eta).
    """

    def __init__(self, x, t, u, beta):
        self.x, self.t, self.u = x, t, u
        self.beta = sp.sympify(beta)
        if self.beta.is_number and self.beta.is_integer:
            raise ValueError("beta must not be an integer")
        self._S = PDESystem([x], [u])
        self.jet = self._S.jet
        self.V = sp.Symbol(f"D^beta_{x}{u}")
        self.rhs = None

    def set_rhs(self, rhs):
        self.rhs = sp.sympify(rhs)
        return self

    def _split(self, expr):
        expr = sp.expand(sp.numer(sp.together(sp.expand(expr))))
        vars_ = [self.V] + _jet_symbols(self.jet, expr)
        groups = {}
        for term in sp.Add.make_args(expr):
            c, mono = sp.powsimp(term).as_independent(*vars_, as_Add=False)
            groups[mono] = groups.get(mono, 0) + c
        return [sp.expand(c) for c in groups.values() if sp.expand(c) != 0]

    def _condition(self, xi, tau, a, b, B):
        x, t, u, be, F = self.x, self.t, self.u, self.beta, self.rhs
        eta = a * u + b
        pr = xi * sp.diff(F, x) + tau * sp.diff(F, t) + (B + (a - be * sp.diff(xi, x)) * self.V) \
            * sp.diff(F, self.V)
        cache = {}
        for s in _jet_symbols(self.jet, F):
            k, J = self.jet.info(s)
            pr += self._S.prolonged_coefficient([xi], [eta], 0, J, cache) * sp.diff(F, s)
        lhs = sp.diff(a, t) * u + sp.diff(b, t) + (a - sp.diff(tau, t)) * F
        return sp.expand(lhs - pr)

    def symmetries(self, verbose=False):
        x, t, be = self.x, self.t, self.beta
        xi = sp.Function("xi")(x)
        tau = sp.Function("tau")(t)
        a, b, B = (sp.Function(n)(x, t) for n in ("a", "b", "B"))
        eqs = self._split(self._condition(xi, tau, a, b, B))
        eqs += [sp.diff(xi, x, 3), sp.diff(a, x) - (be - 1) / 2 * sp.diff(xi, x, 2)]
        unknowns = [xi, tau, a, b, B]
        system = _System(eqs, unknowns, [x, t]).run(verbose=verbose)
        sol = {f: system.solution[f] for f in unknowns}
        used = set().union(*(v.free_symbols for v in sol.values()))
        constants = [c for c in system.constants if c in used]
        if any(sol[f].has(f.func) for f in (xi, tau, a)):
            raise RuntimeError("could not solve the determining equations")
        funcs = set().union(*(sol[f].atoms(AppliedUndef) for f in unknowns)) - {B}
        xi0 = sp.expand(sol[xi].subs(x, 0))                      # xi(0) = 0
        if xi0 != 0:
            fix = sp.solve(xi0, [c for c in constants if xi0.has(c)], dict=True)
            sol = {k: sp.expand(v.subs(fix[0])) for k, v in sol.items()}
            constants = [c for c in constants if c not in fix[0]]
        zero_f = {f: 0 for f in funcs}
        bc = sp.expand(sol[b].subs(zero_f).doit())
        Bc = sp.expand(sol[B].subs(zero_f).doit())
        conds = _coefficients_in(sp.expand((rl_derivative(bc, x, be) if bc != 0 else 0) - Bc),
                                 [x, t])
        if conds:
            fix = sp.solve(conds, [c for c in constants if any(e.has(c) for e in conds)], dict=True)
            if not fix:
                raise RuntimeError("D_x^beta b = B cannot hold")
            sol = {k: sp.expand(v.subs(fix[0])) for k, v in sol.items()}
            constants = [c for c in constants if c not in fix[0]]
        constants = [c for c in constants if any(sol[f].has(c) for f in unknowns)]
        parts = [sol[xi], sol[tau], sp.expand(sol[a] * self.u + sol[b])]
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
                        "constraint": (sp.simplify(sol[b].subs(zero)), sp.simplify(sol[B].subs(zero)))}
        return basis, infinite

    def is_symmetry(self, generator, terms=6):
        x, t, u, be = self.x, self.t, self.u, self.beta
        xi, tau, eta = (sp.expand(sp.sympify(g)) for g in generator)
        if xi.has(t) or xi.has(u) or tau.has(x) or tau.has(u):
            return False
        if sp.diff(eta, u, 2) != 0 or sp.simplify(xi.subs(x, 0)) != 0:
            return False
        a = sp.diff(eta, u)
        b = sp.expand(eta - a * u)
        if any(c != 0 for c in series_coefficients(a, xi, x, be, terms)):
            return False
        B = rl_derivative(b, x, be) if b != 0 else sp.Integer(0)
        return _is_zero(self._condition(xi, tau, a, b, B))
