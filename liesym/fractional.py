"""
Chapter 19: Lie point symmetries of time-fractional evolution equations

    D_t^alpha u = F(x, t, u, u_x, u_xx, ...),      alpha > 0 not an integer,

with D_t^alpha the Riemann-Liouville derivative with lower limit t = 0,

    D_t^alpha f(t) = 1/Gamma(n - alpha) d^n/dt^n int_0^t (t - s)^(n-alpha-1) f(s) ds,
    n - 1 < alpha < n .

The method follows Gazizov, Kasatkin & Lukashchuk (2009). For
X = xi^i d_x^i + tau d_t + eta d_u the prolonged coefficient of D_t^alpha u
follows from the generalized Leibniz rule
D_t^alpha(f g) = sum_n binom(alpha, n) D_t^(alpha-n) f D_t^n g. With

    xi = xi(x),   tau = tau(t),   eta = a(x, t) u + b(x, t)

(the forms used in the literature: xi depending on t or u would leave
terms D_t^n(xi) D_t^(alpha-n) u_x, and eta nonlinear in u an extra
infinite series) it is

    eta^alpha = D_t^alpha b + (a - alpha tau') D_t^alpha u
               + sum_{n>=1} [binom(alpha, n) d_t^n a - binom(alpha, n+1) tau^(n+1)]
                            D_t^(alpha-n) u .

The D_t^(alpha-n) u are independent, so every coefficient of the series
vanishes. For n = 1 and n = 2 this gives

    a_t = (alpha - 1)/2 tau''   and   alpha (alpha - 1)(alpha + 1)/12 tau''' = 0,

so (alpha not an integer, not -1) tau''' = 0 and a_tt = 0, after which all
n >= 3 hold. In addition the lower limit t = 0 must stay fixed:
tau(0) = 0. The invariance condition eta^alpha = pr X(F) on solutions then
splits like an ordinary determining system; D_t^alpha b is carried as an
extra unknown B(x, t). If b is arbitrary, the result contains the
constraint D_t^alpha b = (what B must be), e.g. that b solves a linear
equation.

What this does not do: Caputo derivatives (their prolongation differs),
fractional derivatives in x, symmetries outside the forms above, integer
alpha (use the ordinary machinery).
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .noether import _jet_symbols
from .pde import PDESystem
from .solve_determining import solve_determining_equations


# ----------------------------------------------------------------------
# the Riemann-Liouville derivative of simple functions
# ----------------------------------------------------------------------
def rl_derivative(f, t, alpha):
    """
    D_t^alpha f for f a finite sum of terms c * t**beta (c free of t,
    beta > -1), by D_t^alpha t^beta = Gamma(beta + 1)/Gamma(beta + 1 - alpha)
    t^(beta - alpha). NotImplementedError for anything else.
    """
    out = sp.Integer(0)
    for term in sp.Add.make_args(sp.expand(sp.sympify(f))):
        if term == 0:
            continue
        c, rest = term.as_independent(t, as_Add=False)
        if rest == 1:
            beta = sp.Integer(0)
        elif rest == t:
            beta = sp.Integer(1)
        elif rest.is_Pow and rest.base == t and not rest.exp.has(t):
            beta = rest.exp
        else:
            raise NotImplementedError(f"D_t^alpha of {term} is not implemented")
        out += c * sp.gamma(beta + 1) / sp.gamma(beta + 1 - alpha) * t**(beta - alpha)
    return sp.powsimp(sp.expand(out))


def series_coefficients(a, tau, t, alpha, terms=6):
    """
    The coefficients binom(alpha, n) d_t^n a - binom(alpha, n+1) tau^(n+1),
    n = 1..terms, of D_t^(alpha-n) u in eta^alpha (all must vanish).
    """
    def binom(n):
        return sp.expand_func(sp.binomial(alpha, n))
    return [sp.simplify(binom(n) * sp.diff(a, t, n) - binom(n + 1) * sp.diff(tau, t, n + 1))
            for n in range(1, terms + 1)]


def _split_monomials(jet, expr):
    """
    Coefficients of expr grouped by its monomials in the jet symbols
    (u, u_x, ...). Unlike a polynomial split this also accepts powers such as
    u**k with symbolic k: distinct monomials are taken as independent.
    """
    expr = sp.expand(sp.numer(sp.together(sp.expand(expr))))
    jets = _jet_symbols(jet, expr)
    groups = {}
    for term in sp.Add.make_args(expr):
        term = sp.powsimp(term)
        c, m = term.as_independent(*jets, as_Add=False) if jets else (term, sp.Integer(1))
        groups[m] = groups.get(m, 0) + c
    return [sp.expand(c) for c in groups.values() if sp.expand(c) != 0]


# ----------------------------------------------------------------------
# the equation
# ----------------------------------------------------------------------
class FractionalEquation:
    """
    D_t^alpha u = rhs, with rhs a function of the spatial variables, t, u
    and its spatial derivatives (jet symbols of `self.jet`, a Jet over the
    spatial variables only).

        eq = FractionalEquation([x], t, u, alpha)
        eq.set_rhs(eq.jet.d(u, x, x))           # fractional diffusion
    """

    def __init__(self, space, t, u, alpha):
        self.space = list(space)
        self.t = t
        self.u = u
        self.alpha = sp.sympify(alpha)
        if self.alpha.is_number and self.alpha.is_integer:
            raise ValueError("alpha must not be an integer: use PDESystem instead")
        self._S = PDESystem(self.space, [u])
        self.jet = self._S.jet
        self.rhs = None

    def set_rhs(self, rhs):
        self.rhs = sp.sympify(rhs)
        return self

    # pr X(F) for X = xi(x) d_x + tau(t) d_t + eta d_u
    def _prolong_rhs(self, xis, tau, eta):
        F = self.rhs
        out = sum(xi * sp.diff(F, xv) for xi, xv in zip(xis, self.space))
        out += tau * sp.diff(F, self.t)
        cache = {}
        for s in _jet_symbols(self.jet, F):
            a, J = self.jet.info(s)
            out += self._S.prolonged_coefficient(xis, [eta], 0, J, cache) * sp.diff(F, s)
        return sp.expand(out)

    def determining_equations(self):
        """
        (equations, unknowns, (xis, tau, a, b, B)) with B standing for
        D_t^alpha b.
        """
        if self.rhs is None:
            raise ValueError("set_rhs first")
        X, t, al = self.space, self.t, self.alpha
        xis = [sp.Function(f"xi{i + 1}" if len(X) > 1 else "xi")(*X) for i in range(len(X))]
        tau = sp.Function("tau")(t)
        a = sp.Function("a")(*X, t)
        b = sp.Function("b")(*X, t)
        B = sp.Function("B")(*X, t)
        eta = a * self.u + b
        cond = B + (a - al * sp.diff(tau, t)) * self.rhs - self._prolong_rhs(xis, tau, eta)
        eqs = _split_monomials(self.jet, cond)
        eqs += [sp.diff(tau, t, 3),
                sp.diff(a, t) - (al - 1) / 2 * sp.diff(tau, t, 2)]
        out = []
        for e in eqs:
            e = sp.expand(e)
            if e != 0 and e not in out and -e not in out:
                out.append(e)
        return out, xis + [tau, a, b, B], (xis, tau, a, b, B)

    def symmetries(self, verbose=False):
        """
        Returns (basis, infinite):
          basis: generators (xi^1..xi^p, tau, eta), each checked with
            `is_symmetry`;
          infinite: None, or {'generator', 'functions', 'constraint'} where
            the constraint (f, R) means D_t^alpha f = R.
        """
        eqs, unknowns, (xis, tau, a, b, B) = self.determining_equations()
        variables = self.space + [self.t]
        sol, constants, remaining = solve_determining_equations(eqs, unknowns, variables,
                                                                verbose=verbose)
        # b may stay arbitrary (B = D_t^alpha b is then expressed through it)
        sol = {f: sol.get(f, f) for f in unknowns}
        if any(sol[f].has(f.func) for f in unknowns if f not in (b, B)):
            raise RuntimeError("could not solve the determining equations")
        leftover = set().union(*(e.atoms(AppliedUndef) for e in remaining)) if remaining else set()
        funcs = set().union(*(sol[f].atoms(AppliedUndef) for f in unknowns)) - {B}
        if leftover - funcs:
            raise RuntimeError("unsolved determining equations:\n  "
                               + "\n  ".join(f"{e} = 0" for e in remaining))
        # the lower limit t = 0 must be invariant: tau(0) = 0
        tau0 = sp.expand(sol[tau].subs(self.t, 0))
        if tau0 != 0:
            fix = sp.solve(tau0, [c for c in constants if tau0.has(c)], dict=True)
            if not fix:
                raise RuntimeError(f"cannot satisfy tau(0) = 0: {tau0}")
            sol = {k: sp.expand(v.subs(fix[0])) for k, v in sol.items()}
            constants = [c for c in constants if c not in fix[0]]
        constants = [c for c in constants if any(sol[f].has(c) for f in unknowns)]
        u = self.u
        parts = xis + [tau]
        basis = []
        for c in constants:
            pick = {k: (1 if k == c else 0) for k in constants}
            zero_f = {f: 0 for f in funcs}
            gen = tuple(sp.simplify(sol[f].subs(pick).subs(zero_f)) for f in parts)
            eta = sp.simplify((sol[a] * u + sol[b]).subs(pick).subs(zero_f))
            gen = gen + (eta,)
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
            bpart = sp.simplify(sol[b].subs(zero))
            Bpart = sp.simplify(sol[B].subs(zero))
            gen = tuple(sp.simplify(sol[f].subs(zero)) for f in parts) + \
                (sp.simplify((sol[a] * u + sol[b]).subs(zero)),)
            infinite = {"generator": gen, "functions": sorted(funcs, key=str),
                        "constraint": (bpart, Bpart),
                        "remaining": [sp.simplify(e) for e in remaining]}
        return basis, infinite

    def is_symmetry(self, generator, terms=6):
        """
        Check a generator (xi^1..xi^p, tau, eta): the forms xi(x), tau(t),
        eta = a u + b; tau(0) = 0; the first `terms` series coefficients;
        and the invariance condition with D_t^alpha b from `rl_derivative`.
        """
        X, t, u, al = self.space, self.t, self.u, self.alpha
        p = len(X)
        xis = [sp.sympify(g) for g in generator[:p]]
        tau, eta = sp.sympify(generator[p]), sp.sympify(generator[p + 1])
        if any(xi.has(t) or xi.has(u) for xi in xis):
            return False
        if tau.has(u) or any(tau.has(xv) for xv in X):
            return False
        if sp.diff(eta, u, 2) != 0 or sp.simplify(tau.subs(t, 0)) != 0:
            return False
        a, b = sp.diff(eta, u), sp.expand(eta - sp.diff(eta, u) * u)
        if any(c != 0 for c in series_coefficients(a, tau, t, al, terms)):
            return False
        Db = rl_derivative(b, t, al) if b != 0 else sp.Integer(0)
        cond = Db + (a - al * sp.diff(tau, t)) * self.rhs - self._prolong_rhs(xis, tau, eta)
        return _is_zero(cond)


def _is_zero(e):
    e = sp.expand(sp.numer(sp.together(sp.expand(e))))
    if e == 0 or sp.expand(sp.powsimp(e)) == 0:
        return True
    if e.has(sp.gamma):
        g = sp.expand(sp.powsimp(sp.gammasimp(sp.expand_func(e))))
        if g == 0 or sp.simplify(g) == 0:
            return True
    return sp.simplify(e) == 0


def fractional_symmetries(space, t, u, alpha, rhs, verbose=False):
    """Shortcut: FractionalEquation(space, t, u, alpha).set_rhs(rhs).symmetries()."""
    return FractionalEquation(space, t, u, alpha).set_rhs(rhs).symmetries(verbose=verbose)
