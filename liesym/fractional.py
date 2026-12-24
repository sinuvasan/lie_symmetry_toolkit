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

Caputo derivatives (0 < alpha < 2): FractionalEquation(..., derivative=
"caputo"). The prolongation is the same with D_t^alpha replaced by the
Caputo derivative, plus one term with the initial data: for 0 < alpha < 1
-nu t^(1-alpha) u(x, 0)/Gamma(1-alpha), for 1 < alpha < 2
-2 nu t^(2-alpha) u_t(x, 0)/Gamma(2-alpha), where tau = mu t + nu t^2; so
tau'' = 0 as well, and B stands for the Caputo derivative of b (Chapter 23).

What this does not do: fractional derivatives in x, symmetries outside the forms above, integer
alpha (use the ordinary machinery).
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .noether import _jet_symbols
from .pde import PDESystem
from .solve_determining import _System


# ----------------------------------------------------------------------
# the Riemann-Liouville derivative of simple functions
# ----------------------------------------------------------------------
def _t_exponent(expr, t):
    """beta if expr is t**beta written in any way (t > 0: (1/t)**a, t**a*t**b), else None."""
    if expr == 1:
        return sp.Integer(0)
    if expr == t:
        return sp.Integer(1)
    if expr.is_Pow and not expr.exp.has(t):
        inner = _t_exponent(expr.base, t)
        return None if inner is None else sp.expand(inner * expr.exp)
    if expr.is_Mul:
        parts = [_t_exponent(f, t) for f in expr.args]
        return None if any(p is None for p in parts) else sp.expand(sum(parts))
    return None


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
        beta = _t_exponent(rest, t)
        if beta is None:
            raise NotImplementedError(f"D_t^alpha of {term} is not implemented")
        out += c * sp.gamma(beta + 1) / sp.gamma(beta + 1 - alpha) * t**(beta - alpha)
    return sp.powsimp(sp.expand(out))


def caputo_derivative(f, t, alpha, n=None):
    """
    Caputo derivative cD_t^alpha f, n - 1 < alpha < n (n = 1 or 2; inferred
    from a numeric alpha, else 1), for f a finite sum of c * t**beta:
    cD^alpha f = D^alpha (f - sum_{k<n} f^(k)(0) t^k/k!), so 1, ..., t^(n-1) go
    to 0 and t^beta with beta > n - 1 as for Riemann-Liouville.
    NotImplementedError otherwise (the Taylor data at 0 are not finite).
    """
    n = _caputo_n(alpha, n)
    out = sp.Integer(0)
    for term in sp.Add.make_args(sp.expand(sp.sympify(f))):
        if term == 0:
            continue
        c, rest = term.as_independent(t, as_Add=False)
        beta = _t_exponent(rest, t)
        if beta is None:
            raise NotImplementedError(f"cD_t^alpha of {term} is not implemented")
        if beta.is_integer and 0 <= beta <= n - 1:
            continue
        if (beta - (n - 1)).is_positive is not True:
            raise NotImplementedError(f"cD_t^alpha of {term}: needs a power of t above {n - 1}")
        out += c * sp.gamma(beta + 1) / sp.gamma(beta + 1 - alpha) * t**(beta - alpha)
    return sp.powsimp(sp.expand(out))


def _caputo_n(alpha, n=None):
    if n is not None:
        return n
    alpha = sp.sympify(alpha)
    return int(sp.floor(alpha)) + 1 if alpha.is_number else 1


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


def _split_derivatives(jet, u, expr):
    """Coefficients of expr grouped by monomials in the derivatives of u
    (u itself stays in the coefficients)."""
    expr = sp.expand(sp.numer(sp.together(sp.expand(expr))))
    jets = [s for s in _jet_symbols(jet, expr) if s != u]
    groups = {}
    for term in sp.Add.make_args(expr):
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

    def __init__(self, space, t, u, alpha, derivative="RL", caputo_n=None):
        self.space = list(space)
        self.t = t
        self.u = u
        self.alpha = sp.sympify(alpha)
        if self.alpha.is_number and self.alpha.is_integer:
            raise ValueError("alpha must not be an integer: use PDESystem instead")
        if derivative not in ("RL", "caputo"):
            raise ValueError("derivative must be 'RL' or 'caputo'")
        if derivative == "caputo" and self.alpha.is_number and not (0 < self.alpha < 2):
            raise NotImplementedError("Caputo derivatives: 0 < alpha < 2 only")
        self.derivative = derivative
        self.caputo_n = _caputo_n(self.alpha, caputo_n)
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

    def determining_equations(self, split_u=True):
        """
        (equations, unknowns, (xis, tau, a, b, B)) with B standing for
        D_t^alpha b. split_u=False splits only in the derivatives u_x, ...
        and leaves u as a variable (for group classification, where the
        right side contains an arbitrary K(u) or a power u**sigma).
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
        if split_u:
            eqs = _split_monomials(self.jet, cond)
        else:
            eqs = _split_derivatives(self.jet, self.u, cond)
        eqs += [sp.diff(tau, t, 3),
                sp.diff(a, t) - (al - 1) / 2 * sp.diff(tau, t, 2)]
        if self.derivative == "caputo":
            # the initial value u(x, 0) enters with factor tau'' (Chapter 23)
            eqs.append(sp.diff(tau, t, 2))
        out = []
        for e in eqs:
            e = sp.expand(e)
            if e != 0 and e not in out and -e not in out:
                out.append(e)
        return out, xis + [tau, a, b, B], (xis, tau, a, b, B)

    def symmetries(self, verbose=False, parameters=(), split_u=True, kernel_of=None):
        """
        Returns (basis, infinite):
          basis: generators (xi^1..xi^p, tau, eta), each checked with
            `is_symmetry`;
          infinite: None, or {'generator', 'functions', 'constraint'} where
            the constraint (f, R) means D_t^alpha f = R.
        parameters: symbols or functions of the equation (e.g. sigma, K(u))
        passed to the solver; the expressions it divided by are left in
        self.divisors (group classification, Chapter 24).
        kernel_of: an arbitrary function K(u) in the right side; K, K', ...
        are replaced by independent symbols and split as well, which gives
        the kernel (the symmetries for every K).
        """
        eqs, unknowns, (xis, tau, a, b, B) = self.determining_equations(split_u)
        variables = self.space + [self.t] + ([] if split_u else [self.u])
        if kernel_of is not None:
            (v,) = kernel_of.args
            order = max([d.derivative_count for e in eqs for d in e.atoms(sp.Derivative)
                         if d.expr == kernel_of] + [0])
            ks = sp.symbols(f"k0:{order + 1}")
            subs = [(sp.Derivative(kernel_of, (v, n)), ks[n]) for n in range(order, 0, -1)]
            subs.append((kernel_of, ks[0]))
            eqs = [sp.expand(e.subs(subs)) for e in eqs]
            variables = variables + list(ks)
        system = _System(eqs, unknowns, variables, parameters).run(verbose=verbose)
        self.divisors = system.divisors
        used = set().union(*(v.free_symbols for v in system.solution.values()))
        sol = system.solution
        constants = [c for c in system.constants if c in used]
        remaining = system.eqs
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
        # the part of b built from constants must satisfy D^alpha b = B
        zero_f = {f: 0 for f in funcs}
        bc = sp.expand(sol[b].subs(zero_f).doit())
        Bc = sp.expand(sol[B].subs(zero_f).doit())
        if bc != 0 or Bc != 0:
            mismatch = sp.expand(self._frac_derivative(bc) - Bc)
            conds = _coefficients_in(mismatch, self.space + [self.t])
            if conds:
                fix = sp.solve(conds, [c for c in constants if mismatch.has(c)], dict=True)
                if not fix:
                    raise RuntimeError(f"D^alpha b = B cannot hold: {mismatch}")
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

    def _frac_derivative(self, f):
        """D_t^alpha f (Riemann-Liouville or Caputo) of a sum of powers of t."""
        if sp.sympify(f) == 0:
            return sp.Integer(0)
        if self.derivative == "caputo":
            return caputo_derivative(f, self.t, self.alpha, self.caputo_n)
        return rl_derivative(f, self.t, self.alpha)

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
        if self.derivative == "caputo":
            if sp.diff(tau, t, 2) != 0:
                return False
            try:
                Db = caputo_derivative(b, t, al, self.caputo_n)
            except NotImplementedError:
                return False            # b singular at t = 0
        else:
            Db = rl_derivative(b, t, al) if b != 0 else sp.Integer(0)
        cond = Db + (a - al * sp.diff(tau, t)) * self.rhs - self._prolong_rhs(xis, tau, eta)
        return _is_zero(cond)


def _coefficients_in(expr, variables):
    """The coefficients of expr as a combination of distinct functions of
    `variables` (the equations for it to vanish identically)."""
    expr = sp.expand(sp.numer(sp.together(sp.expand(expr))))
    groups = {}
    for term in sp.Add.make_args(expr):
        c, m = term.as_independent(*variables, as_Add=False)
        m = sp.powsimp(m, force=True)
        groups[m] = groups.get(m, 0) + c
    return [sp.expand(c) for c in groups.values() if sp.expand(c) != 0]


def _is_zero(e):
    e = sp.expand(sp.numer(sp.together(sp.expand(e))))
    if e == 0 or sp.expand(sp.powsimp(e)) == 0:
        return True
    if e.has(sp.gamma):
        g = sp.expand(sp.powsimp(sp.gammasimp(sp.expand_func(e))))
        if g == 0 or sp.simplify(g) == 0:
            return True
    return sp.simplify(e) == 0


def fractional_symmetries(space, t, u, alpha, rhs, derivative="RL", verbose=False):
    """Shortcut: FractionalEquation(space, t, u, alpha, derivative).set_rhs(rhs).symmetries()."""
    return FractionalEquation(space, t, u, alpha, derivative).set_rhs(rhs).symmetries(verbose=verbose)
