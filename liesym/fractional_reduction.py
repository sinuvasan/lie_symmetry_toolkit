"""
Chapter 22: invariant (similarity) solutions of time-fractional equations

    D_t^alpha u = F(x, t, u, u_x, u_xx, ...)      (Riemann-Liouville, one x)

A symmetry X = xi d_x + tau d_t + eta d_u from Chapter 19 with

    xi = lambda x + c,   tau = mu t,   eta = gamma u        (mu != 0)

has the invariants z = (x + c/lambda) t^(-delta) and u t^(-kappa), with
delta = lambda/mu and kappa = gamma/mu. The ansatz u = t^kappa f(z) turns
D_t^alpha u into t^(kappa - alpha) times an Erdelyi-Kober operator acting
on f (Buckwar & Luchko 1998; Gazizov, Kasatkin & Lukashchuk 2009):

    D_t^alpha [t^kappa f(x t^-delta)] = t^(kappa - alpha) (P^{1 + kappa - alpha, alpha}_{1/delta} f)(z),

    (P^{tau,alpha}_beta f)(z) = prod_{j=0}^{n-1} (tau + j - (1/beta) z d/dz) (K^{tau+alpha, n-alpha}_beta f)(z),
    (K^{tau,alpha}_beta f)(z) = 1/Gamma(alpha) int_1^oo (s-1)^(alpha-1) s^-(tau+alpha) f(z s^(1/beta)) ds,

n = [alpha] + 1. On a power the operator is a multiplication (its Mellin
symbol):

    P^{tau,alpha}_{1/delta} z^s = Gamma(tau + alpha - delta s)/Gamma(tau - delta s) z^s .

The right side F becomes t^(kappa - alpha) G(z, f, f', ...) exactly when X is
a symmetry; the reduced equation is P f = G. Two more cases:

  * lambda = c = 0 (delta = 0): z = x, and P is the number
    Gamma(1 + kappa)/Gamma(1 + kappa - alpha): an ordinary ODE in x;
  * tau = 0, xi = c != 0, eta = gamma u: u = exp(gamma x/c) f(t), a
    fractional ODE D_t^alpha f = G(t, f) in t.

Solutions of the reduced equation:

  * power_solutions: f = C z^s, matching powers of z (nonlinear equations);
  * series_solution: for linear reduced equations G[z^s] = P(s) z^(s+d),
    d < 0, the series f = sum c_k z^(s0 + k d), started at a zero of the
    multiplier, so that the first term of u is in the kernel of D_t^alpha
    (t^(alpha-1-n), n < alpha). With delta > 0 the t-powers then increase
    along the series, all above -1, so every Riemann-Liouville integral
    converges; the series stops when P(s_k) = 0.

A solution is a genuine (Riemann-Liouville) solution only where all its
t-powers exceed -1; power_solutions drops those where this fails for
certain and otherwise leaves the condition to the reader (e.g. x t^-alpha
needs alpha < 1).

Every solution is checked in the original equation with `rl_derivative`
(a truncated infinite series is checked to leave exactly its last term).
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .fractional import (FractionalEquation, _is_zero, _t_exponent, caputo_derivative,
                         rl_derivative)
from .noether import _jet_symbols


class ErdelyiKober(sp.Function):
    """Unevaluated (P^{tau, alpha}_{1/delta} f)(z): args (f, tau, alpha, delta)."""
    nargs = 4

    def _parts(self, printer):
        f, tau, al, de = self.args
        return [printer._print(v) for v in (f, tau, al, sp.simplify(1 / de))]

    def _sympystr(self, printer):
        f, tau, al, beta = self._parts(printer)
        return f"P^({tau}, {al})_({beta})[{f}]"

    def _latex(self, printer):
        f, tau, al, beta = self._parts(printer)
        return r"\left(P^{%s,\,%s}_{%s} %s\right)" % (tau, al, beta, f)


class CaputoErdelyiKober(ErdelyiKober):
    """The Caputo form: as P on f with t^kappa f positive powers of t, 0 on t^0."""

    def _sympystr(self, printer):
        return "c" + super()._sympystr(printer)

    def _latex(self, printer):
        return r"{}^c" + super()._latex(printer)


def ek_multiplier(s, tau, alpha, delta):
    """Mellin symbol of P^{tau,alpha}_{1/delta}: its action on z^s is this times z^s."""
    return sp.gamma(tau + alpha - delta * s) / sp.gamma(tau - delta * s)


def ek_apply(f, z, tau, alpha, delta):
    """P^{tau,alpha}_{1/delta} f for f a finite sum of c z^s (c free of z)."""
    out = sp.Integer(0)
    for term in sp.Add.make_args(sp.expand(sp.sympify(f))):
        if term == 0:
            continue
        c, rest = term.as_independent(z, as_Add=False)
        if rest == 1:
            s = sp.Integer(0)
        elif rest == z:
            s = sp.Integer(1)
        elif rest.is_Pow and rest.base == z and not rest.exp.has(z):
            s = rest.exp
        else:
            raise NotImplementedError(f"P applied to {term} is not implemented")
        out += c * ek_multiplier(s, tau, alpha, delta) * z**s
    return sp.expand(out)


def ek_numeric(s, tau, alpha, delta, z=1.3, dps=30):
    """
    (P^{tau,alpha}_{1/delta} z^s) at z computed from the integral definition
    (mpmath quadrature), to compare with the Mellin symbol. 0 < alpha < 1
    (n = 1): P f = (tau - delta z d/dz) K^{tau+alpha, 1-alpha} f. The
    integral converges for tau + alpha - delta s > 0; otherwise the Mellin
    symbol is its analytic continuation.
    """
    import mpmath as mp
    mp.mp.dps = dps
    s, tau, alpha, delta, z = (mp.mpf(sp.N(v, dps)) for v in (s, tau, alpha, delta, z))
    a = 1 - alpha                      # order of K
    tk = tau + alpha                   # first index of K

    def K(zz):
        # r = 1 + w^(1/a) removes the endpoint singularity (r - 1)^(a - 1)
        def g(w):
            r = 1 + w**(1 / a)
            return r**(-(tk + a)) * (zz * r**delta)**s / a
        return mp.quad(g, [0, 1, mp.inf]) / mp.gamma(a)

    return tau * K(z) - delta * z * mp.diff(K, z)


class ReducedEquation:
    """
    The reduction of a FractionalEquation by one generator.

    kind: 'erdelyi-kober' (delta != 0), 'ode-x' (delta = 0), 'ode-t' (tau = 0).
    ansatz: u as an expression in x, t and f(z) (or f(t)).
    lhs, rhs: the reduced equation lhs = rhs in z, f(z) and its derivatives.
    """

    def __init__(self, eq, kind, z, f, ansatz, kappa, delta, shift, lhs, rhs, gamma_x=0):
        self.eq, self.kind, self.z, self.f = eq, kind, z, f
        self.ansatz, self.kappa, self.delta, self.shift = ansatz, kappa, delta, shift
        self.lhs, self.rhs, self.gamma_x = lhs, rhs, gamma_x
        self.alpha = eq.alpha
        self.tau_ek = 1 + kappa - eq.alpha
        self.caputo = getattr(eq, "derivative", "RL") == "caputo"

    def __repr__(self):
        return f"ReducedEquation({self.kind}: {self.lhs} = {self.rhs})"

    def equation(self):
        return sp.Eq(self.lhs, self.rhs)

    # the left side on f = z^s, as a multiple of z^s
    def t_power(self, s):
        """The power of t in u for f = z^s (t^s for 'ode-t')."""
        if self.kind == "ode-t":
            return s
        return sp.expand(self.kappa - self.delta * s)

    def multiplier(self, s):
        # Caputo: as Riemann-Liouville on positive powers of t, 0 on t^0
        if self.caputo and sp.simplify(self.t_power(s)) == 0:
            return sp.Integer(0)
        if self.kind == "erdelyi-kober":
            return ek_multiplier(s, self.tau_ek, self.alpha, self.delta)
        if self.kind == "ode-x":
            return sp.gamma(1 + self.kappa) / sp.gamma(1 + self.kappa - self.alpha)
        # ode-t: D_t^alpha t^s
        return sp.gamma(s + 1) / sp.gamma(s + 1 - self.alpha)

    def lhs_shift(self):
        """Power of z the left side adds to z^s (-alpha for 'ode-t', else 0)."""
        return -self.alpha if self.kind == "ode-t" else sp.Integer(0)

    def rhs_on(self, fexpr):
        """G with f replaced by an explicit function of z."""
        out = self.rhs.replace(self.f, sp.Lambda(self.z, fexpr)).doit()
        return sp.expand(out)

    def solution(self, fexpr):
        """u(x, t) from f(z)."""
        lam = sp.Lambda(self.z, fexpr)
        return _tidy(self.ansatz.replace(self.f, lam).doit())


def _tidy(expr, symbols=None):
    """Combine powers of t (and x) written in any way: t**a*(1/t)**b -> t**(a-b)."""
    expr = sp.expand(expr)
    symbols = symbols or sorted(expr.free_symbols, key=str)
    out = sp.Integer(0)
    for term in sp.Add.make_args(expr):
        factors = sp.Mul.make_args(sp.expand_power_base(term, force=True))
        rest, powers = sp.Integer(1), {}
        for fac in factors:
            for v in symbols:
                e = _t_exponent(fac, v) if fac.has(v) else None
                if e is not None and fac.free_symbols <= {v} | (e.free_symbols - {v}):
                    powers[v] = powers.get(v, 0) + e
                    break
            else:
                rest *= fac
        out += rest * sp.Mul(*[v**e for v, e in powers.items()])
    return out


# ----------------------------------------------------------------------
def similarity_reduction(eq, generator, z=None, f=None):
    """
    Reduce `eq` (a FractionalEquation in one space variable, Riemann-Liouville)
    by `generator` (xi, tau, eta). Returns a ReducedEquation; raises
    ValueError if the generator is not a symmetry and NotImplementedError
    outside the forms listed in the module docstring.
    """
    if not isinstance(eq, FractionalEquation) or len(eq.space) != 1:
        raise NotImplementedError("one space variable only")
    if not eq.is_symmetry(generator):
        raise ValueError(f"{generator} is not a symmetry")
    (x,), t, u, al = eq.space, eq.t, eq.u, eq.alpha
    xi, tau, eta = (sp.expand(sp.sympify(g)) for g in generator)
    gam = sp.diff(eta, u)
    if sp.expand(eta - gam * u) != 0 or gam.has(x) or gam.has(t):
        raise NotImplementedError("eta must be gamma*u with gamma constant")
    lam = sp.diff(xi, x)
    c = sp.expand(xi - lam * x)
    if lam.has(x):
        raise NotImplementedError("xi must be lambda x + c")
    z = z or sp.Symbol("z", positive=True)
    f = f or sp.Function("f")
    jets = _jet_symbols(eq.jet, eq.rhs)

    if tau == 0:
        if c == 0 or lam != 0:
            raise NotImplementedError("for tau = 0 only xi = c (a translation) is handled")
        g = gam / c                     # u = exp(g x) f(t)
        sub = {s: g**eq.jet.info(s)[1][0] * sp.exp(g * x) * f(t) for s in jets}
        G = sp.simplify(sp.expand(eq.rhs.subs(sub) * sp.exp(-g * x)))
        if G.has(x):
            raise RuntimeError(f"reduction failed, x remains: {G}")
        z = t
        return ReducedEquation(eq, "ode-t", z, f, sp.exp(g * x) * f(t), 0, 0, 0,
                               sp.Symbol(f"cD^{al} f" if eq.derivative == "caputo" else f"D^{al} f"),
                               G, gamma_x=g)

    mu = sp.diff(tau, t)
    if sp.diff(tau, t, 2) != 0 or mu.has(t):
        raise NotImplementedError("tau must be mu*t (no projective t^2 part)")
    delta, kappa = sp.simplify(lam / mu), sp.simplify(gam / mu)
    if lam == 0 and c != 0:
        raise NotImplementedError("xi = c with tau != 0 gives z = x - c log(t)/mu: not of power type")
    shift = c / lam if lam != 0 else sp.Integer(0)
    X = x + shift
    zt = X * t**(-delta)
    ansatz = t**kappa * f(zt)
    # u_{x^k} = t^(kappa - k delta) f^(k)(z)
    sub = {}
    for s in jets:
        k = eq.jet.info(s)[1][0]
        sub[s] = t**(kappa - k * delta) * (sp.diff(f(z), z, k) if k else f(z))
    G = eq.rhs.subs(sub)
    G = G.subs(x, z * t**delta - shift)
    G = sp.simplify(sp.powsimp(sp.expand(G * t**(al - kappa)), force=True))
    if G.has(t):
        raise RuntimeError(f"reduction failed, t remains: {G}")
    if delta == 0:
        mult = sp.gamma(1 + kappa) / sp.gamma(1 + kappa - al)
        return ReducedEquation(eq, "ode-x", z, f, ansatz, kappa, delta, shift, mult * f(z), G)
    EK = CaputoErdelyiKober if eq.derivative == "caputo" else ErdelyiKober
    lhs = EK(f(z), sp.simplify(1 + kappa - al), al, delta)
    return ReducedEquation(eq, "erdelyi-kober", z, f, ansatz, kappa, delta, shift, lhs, G)


def check_reduction_identity(red, s=None):
    """
    D_t^alpha [t^kappa X^s t^(-delta s)] = t^(kappa - alpha) (P z^s) at z = X t^-delta,
    with D_t^alpha from rl_derivative and symbolic s. True if it holds.
    """
    if red.kind == "ode-t":
        return True
    s = s if s is not None else sp.Symbol("s")
    eq, t = red.eq, red.eq.t
    X = sp.Symbol("X", positive=True)
    u = X**s * t**(red.kappa - red.delta * s)
    left = rl_derivative(u, t, red.alpha)
    right = t**(red.kappa - red.alpha) * red.multiplier(s) * X**s * t**(-red.delta * s)
    return _is_zero(left - right)


# ----------------------------------------------------------------------
# solutions of the reduced equation
# ----------------------------------------------------------------------
def _z_powers(expr, z):
    """{exponent of z: coefficient} for a sum of terms c z^e."""
    out = {}
    for term in sp.Add.make_args(_tidy(expr, [z])):
        if term == 0:
            continue
        c, rest = term.as_independent(z, as_Add=False)
        e = _t_exponent(rest, z)
        if e is None:
            raise NotImplementedError(f"not a power of {z}: {term}")
        out[e] = out.get(e, 0) + c
    return out


def check_solution(eq, u_expr):
    """D_t^alpha u - F[u] == 0 exactly, D_t^alpha by rl_derivative (or
    caputo_derivative), u a sum of terms (function of x) * t^p."""
    return _is_zero(_residual(eq, u_expr))


def _residual(eq, u_expr):
    (x,), t = eq.space, eq.t
    if getattr(eq, "derivative", "RL") == "caputo":
        Du = caputo_derivative(u_expr, t, eq.alpha)
    else:
        Du = rl_derivative(u_expr, t, eq.alpha)
    sub = {}
    for s in _jet_symbols(eq.jet, eq.rhs):
        k = eq.jet.info(s)[1][0]
        sub[s] = sp.diff(u_expr, x, k)
    return sp.expand(Du - eq.rhs.subs(sub))


def power_solutions(red, check=True):
    """
    Solutions f = C z^s (C != 0) of the reduced equation: the left side gives
    multiplier(s) C z^(s + lhs_shift), the right side a sum of powers of z;
    s is found by equating two exponents, then C from the coefficients.
    Each u is checked in the original equation. Returns a list of (f, u).
    """
    z = red.z
    s, C = sp.Symbol("s"), sp.Symbol("C")
    left = {sp.expand(s + red.lhs_shift()): red.multiplier(s) * C}
    right = _z_powers(red.rhs_on(C * z**s), z)
    terms = list(left.items()) + [(e, -c) for e, c in right.items()]
    exps = [e for e, _ in terms]
    cands = set()
    # the left side vanishes where 1/Gamma has its first zero (the kernel)
    if red.caputo and red.kind != "ode-x":
        cands.add(sp.simplify(sp.solve(red.t_power(s), s)[0]))       # t^0
    elif red.kind == "erdelyi-kober":
        cands.add(sp.simplify(red.tau_ek / red.delta))
    elif red.kind == "ode-t":
        cands.add(sp.simplify(red.alpha - 1))
    for i in range(len(exps)):
        for j in range(i + 1, len(exps)):
            sol = sp.solve(sp.Eq(exps[i], exps[j]), s)
            cands.update(sp.simplify(v) for v in sol)
    out = []
    for sv in cands:
        groups = {}
        for e, cf in terms:
            ee = sp.simplify(e.subs(s, sv))
            groups[ee] = groups.get(ee, 0) + cf.subs(s, sv)
        eqs = [sp.expand(g) for g in groups.values()]
        eqs = [g for g in eqs if not _is_zero(g)]
        # hide the Gamma values from solve, which would rewrite them
        gam = {g: sp.Dummy() for e in eqs for g in e.atoms(sp.gamma)}
        back = {v: k for k, v in gam.items()}
        sols = sp.solve([e.subs(gam) for e in eqs], C, dict=True) if eqs else [{C: C}]
        for Cv in sols:
            Cv = sp.powsimp(sp.factor_terms(sp.sympify(Cv[C]).subs(back)))
            if Cv == 0:
                continue
            fexpr = Cv * z**sv
            uexpr = red.solution(fexpr)
            tp = [_t_exponent(term.as_independent(red.eq.t, as_Add=False)[1], red.eq.t)
                  for term in sp.Add.make_args(uexpr)]
            if any(e is not None and (e + 1).is_positive is False for e in tp):
                continue                    # not integrable at t = 0
            if red.caputo and any(e is not None and (e.is_negative or
                                  (e.is_positive is not True and e != 0)) for e in tp):
                continue                    # Caputo derivative not defined
            if check and not check_solution(red.eq, uexpr):
                raise RuntimeError(f"{uexpr} failed the check")
            if (fexpr, uexpr) not in out:
                out.append((fexpr, uexpr))
    return out


def _linear_shift(red):
    """For a linear rhs with G[z^s] = P(s) z^(s+d): (P, d) with s symbolic."""
    z, s = red.z, sp.Symbol("s")
    fz = red.f(z)
    lin = red.rhs
    test = sp.expand(lin.subs(fz, 2 * fz).doit() - 2 * lin)
    if not _is_zero(test) or red.rhs.subs(fz, 0).doit() != 0:
        raise NotImplementedError("series_solution needs a linear homogeneous reduced equation")
    powers = _z_powers(red.rhs_on(z**s), z)
    if len(powers) != 1:
        raise NotImplementedError(f"the right side shifts z^s by several powers: {list(powers)}")
    (e, P), = powers.items()
    return sp.factor(P), sp.expand(e - s - red.lhs_shift())


def series_solution(red, s0=None, terms=6, n=0):
    """
    The series f = sum_k c_k z^(s_k), s_k = s0 + k d, c_0 = 1, for a linear
    reduced equation with G[z^s] = P(s) z^(s+d), d < 0 ('erdelyi-kober' only).

    c_(k+1) = P(s_k) c_k / multiplier(s_(k+1)), started at a zero of the
    multiplier: 1 + kappa - alpha - delta s0 = -n (the first term of u is a
    multiple of t^(alpha - 1 - n), in the kernel of D_t^alpha). s0 is
    computed from n unless given. Returns (f, u, finite): finite is True if
    the series stopped (P(s_k) = 0) and is then an exact solution;
    otherwise the truncation leaves exactly the term -t^(kappa-alpha) P(s_N) c_N z^(s_N + d),
    which is checked.
    """
    if red.kind != "erdelyi-kober":
        raise NotImplementedError("series_solution is for the Erdelyi-Kober case")
    P, d = _linear_shift(red)
    if not (d.is_number and d < 0):
        raise NotImplementedError(f"the shift d = {d} must be a negative number")
    if red.delta.is_positive is not True:
        raise NotImplementedError("delta must be positive (t-powers must increase along the series)")
    if (red.alpha - n).is_positive is False:
        raise ValueError(f"n = {n}: the first term t^(alpha-1-n) is not integrable at t = 0")
    s = sp.Symbol("s")
    al, kappa, delta = red.alpha, red.kappa, red.delta
    if red.caputo:
        # start with t^0: the Caputo derivative of a constant in t vanishes
        if s0 is None:
            s0 = sp.simplify(kappa / delta)
        if sp.simplify(red.t_power(s0)) != 0:
            raise ValueError(f"s0 = {s0}: Caputo series start at a term constant in t")
    else:
        if s0 is None:
            s0 = sp.simplify((1 + kappa - al + n) / delta)
        pole = sp.simplify(red.tau_ek - delta * s0)
        if not (pole.is_integer and pole <= 0):
            raise ValueError(f"s0 = {s0} is not a zero of the multiplier")
    z = red.z
    sk, c = s0, sp.Integer(1)
    f = c * z**sk
    finite = False
    for _ in range(terms - 1):
        p = sp.simplify(P.subs(s, sk))
        if p == 0:
            finite = True
            break
        snext = sp.expand(sk + d)
        m = red.multiplier(snext)
        if _is_zero(sp.gammasimp(m)):
            raise RuntimeError(f"the multiplier vanishes at s = {snext}: the series breaks down")
        c = sp.powsimp(sp.expand(p * c / m))
        sk = snext
        f += c * z**sk
    else:
        finite = _is_zero(P.subs(s, sk))
    u = red.solution(f)
    if finite:
        if not check_solution(red.eq, u):
            raise RuntimeError("the terminating series failed the check")
    else:
        t, x = red.eq.t, red.eq.space[0]
        tail = -t**(kappa - al) * P.subs(s, sk) * c * z**(sk + d)
        tail = _tidy(tail.subs(z, (x + red.shift) * t**(-delta)))
        if not _is_zero(_residual(red.eq, u) - tail):
            raise RuntimeError("the truncated series does not leave only its last term")
    return f, u, finite


# ----------------------------------------------------------------------
# Wright-function solutions (Chapter 22)
# ----------------------------------------------------------------------
class WrightW(sp.Function):
    """The Wright function W_{rho,beta}(y) = sum_n y^n/(n! Gamma(rho n + beta)), rho > -1."""
    nargs = 3

    def _sympystr(self, printer):
        y, rho, beta = (printer._print(a) for a in self.args)
        return f"W_({rho}, {beta})({y})"

    def _latex(self, printer):
        y, rho, beta = (printer._print(a) for a in self.args)
        return r"W_{%s,\,%s}\left(%s\right)" % (rho, beta, y)

    def series(self, terms):
        y, rho, beta = self.args
        return sum(y**n / (sp.factorial(n) * sp.gamma(rho * n + beta)) for n in range(terms))


def wright_numeric(y, rho, beta, dps=60):
    """W_{rho,beta}(y) by its power series, summed with `dps` digits (the
    terms grow before they cancel), returned at the current precision."""
    import mpmath as mp
    with mp.workdps(dps):
        y, rho, beta = mp.mpf(y), mp.mpf(rho), mp.mpf(beta)
        total, n, term_max = mp.mpf(0), 0, mp.mpf(0)
        while True:
            g = rho * n + beta
            term = 0 if (g <= 0 and g == int(g)) else y**n / (mp.factorial(n) * mp.gamma(g))
            total += term
            term_max = max(term_max, abs(term))
            # stop past the largest term (terms at poles of Gamma are 0: skip them)
            if term != 0 and n > 20 and abs(term) < mp.mpf(10)**(-dps + 5) * max(1, term_max):
                break
            n += 1
    return +total


def _diffusion_constant(red):
    """c if the reduced right side is c f'' (c free of z), else None."""
    z, fz = red.z, red.f(red.z)
    c = sp.simplify(red.rhs / sp.Derivative(fz, (z, 2)))
    return None if c.has(z) or c.has(red.f) else c


def wright_solutions(red, growing=False):
    """
    For D_t^alpha u = c u_xx reduced by x d_x + (2t/alpha) d_t + gamma u d_u
    (delta = alpha/2): the two solutions

        u = t^kappa W_{-alpha/2, 1+kappa}(-+ x t^(-alpha/2) / sqrt(c))

    of the reduced equation P f = c f''. The Wright series satisfies the
    reduced equation term by term (checked here on the first terms); that
    the sum is a genuine solution is checked numerically by
    `check_wright_numeric`. Returns a list of u: by default only the
    solution with W(-x t^(-alpha/2)/sqrt(c)), which decays as t -> 0 for x > 0
    (so every integral converges); growing=True adds the formal one with
    W(+...).
    """
    if red.kind != "erdelyi-kober" or sp.simplify(red.delta - red.alpha / 2) != 0:
        raise NotImplementedError("needs the reduction of u_t^alpha = c u_xx with delta = alpha/2")
    c = _diffusion_constant(red)
    if c is None:
        raise NotImplementedError("the reduced equation must be P f = c f''")
    z, al, kappa = red.z, red.alpha, red.kappa
    rho, beta = -al / 2, 1 + kappa
    out = []
    for sign in ((-1, 1) if growing else (-1,)):
        y = sign * z / sp.sqrt(c)
        # term-by-term check of P f = c f'' on the series
        N = 8
        series = sum((y**n / (sp.factorial(n) * sp.gamma(rho * n + beta))) for n in range(N))
        lhs = sum(ek_multiplier(n, red.tau_ek, al, red.delta) * (sign / sp.sqrt(c))**n * z**n
                  / (sp.factorial(n) * sp.gamma(rho * n + beta)) for n in range(N))
        rhs = c * sp.diff(series, z, 2)
        resid = _z_powers(sp.expand(lhs - rhs), z)
        if any(not _is_zero(v) for e, v in resid.items() if e.is_number and e < N - 2):
            raise RuntimeError("the Wright series does not satisfy the reduced equation")
        x, t = red.eq.space[0], red.eq.t
        zt = (x + red.shift) * t**(-red.delta)
        out.append(t**kappa * WrightW(sign * zt / sp.sqrt(c), rho, beta))
    return out


def check_wright_numeric(eq, u_expr, x0, t0, alpha_value, dps=40, z_cut=30):
    """
    D_t^alpha u - F[u] at (x0, t0) with the Riemann-Liouville (or Caputo)
    derivative computed from its integral definition by quadrature, u
    containing WrightW. Returns |residual| (should be ~ 0). 0 < alpha < 1.
    """
    import mpmath as mp
    mp.mp.dps = dps
    (x,), t = eq.space, eq.t
    al = mp.mpf(sp.N(alpha_value, dps))
    expr = sp.sympify(u_expr).subs(eq.alpha, alpha_value)

    # u as an mpmath function: WrightW -> wright_numeric
    W = sp.Function("Wn")
    e = expr.replace(WrightW, lambda y, r, b: W(y, r, b))
    Wn = lambda y, r, b: wright_numeric(y, r, b, dps + 60)
    U = sp.lambdify((x, t), e, modules=[{"Wn": Wn}, "mpmath"])

    # u(x0, s) is negligible for s below s_min (x0 s^(-alpha/2) > z_cut)
    s_min = (mp.mpf(x0) / z_cut)**(2 / al)

    def I(tv):
        f = lambda s_: (tv - s_)**(-al) * U(mp.mpf(x0), s_)
        return mp.quad(f, [s_min, tv / 2, tv]) / mp.gamma(1 - al)

    D = mp.diff(I, t0)          # Caputo: the same, as u(x0, 0) = 0 for x0 > 0
    from .noether import _jet_symbols
    jets = _jet_symbols(eq.jet, eq.rhs)
    vals = []
    for sym in jets:
        k = eq.jet.info(sym)[1][0]
        vals.append(mp.diff(lambda xv: U(xv, t0), x0, k) if k else U(x0, t0))
    Ffun = sp.lambdify([x, t] + jets, eq.rhs.subs(eq.alpha, alpha_value), modules="mpmath")
    F = Ffun(mp.mpf(x0), mp.mpf(t0), *vals)
    return abs(D - F)
