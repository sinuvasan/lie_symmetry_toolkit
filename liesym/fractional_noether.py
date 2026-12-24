"""
Chapter 21: Noether's theorem for fractional Lagrangians.

Setting (Agrawal 2002; Frederico & Torres 2007): the action

    J[q] = int_0^T L(t, q(t), D^alpha q(t)) dt ,    0 < alpha < 1,

with D^alpha = 0D_t^alpha the *left* Riemann-Liouville derivative and
q = (q_1..q_n). Fractional integration by parts moves D^alpha onto the
variation as the *right* Riemann-Liouville derivative tD_T^alpha, so the
fractional Euler-Lagrange equations are

    dL/dq_i + tD_T^alpha( dL/d(D^alpha q_i) ) = 0 .

Noether (Frederico & Torres 2007, transformations of q only): if

    q -> q + eps xi(t, q)  leaves J invariant, i.e.
    sum_i [ dL/dq_i xi_i + dL/d(D^alpha q_i) D^alpha xi_i ] = 0 ,

then along every extremal

    sum_i [ dL/d(D^alpha q_i) D^alpha xi_i - xi_i tD_T^alpha( dL/d(D^alpha q_i) ) ] = 0 ,

a "fractional conservation law": for alpha = 1 (D^alpha -> d/dt,
tD_T^alpha -> -d/dt) the left side is d/dt( sum p_i xi_i ). The proof is one
line: substitute the Euler-Lagrange equations into the invariance condition.

Symmetries are sought as  xi = A q + b(t)  with A a constant matrix: then
D^alpha xi = A D^alpha q + D^alpha b is again a combination of the
variables, which is what makes the invariance condition *local*. (For xi
nonlinear in q, or A depending on t, D^alpha xi is an infinite series.) The
condition splits into a linear system for A, b and beta = D^alpha b; at the
end D^alpha b = beta is imposed, using that the kernel of D^alpha on
(0, T) is spanned by t^(alpha - 1).

Time scaling and gauge terms (`noether_symmetries_extended`)
------------------------------------------------------------
The lower limit t = 0 must stay fixed, so the only admissible time
transformations are tau(t) with tau(0) = 0; with A constant the series
conditions of Chapter 19 leave tau = mu t (the scaling). By the
prolongation of Chapter 19, D^alpha q_i changes by
eta^alpha_i = D^alpha b_i + sum_j A_ij D^alpha q_j - alpha mu D^alpha q_i. The
action is invariant up to a gauge term F(t) (L does not contain q', so a
gauge term cannot depend on q) if

    mu t L_t + sum_i L_{q_i} xi_i + sum_i p_i eta^alpha_i + mu L = F'(t).

With the characteristic Q_i = xi_i - mu t q_i' this gives, on extremals,

    sum_i [ p_i D^alpha Q_i - Q_i tD_T^alpha p_i ] + D_t(mu t L - F) = 0,

where D^alpha Q_i = eta^alpha_i - mu t D_t(D^alpha q_i). At alpha = 1 it is
d/dt[ p.xi - mu t (p.q' - L) - F ]: the classical Noether first integral
with an energy term. A time translation (tau = 1) moves the lower limit
and is not admissible, which is why the fractional oscillator has no
energy law.

Not covered: alpha >= 1, Caputo derivatives, xi nonlinear in q.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .fractional import _is_zero, rl_derivative
from .pde import Jet
from .solve_determining import solve_determining_equations


def _antiderivative(f, t):
    """An antiderivative of f, term by term for powers of t (generic exponent)."""
    from .fractional import _t_exponent
    out = sp.Integer(0)
    for term in sp.Add.make_args(sp.expand(f)):
        if term == 0:
            continue
        c, rest = term.as_independent(t, as_Add=False)
        k = _t_exponent(rest, t)
        if k is not None and sp.simplify(k + 1) != 0:
            out += c * t**(k + 1) / (k + 1)
        else:
            out += sp.integrate(term, t)
    return out


class RightD(sp.Function):
    """Unevaluated right Riemann-Liouville derivative tD_T^alpha(expr)."""
    nargs = 1

    def _sympystr(self, printer):
        return "D_T^alpha[%s]" % printer._print(self.args[0])

    def _latex(self, printer):
        return r"{}_tD_T^{\alpha}\left(%s\right)" % printer._print(self.args[0])


class FractionalLagrangian:
    """
    L(t, q, D^alpha q). Build L with `self.D(q)`, the symbol for D^alpha q:

        F = FractionalLagrangian(t, [q], alpha)
        F.set_lagrangian(F.D(q)**2 / 2 - q**2 / 2)
    """

    def __init__(self, t, qs, alpha):
        self.t = t
        self.qs = list(qs)
        self.alpha = sp.sympify(alpha)
        if self.alpha.is_number and not (0 < self.alpha < 1):
            raise ValueError("0 < alpha < 1 is required")
        self.Dq = [sp.Symbol(f"D{q}") for q in self.qs]
        self.L = None

    def D(self, q):
        return self.Dq[self.qs.index(q)]

    def set_lagrangian(self, L):
        self.L = sp.sympify(L)
        return self

    def momenta(self):
        """p_i = dL/d(D^alpha q_i)."""
        return [sp.diff(self.L, d) for d in self.Dq]

    def euler_lagrange(self):
        """dL/dq_i + tD_T^alpha(p_i), with the right derivative unevaluated."""
        return [sp.diff(self.L, q) + RightD(p) for q, p in zip(self.qs, self.momenta())]

    # ------------------------------------------------------------------
    def _split(self, expr):
        """Coefficients of expr grouped by monomials in q and D^alpha q."""
        vars_ = self.qs + self.Dq
        expr = sp.expand(sp.numer(sp.together(sp.expand(expr))))
        groups = {}
        for term in sp.Add.make_args(expr):
            c, m = sp.powsimp(term).as_independent(*vars_, as_Add=False)
            groups[m] = groups.get(m, 0) + c
        return [sp.expand(c) for c in groups.values() if sp.expand(c) != 0]

    def invariance_condition(self, xi, Dxi=None):
        """
        sum dL/dq_i xi_i + p_i D^alpha xi_i. xi_i must be linear in q with
        constant coefficients plus b_i(t); D^alpha b_i is computed by
        `rl_derivative` unless Dxi (the list of D^alpha xi_i) is given.
        """
        xi = [sp.sympify(c) for c in xi]
        if Dxi is None:
            Dxi = [self._D_of(c) for c in xi]
        return sp.expand(sum(sp.diff(self.L, q) * c + p * d
                             for q, c, p, d in zip(self.qs, xi, self.momenta(), Dxi)))

    def _D_of(self, xi_i):
        """D^alpha of A q + b(t), A constant."""
        t = self.t
        lin = sp.Integer(0)
        rest = sp.expand(xi_i)
        for q, d in zip(self.qs, self.Dq):
            a = sp.diff(xi_i, q)
            if a.has(t) or any(a.has(s) for s in self.qs):
                raise NotImplementedError("xi must be A q + b(t) with A constant")
            lin += a * d
            rest = sp.expand(rest - a * q)
        return lin + (rl_derivative(rest, t, self.alpha) if rest != 0 else 0)

    def is_symmetry(self, xi):
        """The Frederico-Torres invariance condition, identically."""
        return _is_zero(self.invariance_condition(xi))

    # ------------------------------------------------------------------
    def noether_symmetries(self, verbose=False):
        """
        Variational symmetries xi = A q + b(t). Returns (basis, constraints):
        basis a list of tuples (xi_1..xi_n), each checked; constraints lists
        conditions D^alpha b_i = beta_i that could not be resolved.
        """
        n, t, al = len(self.qs), self.t, self.alpha
        A = [[sp.Function(f"A{i}{j}")(t) for j in range(n)] for i in range(n)]
        b = [sp.Function(f"b{i}")(t) for i in range(n)]
        beta = [sp.Function(f"beta{i}")(t) for i in range(n)]
        xi = [sum(A[i][j] * self.qs[j] for j in range(n)) + b[i] for i in range(n)]
        Dxi = [sum(A[i][j] * self.Dq[j] for j in range(n)) + beta[i] for i in range(n)]
        eqs = self._split(self.invariance_condition(xi, Dxi))
        eqs += [sp.diff(A[i][j], t) for i in range(n) for j in range(n)]
        unknowns = [a for row in A for a in row] + b + beta
        sol, constants, remaining = solve_determining_equations(eqs, unknowns, [t],
                                                                verbose=verbose)
        sol = {f: sol.get(f, f) for f in unknowns}
        # impose D^alpha b_i = beta_i
        constraints = []
        extra = {}
        k = 0
        for i in range(n):
            bi, Bi = sol[b[i]], sol[beta[i]]
            if Bi == 0 and bi.has(AppliedUndef):
                # b_i free with D^alpha b_i = 0: b_i in the kernel, c t^(alpha-1)
                for f in bi.atoms(AppliedUndef):
                    c = sp.Symbol(f"k{k}")
                    k += 1
                    extra[f] = c * t**(al - 1)
                    constants.append(c)
            elif not bi.has(AppliedUndef) and not Bi.has(AppliedUndef):
                diff = sp.expand((rl_derivative(bi, t, al) if bi != 0 else 0) - Bi)
                if not _is_zero(diff):
                    # D^alpha b_i = beta_i must hold for each constant separately
                    fix = sp.solve(self._split_t(diff), [c for c in constants if diff.has(c)],
                                   dict=True)
                    if not fix:
                        raise RuntimeError(f"D^alpha b{i} = beta{i} cannot hold")
                    sol = {f: sp.expand(v.subs(fix[0])) for f, v in sol.items()}
            else:
                constraints.append((bi, Bi))
        sol = {f: sp.expand(v.subs(extra)) for f, v in sol.items()}
        constants = [c for c in constants if any(sol[f].has(c) for f in unknowns)]
        xi_sol = [sp.expand(sum(sol[A[i][j]] * self.qs[j] for j in range(n)) + sol[b[i]])
                  for i in range(n)]
        basis = []
        for c in constants:
            pick = {h: (1 if h == c else 0) for h in constants}
            g = tuple(sp.simplify(x.subs(pick)) for x in xi_sol)
            if all(x == 0 for x in g):
                continue
            if any(x.has(AppliedUndef) for x in g):
                continue
            if not self.is_symmetry(g):
                raise RuntimeError(f"{g} failed the invariance check")
            basis.append(g)
        return basis, constraints

    def _split_t(self, expr):
        """Coefficients of expr as a combination of distinct powers of t."""
        groups = {}
        for term in sp.Add.make_args(sp.expand(expr)):
            c, m = term.as_independent(self.t, as_Add=False)
            groups[m] = groups.get(m, 0) + c
        return [c for c in groups.values() if c != 0]

    # ------------------------------------------------------------------
    def conservation_law(self, xi):
        """
        The fractional conservation law sum p_i D^alpha xi_i - xi_i tD_T^alpha(p_i)
        (= 0 on extremals). Checked: law + xi . EL vanishes identically.
        """
        xi = [sp.sympify(c) for c in xi]
        if not self.is_symmetry(xi):
            raise ValueError(f"{xi} is not a variational symmetry")
        p = self.momenta()
        law = sp.expand(sum(pi * self._D_of(c) - c * RightD(pi) for pi, c in zip(p, xi)))
        EL = self.euler_lagrange()
        check = law + sum(c * e for c, e in zip(xi, EL))
        if not _is_zero(check - self.invariance_condition(xi)):
            raise RuntimeError("Noether identity check failed")
        return law

    def classical_limit(self, expr):
        """
        alpha -> 1: D^alpha q_i -> q_i', tD_T^alpha(f) -> -D_t f, alpha -> 1, on
        the jet of q(t). Returns (expression, jet).
        """
        jet = Jet([self.t], self.qs)
        sub = {d: jet.d(q, self.t) for q, d in zip(self.qs, self.Dq)}
        e = sp.sympify(expr).subs(self.alpha, 1)
        e = e.replace(RightD, lambda f: -jet.total_derivative(sp.sympify(f).subs(sub), 0))
        return sp.expand(e.subs(sub)), jet

    def classical_check(self, xi):
        """
        At alpha = 1 the law must be D_t(sum p_i xi_i), the classical Noether
        first integral (with t^(alpha-1) -> 1). Returns that first integral.
        """
        law, jet = self.classical_limit(self.conservation_law(xi))
        sub = {d: jet.d(q, self.t) for q, d in zip(self.qs, self.Dq)}
        P = sp.expand(sum(p * sp.sympify(c) for p, c in zip(self.momenta(), xi))
                      .subs(self.alpha, 1).subs(sub))
        if not _is_zero(law - jet.total_derivative(P, 0)):
            raise RuntimeError("the alpha = 1 limit is not d/dt of p.xi")
        return P

    # ------------------------------------------------------------------
    # time scaling and gauge terms
    # ------------------------------------------------------------------
    def _dots(self):
        qd = [sp.Symbol(f"{q}_t") for q in self.qs]          # q_i'
        Dqt = [sp.Symbol(f"D{q}_t") for q in self.qs]        # D_t(D^alpha q_i)
        return qd, Dqt

    def extended_condition(self, mu, xi, Dxi, F=0):
        """mu t L_t + L_q.xi + p.(Dxi - alpha mu Dq) + mu L - F'(t), Dxi the list
        of D^alpha b_i + sum_j A_ij D^alpha q_j."""
        t, al = self.t, self.alpha
        p = self.momenta()
        out = mu * t * sp.diff(self.L, t) + mu * self.L - sp.diff(F, t)
        for q, d, c, dc, pi in zip(self.qs, self.Dq, xi, Dxi, p):
            out += sp.diff(self.L, q) * c + pi * (dc - al * mu * d)
        return sp.expand(out)

    def noether_symmetries_extended(self, verbose=False):
        """
        Variational symmetries with tau = mu t, xi = A q + b(t) and a gauge
        term F(t). Returns a list of dicts {'tau', 'xi', 'F'}, each checked
        with `is_symmetry_extended`.
        """
        n, t, al = len(self.qs), self.t, self.alpha
        A = [[sp.Function(f"A{i}{j}")(t) for j in range(n)] for i in range(n)]
        b = [sp.Function(f"b{i}")(t) for i in range(n)]
        beta = [sp.Function(f"beta{i}")(t) for i in range(n)]
        mu = sp.Function("mu")(t)
        f = sp.Function("f")(t)                              # F'(t)
        xi = [sum(A[i][j] * self.qs[j] for j in range(n)) + b[i] for i in range(n)]
        Dxi = [sum(A[i][j] * self.Dq[j] for j in range(n)) + beta[i] for i in range(n)]
        cond = self.extended_condition(mu, xi, Dxi) - f
        eqs = self._split(cond)
        eqs += [sp.diff(A[i][j], t) for i in range(n) for j in range(n)] + [sp.diff(mu, t)]
        unknowns = [a for row in A for a in row] + b + beta + [mu, f]
        sol, constants, remaining = solve_determining_equations(eqs, unknowns, [t],
                                                                verbose=verbose)
        sol = {g: sol.get(g, g) for g in unknowns}
        extra, k = {}, 0
        for i in range(n):
            bi, Bi = sol[b[i]], sol[beta[i]]
            if Bi == 0 and bi.has(AppliedUndef):
                for g in bi.atoms(AppliedUndef):
                    c = sp.Symbol(f"k{k}")
                    k += 1
                    extra[g] = c * t**(al - 1)
                    constants.append(c)
            elif not bi.has(AppliedUndef) and not Bi.has(AppliedUndef):
                diff = sp.expand((rl_derivative(bi, t, al) if bi != 0 else 0) - Bi)
                if not _is_zero(diff):
                    fix = sp.solve(self._split_t(diff), [c for c in constants if diff.has(c)],
                                   dict=True)
                    if not fix:
                        raise RuntimeError(f"D^alpha b{i} = beta{i} cannot hold")
                    sol = {g: sp.expand(v.subs(fix[0])) for g, v in sol.items()}
        sol = {g: sp.expand(v.subs(extra)) for g, v in sol.items()}
        if any(sol[g].has(AppliedUndef) for g in unknowns if g not in beta):
            raise RuntimeError("unresolved arbitrary functions in the symmetries")
        constants = [c for c in constants if any(sol[g].has(c) for g in unknowns)]
        out = []
        for c in constants:
            pick = {h: (1 if h == c else 0) for h in constants}
            tau = sp.simplify(sol[mu].subs(pick)) * t
            xs = tuple(sp.simplify(sum(sol[A[i][j]] * self.qs[j] for j in range(n))
                                   .subs(pick) + sol[b[i]].subs(pick)) for i in range(n))
            F = _antiderivative(sp.expand(sol[f].subs(pick)), t)
            if tau == 0 and all(x == 0 for x in xs):
                continue
            g = {"tau": tau, "xi": xs, "F": sp.simplify(F)}
            if not self.is_symmetry_extended(g):
                raise RuntimeError(f"{g} failed the invariance check")
            out.append(g)
        return out

    def _parts(self, g):
        """mu, xi, D^alpha-parts (Dxi) of a symmetry dict."""
        t = self.t
        tau = sp.sympify(g["tau"])
        mu = sp.simplify(tau / t) if tau != 0 else sp.Integer(0)
        if mu.has(t):
            raise NotImplementedError("tau must be mu*t")
        xi = [sp.sympify(c) for c in g["xi"]]
        return mu, xi, [self._D_of(c) for c in xi], sp.sympify(g.get("F", 0))

    def is_symmetry_extended(self, g):
        mu, xi, Dxi, F = self._parts(g)
        return _is_zero(self.extended_condition(mu, xi, Dxi, F))

    def conservation_law_extended(self, g):
        """
        sum p_i D^alpha Q_i - Q_i tD_T^alpha p_i + D_t(mu t L - F), with
        Q_i = xi_i - mu t q_i' and D^alpha Q_i = eta^alpha_i - mu t D_t(D^alpha q_i);
        q_i' and D_t(D^alpha q_i) are the symbols q_t and Dq_t. Checked:
        law + Q.EL equals the invariance condition identically.
        """
        if not self.is_symmetry_extended(g):
            raise ValueError(f"{g} is not a variational symmetry")
        t, al = self.t, self.alpha
        mu, xi, Dxi, F = self._parts(g)
        qd, Dqt = self._dots()
        p = self.momenta()
        Q = [c - mu * t * v for c, v in zip(xi, qd)]
        DQ = [dc - al * mu * d - mu * t * w for dc, d, w in zip(Dxi, self.Dq, Dqt)]
        DtL = sp.diff(self.L, t) + sum(sp.diff(self.L, q) * v + pi * w
                                       for q, v, pi, w in zip(self.qs, qd, p, Dqt))
        law = sum(pi * dq - qi * RightD(pi) for pi, dq, qi in zip(p, DQ, Q))
        law = sp.expand(law + mu * self.L + mu * t * DtL - sp.diff(F, t))
        check = law + sum(qi * e for qi, e in zip(Q, self.euler_lagrange()))
        if not _is_zero(check - self.extended_condition(mu, xi, Dxi, F)):
            raise RuntimeError("Noether identity check failed")
        return law

    def classical_check_extended(self, g):
        """
        At alpha = 1 the law must be D_t[p.xi - mu t (p.q' - L) - F]; returns
        that classical first integral.
        """
        law = self.conservation_law_extended(g)
        jet = Jet([self.t], self.qs)
        qd, Dqt = self._dots()
        sub = {d: jet.d(q, self.t) for q, d in zip(self.qs, self.Dq)}
        sub.update({v: jet.d(q, self.t) for q, v in zip(self.qs, qd)})
        sub.update({w: jet.d(q, self.t, self.t) for q, w in zip(self.qs, Dqt)})
        e = law.subs(self.alpha, 1)
        e = e.replace(RightD, lambda h: -jet.total_derivative(sp.sympify(h).subs(sub), 0))
        e = sp.expand(e.subs(sub))
        mu, xi, _, F = self._parts(g)
        p = self.momenta()
        P = sum(pi * c for pi, c in zip(p, xi)) \
            - mu * self.t * (sum(pi * d for pi, d in zip(p, self.Dq)) - self.L) - F
        P = sp.expand(sp.sympify(P).subs(self.alpha, 1).subs(sub))
        if not _is_zero(e - jet.total_derivative(P, 0)):
            raise RuntimeError("the alpha = 1 limit is not d/dt of the classical integral")
        return P
