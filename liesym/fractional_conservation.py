"""
Chapter 20: conservation laws of time-fractional evolution equations

    F = D_t^alpha u - G(x, t, u, u_x, ...) = 0      (Riemann-Liouville, lower limit 0)

from their Lie symmetries, following Lukashchuk (2015), the fractional form of
Ibragimov's method (Chapter 11).

Adjoint equation
----------------
With the formal Lagrangian v F, fractional integration by parts moves
D_t^alpha onto v as the *right-sided Caputo derivative* cD_{T-}^alpha, so

    F*[u, v] = cD_{T-}^alpha v - E_u(v G) .

A substitution v = phi makes F* vanish on solutions. Because cD_{T-}^alpha
is nonlocal in t, phi must not depend on u; here phi = phi(x) is taken
independent of t as well, so cD_{T-}^alpha phi = 0 and the condition is the
*local* equation E_u(phi G) = 0, identically in u. It is linear in phi and
solved by the Module 4 solver.

Conserved vector
----------------
For a symmetry with characteristic W = eta - xi^i u_i - tau u_t and such a
phi, set

    C^t = phi D_t^(alpha-1) W ,     C^x = -K ,

where K is the spatial flux of the (local) Lagrange identity

    phi l_G[W] - W l_G*[phi] = Div_x K .

Since D_t D_t^(alpha-1) = D_t^alpha for the Riemann-Liouville derivative and
phi does not depend on t,

    D_t C^t + Div_x C^x = phi l_F[W] - W F*[phi] ,

which vanishes on solutions (W is a symmetry: l_F[W] = 0 there; phi solves
the adjoint equation).

phi depending on t (Chapter 20, second part)
--------------------------------------------
cD_{T-}^alpha maps (T - t)^(j alpha) to Gamma(j alpha + 1)/Gamma((j-1) alpha + 1)
(T - t)^((j-1) alpha), so phi = sum_{j<=m} phi_j(x) (T - t)^(j alpha) turns the
adjoint condition into equations for the phi_j(x) (`adjoint_substitutions(eq,
levels=m)`). The conserved density then gains the double integral

    J(f, g) = 1/Gamma(1-alpha) int_0^t int_t^T f(s) g(r) (r - s)^(-alpha) dr ds,
    C^t = phi D_t^(alpha-1) W + J(W, D_t phi),

with D_t J(f, g) = f I_{T-}^(1-alpha) g - g I_{0+}^(1-alpha) f, and
cD_{T-}^alpha phi = -I_{T-}^(1-alpha) D_t phi; so again
D_t C^t + Div_x C^x = phi l_F[W] - W F*[phi]. 0 < alpha < 1.

Caputo equations
----------------
For cD_t^alpha u = G and phi(x): C^t = phi D_t^(alpha-1)(W - W|_{t=0}), whose
t-derivative is phi cD_t^alpha W; the spatial part is unchanged, and
D_t C^t + Div_x C^x = phi (cD_t^alpha W - l_G[W]) + W E_u(phi G) = 0 on
solutions. (phi depending on t is not implemented for Caputo.)

C^t is returned with an unevaluated `FracD(W, alpha - 1)`. `check_on_solution`
evaluates everything on an explicit solution (sums of powers of t) and
checks D_t C^t + Div_x C^x = 0 exactly.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .conservation_laws import _substitute_v
from .fractional import _is_zero, caputo_derivative, rl_derivative
from .noether import _jet_symbols, divergence, euler_operator, invert_divergence, total_derivative_J
from .pde import Jet
from .solve_determining import solve_determining_equations


class FracD(sp.Function):
    """Unevaluated D_t^order(expr), Riemann-Liouville with lower limit 0."""
    nargs = 2

    def _latex(self, printer):
        return r"D_t^{%s}\left(%s\right)" % (printer._print(self.args[1]),
                                              printer._print(self.args[0]))

    def _sympystr(self, printer):
        return "D_t^(%s)[%s]" % (printer._print(self.args[1]), printer._print(self.args[0]))


class AtZero(sp.Function):
    """Unevaluated value of expr at t = 0 (W(x, 0) for Caputo laws)."""
    nargs = 1

    def _sympystr(self, printer):
        return "[%s]_(t=0)" % printer._print(self.args[0])

    def _latex(self, printer):
        return r"\left.%s\right|_{t=0}" % printer._print(self.args[0])


class JTerm(sp.Function):
    """Unevaluated J(f, g) = 1/Gamma(1-alpha) int_0^t int_t^T f(s) g(r) (r-s)^-alpha dr ds."""
    nargs = 2

    def _sympystr(self, printer):
        return "J[%s, %s]" % tuple(printer._print(a) for a in self.args)

    def _latex(self, printer):
        return r"J\left(%s,\ %s\right)" % tuple(printer._print(a) for a in self.args)


def right_integral(g, t, T, beta):
    """I_{T-}^beta g for g a sum of c (T - t)^gamma (c free of t):
    Gamma(gamma + 1)/Gamma(gamma + 1 + beta) (T - t)^(gamma + beta)."""
    from .fractional import _t_exponent
    sv = sp.Dummy("s", positive=True)
    g = sp.expand(sp.sympify(g).subs(t, T - sv))
    out = sp.Integer(0)
    for term in sp.Add.make_args(g):
        if term == 0:
            continue
        c, rest = term.as_independent(sv, as_Add=False)
        gam = _t_exponent(rest, sv)
        if gam is None:
            raise NotImplementedError(f"I_(T-) of {term}")
        out += c * sp.gamma(gam + 1) / sp.gamma(gam + 1 + beta) * sv**(gam + beta)
    return sp.expand(out.subs(sv, T - t))


def right_caputo(g, t, T, alpha):
    """cD_{T-}^alpha g = -I_{T-}^(1-alpha) D_t g (0 < alpha < 1)."""
    return sp.expand(-right_integral(sp.diff(g, t), t, T, 1 - alpha))


def J_numeric(f, g, t0, T, alpha, dps=20):
    """J(f, g)(t0) by double quadrature (f, g Python callables), for tests."""
    import mpmath as mp
    mp.mp.dps = dps
    al = mp.mpf(alpha)
    inner = lambda s_: mp.quad(lambda r: g(r) * (r - s_)**(-al), [t0, T])
    return mp.quad(lambda s_: f(s_) * inner(s_), [0, t0]) / mp.gamma(1 - al)


def _spatial_jet(eq, extra):
    J = Jet(list(eq.space), [eq.u, extra])
    for s in eq.rhs.free_symbols:
        inf = eq.jet.info(s)
        if inf is not None:
            J.sym(0, inf[1])
    return J


def _is_caputo(eq):
    return getattr(eq, "derivative", "RL") == "caputo"


def _riemann_liouville_only(eq):
    if _is_caputo(eq):
        raise NotImplementedError("this is implemented for Riemann-Liouville only")


def adjoint_equation(eq):
    """
    F*[u, v] = cD_{T-}^alpha v - E_u(v G) for eq: D_t^alpha u = G. Returns
    (Fstar, v, cDv) where cDv is a placeholder symbol for cD_{T-}^alpha v.
    """
    _riemann_liouville_only(eq)
    v = sp.Symbol("v")
    cDv = sp.Symbol("cD_T^alpha(v)")
    J2 = _spatial_jet(eq, v)
    return sp.expand(cDv - euler_operator(J2, v * eq.rhs, 0)), v, cDv


def adjoint_substitutions(eq, levels=0, T=None):
    """
    phi(x) (independent of u and t) with E_u(phi G) = 0 identically, so
    that v = phi solves the adjoint equation. Returns (basis, infinite)
    like conservation_laws.multipliers.

    levels = m > 0: phi = sum_{j=0}^m phi_j(x) (T - t)^(j alpha), solving
    cD_{T-}^alpha phi = E_u(phi G) identically in u (Riemann-Liouville
    equations, 0 < alpha < 1). The basis then contains only the phi that
    really depend on t.
    """
    if levels:
        return _adjoint_substitutions_t(eq, levels, T or sp.Symbol("T", positive=True))
    v = sp.Symbol("v")
    J2 = _spatial_jet(eq, v)
    X = list(eq.space)
    phi = sp.Function("phi")(*X)
    expr = _substitute_v(J2, euler_operator(J2, v * eq.rhs, 0), phi)
    expr = sp.expand(sp.numer(sp.together(expr)))
    jets = _jet_symbols(eq.jet, expr)
    groups = {}
    for term in sp.Add.make_args(expr):
        term = sp.powsimp(term)
        c, m = term.as_independent(*jets, eq.t, as_Add=False) if jets else (term, 1)
        groups[m] = groups.get(m, 0) + c
    eqs = [sp.expand(c) for c in groups.values() if sp.expand(c) != 0]
    if not eqs:
        return [], {"phi": phi, "functions": [phi], "constraints": []}
    sol, constants, remaining = solve_determining_equations(eqs, [phi], X)
    if sol.get(phi, phi).has(phi.func):
        raise RuntimeError("could not solve the adjoint conditions for phi")
    funcs = sol[phi].atoms(AppliedUndef)
    basis = []
    for c in constants:
        m = sp.simplify(sp.diff(sol[phi], c))
        if m != 0:
            basis.append(sp.simplify(m / sp.factor_terms(m).as_coeff_Mul()[0]))
    basis.sort(key=lambda m: (sp.count_ops(m), str(m)))
    infinite = None
    if funcs:
        infinite = {"phi": sp.simplify(sol[phi].subs({c: 0 for c in constants})),
                    "functions": sorted(funcs, key=str),
                    "constraints": [sp.simplify(e) for e in remaining]}
    return basis, infinite


def _adjoint_substitutions_t(eq, m, T):
    _riemann_liouville_only(eq)
    al, t = eq.alpha, eq.t
    X = list(eq.space)
    S = sp.Dummy("S")                                    # S = (T - t)^alpha
    phis = [sp.Function(f"phi{j}")(*X) for j in range(m + 1)]
    v = sp.Symbol("v")
    J2 = _spatial_jet(eq, v)
    # cD_{T-}^alpha S^j = Gamma(j alpha + 1)/Gamma((j-1) alpha + 1) S^(j-1)
    lhs = sum(sp.gamma(j * al + 1) / sp.gamma((j - 1) * al + 1) * phis[j] * S**(j - 1)
              for j in range(1, m + 1))
    rhs = sum(_substitute_v(J2, euler_operator(J2, v * eq.rhs, 0), phis[j]) * S**j
              for j in range(m + 1))
    expr = sp.expand(sp.numer(sp.together(sp.expand(lhs - rhs))))
    jets = _jet_symbols(eq.jet, expr)
    groups = {}
    for term in sp.Add.make_args(expr):
        c, mono = sp.powsimp(term).as_independent(*jets, S, eq.t, as_Add=False)
        groups[mono] = groups.get(mono, 0) + c
    eqs = [sp.expand(c) for c in groups.values() if sp.expand(c) != 0]
    sol, constants, remaining = solve_determining_equations(eqs, phis, X)
    if any(sol.get(f, f).has(f.func) for f in phis) or remaining:
        raise RuntimeError("could not solve the adjoint conditions for phi")
    phi = sp.expand(sum(sol[phis[j]] * (T - t)**(j * al) for j in range(m + 1)))
    basis = []
    for c in constants:
        g = sp.expand(sp.diff(phi, c))
        if g != 0 and g.has(t):
            basis.append(sp.expand(g / sp.factor_terms(g).as_coeff_Mul()[0]))
    basis.sort(key=lambda g: (sp.count_ops(g), str(g)))
    return basis, None


def _full_jet(eq):
    """Jet in (x..., t) for characteristics containing u_t."""
    return Jet(list(eq.space) + [eq.t], [eq.u])


def characteristic(eq, generator):
    """W = eta - xi^i u_{x^i} - tau u_t (u_t a symbol of the (x, t) jet)."""
    p = len(eq.space)
    Jf = _full_jet(eq)
    zero = (0,) * (p + 1)
    W = sp.sympify(generator[p + 1])
    for i in range(p):
        W -= sp.sympify(generator[i]) * Jf.sym(0, Jf.add(zero, i))
    W -= sp.sympify(generator[p]) * Jf.sym(0, Jf.add(zero, p))
    return sp.expand(W), Jf


def conserved_vector(eq, generator, phi):
    """
    The conserved vector (C^t, C^x) of a symmetry and a substitution phi(x):
    C^t = phi * FracD(W, alpha - 1), C^x = -K from the Lagrange identity
    (checked identically). Returns a dict with 'Ct', 'Cx', 'W', 'phi'.
    """
    phi = sp.sympify(phi)
    X, t = list(eq.space), eq.t
    if phi.has(eq.u):
        raise NotImplementedError("phi must not depend on u")
    if phi.has(t) and _is_caputo(eq):
        raise NotImplementedError("phi depending on t: Riemann-Liouville equations only")
    if not eq.is_symmetry(generator):
        raise ValueError(f"{generator} is not a symmetry")
    if eq.rhs is None:
        raise ValueError("set_rhs first")
    # the adjoint condition
    v = sp.Symbol("v")
    J2 = _spatial_jet(eq, v)
    Eu = _substitute_v(J2, euler_operator(J2, v * eq.rhs, 0), phi)
    T = None
    if phi.has(t):
        Ts = [s_ for s_ in phi.free_symbols if s_.name == "T"]
        if len(Ts) != 1:
            raise ValueError("phi depending on t must be written with a symbol T")
        T = Ts[0]
        Eu = sp.expand(Eu - right_caputo(phi, t, T, eq.alpha))
    if not _is_zero(Eu):
        raise ValueError(f"phi = {phi} does not solve the adjoint equation")
    # Lagrange identity with a generic w in place of W
    w = sp.Symbol("w")
    J3 = _spatial_jet(eq, w)
    G = eq.rhs
    lin = sp.Integer(0)
    for s in _jet_symbols(eq.jet, G):
        a, J = eq.jet.info(s)
        lin += sp.diff(G, s) * J3.sym(1, J)
    adj = _substitute_v(J2, euler_operator(J2, v * G, 0), phi)
    R = sp.expand(phi * lin - w * adj)
    K = invert_divergence(J3, R)
    # w_J -> D_J W in the (x, t) jet
    W, Jf = characteristic(eq, generator)
    subs = {}
    for s in set().union(*(_jet_symbols(J3, k) for k in K)) | {w}:
        a, J = J3.info(s)
        if a == 1:
            subs[s] = total_derivative_J(Jf, W, tuple(J) + (0,))
    Cx = [sp.powsimp(sp.expand(-k.subs(subs, simultaneous=True))) for k in K]
    if _is_caputo(eq):
        Ct = phi * FracD(W - AtZero(W), eq.alpha - 1)
    else:
        Ct = phi * FracD(W, eq.alpha - 1)
        if T is not None:
            Ct = Ct + JTerm(W, sp.diff(phi, t))
    return {"Ct": Ct, "Cx": Cx, "W": W, "phi": phi, "generator": tuple(generator), "T": T}


def conservation_laws(eq, levels=0):
    """
    All conserved vectors from the symmetry basis of eq and the basis of
    adjoint substitutions phi(x) (and, with levels > 0, the phi depending on
    t). Laws with C = 0 are dropped.
    """
    basis, _ = eq.symmetries()
    phis, _ = adjoint_substitutions(eq)
    if levels:
        phis = phis + adjoint_substitutions(eq, levels)[0]
    out = []
    for phi in phis:
        for g in basis:
            law = conserved_vector(eq, g, phi)
            if law["Ct"] == 0 and all(c == 0 for c in law["Cx"]):
                continue
            out.append(law)
    return out


def check_on_solution(eq, law, solution):
    """
    Evaluate a law on an explicit solution u(x, t) (a sum of terms c(x) t^beta)
    and check D_t C^t + Div_x C^x = 0 exactly. Also checks that `solution`
    solves the equation.
    """
    X, t, u = list(eq.space), eq.t, eq.u
    sol = sp.sympify(solution)
    Jf = _full_jet(eq)

    def on_sol(expr):
        subs = {}
        for s in expr.free_symbols:
            inf = Jf.info(s) or eq.jet.info(s)
            if inf is None:
                continue
            a, J = inf
            J = tuple(J) + (0,) * (len(X) + 1 - len(J))
            d = sol
            for i, n in enumerate(J):
                d = sp.diff(d, (X + [t])[i], n)
            subs[s] = d
        return expr.subs(subs, simultaneous=True)

    D = caputo_derivative if _is_caputo(eq) else rl_derivative
    if not _is_zero(D(sol, t, eq.alpha) - on_sol(eq.rhs)):
        raise ValueError("the given u does not solve the equation")
    Ct = law["Ct"].replace(AtZero, lambda f: on_sol(f).subs(t, 0))
    # D_t J(f, g) = f I_{T-}^(1-alpha) g - g I_{0+}^(1-alpha) f
    dJ = sp.Integer(0)
    for j in Ct.atoms(JTerm):
        f, g = on_sol(j.args[0]), j.args[1]
        dJ += f * right_integral(g, t, law["T"], 1 - eq.alpha) \
            - g * rl_derivative(f, t, eq.alpha - 1)
    Ct = Ct.subs({j: 0 for j in Ct.atoms(JTerm)})
    Ct = Ct.replace(FracD, lambda f, o: rl_derivative(on_sol(f), t, o))
    total = sp.diff(Ct, t) + dJ + sum(sp.diff(on_sol(c), xv) for c, xv in zip(law["Cx"], X))
    return _is_zero(sp.expand(total))
