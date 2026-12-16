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
the adjoint equation). For phi depending on t Lukashchuk's C^t has an extra
double-integral term J(W, D_t phi); that case is not implemented.

C^t is returned with an unevaluated `FracD(W, alpha - 1)`. `check_on_solution`
evaluates everything on an explicit solution (sums of powers of t) and
checks D_t C^t + Div_x C^x = 0 exactly.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .conservation_laws import _substitute_v
from .fractional import _is_zero, rl_derivative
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


def _spatial_jet(eq, extra):
    J = Jet(list(eq.space), [eq.u, extra])
    for s in eq.rhs.free_symbols:
        inf = eq.jet.info(s)
        if inf is not None:
            J.sym(0, inf[1])
    return J


def adjoint_equation(eq):
    """
    F*[u, v] = cD_{T-}^alpha v - E_u(v G) for eq: D_t^alpha u = G. Returns
    (Fstar, v, cDv) where cDv is a placeholder symbol for cD_{T-}^alpha v.
    """
    v = sp.Symbol("v")
    cDv = sp.Symbol("cD_T^alpha(v)")
    J2 = _spatial_jet(eq, v)
    return sp.expand(cDv - euler_operator(J2, v * eq.rhs, 0)), v, cDv


def adjoint_substitutions(eq):
    """
    phi(x) (independent of u and t) with E_u(phi G) = 0 identically, so
    that v = phi solves the adjoint equation. Returns (basis, infinite)
    like conservation_laws.multipliers.
    """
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
    if phi.has(t) or phi.has(eq.u):
        raise NotImplementedError("phi must depend on x only")
    if not eq.is_symmetry(generator):
        raise ValueError(f"{generator} is not a symmetry")
    if eq.rhs is None:
        raise ValueError("set_rhs first")
    # the adjoint condition
    v = sp.Symbol("v")
    J2 = _spatial_jet(eq, v)
    if not _is_zero(_substitute_v(J2, euler_operator(J2, v * eq.rhs, 0), phi)):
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
    Ct = phi * FracD(W, eq.alpha - 1)
    return {"Ct": Ct, "Cx": Cx, "W": W, "phi": phi, "generator": tuple(generator)}


def conservation_laws(eq):
    """
    All conserved vectors from the symmetry basis of eq and the basis of
    adjoint substitutions phi(x). Laws with C = 0 are dropped.
    """
    basis, _ = eq.symmetries()
    phis, _ = adjoint_substitutions(eq)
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

    if not _is_zero(rl_derivative(sol, t, eq.alpha) - on_sol(eq.rhs)):
        raise ValueError("the given u does not solve the equation")
    Ct = law["Ct"].replace(FracD, lambda f, o: rl_derivative(on_sol(f), t, o))
    total = sp.diff(Ct, t) + sum(sp.diff(on_sol(c), xv) for c, xv in zip(law["Cx"], X))
    return _is_zero(sp.expand(total))
