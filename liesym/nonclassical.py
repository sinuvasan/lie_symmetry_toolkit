"""
Module 14: nonclassical (conditional) symmetries -- the method of Bluman and
Cole (1969).

See Chapter 14 of the companion book (lie_symmetry_book/).

For an evolution equation  Delta = u_t - K(x, t, u, u_x, ..., u_n) = 0  and
a generator  X = xi d_x + tau d_t + phi d_u  with tau != 0 (normalised to
tau = 1), the solutions invariant under X satisfy the *invariant surface
condition*
        Q = phi - xi u_x - u_t = 0 .
X is a *nonclassical symmetry* if  pr X(Delta) = 0  on the joint solution set
of Delta = 0 and Q = 0 -- rather than on Delta = 0 alone, as for a classical
(Lie point) symmetry. Every classical symmetry with tau != 0, divided by tau,
is nonclassical; the others are new.

Because Q contains xi and phi, the determining equations are *nonlinear* in
(xi, phi). Here they are computed in general and solved for a polynomial
ansatz with constant coefficients (a nonlinear algebraic system). Reductions
use the invariant surface condition, a first-order quasilinear PDE.

The case tau = 0 (xi = 1) is a "no-go" case: its determining equation is
equivalent to the original equation (one more dependent variable), so no
general solution can be expected; it is not treated here.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .noether import _jet_symbols
from .pde import PDESystem


def _evolution(system):
    jet = system.jet
    if len(jet.X) != 2 or len(jet.U) != 1 or len(system.equations) != 1:
        raise ValueError("nonclassical symmetries are implemented for one "
                         "evolution equation u_t = K in u(x, t)")
    x, t = jet.X
    u = jet.U[0]
    ((a, J), K), = system.equations.items()
    if J != (0, 1):
        raise ValueError("write the equation as u_t = K(x, t, u, u_x, ...)")
    n = max([0] + [jet.info(s)[1][0] for s in _jet_symbols(jet, K)])
    if n < 2 or any(jet.info(s)[1][1] for s in _jet_symbols(jet, K)):
        raise ValueError("K must contain x-derivatives only, of order >= 2")
    return x, t, u, K, n


def _augmented(system, xi, phi):
    """The joint system Delta = 0, Q = 0 solved for u_t and u_{x^n}."""
    x, t, u, K, n = _evolution(system)
    jet = system.jet
    un = jet.sym(0, (n, 0))
    ut_value = phi - xi * jet.d(u, x)
    sol = sp.solve(sp.Eq(ut_value, K), un)
    if len(sol) != 1:
        raise ValueError(f"cannot solve the equation for {un}")
    S = PDESystem([x, t], [u])
    S.jet = jet                       # share the jet symbols
    S.equations = {(0, (0, 1)): sp.expand(ut_value), (0, (n, 0)): sp.expand(sol[0])}
    return S


def nonclassical_condition(system, xi=None, phi=None):
    """
    pr X(Delta) with X = xi d_x + d_t + phi d_u, reduced on Delta = 0 and
    Q = 0 (numerator only). It is a function of x, t, u, u_x, ..., u_{n-1}.
    """
    x, t, u, K, n = _evolution(system)
    if xi is None:
        xi = sp.Function("xi")(x, t, u)
    if phi is None:
        phi = sp.Function("phi")(x, t, u)
    jet = system.jet
    Delta = jet.d(u, t) - K
    xis, phis = [sp.sympify(xi), sp.Integer(1)], [sp.sympify(phi)]
    cache = {}
    expr = xis[0] * sp.diff(Delta, x) + sp.diff(Delta, t)
    for s in Delta.free_symbols:
        inf = jet.info(s)
        if inf is None:
            continue
        b, J = inf
        expr += system.prolonged_coefficient(xis, phis, b, J, cache) * sp.diff(Delta, s)
    aug = _augmented(system, xis[0], phis[0])
    expr = aug.reduce(sp.expand(expr))
    return sp.expand(sp.numer(sp.together(sp.expand(expr))))


def nonclassical_determining_equations(system, xi=None, phi=None):
    """
    The nonclassical determining equations: the coefficients of the reduced
    condition as a polynomial in u_x, ..., u_{n-1}. With the default unknown
    functions xi(x, t, u), phi(x, t, u) they are nonlinear PDEs.
    """
    jet = system.jet
    expr = nonclassical_condition(system, xi, phi)
    jets = sorted((s for s in _jet_symbols(jet, expr) if s not in jet.U), key=str)
    coeffs = sp.Poly(expr, *jets).coeffs() if jets else [expr]
    out = []
    for c in coeffs:
        c = sp.expand(c)
        if c != 0 and c not in out and -c not in out:
            out.append(c)
    return out


def polynomial_ansatz(var, degree, name):
    """sum_k name_k var**k with fresh coefficient symbols; returns (expr, coefficients)."""
    cs = sp.symbols(f"{name}0:{degree + 1}")
    return sum(c * var**k for k, c in enumerate(cs)), list(cs)


def nonclassical_symmetries(system, xi, phi, unknowns, parameters=()):
    """
    Solve the nonclassical determining equations for an ansatz
    (xi, phi) whose undetermined constants are `unknowns`.

    The equations are split in x, t, u and the free derivatives and solved
    as a polynomial system. Returns a list of dicts with 'xi', 'phi',
    'classical' (True if (xi, 1, phi) is a Lie point symmetry) and 'free'
    (constants left arbitrary). `parameters` are constants of the equation
    (e.g. a in the Nagumo equation); solutions valid only for special
    parameter values are returned with those values in 'conditions'.
    """
    x, t, u, K, n = _evolution(system)
    jet = system.jet
    expr = nonclassical_condition(system, xi, phi)
    gens = sorted(set(_jet_symbols(jet, expr)) | {x, t, u}, key=str)
    eqs = [c for c in sp.Poly(expr, *gens).coeffs() if c != 0]
    sols = sp.solve(eqs, list(unknowns) + list(parameters), dict=True)
    out = []
    for s in sols:
        cond = {p: s[p] for p in parameters if p in s}
        X = sp.factor(sp.sympify(xi).subs(s))
        P = sp.factor(sp.sympify(phi).subs(s))
        free = sorted((X.free_symbols | P.free_symbols) & set(unknowns), key=str)
        check = sp.expand(nonclassical_condition(_subs_system(system, cond), X, P))
        if check != 0:
            raise RuntimeError(f"solution {X}, {P} does not satisfy the condition")
        classical = _subs_system(system, cond).is_symmetry((X, 1, P))
        out.append({"xi": X, "phi": P, "classical": classical, "free": free,
                    "conditions": cond})
    return out


def _subs_system(system, values):
    if not values:
        return system
    S = PDESystem(system.jet.X, system.jet.U)
    S.jet = system.jet
    S.equations = {k: sp.sympify(v).subs(values) for k, v in system.equations.items()}
    return S


def invariant_surface_condition(system, xi, phi):
    """The expression u_t + xi u_x - phi (= 0 for invariant solutions)."""
    x, t, u, K, n = _evolution(system)
    jet = system.jet
    return jet.d(u, t) + xi * jet.d(u, x) - phi


def is_invariant_solution(system, solution, xi, phi):
    """Does u = solution(x, t) solve both the equation and Q = 0?"""
    x, t, u, K, n = _evolution(system)
    jet = system.jet
    values = {}
    for s in _jet_symbols(jet, K) + [jet.d(u, x), jet.d(u, t)]:
        _, (i, j) = jet.info(s)
        values[s] = sp.diff(solution, x, i, t, j) if (i or j) else solution
    values[u] = solution
    eq = values[jet.d(u, t)] - K.subs(values, simultaneous=True)
    Q = (jet.d(u, t) + sp.sympify(xi) * jet.d(u, x) - sp.sympify(phi)).subs(values, simultaneous=True)
    return _is_zero(eq) and _is_zero(Q)


def _is_zero(e):
    """Exact zero test; cheap for sums of exponentials over a common denominator."""
    n = sp.numer(sp.together(sp.expand(e)))
    n = sp.expand(sp.powsimp(sp.expand(n), combine="exp"))
    return n == 0 or sp.simplify(n) == 0


# ----------------------------------------------------------------------
# general coefficients (no constant-coefficient ansatz)
# ----------------------------------------------------------------------
def _unknown_atoms(expr, unknowns):
    """Unknown functions and their derivatives occurring in expr."""
    names = {f.func for f in unknowns}
    out = set()
    for d in expr.atoms(sp.Derivative):
        if getattr(d.expr, "func", None) in names:
            out.add(d)
    for f in expr.atoms(AppliedUndef):
        if f.func in names:
            out.add(f)
    return out


def _is_linear(expr, unknowns):
    atoms = list(_unknown_atoms(expr, unknowns))
    if not atoms:
        return True
    dummies = sp.symbols(f"_z0:{len(atoms)}")
    e = sp.expand(expr.subs(dict(zip(atoms, dummies)), simultaneous=True))
    try:
        return sp.Poly(e, *dummies).total_degree() <= 1
    except sp.PolynomialError:
        return False


def _u_degree_from(eqs, F, u):
    """If some equation is just d^m F / du^m (times a constant), F has u-degree < m."""
    for e in eqs:
        atoms = e.atoms(sp.Derivative)
        if len(atoms) == 1:
            (d,) = atoms
            vc = dict(d.variable_count)
            if d.expr == F and set(vc) == {u} and sp.simplify(e / d).is_number:
                return vc[u] - 1
    return None


def _integrate_in_u(eqs, F, u, others, names):
    """
    Find an equation  c * d^m F/du^m + R = 0  with c a number and R free of F;
    return F = -int^m R/c du^m + sum_{k<m} b_k(others) u^k and the new b_k.
    """
    for e in eqs:
        for d in e.atoms(sp.Derivative):
            vc = dict(d.variable_count)
            if d.expr != F or set(vc) != {u}:
                continue
            c = sp.diff(e, d)
            R = sp.expand(e - c * d)
            if not c.is_number or R.has(F):
                continue
            m = vc[u]
            val = -R / c
            for _ in range(m):
                val = sp.integrate(sp.expand(val), u)
            bs = [sp.Function(f"{names}{k}")(*others) for k in range(m)]
            return sp.expand(val + sum(b * u**k for k, b in enumerate(bs))), bs
    return None


def _branch_solve(eqs, unknowns, variables, depth=0, max_depth=12):
    """
    Solve a polynomial system of PDEs by branching on algebraic equations,
    finishing with the linear solver. Returns a list of
    (substitutions, remaining equations, still-unknown functions).
    """
    from .solve_determining import solve_determining_equations

    eqs = [sp.expand(e.doit()) for e in eqs]
    eqs = [e for e in eqs if e != 0]
    if any(not _unknown_atoms(e, unknowns) for e in eqs):
        # an equation without unknowns: consistent only if it vanishes
        if any(sp.simplify(e) != 0 for e in eqs if not _unknown_atoms(e, unknowns)):
            return []
        eqs = [e for e in eqs if _unknown_atoms(e, unknowns)]
    if not eqs:
        return [({}, [], unknowns)]
    if all(_is_linear(e, unknowns) for e in eqs):
        sol, consts, remaining = solve_determining_equations(eqs, list(unknowns), list(variables))
        return [(sol, remaining, unknowns)]
    if depth >= max_depth:
        return [({}, eqs, unknowns)]
    # pick an algebraic equation in some unknown f (f appears, no derivative
    # of f); prefer a numeric leading coefficient (no case split needed)
    best = None
    for e in eqs:
        for f in unknowns:
            if not e.has(f) or any(d.expr == f for d in e.atoms(sp.Derivative)):
                continue
            try:
                P = sp.Poly(e, f)
            except sp.PolynomialError:
                continue
            key = (not P.LC().is_number, P.degree(), sp.count_ops(e))
            if best is None or key < best[0]:
                best = (key, e, f, P.LC())
    if best is None:
        return [({}, eqs, unknowns)]
    _, e, f, lc = best
    out = []
    if not lc.is_number:
        # case split: leading coefficient zero ...
        out += _branch_solve(eqs + [lc], unknowns, variables, depth + 1, max_depth)
    # ... or non-zero: solve for f
    others = [g for g in unknowns if g != f]
    for factor, _mult in sp.factor_list(e, f)[1]:
        if not factor.has(f):
            continue
        for val in sp.solve(factor, f):
            sub = {f: val}
            rest = [sp.numer(sp.together(sp.expand(q.subs(sub).doit()))) for q in eqs]
            for s2, rem, unk in _branch_solve(rest, others, variables, depth + 1, max_depth):
                full = {g: sp.sympify(v).subs(s2).doit() for g, v in sub.items()}
                full.update(s2)
                out.append((full, rem, unk))
    return out


def nonclassical_symmetries_general(system):
    """
    Nonclassical symmetries with xi, phi general functions of (x, t, u):
    the u-dependence is derived from the determining equations (xi is a
    polynomial in u when some equation is d^m xi/du^m = 0; phi is then
    integrated in u), the coefficients are unknown functions of (x, t), and
    the resulting nonlinear system is solved by branching on algebraic
    equations, finishing with the linear solver.

    Returns a list of dicts with 'xi', 'phi', 'classical' (None if xi, phi
    still contain arbitrary functions), 'functions' and 'remaining'
    (equations the method could not solve; then the branch is incomplete).
    """
    x, t, u, K, n = _evolution(system)
    xi = sp.Function("xi")(x, t, u)
    phi = sp.Function("phi")(x, t, u)
    eqs = nonclassical_determining_equations(system, xi, phi)
    m = _u_degree_from(eqs, xi, u)
    if m is None:
        raise RuntimeError("could not bound the u-degree of xi")
    a = [sp.Function(f"a{k}")(x, t) for k in range(m + 1)]
    xi_p = sum(ak * u**k for k, ak in enumerate(a))
    eqs = [sp.expand(e.subs(xi, xi_p).doit()) for e in eqs]
    found = _integrate_in_u(eqs, phi, u, [x, t], "b")
    if found is None:
        raise RuntimeError("could not determine the u-dependence of phi")
    phi_p, b = found
    eqs = [sp.expand(e.subs(phi, phi_p).doit()) for e in eqs]
    split = []
    for e in eqs:
        if e == 0:
            continue
        split.extend(c for c in sp.Poly(e, u).coeffs() if c != 0)
    results = []
    for sub, remaining, unk in _branch_solve(split, a + b, [x, t]):
        X = sp.simplify(xi_p.subs(sub).doit())
        P = sp.simplify(phi_p.subs(sub).doit())
        funcs = sorted({g for g in (X.atoms(AppliedUndef) | P.atoms(AppliedUndef))}, key=str)
        classical = None
        if not funcs and not remaining:
            if sp.simplify(nonclassical_condition(system, X, P)) != 0:
                raise RuntimeError(f"branch {X}, {P} fails the check")
            classical = system.is_symmetry((X, 1, P))
        results.append({"xi": X, "phi": P, "classical": classical,
                        "functions": funcs, "remaining": [sp.factor(r) for r in remaining]})
    return results
