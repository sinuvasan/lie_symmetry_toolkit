"""
Chapter 24: group classification of time-fractional equations

    D_t^alpha u = F(x, u, u_x, u_xx; K)     with an arbitrary element K,

e.g. the nonlinear anomalous diffusion equation D_t^alpha u = (K(u) u_x)_x.
The method is that of Chapter 6, applied to the determining equations of
Chapter 19 (xi = xi(x), tau = tau(t), eta = a(x, t) u + b(x, t), tau(0) = 0,
the series conditions, and D_t^alpha b = B):

  * kernel: K, K', K'', ... replaced by independent symbols and split;
  * classifying equations: the solver keeps K and never divides by K', ...;
    what it cannot solve is the classifying system;
  * a family with a parameter (K = u**sigma, exp(sigma u), ...): the solver
    records every expression in sigma it divides by; each root (which may
    depend on alpha) is a candidate special case and is computed again.

Every generator in every case is checked with FractionalEquation.is_symmetry.
"""
import sympy as sp

from .classification import extension
from .fractional import FractionalEquation
from .solve_determining import _System


def nonlinear_diffusion(K, space, t, u, alpha, derivative="RL"):
    """FractionalEquation for D_t^alpha u = (K u_x)_x, K an expression in u."""
    (x,) = space
    eq = FractionalEquation(space, t, u, alpha, derivative)
    J = eq.jet
    return eq.set_rhs(sp.expand(sp.diff(K, u) * J.d(u, x)**2 + K * J.d(u, x, x)))


def kernel(eq, K, verbose=False):
    """Generators admitted for every K (K an applied function such as K(u))."""
    basis, _ = eq.symmetries(verbose=verbose, split_u=False, kernel_of=K)
    return basis


def classifying_equations(eq, K, verbose=False):
    """
    (solution, remaining): the determining equations solved as far as
    possible with K arbitrary; `remaining` are the classifying equations.
    """
    eqs, unknowns, _ = eq.determining_equations(split_u=False)
    variables = eq.space + [eq.t, eq.u]
    system = _System(eqs, unknowns, variables, [K]).run(verbose=verbose)
    sol = {f: system.solution[f] for f in unknowns}
    rem = list(system.eqs)
    tau = unknowns[len(eq.space)]
    tau0 = sp.expand(sol[tau].subs(eq.t, 0))          # tau(0) = 0
    if tau0 != 0:
        fix = sp.solve(tau0, list(tau0.free_symbols - {eq.t}), dict=True)
        if fix:
            sol = {f: sp.expand(v.subs(fix[0])) for f, v in sol.items()}
            rem = [sp.expand(e.subs(fix[0])) for e in rem]
    return sol, [e for e in rem if e != 0]


def classify_parameter(build, parameter, verbose=False):
    """
    Group classification of a one-parameter family: build(value) returns the
    FractionalEquation. Returns {value: (basis, infinite)}, the key
    `parameter` standing for the generic case. Special values are the roots
    of the divisors recorded by the solver (they may depend on alpha).
    """
    eq = build(parameter)
    try:
        basis, infinite = eq.symmetries(verbose=verbose, parameters=[parameter], split_u=False)
    except RuntimeError:
        # e.g. exp(sigma u): split in u-monomials as well (no special values
        # from u-dependence are then detected)
        eq = build(parameter)
        basis, infinite = eq.symmetries(verbose=verbose, parameters=[parameter])
    cases = {parameter: (basis, infinite)}
    special = []
    for d in eq.divisors:
        for root in sp.solve(d, parameter):
            bad = {eq.u, eq.t} | set(eq.space)
            if root.free_symbols & bad or root in special:
                continue
            special.append(sp.simplify(root))
    for value in special:
        e = build(value)
        try:
            cases[value] = e.symmetries(verbose=verbose, split_u=False)
        except (RuntimeError, ValueError):
            cases[value] = e.symmetries(verbose=verbose)
    return cases


def classification_table(cases, parameter):
    """
    Rows (value, dimension, infinite?, extra generators) with the extra
    generators those not in the span of the generic basis.
    """
    generic, _ = cases[parameter]
    rows = [(parameter, len(generic), False, [])]
    for value, (basis, infinite) in cases.items():
        if value == parameter:
            continue
        gen = [tuple(sp.sympify(c).subs(parameter, value) for c in g) for g in generic]
        gen = [g for g in gen if not any(c.has(sp.zoo, sp.nan, sp.oo) for c in g)]
        # alpha and other symbols are constants here: fix them at generic
        # values for the rank test, then report the generators themselves
        syms = sorted(set().union(*(sp.sympify(c).free_symbols for g in basis + gen for c in g))
                      - set(_coordinates(basis + gen)), key=str)
        fixed = {s: sp.Rational(3 + 2 * i, 11 + 3 * i) for i, s in enumerate(syms)}
        num = [tuple(sp.sympify(c).subs(fixed) for c in g) for g in basis]
        numgen = [tuple(sp.sympify(c).subs(fixed) for c in g) for g in gen]
        extra = extension(num, numgen)
        rows.append((value, len(basis), infinite is not None,
                     [basis[num.index(g)] for g in extra]))
    return rows


def _coordinates(gens):
    names = {"x", "y", "z", "t", "u", "v"}
    return [s for g in gens for c in g for s in sp.sympify(c).free_symbols if s.name in names]
