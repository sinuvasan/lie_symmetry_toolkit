"""
Module 15 (part 2): approximate symmetries (Baikov, Gazizov & Ibragimov),
to first or higher order in eps (Chapter 17).

See Chapter 15 of the companion book (lie_symmetry_book/).

For a perturbed evolution equation  u_t = K0 + eps K1  an *approximate
symmetry* (to first order) is a generator  X = X0 + eps X1  with

        pr X (u_t - K0 - eps K1) = O(eps^2)  on solutions (to O(eps^2)).

Order eps^0: X0 is an exact symmetry of the unperturbed equation u_t = K0.
Order eps^1: pr X1(Delta0) + H = 0 on Delta0 = 0, where H, the
"auxiliary function", comes from X0 and K1. It is linear in X1 and in the
constants of X0, so the whole problem is a linear determining system:
the constants of X0 = sum c_k Y_k are unknowns too, and only some
combinations of the Y_k survive ("stable" symmetries extend). Here this is
solved with the Module 4 solver, the c_k entered as unknown functions with
zero gradient.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .pde import PDESystem
from .solve_determining import solve_determining_equations


def _check(system):
    jet = system.jet
    if len(system.equations) != 1:
        raise ValueError("one equation, solved for its leading derivative")
    return jet


def approximate_determining_equations(system, K1, eps, exact_basis, order=1):
    """
    Approximate determining equations, to O(eps^(order+1)), for
    X0 + eps X1 + ... + eps^order X_order with X0 = sum_k c_k Y_k
    (Y_k = exact_basis) and X1, ..., X_order unknown functions of (x, u).
    The system is linear in all unknowns. Returns (equations, unknowns, cs,
    corrections) -- corrections is a list of lists of unknown functions;
    the c_k are functions of (x, u) here, with equations c_k' = 0 added.
    """
    jet = _check(system)
    ((a, J0), K0), = system.equations.items()
    args = list(jet.X) + list(jet.U)
    n = len(exact_basis)
    cs = [sp.Function(f"c{k + 1}")(*args) for k in range(n)]
    ks = sp.symbols(f"k1:{n + 1}")      # the c_k as plain constants while prolonging
    corr = [[sp.Function(f"xi{i + 1}_{m}")(*args) for i in range(len(jet.X))] +
            [sp.Function(f"phi{b + 1}_{m}")(*args) for b in range(len(jet.U))]
            for m in range(1, order + 1)]
    p = len(jet.X)
    X0 = [sum(c * sp.sympify(Y[s]) for c, Y in zip(ks, exact_basis)) for s in range(len(args))]
    X = [X0[s] + sum(eps**(m + 1) * corr[m][s] for m in range(order))
         for s in range(len(args))]

    pert = PDESystem(jet.X, jet.U)
    pert.jet = jet
    pert.equations = {(a, J0): sp.expand(K0 + eps * K1)}
    Delta = jet.sym(a, J0) - K0 - eps * K1
    xis, phis = X[:p], X[p:]
    expr = sum(xi * sp.diff(Delta, v) for xi, v in zip(xis, jet.X))
    cache = {}
    for s in Delta.free_symbols:
        inf = jet.info(s)
        if inf is None:
            continue
        b, J = inf
        expr += pert.prolonged_coefficient(xis, phis, b, J, cache) * sp.diff(Delta, s)
    expr = pert.reduce(sp.expand(expr))
    expr = sp.expand(expr)
    levels = [sp.expand(expr.coeff(eps, m)) for m in range(order + 1)]
    eqs = []
    for e in levels:
        jets = sorted((s for s in e.free_symbols if jet.info(s) is not None and s not in jet.U),
                      key=str)
        e = sp.expand(sp.numer(sp.together(e)))
        if e == 0:
            continue
        eqs.extend(sp.Poly(e, *jets).coeffs() if jets else [e])
    eqs = [e.subs(dict(zip(ks, cs))) for e in eqs]      # constants -> unknowns
    eqs += [sp.diff(c, v) for c in cs for v in args]
    out = []
    for e in eqs:
        e = sp.expand(e)
        if e != 0 and e not in out and -e not in out:
            out.append(e)
    return out, cs + [f for c in corr for f in c], cs, corr


def approximate_symmetries(system, K1, eps, exact_basis, order=1):
    """
    First-order approximate symmetries of u_t = K0 + eps K1 (system holds
    u_t = K0, with exact point symmetries `exact_basis`).

    Returns a list of dicts {'X0', 'X1', 'corrections'}: the generator is
    X0 + eps X1 + eps^2 X2 + ... (corrections = [X1, X2, ...], to the given
    order), with X0 a combination of the exact symmetries. Basis elements whose X1
    is zero are exact symmetries of the perturbed equation to this order
    with no correction; X1 is determined up to adding eps * (a symmetry of
    the unperturbed equation), which is dropped.
    """
    eqs, unknowns, cs, corr = approximate_determining_equations(system, K1, eps, exact_basis,
                                                                order)
    jet = system.jet
    args = list(jet.X) + list(jet.U)
    sol, consts, remaining = solve_determining_equations(eqs, unknowns, args)
    funcs = set().union(*(v.atoms(AppliedUndef) for v in sol.values())) - set(unknowns)
    left = set().union(*(e.atoms(AppliedUndef) for e in remaining)) if remaining else set()
    # equations left only on free functions of X1 (e.g. eps * superposition
    # symmetries of a linear K0) are harmless: those functions are set to 0
    if any(sol.get(f, f).has(f.func) for f in unknowns) or (left - funcs):
        raise RuntimeError("could not solve the approximate determining equations:\n  "
                           + "\n  ".join(f"{e} = 0" for e in remaining))
    out = []
    zero_f = {f: 0 for f in funcs}
    for k in consts:
        c_vals = [sp.diff(sol[c], k) for c in cs]
        if all(v == 0 for v in c_vals):
            continue       # only shifts X1 by an exact symmetry
        X0 = tuple(sp.expand(sum(v * sp.sympify(Y[s]) for v, Y in zip(c_vals, exact_basis)))
                   for s in range(len(args)))
        Xs = [tuple(sp.expand(sp.diff(sol[f], k).subs(zero_f)) for f in fs) for fs in corr]
        out.append({"X0": X0, "X1": Xs[0], "corrections": Xs})
    return out


def is_approximate_symmetry(system, K1, eps, generator, order=1):
    """pr X (Delta_eps) = O(eps^(order+1)) on solutions of the perturbed equation?"""
    jet = system.jet
    ((a, J0), K0), = system.equations.items()
    pert = PDESystem(jet.X, jet.U)
    pert.jet = jet
    pert.equations = {(a, J0): sp.expand(K0 + eps * K1)}
    p = len(jet.X)
    gen = [sp.sympify(g) for g in generator]
    Delta = jet.sym(a, J0) - K0 - eps * K1
    expr = sum(xi * sp.diff(Delta, v) for xi, v in zip(gen[:p], jet.X))
    cache = {}
    for s in Delta.free_symbols:
        inf = jet.info(s)
        if inf is None:
            continue
        b, J = inf
        expr += pert.prolonged_coefficient(gen[:p], gen[p:], b, J, cache) * sp.diff(Delta, s)
    expr = sp.expand(pert.reduce(sp.expand(expr)))
    series = sp.expand(sp.series(expr, eps, 0, order + 1).removeO())
    return sp.simplify(series) == 0
