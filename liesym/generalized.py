"""
Module 13: contact and generalized (higher-order, Lie-Baecklund) symmetries.

See Chapter 13 of the companion book (lie_symmetry_book/).

Evolutionary form
-----------------
Every point symmetry  X = xi^i d_{x^i} + phi^a d_{u^a}  has the same action
on solutions as its *evolutionary representative*  Q^a d_{u^a}  with
characteristic  Q^a = phi^a - xi^i u^a_i  (Olver 1986, Ch. 5). A *generalized
symmetry* is a vector field  Q^a[u] d_{u^a}  whose characteristic may depend
on derivatives of any order. The symmetry condition is the linearised
equation
        l_Delta[Q] = sum_{b,K} (d Delta / d u^b_K) D_K Q^b = 0   on solutions.
For  Delta = u^a_{J0} - R  this reads  D_{J0} Q^a = sum (dR/du^b_K) D_K Q^b.

Taking Q to depend on x and the parametric derivatives up to some order, the
condition splits in the remaining parametric derivatives into a linear
overdetermined system for Q -- solved with the Module 4 solver -- or, for a
polynomial ansatz, plain linear algebra.

Kinds
-----
 * point:   Q = phi - xi^i u_i (reduced on solutions) with xi, phi functions
            of (x, u);
 * contact: one dependent variable, Q depends on x, u and first derivatives
            only (every contact transformation has such a characteristic,
            the "generating function"), but is not of point form;
 * generalized: Q involves higher derivatives.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .conservation_laws import _split, parametric_derivatives
from .noether import _jet_symbols, total_derivative_J
from .solve_determining import solve_determining_equations


def _orders(jet, Q):
    return [sum(jet.info(s)[1]) for s in _jet_symbols(jet, Q)]


def order(system, Q):
    """Highest derivative order occurring in the characteristic(s)."""
    Q = Q if isinstance(Q, (tuple, list)) else (Q,)
    return max([0] + [o for q in Q for o in _orders(system.jet, sp.sympify(q))])


def linearisation(system, Q):
    """
    The linearised equations l_Delta[Q] for Delta_b = lead_b - R_b,
    reduced on solutions (a list, one entry per equation).
    """
    jet = system.jet
    Q = [sp.sympify(q) for q in (Q if isinstance(Q, (tuple, list)) else (Q,))]
    out = []
    cache = {}

    def DQ(b, K):
        if (b, K) not in cache:
            cache[(b, K)] = total_derivative_J(jet, Q[b], K)
        return cache[(b, K)]

    for (a, J0), R in system.equations.items():
        expr = DQ(a, J0)
        for s in _jet_symbols(jet, R):
            b, K = jet.info(s)
            expr -= sp.diff(R, s) * DQ(b, K)
        out.append(sp.expand(system.reduce(sp.expand(expr))))
    return out


def is_generalized_symmetry(system, Q):
    """Does l_Delta[Q] vanish on solutions?"""
    return all(sp.simplify(e) == 0 for e in linearisation(system, Q))


def determining_equations(system, variables):
    """
    Determining equations for characteristics Q^a(variables). Returns
    (equations, unknowns).
    """
    jet = system.jet
    q = len(jet.U)
    names = ["Q"] if q == 1 else [f"Q{a + 1}" for a in range(q)]
    Qs = [sp.Function(nm)(*variables) for nm in names]
    eqs = []
    for e in linearisation(system, Qs):
        eqs.extend(_split(jet, e, set(variables)))
    out = []
    for e in eqs:
        e = sp.expand(e)
        if e != 0 and e not in out and -e not in out:
            out.append(e)
    return out, Qs


def _normalise(m):
    lead = next(x for x in m if x != 0)
    scale = sp.factor_terms(sp.expand(lead)).as_coeff_Mul()[0]
    return tuple(sp.expand(x / scale) for x in m)


def generalized_symmetries(system, order=2, variables=None):
    """
    Characteristics Q depending on x and the parametric derivatives of order
    <= `order` (or on the given `variables`).

    Returns (basis, infinite) like conservation_laws.multipliers: basis is a
    list of tuples (Q^1, ..., Q^q), infinite None or a dict with
    'characteristic', 'functions', 'constraints'.
    """
    jet = system.jet
    if variables is None:
        variables = list(jet.X) + parametric_derivatives(system, order)
    eqs, Qs = determining_equations(system, variables)
    solution, constants, remaining = solve_determining_equations(eqs, Qs, list(variables))
    if any(solution.get(Q, Q).has(Q.func) for Q in Qs):
        raise RuntimeError("the solver could not solve the determining equations; "
                           "try polynomial_symmetries for a polynomial ansatz")
    funcs = set().union(*(v.atoms(AppliedUndef) for v in solution.values()))
    leftover = set().union(*(e.atoms(AppliedUndef) for e in remaining)) if remaining else set()
    if leftover - funcs:
        raise RuntimeError("could not solve the determining equations; left over:\n  "
                           + "\n  ".join(f"{e} = 0" for e in remaining))
    basis = []
    for c in constants:
        m = tuple(sp.simplify(sp.diff(solution[Q], c)) for Q in Qs)
        if all(x == 0 for x in m):
            continue
        basis.append(_normalise(m))
    basis.sort(key=lambda m: (_order_key(system, m), sum(sp.count_ops(x) for x in m), str(m)))
    infinite = None
    if funcs:
        zero = {c: 0 for c in constants}
        infinite = {"characteristic": tuple(sp.simplify(solution[Q].subs(zero)) for Q in Qs),
                    "functions": sorted(funcs, key=str),
                    "constraints": [sp.simplify(e) for e in remaining]}
    return basis, infinite


def _order_key(system, m):
    return order(system, m)


def polynomial_symmetries(system, variables, degree):
    """
    Characteristics that are polynomials of total degree <= `degree` in the
    given variables. Plain linear algebra; each result is checked.
    """
    jet = system.jet
    monos = sorted(sp.itermonomials(variables, degree), key=sp.default_sort_key)
    q = len(jet.U)
    coeffs = [sp.symbols(f"k{a}_0:{len(monos)}") for a in range(q)]
    Qs = [sum(c * m for c, m in zip(ca, monos)) for ca in coeffs]
    eqs = []
    for e in linearisation(system, Qs):
        e = sp.expand(sp.numer(sp.together(e)))
        syms = sorted(set(_jet_symbols(jet, e)) | set(jet.X), key=str)
        if e != 0:
            eqs.extend(sp.Poly(e, *syms).coeffs())
    unknowns = [c for ca in coeffs for c in ca]
    (general,) = sp.linsolve(eqs, unknowns) if eqs else sp.FiniteSet(tuple(unknowns))
    free = sorted(set().union(*[sp.sympify(g).free_symbols for g in general]) & set(unknowns),
                  key=str)
    sub = dict(zip(unknowns, general))
    out = []
    for f in free:
        pick = {h: (1 if h == f else 0) for h in free}
        m = tuple(sp.expand(Q.subs(sub).subs(pick)) for Q in Qs)
        if any(x != 0 for x in m):
            assert is_generalized_symmetry(system, m)
            out.append(_normalise(m))
    out.sort(key=lambda m: (order(system, m), sum(sp.count_ops(x) for x in m), str(m)))
    return out


def characteristic(system, generator):
    """Q^a = phi^a - xi^i u^a_i of a point generator, reduced on solutions."""
    jet = system.jet
    p = len(jet.X)
    xis, phis = generator[:p], generator[p:]
    return tuple(sp.expand(system.reduce(sp.sympify(phi) - sum(
        sp.sympify(xi) * jet.sym(a, jet.add(jet.zero(), i)) for i, xi in enumerate(xis))))
        for a, phi in enumerate(phis))


def point_form(system, Q):
    """
    If Q is the (reduced) characteristic of a point symmetry, return the
    generator (xi^1..xi^p, phi^1..phi^q) with xi, phi functions of (x, u);
    otherwise None.
    """
    jet = system.jet
    Q = [sp.sympify(c) for c in (Q if isinstance(Q, (tuple, list)) else (Q,))]
    base = list(jet.X) + list(jet.U)
    xis = [sp.Function(f"xi{i}")(*base) for i in range(len(jet.X))]
    phis = [sp.Function(f"phi{a}")(*base) for a in range(len(jet.U))]
    C = characteristic(system, tuple(xis) + tuple(phis))
    eqs = []
    for q, c in zip(Q, C):
        eqs.extend(_split(jet, sp.expand(q - c), set(base)))
    if not eqs:
        return tuple(xis) + tuple(phis)
    unknowns = xis + phis
    sol = sp.solve(eqs, unknowns, dict=True)
    if not sol:
        return None
    sol = sol[0]
    gen = tuple(sp.simplify(sol.get(f, f)) for f in unknowns)
    if any(g.has(AppliedUndef) for g in gen):
        # undetermined components (e.g. xi^t when it does not appear): take 0
        gen = tuple(g.subs({f: 0 for f in unknowns}) for g in gen)
    if any(sp.simplify(q - c) != 0 for q, c in zip(Q, characteristic(system, gen))):
        return None
    return gen


def kind(system, Q):
    """'point', 'contact' or 'generalized'."""
    if point_form(system, Q) is not None:
        return "point"
    if len(system.jet.U) == 1 and order(system, Q) <= 1:
        return "contact"
    return "generalized"
