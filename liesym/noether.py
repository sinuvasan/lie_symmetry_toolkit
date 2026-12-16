"""
Core engine, Module 10: Noether's theorem -- variational symmetries and
conservation laws.

See Chapter 10 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

Setting: a Lagrangian L(x, u, u_J) on the jet space of a `Jet` (from
liesym.pde), with independent variables x = (x^1..x^p) and dependent
variables u = (u^1..u^q). For ODEs p = 1.

* Euler operator     E_a(f) = sum_J (-D)_J  df/du^a_J.
  Its zeros are the Euler-Lagrange equations; it annihilates exactly the
  total divergences (used to test whether something is a divergence).
* A point symmetry X = xi^i d/dx^i + phi^a d/du^a is *variational*
  (a divergence symmetry) if
        pr X(L) + L Div(xi) = Div(B)
  for some B = (B^1..B^p).
* Noether's theorem: then, with characteristic Q^a = phi^a - xi^i u^a_i,
        Div P = - Q . E(L),
        P^i = xi^i L - B^i + A^i,
  where A comes from integrating pr v_Q(L) by parts. For Lagrangians of
  order <= 2
        A^i = Q^a ( dL/du^a_i - D_j L^{a,ij} ) + D_j(Q^a) L^{a,ij},
  L^{a,ij} = dL/du^a_ij for i = j and half of it for i != j. So P is
  conserved on solutions: Div P = 0 there.

Every current returned is checked by computing Div P + Q . E(L) == 0
identically on the jet space (not only on solutions).
"""

import itertools
import random

import sympy as sp

from .pde import Jet


# ----------------------------------------------------------------------
# jet-space operators
# ----------------------------------------------------------------------
def _jet_symbols(jet, expr):
    """Jet coordinates (u^a_J, including u^a) occurring in expr."""
    return [s for s in sp.sympify(expr).free_symbols if jet.info(s) is not None]


def total_derivative(jet, expr, i, times=1):
    for _ in range(times):
        expr = jet.total_derivative(expr, i)
    return expr


def total_derivative_J(jet, expr, J):
    for i, n in enumerate(J):
        expr = total_derivative(jet, expr, i, n)
    return expr


def divergence(jet, P):
    """Div P = sum_i D_i P^i."""
    return sp.expand(sum(jet.total_derivative(sp.sympify(Pi), i) for i, Pi in enumerate(P)))


def euler_operator(jet, expr, a=0):
    """E_a(expr) = sum_J (-D)_J d expr / d u^a_J."""
    expr = sp.sympify(expr)
    out = 0
    for s in _jet_symbols(jet, expr):
        b, J = jet.info(s)
        if b != a:
            continue
        term = total_derivative_J(jet, sp.diff(expr, s), J)
        out += (-1) ** sum(J) * term
    return sp.expand(out)


def euler_lagrange(jet, L):
    """The Euler-Lagrange expressions E_a(L), a = 0..q-1."""
    return [euler_operator(jet, L, a) for a in range(len(jet.U))]


def is_divergence(jet, expr):
    """True if expr is a total divergence (all Euler operators vanish)."""
    return all(sp.simplify(euler_operator(jet, expr, a)) == 0 for a in range(len(jet.U)))


def characteristic(jet, generator):
    """Q^a = phi^a - xi^i u^a_i for generator (xi^1..xi^p, phi^1..phi^q)."""
    p = len(jet.X)
    xi, phi = generator[:p], generator[p:]
    return [sp.sympify(phi[a]) - sum(sp.sympify(xi[i]) * jet.sym(a, jet.add(jet.zero(), i))
                                     for i in range(p)) for a in range(len(jet.U))]


def prolong_apply(jet, generator, expr):
    """pr X(expr), using phi^a_J = D_J Q^a + xi^i u^a_{J+i}."""
    p = len(jet.X)
    xi = [sp.sympify(c) for c in generator[:p]]
    Q = characteristic(jet, generator)
    expr = sp.sympify(expr)
    out = sum(xi[i] * sp.diff(expr, jet.X[i]) for i in range(p))
    for s in _jet_symbols(jet, expr):
        a, J = jet.info(s)
        phiJ = total_derivative_J(jet, Q[a], J) + sum(
            xi[i] * jet.sym(a, jet.add(J, i)) for i in range(p))
        out += phiJ * sp.diff(expr, s)
    return sp.expand(out)


def lagrangian_order(jet, L):
    return max([sum(jet.info(s)[1]) for s in _jet_symbols(jet, L)] or [0])


# ----------------------------------------------------------------------
# inverting the divergence
# ----------------------------------------------------------------------
def _integrate_1d(jet, R):
    """B with D_x B = R, one independent variable (R a total derivative)."""
    x = jet.X[0]
    R = sp.expand(R)
    B = 0
    for _ in range(100):
        syms = _jet_symbols(jet, R)
        if not syms:
            return sp.expand(B + sp.integrate(R, x))
        n = max(sum(jet.info(s)[1]) for s in syms)
        if n == 0:
            raise ValueError("not a total derivative (depends on u, not on u_x)")
        for a in range(len(jet.U)):
            top = jet.sym(a, (n,))
            if not R.has(top):
                continue
            c = sp.diff(R, top)
            if c.has(top):
                raise ValueError("not a total derivative (nonlinear in top derivative)")
            below = jet.sym(a, (n - 1,)) if n > 1 else jet.U[a]
            g = _generic(sp.integrate(c, below))
            B += g
            R = sp.expand(R - jet.total_derivative(g, 0))
    raise ValueError("could not integrate the total derivative")


def _generic(expr):
    """
    Replace a Piecewise from integration with its generic (last) branch,
    e.g. int u^k du -> u^(k+1)/(k+1): symbolic parameters are taken generic.
    """
    return expr.replace(lambda e: isinstance(e, sp.Piecewise), lambda e: e.args[-1][0])


def _homotopy(jet, R):
    """
    B with Div B = R for p >= 2 via the homotopy operator (Olver 1986,
    sec. 5.4; explicit form for two or more variables as in Hereman et al.).
    """
    p = len(jet.X)
    lam = sp.Symbol("lambda_h", positive=True)
    syms = _jet_symbols(jet, R)
    zero = {s: 0 for s in syms}
    R0 = sp.expand(R.subs(zero))           # part without u: a function of x
    R1 = sp.expand(R - R0)
    B = [sp.Integer(0)] * p
    B[0] = sp.integrate(R0, jet.X[0])
    for i in range(p):
        total = sp.Integer(0)
        for s in syms:
            a, J = jet.info(s)
            if J[i] == 0:
                continue
            f = sp.diff(R1, s)
            # sum over multi-indices K <= J with K_i <= J_i - 1
            ranges = [range(J[m]) if m == i else range(J[m] + 1) for m in range(p)]
            for K in itertools.product(*ranges):
                # combinatorial weight (generalising Hereman's B^(x))
                num = sp.factorial(sum(K)) / sp.prod([sp.factorial(k) for k in K])
                rest = [J[m] - K[m] - (1 if m == i else 0) for m in range(p)]
                num *= sp.factorial(sum(rest)) / sp.prod([sp.factorial(r) for r in rest])
                den = sp.factorial(sum(J)) / sp.prod([sp.factorial(j) for j in J])
                weight = num / den
                term = f
                for m in range(p):
                    term = total_derivative(jet, term, m, rest[m])
                term = (-1) ** sum(rest) * term
                total += weight * jet.sym(a, K) * term
        # integrate along u -> lambda u
        scaled = total.subs({s: lam * s for s in _jet_symbols(jet, total)}, simultaneous=True)
        B[i] += sp.integrate(sp.expand(scaled / lam), (lam, 0, 1))
    return [sp.expand(b) for b in B]


def invert_divergence(jet, R):
    """
    A flux B with Div B = R (R must be a total divergence). Checked;
    raises ValueError if R is not a divergence or the inversion fails.
    """
    R = sp.expand(R)
    if R == 0:
        return [sp.Integer(0)] * len(jet.X)
    if not is_divergence(jet, R):
        raise ValueError("expression is not a total divergence")
    if len(jet.X) == 1:
        B = [_integrate_1d(jet, R)]
    else:
        B = _homotopy(jet, R)
    if sp.simplify(divergence(jet, B) - R) != 0:
        raise ValueError("divergence inversion failed the check Div B = R")
    return B


# ----------------------------------------------------------------------
# variational symmetries and Noether currents
# ----------------------------------------------------------------------
def variational_defect(jet, L, generator):
    """R = pr X(L) + L Div(xi): X is variational iff R is a divergence."""
    p = len(jet.X)
    xi = generator[:p]
    # D_i xi^i: total, not partial, derivatives (xi may depend on u)
    div_xi = sum(jet.total_derivative(sp.sympify(xi[i]), i) for i in range(p))
    return sp.expand(prolong_apply(jet, generator, L) + L * div_xi)


def is_variational(jet, L, generator):
    return is_divergence(jet, variational_defect(jet, L, generator))


def variational_subalgebra(jet, L, basis, seed=0):
    """
    Combinations sum c_k X_k of the given symmetries that are variational.
    The condition E(R) = 0 is linear in c. Its coefficients (as polynomials
    in the jet coordinates) are evaluated at random values of the
    independent variables, the linear system for c is solved exactly, and
    every resulting generator is checked with `is_variational`.
    Returns a list of coordinate vectors spanning the subalgebra.
    """
    n = len(basis)
    cs = sp.symbols(f"c0:{n}")
    S = [sp.expand(sum(c * euler_operator(jet, variational_defect(jet, L, g), a)
                       for c, g in zip(cs, basis)))
         for a in range(len(jet.U))]
    rng = random.Random(seed)
    eqs = []
    for _ in range(n + 4):
        point = {x: sp.Rational(rng.randint(1, 30), rng.randint(2, 7)) for x in jet.X}
        for e in S:
            e = sp.expand(e.subs(point))
            syms = _jet_symbols(jet, e)
            if syms:
                eqs.extend(sp.Poly(e, *syms).coeffs())
            elif e != 0:
                eqs.append(e)
    sol = sp.linsolve(eqs, cs) if eqs else sp.FiniteSet(tuple(cs))
    if not sol:
        return []
    (general,) = sol
    free = sorted(set().union(*[sp.sympify(g).free_symbols for g in general]) & set(cs), key=str)
    out = []
    for f in free:
        v = sp.Matrix([sp.sympify(g).subs({h: (1 if h == f else 0) for h in free})
                       for g in general])
        gen = [sp.simplify(sum(v[k] * sp.sympify(basis[k][m]) for k in range(n)))
               for m in range(len(basis[0]))]
        if not is_variational(jet, L, gen):
            raise ValueError(f"sampled condition gave a non-variational generator {gen}")
        out.append(v)
    return out


def noether_symmetries(jet, L, gauge_order=None, verbose=False):
    """
    Noether (variational) point symmetries found from the Lagrangian alone,
    with their gauge terms: solve

        pr X(L) + L Div(xi) = Div(B)      identically on the jet space

    for xi^i(x, u), phi^a(x, u) and the gauge B^i -- no list of candidate
    symmetries is needed.

    ODEs (one independent variable): the gauge B is an unknown too, which
    may depend on x, u and derivatives of order <= gauge_order (default:
    order of L minus 1, i.e. B = B(t, q) for first-order Lagrangians). The
    condition is linear in (xi, phi, B); it is split in the remaining jet
    coordinates and solved with the Module 4 solver.

    PDEs: B is fixed only up to a divergence-free field, a freedom that
    would swamp the solution, so instead the defect R = pr X(L) + L Div xi
    must be a divergence, E_a(R) = 0 (linear in xi, phi); B is then found by
    inverting Div B = R (homotopy operator). `gauge_order` is ignored.

    Returns (found, infinite):
      found    : list of dicts {'generator': (xi.., phi..), 'gauge': (B..)}.
                 B is fixed only up to adding a divergence-free term
                 (a constant for ODEs); pure gauge solutions (X = 0) are
                 dropped. Each pair is checked.
      infinite : None, or {'generator', 'gauge', 'functions', 'constraints'}
                 when arbitrary functions remain (e.g. linear equations).
    """
    from sympy.core.function import AppliedUndef

    from .conservation_laws import _split, parametric_derivatives
    from .solve_determining import solve_determining_equations

    p, q = len(jet.X), len(jet.U)
    if p > 1:
        return _noether_symmetries_pde(jet, L, verbose)
    if gauge_order is None:
        gauge_order = max(0, lagrangian_order(jet, L) - 1)
    base = list(jet.X) + list(jet.U)
    gauge_args = list(jet.X) + [jet.sym(a, J) for a in range(q)
                                for n in range(gauge_order + 1)
                                for J in itertools.product(range(n + 1), repeat=p)
                                if sum(J) == n]
    xi = [sp.Function(f"xi{i + 1}" if p > 1 else "xi")(*base) for i in range(p)]
    phi = [sp.Function(f"phi{a + 1}" if q > 1 else "phi")(*base) for a in range(q)]
    B = [sp.Function(f"B{i + 1}" if p > 1 else "B")(*gauge_args) for i in range(p)]
    expr = variational_defect(jet, L, xi + phi) - divergence(jet, B)
    eqs = []
    for e in _split(jet, expr, set(gauge_args)):
        e = sp.expand(e)
        if e != 0 and e not in eqs and -e not in eqs:
            eqs.append(e)
    unknowns = xi + phi + B
    solution, constants, remaining = solve_determining_equations(
        eqs, unknowns, gauge_args, verbose=verbose)
    if any(solution.get(f, f).has(f.func) for f in unknowns):
        raise RuntimeError("could not solve the Noether determining equations; left over:\n  "
                           + "\n  ".join(f"{e} = 0" for e in remaining))
    funcs = set().union(*(v.atoms(AppliedUndef) for v in solution.values()))
    gen_part = [solution[f] for f in xi + phi]
    found = []
    for c in constants:
        g = tuple(sp.simplify(sp.diff(v, c)) for v in gen_part)
        if all(v == 0 for v in g):
            continue                      # only changes B by a constant
        b = tuple(sp.simplify(sp.diff(solution[f], c)) for f in B)
        check = sp.simplify(variational_defect(jet, L, g) - divergence(jet, b))
        if check != 0:
            raise RuntimeError(f"Noether condition fails for {g} with gauge {b}")
        found.append({"generator": g, "gauge": b})
    infinite = None
    if funcs:
        zero = {c: 0 for c in constants}
        infinite = {"generator": tuple(sp.simplify(v.subs(zero)) for v in gen_part),
                    "gauge": tuple(sp.simplify(solution[f].subs(zero)) for f in B),
                    "functions": sorted(funcs, key=str),
                    "constraints": [sp.simplify(e) for e in remaining]}
    return found, infinite


def _noether_symmetries_pde(jet, L, verbose=False):
    from sympy.core.function import AppliedUndef

    from .conservation_laws import _split
    from .solve_determining import solve_determining_equations

    p, q = len(jet.X), len(jet.U)
    base = list(jet.X) + list(jet.U)
    xi = [sp.Function(f"xi{i + 1}")(*base) for i in range(p)]
    phi = [sp.Function(f"phi{a + 1}" if q > 1 else "phi")(*base) for a in range(q)]
    R = variational_defect(jet, L, xi + phi)
    eqs = []
    for a in range(q):
        for e in _split(jet, euler_operator(jet, R, a), set(base)):
            e = sp.expand(e)
            if e != 0 and e not in eqs and -e not in eqs:
                eqs.append(e)
    unknowns = xi + phi
    solution, constants, remaining = solve_determining_equations(eqs, unknowns, base,
                                                                 verbose=verbose)
    if any(solution.get(f, f).has(f.func) for f in unknowns):
        raise RuntimeError("could not solve the Noether determining equations; left over:\n  "
                           + "\n  ".join(f"{e} = 0" for e in remaining))
    funcs = set().union(*(v.atoms(AppliedUndef) for v in solution.values()))
    found = []
    for c in constants:
        g = tuple(sp.simplify(sp.diff(solution[f], c)) for f in unknowns)
        if all(v == 0 for v in g):
            continue
        b = tuple(invert_divergence(jet, variational_defect(jet, L, g)))
        found.append({"generator": g, "gauge": tuple(sp.simplify(v) for v in b)})
    infinite = None
    if funcs:
        zero = {c: 0 for c in constants}
        infinite = {"generator": tuple(sp.simplify(solution[f].subs(zero)) for f in unknowns),
                    "gauge": None,
                    "functions": sorted(funcs, key=str),
                    "constraints": [sp.simplify(e) for e in remaining]}
    return found, infinite


def _noether_flux_order2(jet, L, Q):
    """A^i for Lagrangians of order <= 2 (see module docstring)."""
    p = len(jet.X)
    A = [sp.Integer(0)] * p
    for a in range(len(jet.U)):
        Li = [sp.diff(L, jet.sym(a, jet.add(jet.zero(), i))) for i in range(p)]
        Lij = [[None] * p for _ in range(p)]
        for i in range(p):
            for j in range(p):
                s = jet.sym(a, jet.add(jet.add(jet.zero(), i), j))
                Lij[i][j] = sp.diff(L, s) * (1 if i == j else sp.Rational(1, 2))
        for i in range(p):
            A[i] += Q[a] * (Li[i] - sum(jet.total_derivative(Lij[i][j], j) for j in range(p)))
            A[i] += sum(jet.total_derivative(Q[a], j) * Lij[i][j] for j in range(p))
    return A


def noether_current(jet, L, generator, B=None):
    """
    The conserved current P of a variational symmetry.

    Returns a dict with
        'P'  : [P^1, ..., P^p] with Div P = -Q . E(L) (so Div P = 0 on
               solutions); for an ODE, P[0] is a first integral;
        'B'  : the gauge term used;
        'Q'  : the characteristic.
    Raises ValueError if the generator is not variational.
    """
    p = len(jet.X)
    R = variational_defect(jet, L, generator)
    if B is None:
        B = invert_divergence(jet, R)
    elif sp.simplify(divergence(jet, B) - R) != 0:
        raise ValueError("the given B does not satisfy Div B = pr X(L) + L Div xi")
    Q = characteristic(jet, generator)
    EL = euler_lagrange(jet, L)
    target = -sp.expand(sum(q * e for q, e in zip(Q, EL)))
    if lagrangian_order(jet, L) <= 2:
        A = _noether_flux_order2(jet, L, Q)
        P = [sp.expand(sp.sympify(generator[i]) * L - B[i] + A[i]) for i in range(p)]
    else:
        P = invert_divergence(jet, target)
    if sp.simplify(divergence(jet, P) - target) != 0:
        raise ValueError("Noether current failed the check Div P = -Q.E(L)")
    return {"P": [sp.simplify(c) for c in P], "B": B, "Q": Q}


def is_conservation_law(system, P):
    """Div P = 0 on the solutions of `system` (a PDESystem)."""
    return sp.simplify(system.reduce(divergence(system.jet, P))) == 0


# ----------------------------------------------------------------------
# generalized (higher-order) Noether symmetries (Chapter 18)
# ----------------------------------------------------------------------
def is_generalized_variational(jet, L, Q):
    """
    Is the evolutionary vector field v_Q variational for L, i.e.
    pr v_Q(L) = Div B for some B? Since pr v_Q(L) = Q.E(L) + Div A, this is
    E_a(Q.E(L)) = 0 identically. Q may depend on derivatives of any order.
    """
    Q = [sp.sympify(c) for c in (Q if isinstance(Q, (tuple, list)) else (Q,))]
    EL = euler_lagrange(jet, L)
    total = sp.expand(sum(q * e for q, e in zip(Q, EL)))
    return all(sp.simplify(euler_operator(jet, total, a)) == 0 for a in range(len(jet.U)))


def _match_equations(system, EL):
    """kappa_a, b(a) with E_a(L) = kappa_a Delta_b(a), kappa_a a nonzero constant."""
    from .conservation_laws import _deltas
    jet = system.jet
    deltas = _deltas(system)
    coords = set(jet.X)
    out = []
    for a, e in enumerate(EL):
        for b, (d, _) in enumerate(deltas):
            r = sp.simplify(sp.expand(e) / sp.expand(d))
            if r != 0 and not (r.free_symbols & coords) and not _jet_symbols(jet, r):
                out.append((r, b))
                break
        else:
            raise ValueError(f"E_{a}(L) = {e} is not a constant multiple of an "
                             "equation of the system")
    if len({b for _, b in out}) != len(out):
        raise ValueError("Euler-Lagrange equations and system do not match one to one")
    return out


def generalized_noether_symmetries(system, L, order=1, variables=None, degree=None):
    """
    Generalized (higher-order) variational symmetries of L and their
    conservation laws.

    By Noether's theorem v_Q is variational iff E(Q.E(L)) = 0, i.e. iff Q
    (up to the constant factor between E(L) and the equations of `system`)
    is a *multiplier* of the Euler-Lagrange equations. So the
    characteristics are found with the Module 11 multiplier solver
    (`order` / `variables`), or with a polynomial ansatz of total degree
    `degree` in `variables`.

    `system` is the Euler-Lagrange system written as a PDESystem; each
    E_a(L) must be a constant multiple of one of its equations (checked).

    Returns (found, infinite): found is a list of dicts with
      'characteristic' (Q^1..Q^q), 'kind' ('point', 'contact',
      'generalized'), 'current' P with Div P = -Q.E(L) identically;
    every Q is checked to be variational and a generalized symmetry.
    """
    from .conservation_laws import conservation_law, multipliers, polynomial_multipliers
    from .generalized import is_generalized_symmetry, kind

    jet = system.jet
    EL = euler_lagrange(jet, L)
    match = _match_equations(system, EL)
    if degree is not None:
        if variables is None:
            raise ValueError("a polynomial ansatz needs `variables`")
        basis, infinite = polynomial_multipliers(system, variables, degree), None
    else:
        basis, infinite = multipliers(system, order, variables)
    found = []
    for lam in basis:
        Q = tuple(sp.simplify(lam[b] / k) for k, b in match)
        if not is_generalized_variational(jet, L, Q):
            raise RuntimeError(f"{Q} should be variational")
        if not is_generalized_symmetry(system, Q):
            raise RuntimeError(f"{Q} should be a symmetry of the Euler-Lagrange equations")
        P = [sp.expand(-c) for c in conservation_law(system, lam)]
        found.append({"characteristic": Q, "kind": kind(system, Q), "current": P})
    if infinite is not None:
        lam = infinite["multiplier"]
        infinite = dict(infinite, characteristic=tuple(sp.simplify(lam[b] / k)
                                                       for k, b in match))
    return found, infinite
