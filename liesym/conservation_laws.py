"""
Core engine, Module 11: conservation laws of any PDE system -- the
multiplier (direct) method and nonlinear self-adjointness.

See Chapter 11 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

Multipliers
-----------
A conservation law  Div P = 0 on solutions  can always be written (up to
trivial laws) in *characteristic form*

        Div P = sum_b Lambda_b Delta_b         identically on the jet space,

where Delta_b = 0 are the equations and Lambda_b the *multipliers*. Since the
Euler operator kills exactly the divergences (Module 10), the multipliers are
the solutions of the *linear* determining equations

        E_a( sum_b Lambda_b Delta_b ) = 0      identically, for every a.

Taking Lambda to depend on x, u and chosen parametric derivatives (those that
are not derivatives of a leading term), these split into an overdetermined
linear system, solved with the Module 4 solver. No Lagrangian and no
symmetry are needed. The flux P is then obtained by inverting the divergence
(homotopy operator, Module 10).

Nonlinear self-adjointness (Ibragimov)
--------------------------------------
For one equation F = 0 the adjoint equation is  F*[u, v] = E_u(v F) = 0.
F is *nonlinearly self-adjoint* if F*[u, phi(x, u)] vanishes on solutions of
F = 0 for some phi != 0 (strictly self-adjoint: phi = u). Then for every
symmetry with characteristic W the Lagrange identity

        v l_F[W] - W F*[v] = Div C

(l_F the linearisation) gives, after v -> phi, a conserved current C. This is
Ibragimov's theorem; here C is computed by inverting the divergence.
"""

import itertools

import sympy as sp
from sympy.core.function import AppliedUndef

from .noether import (_jet_symbols, divergence, euler_operator, invert_divergence,
                      total_derivative_J)
from .pde import Jet
from .solve_determining import solve_determining_equations


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _deltas(system):
    """The equations as expressions Delta_b = lead_b - rhs_b, and their (a, J)."""
    return [(system.jet.sym(a, J) - rhs, (a, J)) for (a, J), rhs in system.equations.items()]


def parametric_derivatives(system, order):
    """
    Jet coordinates u^a_J, |J| <= order, that are not derivatives of a
    leading term (so they can be chosen freely on solutions).
    """
    jet = system.jet
    p = len(jet.X)
    out = []
    for a in range(len(jet.U)):
        for n in range(order + 1):
            for J in itertools.product(range(n + 1), repeat=p):
                if sum(J) != n:
                    continue
                if system._principal(a, J) is None:
                    out.append(jet.sym(a, J))
    return out


def _split(jet, expr, keep):
    """Coefficients of expr as a polynomial in the jet symbols not in `keep`."""
    expr = sp.expand(sp.numer(sp.together(sp.expand(expr))))
    jets = sorted((s for s in _jet_symbols(jet, expr) if s not in keep), key=str)
    if not jets:
        return [expr] if expr != 0 else []
    return [c for c in sp.Poly(expr, *jets).coeffs() if c != 0]


# ----------------------------------------------------------------------
# multipliers
# ----------------------------------------------------------------------
def multiplier_determining_equations(system, variables):
    """
    Determining equations for multipliers Lambda_b(variables), one per
    equation. Returns (equations, unknowns).
    """
    jet = system.jet
    deltas = _deltas(system)
    names = ["Lambda"] if len(deltas) == 1 else [f"Lambda{b + 1}" for b in range(len(deltas))]
    lams = [sp.Function(nm)(*variables) for nm in names]
    total = sum(lam * d for lam, (d, _) in zip(lams, deltas))
    eqs = []
    for a in range(len(jet.U)):
        eqs.extend(_split(jet, euler_operator(jet, total, a), set(variables)))
    out = []
    for e in eqs:
        e = sp.expand(e)
        if e != 0 and e not in out and -e not in out:
            out.append(e)
    return out, lams


def multipliers(system, order=0, variables=None):
    """
    Multipliers depending on x, u and the parametric derivatives of order
    <= `order` (or on the given `variables`).

    Returns (basis, infinite):
        basis    : list of tuples (Lambda_1, ..., Lambda_m), one per constant;
        infinite : None, or {'multiplier', 'functions', 'constraints'} for
                   multipliers containing arbitrary functions (linear PDEs).
    """
    jet = system.jet
    if variables is None:
        variables = list(jet.X) + parametric_derivatives(system, order)
    eqs, lams = multiplier_determining_equations(system, variables)
    solution, constants, remaining = solve_determining_equations(eqs, lams, list(variables))
    if any(solution.get(lam, lam).has(lam.func) for lam in lams):
        raise RuntimeError("the solver could not solve the multiplier equations; "
                           "try polynomial_multipliers for a polynomial ansatz")
    funcs = set().union(*(v.atoms(AppliedUndef) for v in solution.values()))
    leftover = set().union(*(e.atoms(AppliedUndef) for e in remaining)) if remaining else set()
    if leftover - funcs:
        raise RuntimeError("could not solve the multiplier equations; left over:\n  "
                           + "\n  ".join(f"{e} = 0" for e in remaining))
    basis = []
    for c in constants:
        m = tuple(sp.simplify(sp.diff(solution[lam], c)) for lam in lams)
        if all(x == 0 for x in m):
            continue
        lead = next(x for x in m if x != 0)
        scale = sp.factor_terms(lead).as_coeff_Mul()[0]
        basis.append(tuple(sp.simplify(x / scale) for x in m))
    basis.sort(key=lambda m: (sum(sp.count_ops(x) for x in m), str(m)))
    infinite = None
    if funcs:
        zero = {c: 0 for c in constants}
        infinite = {"multiplier": tuple(sp.simplify(solution[lam].subs(zero)) for lam in lams),
                    "functions": sorted(funcs, key=str),
                    "constraints": [sp.simplify(e) for e in remaining]}
    return basis, infinite


def polynomial_multipliers(system, variables, degree):
    """
    Multipliers that are polynomials of total degree <= `degree` in the
    given variables (independent variables and jet coordinates). A plain
    linear-algebra fallback for systems where the general solver stops.
    Returns a list of tuples (Lambda_1, ..., Lambda_m), each checked.
    """
    jet = system.jet
    deltas = _deltas(system)
    monos = sorted(sp.itermonomials(variables, degree), key=sp.default_sort_key)
    coeffs = [sp.symbols(f"k{b}_0:{len(monos)}") for b in range(len(deltas))]
    lams = [sum(c * m for c, m in zip(cb, monos)) for cb in coeffs]
    total = sum(lam * d for lam, (d, _) in zip(lams, deltas))
    eqs = []
    for a in range(len(jet.U)):
        E = sp.expand(euler_operator(jet, total, a))
        syms = sorted(set(_jet_symbols(jet, E)) | set(jet.X), key=str)
        if E != 0:
            eqs.extend(sp.Poly(E, *syms).coeffs())
    unknowns = [c for cb in coeffs for c in cb]
    sol = sp.linsolve(eqs, unknowns) if eqs else sp.FiniteSet(tuple(unknowns))
    (general,) = sol
    free = sorted(set().union(*[sp.sympify(g).free_symbols for g in general]) & set(unknowns),
                  key=str)
    sub = dict(zip(unknowns, general))
    out = []
    for f in free:
        pick = {h: (1 if h == f else 0) for h in free}
        m = tuple(sp.expand(lam.subs(sub).subs(pick)) for lam in lams)
        if any(x != 0 for x in m):
            assert is_multiplier(system, m)
            out.append(m)
    out.sort(key=lambda m: (sum(sp.count_ops(x) for x in m), str(m)))
    return out


def is_multiplier(system, multiplier):
    """E_a(sum Lambda_b Delta_b) = 0 identically for every a."""
    jet = system.jet
    total = sum(sp.sympify(lam) * d for lam, (d, _) in zip(multiplier, _deltas(system)))
    return all(sp.simplify(euler_operator(jet, total, a)) == 0 for a in range(len(jet.U)))


# ----------------------------------------------------------------------
# from a multiplier to the conservation law
# ----------------------------------------------------------------------
def conservation_law(system, multiplier):
    """
    The current P with Div P = sum_b Lambda_b Delta_b identically (checked).
    """
    jet = system.jet
    if not is_multiplier(system, multiplier):
        raise ValueError(f"{multiplier} is not a multiplier")
    total = sp.expand(sum(sp.sympify(lam) * d for lam, (d, _) in zip(multiplier, _deltas(system))))
    return invert_divergence(jet, total)


def _integrate_direction(jet, R, i):
    """B with D_i B = R, for R containing only derivatives in direction i."""
    xi = jet.X[i]
    R = sp.expand(R)
    B = sp.Integer(0)
    for _ in range(100):
        syms = _jet_symbols(jet, R)
        for s in syms:
            a, J = jet.info(s)
            if any(J[m] for m in range(len(J)) if m != i):
                raise ValueError("expression contains derivatives in other directions")
        if not syms:
            return sp.expand(B + sp.integrate(R, xi))
        n = max(jet.info(s)[1][i] for s in syms)
        if n == 0:
            raise ValueError("not a total derivative")
        for a in range(len(jet.U)):
            top = jet.sym(a, jet.add(jet.zero(), i, n))
            if not R.has(top):
                continue
            c = sp.diff(R, top)
            if c.has(top):
                raise ValueError("not a total derivative (nonlinear in top derivative)")
            below = jet.sym(a, jet.add(jet.zero(), i, n - 1))
            g = sp.integrate(c, below)
            B += g
            R = sp.expand(R - jet.total_derivative(g, i))
    raise ValueError("could not integrate")


def density_flux(system, multiplier=None, P=None, time=None):
    """
    For an evolution system in (x, t): the conserved density T and flux X
    with D_t T + D_x X = 0 on solutions, T free of t-derivatives.
    Give either the multiplier or a current P. Checked on solutions.
    """
    jet = system.jet
    if len(jet.X) != 2:
        raise NotImplementedError("density_flux expects two independent variables")
    it = jet.X.index(time) if time is not None else 1
    ix = 1 - it
    if P is None:
        P = conservation_law(system, multiplier)
    T = sp.expand(system.reduce(sp.expand(P[it])))
    R = sp.expand(system.reduce(jet.total_derivative(T, it)))
    X = -_integrate_direction(jet, R, ix)
    check = system.reduce(jet.total_derivative(T, it) + jet.total_derivative(X, ix))
    if sp.simplify(check) != 0:
        raise ValueError("density/flux check failed")
    return sp.simplify(T), sp.simplify(X)


def characteristic_of_density(system, T):
    """
    For an evolution equation u_t = K, the multiplier of the law with
    density T is E_u(T) (two laws are equivalent iff these agree).
    """
    return tuple(sp.simplify(euler_operator(system.jet, T, a)) for a in range(len(system.jet.U)))


def is_trivial_density(system, T):
    """A density that is a total x-derivative gives a trivial law."""
    return all(sp.simplify(euler_operator(system.jet, T, a)) == 0
               for a in range(len(system.jet.U)))


# ----------------------------------------------------------------------
# nonlinear self-adjointness
# ----------------------------------------------------------------------
def _adjoint_jet(system):
    """Jet with dependent variables (u, v) -- u's symbols coincide with system's."""
    jet = system.jet
    if len(jet.U) != 1:
        raise NotImplementedError("self-adjointness is implemented for one equation")
    v = sp.Symbol("v")
    return Jet(list(jet.X), [jet.U[0], v]), v


def _register(J2, jet, expr):
    """Make J2 know the u-derivative symbols (created by `jet`) in expr."""
    for s in sp.sympify(expr).free_symbols:
        inf = jet.info(s)
        if inf is not None:
            J2.sym(0, inf[1])


def formal_adjoint(system):
    """F*[u, v] = E_u(v F) for the single equation F = lead - rhs."""
    ((F, _),) = _deltas(system)
    J2, v = _adjoint_jet(system)
    _register(J2, system.jet, F)
    return sp.expand(euler_operator(J2, v * F, 0)), J2, v


def _substitute_v(J2, expr, phi):
    """Replace v and its derivatives v_J by D_J phi."""
    subs = {}
    for s in _jet_symbols(J2, expr):
        a, J = J2.info(s)
        if a == 1:
            subs[s] = total_derivative_J(J2, phi, J)
    return sp.expand(expr.subs(subs, simultaneous=True))


def self_adjointness(system, variables=None):
    """
    Substitutions v = phi(variables) (default phi(x, u)) that make the
    adjoint equation hold on solutions: F*[u, phi] = 0 when F = 0.

    Returns (basis, infinite) like `multipliers`; phi = u (times a constant)
    means strict self-adjointness.
    """
    jet = system.jet
    if variables is None:
        variables = list(jet.X) + [jet.U[0]]
    Fstar, J2, v = formal_adjoint(system)
    phi = sp.Function("phi")(*variables)
    expr = system.reduce(_substitute_v(J2, Fstar, phi))
    eqs = _split(jet, expr, set(variables))
    eqs = [e for e in {sp.expand(e) for e in eqs} if e != 0]
    solution, constants, remaining = solve_determining_equations(eqs, [phi], list(variables))
    funcs = set().union(*(x.atoms(AppliedUndef) for x in solution.values()))
    basis = [sp.simplify(sp.diff(solution[phi], c)) for c in constants]
    basis = [b for b in basis if b != 0]
    infinite = None
    if funcs:
        zero = {c: 0 for c in constants}
        infinite = {"phi": sp.simplify(solution[phi].subs(zero)),
                    "functions": sorted(funcs, key=str),
                    "constraints": [sp.simplify(e) for e in remaining]}
    return basis, infinite


def linearisation(system, W):
    """l_F[W] = sum_J D_J(W) dF/du_J for the single equation F."""
    ((F, _),) = _deltas(system)
    jet = system.jet
    out = 0
    for s in _jet_symbols(jet, F):
        a, J = jet.info(s)
        out += total_derivative_J(jet, W, J) * sp.diff(F, s)
    return sp.expand(out)


def ibragimov_current(system, generator, phi):
    """
    Ibragimov's conserved current for a symmetry (xi^1..xi^p, eta) and a
    self-adjointness substitution v = phi: invert the Lagrange identity
    v l_F[W] - W F*[v] = Div C, then put v = phi. Checked on solutions.
    """
    jet = system.jet
    p = len(jet.X)
    xi, eta = generator[:p], generator[p]
    W = sp.sympify(eta) - sum(sp.sympify(xi[i]) * jet.sym(0, jet.add(jet.zero(), i))
                              for i in range(p))
    Fstar, J2, v = formal_adjoint(system)
    lagrange = sp.expand(v * linearisation(system, W) - W * Fstar)
    _register(J2, jet, lagrange)
    C = invert_divergence(J2, lagrange)
    C = [sp.expand(_substitute_v(J2, c, sp.sympify(phi))) for c in C]
    if sp.simplify(system.reduce(divergence(jet, C))) != 0:
        raise ValueError("Ibragimov current is not conserved -- is the generator a "
                         "symmetry and phi a self-adjointness substitution?")
    return C
