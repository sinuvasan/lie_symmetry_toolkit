"""
Module 12: potential symmetries (nonlocal symmetries from conservation laws).

A conservation law  D_t T + D_x X = 0  of an equation Delta = 0 in u(x, t)
gives a potential v through the *potential system*

    v_x = T,   v_t = -X,   Delta = 0 .

Every solution of Delta = 0 gives a solution (u, v) of the system and vice
versa (v is fixed up to a constant). A point symmetry of the potential system,
    X = xi d_x + tau d_t + phi d_u + psi d_v ,
acts on solutions of Delta = 0. If xi, tau or phi depends on v it is NOT a
point symmetry of Delta = 0: it is a *potential symmetry* -- nonlocal in u,
since v = integral of T dx (Bluman, Reid & Kumei 1988).

Here T is assumed to depend on (x, t, u) only and to be solvable for u,
u = g(x, t, v_x). Then the potential system is equivalent to the single
*potential equation*
    v_t = -X |_{u = g} ,
whose point symmetries (xi, tau, psi)(x, t, v) are computed with the
Module 5 machinery. The u-component follows from the characteristic:
since v_x - T = 0, D_x Q_v = T_u Q_u, so

    phi = Q_u + xi u_x + tau u_t ,   Q_u = D_x(psi - xi v_x - tau v_t) / T_u ,

evaluated on the potential system. Every lifted generator is verified as a
point symmetry of the potential system.
"""
import sympy as sp

from .noether import _jet_symbols, total_derivative_J
from .pde import PDESystem


def _single(system):
    if len(system.jet.X) != 2 or len(system.jet.U) != 1:
        raise ValueError("potential symmetries are implemented for one "
                         "equation in u(x, t)")
    return system.jet.X[0], system.jet.X[1], system.jet.U[0]


def check_law(system, T, X):
    """Is D_t T + D_x X = 0 on solutions of the system?"""
    j = system.jet
    lhs = total_derivative_J(j, sp.sympify(T), (0, 1)) + \
        total_derivative_J(j, sp.sympify(X), (1, 0))
    return sp.simplify(system.reduce(sp.expand(lhs))) == 0


def potential_system(system, T, X, potential=None):
    """The system v_x = T, v_t = -X, Delta = 0 as a PDESystem in (u, v)."""
    x, t, u = _single(system)
    v = potential if potential is not None else sp.Symbol("v")
    S = PDESystem([x, t], [u, v])
    j0, j = system.jet, S.jet
    to_S = {s: j.sym(0, j0.info(s)[1]) for s in _jet_symbols(j0, sp.Tuple(T, X))}
    eqs = {j.d(v, x): sp.sympify(T).subs(to_S, simultaneous=True),
           j.d(v, t): -sp.sympify(X).subs(to_S, simultaneous=True)}
    for (a, J), rhs in system.equations.items():
        rs = {s: j.sym(0, j0.info(s)[1]) for s in _jet_symbols(j0, rhs)}
        eqs[j.sym(0, J)] = rhs.subs(rs, simultaneous=True)
    S.set_equations(eqs)
    return S


def potential_equation(system, T, X, potential=None):
    """
    The potential equation v_t = -X|_{u=g}, where u = g(x, t, v_x) solves
    v_x = T(x, t, u). Returns (P, g) with P a PDESystem in v(x, t).
    """
    x, t, u = _single(system)
    j0 = system.jet
    T, X = sp.sympify(T), sp.sympify(X)
    if not check_law(system, T, X):
        raise ValueError("(T, X) is not a conservation law of the system")
    if any(s != u for s in _jet_symbols(j0, T)):
        raise ValueError("the density T must depend on x, t, u only")
    v = potential if potential is not None else sp.Symbol("v")
    P = PDESystem([x, t], [v])
    jp = P.jet
    sols = sp.solve(sp.Eq(T, jp.d(v, x)), u)
    if len(sols) != 1:
        raise ValueError(f"v_x = T does not determine u uniquely: {sols}")
    g = sols[0]
    subs = {s: total_derivative_J(jp, g, j0.info(s)[1]) for s in _jet_symbols(j0, X)}
    rhs = sp.simplify(-X.subs(subs, simultaneous=True))
    P.set_equations({jp.d(v, t): rhs})
    return P, g


def lift(system, T, X, generator, potential=None):
    """
    The full generator (xi, tau, phi, psi) on (x, t, u, v) induced by a point
    symmetry (xi, tau, psi) of the potential equation.
    """
    x, t, u = _single(system)
    j0 = system.jet
    T, X = sp.sympify(T), sp.sympify(X)
    P, g = potential_equation(system, T, X, potential)
    jp = P.jet
    v = jp.U[0]
    xi, tau, psi = (sp.sympify(c) for c in generator)
    Qv = psi - xi * jp.d(v, x) - tau * jp.d(v, t)
    DQ = total_derivative_J(jp, Qv, (1, 0))
    # back to u: v_{x^a t^b} = D_x^{a-1} D_t^b T (a >= 1), D_t^{b-1}(-X) (a = 0)
    back = {}
    for s in _jet_symbols(jp, DQ):
        a, J = jp.info(s)
        if J == (0, 0):
            continue
        if J[0] >= 1:
            back[s] = system.reduce(sp.expand(total_derivative_J(j0, T, (J[0] - 1, J[1]))))
        else:
            back[s] = system.reduce(sp.expand(total_derivative_J(j0, -X, (0, J[1] - 1))))
    Qu = DQ.subs(back, simultaneous=True) / sp.diff(T, u)
    phi = Qu + xi * j0.d(u, x) + tau * system.reduce(j0.d(u, t))
    phi = sp.simplify(system.reduce(sp.expand(phi)))
    return (xi, tau, phi, psi)


def _kind(system, gen, v):
    xi, tau, phi, psi = gen
    x, t, u = _single(system)
    if any(s != u for s in _jet_symbols(system.jet, phi)):
        return "generalized"
    if all(sp.simplify(c) == 0 for c in (xi, tau, phi)):
        return "trivial"     # acts on v only (v -> v + c)
    if any(sp.sympify(c).has(v) for c in (xi, tau, phi)):
        return "potential"
    return "point"


def potential_symmetries(system, T, X, potential=None, check=True):
    """
    Point symmetries of the potential system of the law (T, X).

    Returns (found, infinite):
      found: list of dicts with 'generator' (xi, tau, phi, psi),
        'potential_generator' (xi, tau, psi) and 'kind':
        'potential' (nonlocal: xi, tau or phi involves v), 'point' (a point
        symmetry of the original equation, checked), or 'trivial'
        (acts on v alone);
      infinite: None or a dict like PDESystem.symmetries' infinite part,
        with the lifted 'generator' and its 'kind'.
    """
    P, g = potential_equation(system, T, X, potential)
    v = P.jet.U[0]
    basis, infinite = P.symmetries()
    S = potential_system(system, T, X, v) if check else None
    found = []
    for gv in basis:
        gen = lift(system, T, X, gv, v)
        kind = _kind(system, gen, v)
        if check:
            if not S.is_symmetry(gen):
                raise RuntimeError(f"lifted generator {gen} is not a symmetry")
            if kind == "point" and not system.is_symmetry(gen[:3]):
                raise RuntimeError(f"{gen[:3]} should be a point symmetry")
        found.append({"generator": gen, "potential_generator": tuple(gv), "kind": kind})
    if infinite is not None:
        gen = lift(system, T, X, infinite["generator"], v)
        infinite = dict(infinite, generator=gen, kind=_kind(system, gen, v),
                        potential_generator=infinite["generator"])
    return found, infinite


# ----------------------------------------------------------------------
# several potentials at once (Chapter 17)
# ----------------------------------------------------------------------
def multi_potential_system(system, laws, potentials=None):
    """
    The potential system of several conservation laws (T_k, X_k):
        v_k,x = T_k,  v_k,t = -X_k  (k = 1..m),  Delta = 0,
    as a PDESystem in (u, v_1, ..., v_m). Each law is checked.
    """
    x, t, u = _single(system)
    m = len(laws)
    vs = list(potentials) if potentials else list(sp.symbols(f"v1:{m + 1}"))
    for T, X in laws:
        if not check_law(system, T, X):
            raise ValueError(f"({T}, {X}) is not a conservation law")
    S = PDESystem([x, t], [u] + vs)
    j0, j = system.jet, S.jet

    def to_S(e):
        e = sp.sympify(e)
        return e.subs({s: j.sym(0, j0.info(s)[1]) for s in _jet_symbols(j0, e)},
                      simultaneous=True)

    eqs = {}
    for v, (T, X) in zip(vs, laws):
        eqs[j.d(v, x)] = to_S(T)
        eqs[j.d(v, t)] = -to_S(X)
    for (a, J), rhs in system.equations.items():
        eqs[j.sym(0, J)] = to_S(rhs)
    S.set_equations(eqs)
    return S, vs


def multi_potential_symmetries(system, laws, potentials=None):
    """
    Point symmetries of the potential system with several potentials.

    Returns (found, infinite, S): found is a list of dicts with 'generator'
    (xi, tau, phi_u, psi_1, ..., psi_m), 'kind' ('point', 'potential' or
    'trivial', as in `potential_symmetries`) and 'uses' (the potentials on
    which xi, tau, phi_u depend). A symmetry that uses two or more
    potentials exists only for the joint system. S is the system; every
    generator is checked on it.
    """
    S, vs = multi_potential_system(system, laws, potentials)
    basis, infinite = S.symmetries()
    found = []
    for g in basis:
        if not S.is_symmetry(g):
            raise RuntimeError(f"{g} is not a symmetry of the potential system")
        head = [sp.sympify(c) for c in g[:3]]
        uses = sorted({v for v in vs if any(c.has(v) for c in head)}, key=str)
        if all(c == 0 for c in head):
            kind = "trivial"
        elif uses:
            kind = "potential"
        else:
            kind = "point"
            if not system.is_symmetry(tuple(head)):
                raise RuntimeError(f"{head} should be a point symmetry")
        found.append({"generator": tuple(g), "kind": kind, "uses": uses})
    return found, infinite, S
