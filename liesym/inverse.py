"""
Further extensions (Chapter 18): the inverse problem of the calculus of
variations -- is a given equation an Euler-Lagrange equation, and if so,
of which Lagrangian?

Helmholtz conditions
--------------------
Equations F = (F_1..F_q)[u] = 0 in q unknowns are the Euler-Lagrange
equations E(L) = F of some L iff the linearisation (Frechet derivative)
l_F is formally self-adjoint (Olver 1986):

    l_F[w]_b = sum_a,J dF_b/du^a_J D_J w^a ,   l_F*[w]_a = E_a( sum_b w^b F_b ),
    l_F = l_F*  identically in u and in the test functions w.

Then L is given by the homotopy formula (star-shaped domain, F regular at
lambda u = 0)

    L = int_0^1 u^a F_a[lambda u] d lambda ,

and the order of L is lowered by subtracting total divergences, term by
term, whenever that lowers the order of the term. Every L returned is
checked: E(L) = F exactly.

Multipliers
-----------
Often F itself is not variational but M F is: the damped oscillator
y'' + k y' + y = 0 with M = e^{kx}. For one equation, the conditions
l_{MF} = l_{MF}* are *linear* in M; with M(variables) unknown they split
like any determining system and are solved by the Module 4 solver.
"""
import sympy as sp
from sympy.core.function import AppliedUndef

from .conservation_laws import _split
from .noether import _jet_symbols, euler_operator, total_derivative, total_derivative_J
from .pde import Jet
from .solve_determining import solve_determining_equations


def _as_list(F):
    return [sp.sympify(f) for f in (F if isinstance(F, (tuple, list)) else (F,))]


def _test_jet(jet):
    """Jet in (u^1..u^q, w^1..w^q); u's symbols coincide with `jet`'s."""
    q = len(jet.U)
    ws = list(sp.symbols(f"w1:{q + 1}")) if q > 1 else [sp.Symbol("w")]
    return Jet(list(jet.X), list(jet.U) + ws), ws


def _register(J2, jet, expr):
    for s in sp.sympify(expr).free_symbols:
        inf = jet.info(s)
        if inf is not None:
            J2.sym(inf[0], inf[1])


def helmholtz_conditions(jet, F):
    """
    The expressions l_F[w]_a - l_F*[w]_a (a = 1..q), in u and test
    functions w (returned with the extended jet). F is variational iff all
    vanish identically.
    """
    F = _as_list(F)
    q = len(jet.U)
    if len(F) != q:
        raise ValueError("need as many equations as dependent variables")
    J2, ws = _test_jet(jet)
    for f in F:
        _register(J2, jet, f)
    lin = []
    for b in range(q):
        e = sp.Integer(0)
        for s in _jet_symbols(jet, F[b]):
            a, J = jet.info(s)
            e += sp.diff(F[b], s) * J2.sym(q + a, J)
        lin.append(e)
    pairing = sum(w * f for w, f in zip(ws, F))
    adj = [euler_operator(J2, pairing, a) for a in range(q)]
    return [sp.expand(l - r) for l, r in zip(lin, adj)], J2


def is_euler_lagrange(jet, F):
    """Is F = E(L) for some Lagrangian L (Helmholtz conditions)?"""
    conds, _ = helmholtz_conditions(jet, F)
    return all(sp.simplify(c) == 0 for c in conds)


def _order_of(jet, expr):
    return max([0] + [sum(jet.info(s)[1]) for s in _jet_symbols(jet, expr)])


def _lower_term(jet, term):
    """Integrate one term by parts if that lowers its order; else None."""
    n = _order_of(jet, term)
    if n < 2:
        return None
    for s in sorted(_jet_symbols(jet, term), key=str):
        a, J = jet.info(s)
        if sum(J) != n:
            continue
        c = sp.diff(term, s)
        if c.has(s):
            continue
        for i in range(len(J)):
            if J[i] == 0:
                continue
            Jm = list(J)
            Jm[i] -= 1
            C = sp.integrate(c, jet.sym(a, tuple(Jm)))
            new = sp.expand(term - total_derivative(jet, C, i))
            if _order_of(jet, new) < n:
                return new
    return None


def _lower_order(jet, L):
    """Subtract total divergences, term by term, while that lowers the order."""
    for _ in range(100):
        changed = False
        out = sp.Integer(0)
        for term in sp.Add.make_args(sp.expand(L)):
            new = _lower_term(jet, term)
            if new is None:
                out += term
            else:
                out += new
                changed = True
        L = sp.expand(out)
        if not changed:
            return L
    return L


def lagrangian(jet, F, lower=True):
    """
    A Lagrangian L with E(L) = F (checked), by the homotopy formula; with
    lower=True its order is reduced by subtracting divergences. Raises
    ValueError when F fails the Helmholtz conditions.
    """
    F = _as_list(F)
    if not is_euler_lagrange(jet, F):
        raise ValueError("F is not an Euler-Lagrange expression (Helmholtz conditions fail)")
    lam = sp.Dummy("lambda", positive=True)
    syms = set().union(*(_jet_symbols(jet, f) for f in F)) | set(jet.U)
    scale = {s: lam * s for s in syms}
    integrand = sp.expand(sum(u * f.subs(scale, simultaneous=True)
                              for u, f in zip(jet.U, F)))
    L = sp.integrate(integrand, (lam, 0, 1))
    if L.has(sp.Integral) or L.has(sp.oo, sp.zoo, sp.nan):
        raise ValueError("the homotopy integral failed (F singular at u = 0?)")
    L = sp.expand(L)
    if lower:
        L = _lower_order(jet, L)
    L = sp.simplify(L)
    for a, f in enumerate(F):
        if sp.simplify(euler_operator(jet, L, a) - f) != 0:
            raise RuntimeError("Lagrangian check failed: E(L) != F")
    return L


def variational_multipliers(jet, F, variables=None):
    """
    Functions M(variables) (default M(x, u)) such that M F is an
    Euler-Lagrange expression, for one equation F = 0. The Helmholtz
    conditions for M F are linear in M; they are split and solved.

    Returns (basis, infinite) like conservation_laws.multipliers.
    """
    F = sp.sympify(F)
    if len(jet.U) != 1:
        raise NotImplementedError("variational multipliers for one equation only")
    if variables is None:
        variables = list(jet.X) + list(jet.U)
    M = sp.Function("M")(*variables)
    conds, J2 = helmholtz_conditions(jet, M * F)
    keep = set(variables)
    eqs = []
    for c in conds:
        eqs.extend(_split(J2, c, keep))
    eqs = [e for e in {sp.expand(e) for e in eqs} if e != 0]
    if not eqs:
        return [sp.Integer(1)], {"multiplier": M, "functions": [M], "constraints": []}
    solution, constants, remaining = solve_determining_equations(eqs, [M], list(variables))
    if solution.get(M, M).has(M.func):
        raise RuntimeError("could not solve the conditions for M")
    funcs = solution[M].atoms(AppliedUndef)
    basis = []
    for c in constants:
        m = sp.simplify(sp.diff(solution[M], c))
        if m != 0:
            basis.append(sp.simplify(m / sp.factor_terms(m).as_coeff_Mul()[0]))
    basis.sort(key=lambda m: (sp.count_ops(m), str(m)))
    infinite = None
    if funcs:
        infinite = {"multiplier": sp.simplify(solution[M].subs({c: 0 for c in constants})),
                    "functions": sorted(funcs, key=str),
                    "constraints": [sp.simplify(e) for e in remaining]}
    return basis, infinite


def find_lagrangians(jet, F, variables=None):
    """
    For one equation F = 0: the list of (M, L) with E(L) = M F, one per
    basis multiplier (M = 1 first if F itself is variational). A multiplier
    whose homotopy integral fails is skipped.
    """
    F = sp.sympify(F)
    if is_euler_lagrange(jet, F):
        return [(sp.Integer(1), lagrangian(jet, F))]
    basis, _ = variational_multipliers(jet, F, variables)
    out = []
    for M in basis:
        try:
            out.append((M, lagrangian(jet, sp.expand(M * F))))
        except ValueError:
            continue
    return out
