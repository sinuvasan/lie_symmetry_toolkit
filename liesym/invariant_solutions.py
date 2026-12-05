"""
Core engine, Module 7: group-invariant (similarity) solutions of PDEs.

See Chapter 7 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

A solution u = f(x, t) is *invariant* under a symmetry X if the group maps
its graph to itself. Such solutions are found by reducing the PDE to an ODE:

  1. **Invariants.**  For X = xi d/dx + tau d/dt + phi d/du (with xi, tau not
     depending on u), take canonical coordinates (r, s) of the (x, t)-part:
     X r = 0, X s = 1. Then z = r(x, t) is the *similarity variable*.
  2. **Ansatz.**  Along an orbit, u changes according to du/ds = phi. Solving
     this ODE with z held fixed gives u = G(x, t, C); replacing the constant
     C by an arbitrary function F(z) gives the invariant form of u.
     (phi = 0: u = F(z). phi = -x u / 2 ...: u = F(z) times a known factor.)
  3. **Reduction.**  Substitute the ansatz into the PDE. Because X is a
     symmetry, what comes out is (a non-zero factor times) an ODE for F(z):
     the dependence on s drops out.
  4. **Solve** the ODE if possible and substitute back.

The chain rule is done by hand: F, F', F'', ... are kept as plain symbols
F0, F1, F2, ... and  D_x F_k = F_{k+1} z_x,  D_t F_k = F_{k+1} z_t.
"""

import signal
from contextlib import contextmanager

import sympy as sp

from .canonical import canonical_coordinates


@contextmanager
def _time_limit(seconds):
    """Give up on a SymPy call (e.g. dsolve) that runs longer than `seconds`."""
    def handler(signum, frame):
        raise TimeoutError
    try:
        old = signal.signal(signal.SIGALRM, handler)
    except ValueError:  # not in the main thread: run without a limit
        yield
        return
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _drop_constant_factors(ansatz, F0, x, t):
    """
    u = A(x, t) * F(z): constant factors of A (numbers, I, ...) can be
    absorbed into the arbitrary F. Branch choices made by dsolve, such as
    sqrt(-1/t) = I/sqrt(t) for t > 0, are tidied up the same way.
    """
    xp, tp = sp.symbols("x t", positive=True)
    a = sp.simplify(ansatz.subs({x: xp, t: tp})).subs({xp: x, tp: t})
    if not isinstance(a, sp.Mul) or F0 not in a.args:
        return a
    kept = [f for f in a.args if f.free_symbols & {x, t, F0}]
    return sp.Mul(*kept)


def _total(expr, var, z, Fs):
    """d/dvar of expr(x, t, F0, F1, ...) where F_k = F^(k)(z(x, t))."""
    out = sp.diff(expr, var)
    zv = sp.diff(z, var)
    for k in range(len(Fs) - 1):
        if expr.has(Fs[k]):
            out += Fs[k + 1] * zv * sp.diff(expr, Fs[k])
    return out


def invariant_form(system, generator, z=None, prefactor=None, max_order=8):
    """
    The similarity variable z and the invariant form of u for one generator.

    Parameters
    ----------
    system : PDESystem with two independent variables and one dependent one.
    generator : (xi, tau, phi) for X = xi d/dx + tau d/dt + phi d/du.
    z : optional similarity variable to use instead of the automatic one
        (any invariant, e.g. x/sqrt(t) instead of t/x**2).
    prefactor : optional P(x, t) to write the ansatz as u = P(x, t) F(z)
        (e.g. 1/sqrt(t) instead of 1/x). Allowed when the automatic ansatz
        is A(x, t) F(z) with A/P invariant, i.e. a function of z alone, which
        F then absorbs.

    Returns
    -------
    dict with
        'z'      : z(x, t)
        's'      : s(x, t) with X s = 1 on the (x, t)-plane
        'ansatz' : u in terms of x, t and the symbol F0 (= F(z))
        'Fs'     : the symbols [F0, F1, ...] standing for F, F', ...
    """
    (x, t), (u,) = system.jet.X, system.jet.U
    xi, tau, phi = (sp.sympify(c) for c in generator)
    if xi.has(u) or tau.has(u):
        raise NotImplementedError("xi and tau must not depend on u")

    r, s = canonical_coordinates(xi, tau, x, t)
    if z is None:
        z = r
    z = sp.sympify(z)
    if sp.simplify(xi * sp.diff(z, x) + tau * sp.diff(z, t)) != 0:
        raise ValueError(f"{z} is not invariant under the generator")

    Fs = sp.symbols(f"F0:{max_order + 1}")
    if sp.simplify(phi) == 0:
        return {"z": z, "s": s, "ansatz": Fs[0], "Fs": Fs}

    # solve du/ds = phi along the orbit through a point with invariant R
    R, S = sp.symbols("R S", positive=True)
    inverse = sp.solve([sp.Eq(r, R), sp.Eq(s, S)], [x, t], dict=True)
    if not inverse:
        raise NotImplementedError(f"could not invert r = {r}, s = {s}")
    U = sp.Function("U")
    rhs = sp.simplify(phi.subs(inverse[0]).subs(u, U(S)))
    sol = sp.dsolve(sp.Eq(U(S).diff(S), rhs), U(S))
    sol = sol[0] if isinstance(sol, list) else sol
    C1 = sp.Symbol("C1")
    G = sol.rhs.subs(C1, Fs[0]).subs({R: r, S: s})
    ansatz = _drop_constant_factors(sp.simplify(G), Fs[0], x, t)
    if prefactor is not None:
        A = sp.simplify(ansatz / Fs[0])
        ratio = sp.simplify(A / prefactor)
        if A.has(Fs[0]) or sp.simplify(xi * sp.diff(ratio, x) + tau * sp.diff(ratio, t)) != 0:
            raise ValueError(f"prefactor {prefactor} is not compatible with the ansatz {ansatz}")
        ansatz = sp.sympify(prefactor) * Fs[0]
    # sanity check: X(u - ansatz) = 0 on u = ansatz, i.e. X(ansatz) = phi
    # (F0 is constant along orbits, since z is invariant)
    check = xi * sp.diff(ansatz, x) + tau * sp.diff(ansatz, t) - phi.subs(u, ansatz)
    xp, tp = sp.symbols("x_p t_p", positive=True)
    if sp.simplify(check.subs({x: xp, t: tp})) != 0:
        raise NotImplementedError(f"ansatz {ansatz} failed the invariance check")
    return {"z": z, "s": s, "ansatz": ansatz, "Fs": Fs}


def reduce_pde(system, generator, z=None, prefactor=None):
    """
    Reduce the PDE to an ODE for F(z) using the symmetry `generator`.

    Returns a dict with keys 'z', 'ansatz' (u as an expression in x, t and
    F(z)), and 'ode' (a sympy expression in the function F(z), = 0).
    """
    (x, t), (u,) = system.jet.X, system.jet.U
    form = invariant_form(system, generator, z=z, prefactor=prefactor)
    zexpr, ansatz, Fs = form["z"], form["ansatz"], form["Fs"]

    def derivative(J):
        expr = ansatz
        for var, n in zip((x, t), J):
            for _ in range(n):
                expr = _total(expr, var, zexpr, Fs)
        return expr

    residuals = []
    for (a, J0), rhs in system.equations.items():
        Delta = system.jet.sym(a, J0) - rhs
        subs = {}
        for sym in Delta.free_symbols:
            info = system.jet.info(sym)
            if info is not None:
                subs[sym] = derivative(info[1])
        residuals.append(sp.expand(Delta.subs(subs, simultaneous=True)))
    (E,) = residuals  # one equation for one unknown

    # rewrite in (z, s): pick s as the other coordinate and eliminate x, t
    Z, S = sp.symbols("Z S", positive=True)
    s = form["s"]
    inverse = sp.solve([sp.Eq(zexpr, Z), sp.Eq(s, S)], [x, t], dict=True)
    if not inverse:
        raise NotImplementedError(f"could not invert z = {zexpr}, s = {s}")
    E = sp.factor(sp.simplify(sp.together(E.subs(inverse[0]))))

    # keep only the factors that involve F: the others are non-zero multipliers
    numer = sp.numer(E)
    kept = [f for f in sp.Mul.make_args(numer) if any(f.has(F) for F in Fs)]
    ode = sp.expand(sp.Mul(*kept))
    if ode.has(S):
        raise ValueError("the reduced equation still depends on s -- "
                         f"is the generator a symmetry? Got {ode}")

    zs = sp.Symbol("z")
    F = sp.Function("F")
    to_func = {Fs[k]: F(zs).diff(zs, k) if k else F(zs) for k in range(len(Fs))}
    ode = ode.subs(Z, zs).subs(to_func)
    ansatz_func = ansatz.subs({Fs[0]: F(zexpr)})
    return {"z": zexpr, "ansatz": ansatz_func, "ode": ode, "F": F(zs), "zsym": zs}


def _residuals(system, u_expr):
    (x, t), (u,) = system.jet.X, system.jet.U

    def d(J):
        expr = u_expr
        for var, n in zip((x, t), J):
            if n:
                expr = sp.diff(expr, var, n)
        return expr

    out = []
    for (a, J0), rhs in system.equations.items():
        Delta = system.jet.sym(a, J0) - rhs
        subs = {sym: d(system.jet.info(sym)[1]) for sym in Delta.free_symbols
                if system.jet.info(sym) is not None and sym != u}
        subs[u] = u_expr
        out.append(Delta.subs(subs, simultaneous=True))
    return out


def is_solution(system, u_expr, timeout=20):
    """
    Check u = u_expr(x, t) directly on the PDE (no jet-space machinery).

    First a quick numerical test at a few points (with random values for any
    constants), which catches wrong answers fast; then a symbolic simplify,
    given at most `timeout` seconds. Returns True, False, or None if the
    numbers agree but the symbolic check timed out.
    """
    (x, t) = system.jet.X
    residuals = _residuals(system, u_expr)
    others = sorted(set().union(*(r.free_symbols for r in residuals)) - {x, t}, key=str)
    for i in range(3):
        point = {x: sp.Rational(3 + i, 7), t: sp.Rational(5 + 2 * i, 3)}
        point.update({c: sp.Rational(2 + k + i, 5 + k) for k, c in enumerate(others)})
        for r in residuals:
            try:
                val = complex(sp.N(r.subs(point), 30))
            except TypeError:
                continue  # does not evaluate to a number: leave it to simplify
            if abs(val) > 1e-12:
                return False
    try:
        with _time_limit(timeout):
            return all(sp.simplify(r) == 0 for r in residuals)
    except TimeoutError:
        return None


def _plausible(sol, F, order):
    """Reject dsolve answers that are clearly wrong for a real ODE."""
    rhs = sol.rhs
    if rhs.has(sp.re, sp.im, sp.Abs, sp.atan2, sp.Integral, sp.Order):
        return False
    constants = {s for s in rhs.free_symbols if s.name.startswith("C")}
    return len(constants) <= order


def invariant_solutions(system, generator, z=None, prefactor=None, hint="default",
                        timeout=30):
    """
    Reduce with `generator`, try to solve the ODE with dsolve, and return
    the resulting solutions u(x, t) of the PDE, each checked by is_solution.

    Returns (reduction, solutions); solutions is a list of pairs
    (u(x, t), passes is_solution), empty if dsolve cannot handle the reduced
    ODE within `timeout` seconds.
    """
    red = reduce_pde(system, generator, z=z, prefactor=prefactor)
    try:
        with _time_limit(timeout):
            sols = sp.dsolve(red["ode"], red["F"], hint=hint)
    except (NotImplementedError, ValueError, TimeoutError):
        return red, []
    sols = sols if isinstance(sols, list) else [sols]
    order = sp.ode_order(red["ode"], red["F"])
    sols = [sol for sol in sols if _plausible(sol, red["F"], order)]
    out = []
    for sol in sols:
        u_expr = sp.simplify(red["ansatz"].subs(
            sp.Function("F")(red["z"]), sol.rhs.subs(red["zsym"], red["z"])))
        out.append((u_expr, is_solution(system, u_expr)))
    return red, out
