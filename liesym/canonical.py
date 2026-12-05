"""
Core engine, Module 4 (part 2): canonical coordinates and reduction of order.

See Chapter 4 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

Given a symmetry X = xi(x,y) d/dx + eta(x,y) d/dy, canonical coordinates
(r, s) are new variables in which X becomes a plain translation, X = d/ds:

    X r = xi r_x + eta r_y = 0      (r is invariant under the group)
    X s = xi s_x + eta s_y = 1      (s moves at unit speed along the orbits)

r is found from the characteristic equation dy/dx = eta/xi (r is the
"constant of integration" of its solution), and s by integrating 1/xi along
the characteristic curves (or 1/eta, when xi = 0).

In (r, s) coordinates an ODE that admits X cannot depend on s explicitly
(translating s changes nothing). So setting v = ds/dr lowers the order by
one:

    order-n ODE in y(x)  -->  order-(n-1) ODE in v(r)

For a first-order ODE this is the whole story: the reduced equation reads
ds/dr = G(r), which is solved by one integration (a "quadrature").
"""

import sympy as sp


def _check(xi, eta, f, x, y, target):
    """
    Does X f == target? Canonical coordinates are only ever defined locally
    (e.g. on a half-plane, away from fixed points of X), so if the identity
    cannot be confirmed for all x, y we retry for x, y > 0.
    """
    expr = xi * sp.diff(f, x) + eta * sp.diff(f, y) - target
    if sp.simplify(expr) == 0:
        return True
    xp, yp = sp.symbols("x_p y_p", positive=True)
    return sp.simplify(expr.subs({x: xp, y: yp})) == 0


def _generic_branch(expr):
    """Drop Piecewise conditions, keeping the generic ('otherwise') branch."""
    return expr.replace(lambda e: isinstance(e, sp.Piecewise),
                        lambda e: e.args[-1][0])


def canonical_coordinates(xi, eta, x, y):
    """
    Canonical coordinates (r, s) for X = xi d/dx + eta d/dy.

    Returns (r, s) as sympy expressions in x, y, satisfying X r = 0 and
    X s = 1 (possibly only locally, e.g. for x, y > 0 -- canonical
    coordinates are a local notion). Raises NotImplementedError if SymPy cannot carry out the
    integrations involved.
    """
    xi, eta = sp.sympify(xi), sp.sympify(eta)
    if xi == 0 and eta == 0:
        raise ValueError("X = 0 has no canonical coordinates")

    if xi == 0:
        r, s = x, sp.integrate(1 / eta, y)
    elif eta == 0:
        r, s = y, sp.integrate(1 / xi, x)
    elif not sp.simplify(eta / xi).has(y):
        # dy/dx = g(x): characteristics are y - G(x) = const
        r = sp.simplify(y - sp.integrate(eta / xi, x))
        s = sp.integrate(1 / xi.subs(y, 0), x) if not xi.has(y) else None
        if s is None:
            s = _s_along_characteristics(xi, eta, x, y, r)
    else:
        r = _first_integral(xi, eta, x, y)
        s = _s_along_characteristics(xi, eta, x, y, r)

    r, s = sp.simplify(r), sp.simplify(s)
    if s.has(sp.Integral):
        raise NotImplementedError(f"could not integrate for s; got {s}")
    if not (_check(xi, eta, r, x, y, 0) and _check(xi, eta, s, x, y, 1)):
        raise NotImplementedError(
            f"canonical coordinates found ({r}, {s}) failed the check "
            "X r = 0, X s = 1")
    return r, s


def _first_integral(xi, eta, x, y):
    """Solve dy/dx = eta/xi and return its first integral r(x, y)."""
    # Simple and very common case: scaling-type generators where y/x**k works.
    Y = sp.Function("Y")
    C1 = sp.Symbol("C1")
    sol = sp.dsolve(sp.Eq(Y(x).diff(x), (eta / xi).subs(y, Y(x))), Y(x))
    sols = sol if isinstance(sol, list) else [sol]
    candidates = []
    for sl in sols:
        eq = sl.lhs - sl.rhs
        for c in sp.solve(eq.subs(Y(x), y), C1):
            candidates.append(sp.simplify(c))
    candidates = [c for c in candidates if _check(xi, eta, c, x, y, 0)]
    if not candidates:
        raise NotImplementedError(
            f"could not find an invariant r for dy/dx = {eta / xi}")
    return min(candidates, key=sp.count_ops)


def _s_along_characteristics(xi, eta, x, y, r):
    """
    s = integral of dx / xi(x, y) along a characteristic r(x, y) = R:
    eliminate y using r = R, integrate in x, then put R = r(x, y) back.
    If eliminating y fails, try integrating dy / eta with x eliminated.
    """
    R = sp.Symbol("R", positive=True)
    for var, other, denom in ((x, y, xi), (y, x, eta)):
        try:
            branches = sp.solve(sp.Eq(r, R), other)
        except NotImplementedError:
            continue
        for branch in branches:
            integrand = sp.simplify((1 / denom).subs(other, branch))
            s = _generic_branch(sp.integrate(integrand, var))
            if s.has(sp.Integral):
                continue
            s = sp.simplify(s.subs(R, r))
            if _check(xi, eta, s, x, y, 1):
                return s
    raise NotImplementedError(f"could not find s for X = ({xi}, {eta})")


def reduce_order(rhs, x, y, order, xi, eta, coords=None):
    """
    Use the symmetry X = xi d/dx + eta d/dy of  y^(order) = rhs  to reduce
    the ODE's order by one.

    Parameters
    ----------
    rhs : right-hand side in x, y, y1, ..., y_{order-1}
    xi, eta : the symmetry's infinitesimals
    coords : optional (r, s) to use instead of computing canonical
        coordinates (handy when you want a nicer choice than the automatic one)

    Returns
    -------
    dict with keys
        'r', 's' : the canonical coordinates used
        'v'      : v = ds/dr written in x, y, y1
        'reduced': the reduced ODE, as sympy Eq in r and the function v(r):
                   for order 1 this is  Eq(v, G(r)), i.e. ds/dr = G(r);
                   for order n >= 2 it is an ODE of order n-1 for v(r).
    """
    r, s = coords if coords is not None else canonical_coordinates(xi, eta, x, y)
    jets = [sp.Symbol(f"y{k}") for k in range(1, order + 1)]
    y1 = jets[0]

    def Dx(expr):
        out = sp.diff(expr, x) + y1 * sp.diff(expr, y)
        for lo, hi in zip(jets, jets[1:]):
            out += hi * sp.diff(expr, lo)
        return out

    Dr = Dx(r)
    # v_k = d^k v / dr^k as functions of x, y, y1, ..., y_{k+1}
    vs = [sp.simplify(Dx(s) / Dr)]
    for _ in range(1, order):
        vs.append(sp.simplify(Dx(vs[-1]) / Dr))

    # the highest one involves y_order: eliminate it with the ODE itself
    top = sp.simplify(vs[-1].subs(jets[-1], rhs))

    # now rewrite everything in terms of r, s, v, v', ...
    R, S = sp.symbols("R S")
    V = [sp.Symbol(f"V{k}") for k in range(order)]  # V0 = v, V1 = v', ...
    xy = sp.solve([sp.Eq(r, R), sp.Eq(s, S)], [x, y], dict=True)
    if not xy:
        raise NotImplementedError(f"could not invert r = {r}, s = {s} for x, y")
    xy = xy[0]

    subs = dict(xy)
    # y1 from v, y2 from v', ... (each v_k is linear-fractional in y_{k+1})
    for k in range(order - 1):
        expr_k = vs[k].subs(subs)
        sol = sp.solve(sp.Eq(expr_k, V[k]), jets[k])
        if not sol:
            raise NotImplementedError(f"could not solve v_{k} = V{k} for {jets[k]}")
        subs[jets[k]] = sp.simplify(sol[0])

    reduced_rhs = sp.simplify(top.subs(subs))
    if reduced_rhs.has(S):
        raise ValueError(
            "the reduced equation still depends on s -- is X really a "
            f"symmetry of this ODE? Got {reduced_rhs}")

    v = sp.Function("v")
    rr = sp.Symbol("r")
    sym_to_func = {V[k]: v(rr).diff(rr, k) if k else v(rr) for k in range(order)}
    reduced_rhs = reduced_rhs.subs(R, rr).subs(sym_to_func)
    lhs = v(rr).diff(rr, order - 1) if order > 1 else v(rr)
    return {"r": r, "s": s, "v": vs[0], "reduced": sp.Eq(lhs, reduced_rhs)}


def solve_first_order_by_symmetry(rhs, x, y, xi, eta, coords=None):
    """
    Solve the first-order ODE y' = rhs(x, y) by quadrature, given a symmetry.

    In canonical coordinates the ODE becomes ds/dr = G(r), so
    s = integral G(r) dr + C. Returns the general solution as an implicit
    equation  Eq(s(x, y) - integral(G)(r(x, y)), C).
    """
    out = reduce_order(rhs, x, y, 1, xi, eta, coords=coords)
    rr = sp.Symbol("r")
    G = out["reduced"].rhs
    integral = sp.integrate(G, rr)
    C = sp.Symbol("C")
    return sp.Eq(sp.simplify(out["s"] - integral.subs(rr, out["r"])), C)
