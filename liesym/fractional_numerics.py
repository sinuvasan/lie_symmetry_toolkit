"""
Chapter 25: a numerical solver for time-fractional equations, used to test
the symbolic results on solutions that are not special exact ones.

    cD_t^alpha u = F(x, t, u, u_x, u_xx),   a < x < b,  0 < t <= T,  0 < alpha < 1,
    u(x, 0) = u0(x),  u(a, t), u(b, t) given.

Time: the L1 scheme on a uniform grid t_n = n dt,

    cD_t^alpha u(t_n) ~ dt^(-alpha)/Gamma(2 - alpha) sum_{k=0}^{n-1} b_k (u^(n-k) - u^(n-k-1)),
    b_k = (k + 1)^(1-alpha) - k^(1-alpha),

accurate to O(dt^(2-alpha)) for smooth u (less when u behaves like t^alpha
near t = 0). Space: central differences, O(dx^2). Each step is implicit;
the nonlinear system is solved by Newton's method with a finite-difference
Jacobian (numpy only).

A Riemann-Liouville equation D_t^alpha u = F with bounded u(x, 0) is the
Caputo equation with F - u0(x) t^-alpha / Gamma(1 - alpha); use
derivative="RL" for that.

Checks of the symbolic results:
  * `max_error` against an exact solution (e.g. Chapter 22's invariant
    solutions, or Chapter 23's Caputo solution);
  * `check_law_numerically`: the integral form of a conservation law,
    d/dt int_a^b C^t dx + [C^x]_a^b = 0, with the fractional integral in C^t
    computed by product integration on the grid.
"""
import math

import numpy as np
import sympy as sp

from .noether import _jet_symbols


def l1_weights(n, alpha):
    k = np.arange(n)
    return (k + 1.0)**(1 - alpha) - k**(1.0 - alpha)


def solve(eq, a, b, T, N, M, u0, left, right, alpha_value=None, newton_tol=1e-11):
    """
    Solve eq (a FractionalEquation in one space variable, right side of order
    <= 2) on [a, b] x [0, T] with N space intervals and M time steps. u0,
    left, right are sympy expressions in x (resp. t) or Python functions. Returns (x, t, U) with
    U[n, i] ~ u(x_i, t_n).
    """
    (xs,), ts, us = eq.space, eq.t, eq.u
    al = float(sp.N(alpha_value if alpha_value is not None else eq.alpha))
    if not 0 < al < 1:
        raise NotImplementedError("0 < alpha < 1 only")
    rhs = eq.rhs.subs(eq.alpha, al) if alpha_value is not None else eq.rhs
    jets = _jet_symbols(eq.jet, rhs)
    order = {s_: eq.jet.info(s_)[1][0] for s_ in jets}
    if any(k > 2 for k in order.values()):
        raise NotImplementedError("right sides of order <= 2 only")
    u_s, ux_s, uxx_s = us, eq.jet.d(us, xs), eq.jet.d(us, xs, xs)
    F = sp.lambdify((xs, ts, u_s, ux_s, uxx_s), rhs, modules="numpy")
    x = np.linspace(a, b, N + 1)
    t = np.linspace(0, T, M + 1)
    dx, dt = x[1] - x[0], t[1] - t[0]
    def fun(e, v):
        return e if callable(e) else sp.lambdify(v, sp.sympify(e), modules="numpy")
    u0f, lf, rf = fun(u0, xs), fun(left, ts), fun(right, ts)
    U = np.zeros((M + 1, N + 1))
    U[0] = np.broadcast_to(u0f(x), x.shape)
    rl = getattr(eq, "derivative", "RL") == "RL"
    w = l1_weights(M, al)
    c = dt**(-al) / math.gamma(2 - al)
    xi = x[1:-1]

    def Fvec(v, tn):
        ux = (v[2:] - v[:-2]) / (2 * dx)
        uxx = (v[2:] - 2 * v[1:-1] + v[:-2]) / dx**2
        out = np.broadcast_to(F(xi, tn, v[1:-1], ux, uxx), xi.shape).astype(float)
        if rl:
            out = out - U[0, 1:-1] * tn**(-al) / math.gamma(1 - al)
        return out

    for n in range(1, M + 1):
        tn = t[n]
        # history: sum_{k=1}^{n-1} b_k (u^(n-k) - u^(n-k-1))
        hist = np.zeros(N - 1)
        for k in range(1, n):
            hist += w[k] * (U[n - k, 1:-1] - U[n - k - 1, 1:-1])
        v = U[n - 1].copy()
        v[0], v[-1] = lf(tn), rf(tn)

        def residual(inner):
            vv = v.copy()
            vv[1:-1] = inner
            return c * (w[0] * (inner - U[n - 1, 1:-1]) + hist) - Fvec(vv, tn)

        inner = v[1:-1].copy()
        for _ in range(30):
            r = residual(inner)
            if np.max(np.abs(r)) < newton_tol:
                break
            Jm = np.empty((N - 1, N - 1))
            h = 1e-7 * (1 + np.abs(inner))
            for j in range(N - 1):
                e = inner.copy()
                e[j] += h[j]
                Jm[:, j] = (residual(e) - r) / h[j]
            inner = inner - np.linalg.solve(Jm, r)
        v[1:-1] = inner
        U[n] = v
    return x, t, U


def max_error(x, t, U, exact, xs, ts, from_step=1):
    """max |U - exact| over the grid (times from `from_step` on)."""
    f = sp.lambdify((xs, ts), sp.sympify(exact), modules="numpy")
    X, Tm = np.meshgrid(x, t[from_step:])
    E = np.broadcast_to(f(X, Tm), X.shape)
    return float(np.max(np.abs(U[from_step:] - E)))


def fractional_integral_grid(G, dt, beta):
    """
    I^beta g at every grid time (rows of G are times) by product
    integration with g linear on each step: exact for piecewise-linear g.
    """
    M = G.shape[0] - 1
    out = np.zeros_like(G)
    gb = math.gamma(beta + 2)
    for n in range(1, M + 1):
        # weights of g_j in int_0^{t_n} (t_n - s)^(beta-1) g(s) ds / Gamma(beta)
        a = np.zeros(n + 1)
        # product-trapezoid weights (g linear between grid points)
        a[0] = (n - 1)**(beta + 1) - (n - 1 - beta) * n**beta
        kk = n - np.arange(1, n)
        a[1:n] = (kk + 1)**(beta + 1) - 2 * kk**(beta + 1) + (kk - 1)**(beta + 1)
        a[n] = 1.0
        out[n] = dt**beta / gb * (a[:, None] * G[:n + 1]).sum(axis=0) if G.ndim > 1 \
            else dt**beta / gb * (a * G[:n + 1]).sum()
    return out


def check_law_numerically(eq, law, x, t, U, alpha_value=None):
    """
    The integral form of a Caputo conservation law with phi(x) on a numerical
    solution: R(t) = d/dt int_a^b C^t dx + C^x(b) - C^x(a). Returns
    (max |R|, scale) over the interior times, scale = max |C^x(b) - C^x(a)|.
    """
    from .fractional_conservation import AtZero, FracD, JTerm, _full_jet
    if getattr(eq, "derivative", "RL") != "caputo":
        raise NotImplementedError("numerical law checks are for Caputo equations")
    (xs,), ts = eq.space, eq.t
    al = float(sp.N(alpha_value if alpha_value is not None else eq.alpha))
    dx, dt = x[1] - x[0], t[1] - t[0]
    Jf = _full_jet(eq)
    Ux = np.gradient(U, dx, axis=1, edge_order=2)
    Uxx = np.gradient(Ux, dx, axis=1, edge_order=2)
    Ut = np.gradient(U, dt, axis=0, edge_order=2)
    Uxt = np.gradient(Ux, dt, axis=0, edge_order=2)
    X, Tm = np.meshgrid(x, t)
    grid = {eq.u: U, Jf.d(eq.u, xs): Ux, Jf.d(eq.u, xs, xs): Uxx, Jf.d(eq.u, ts): Ut,
            Jf.d(eq.u, xs, ts): Uxt,
            eq.jet.d(eq.u, xs): Ux, eq.jet.d(eq.u, xs, xs): Uxx}

    def on_grid(expr):
        expr = sp.sympify(expr)
        if alpha_value is not None:
            expr = expr.subs(eq.alpha, alpha_value)
        syms = sorted(expr.free_symbols - {xs, ts}, key=str)
        f = sp.lambdify([xs, ts] + syms, expr, modules="numpy")
        return np.broadcast_to(f(X, Tm, *[grid[s_] for s_ in syms]), X.shape).astype(float)

    Ct = law["Ct"]
    if Ct.atoms(JTerm):
        raise NotImplementedError("phi depending on t")
    (fd,) = Ct.atoms(FracD)
    phi = sp.simplify(Ct / fd)
    W = on_grid(law["W"])
    W = W - W[0]                                   # W - W(x, 0)
    Ctg = on_grid(phi) * fractional_integral_grid(W, dt, 1 - al)
    Cx = on_grid(law["Cx"][0])
    total = np.trapezoid(Ctg, x, axis=1) if hasattr(np, "trapezoid") else np.trapz(Ctg, x, axis=1)
    dtot = np.gradient(total, dt)
    R = dtot + Cx[:, -1] - Cx[:, 0]
    inner = slice(2, len(t) - 2)
    return float(np.max(np.abs(R[inner]))), float(np.max(np.abs((Cx[:, -1] - Cx[:, 0])[inner])))
