"""
Module 15 (part 1): discrete symmetries.

See Chapter 15 of the companion book (lie_symmetry_book/).

A discrete symmetry is a point transformation Gamma: z -> z_hat = Gamma(z)
(z = (x, u)) that maps solutions to solutions but is not in a one-parameter
group (a reflection, an inversion, ...).

Checking a candidate
--------------------
`is_discrete_symmetry` pulls the equation back: with A_ij = D_i x_hat^j, the
hatted total derivatives are D_hat_j = sum_i (A^{-1})_ji D_i; the transformed
equation is evaluated on solutions of the original one.

Hydon's method
--------------
Every symmetry Gamma maps the Lie algebra L of point symmetries to itself:
Gamma_* X_i = sum_l b_il X_l, and B = (b_il) is an automorphism of L:
        c_lm^n b_il b_jm = c_ij^k b_kn .
`automorphisms` solves these quadratic equations (small algebras). Composing
with symmetries in the identity component (inner automorphisms Ad(exp eps X))
reduces B to a few inequivalent normal forms; for each, Gamma solves the
first-order PDEs (`hydon_equations`)
        X_i(z_hat^s) = sum_l b_il zeta_l^s(z_hat) ,
where zeta_l^s is the s-th component of X_l. `solve_hydon_linear` solves them
for a linear ansatz z_hat = M z + m (Hydon 2000).
"""
import itertools

import sympy as sp

from .noether import _jet_symbols


# ----------------------------------------------------------------------
# checking a transformation
# ----------------------------------------------------------------------
def transformed_equations(system, mapping):
    """
    The equations of the system written for u_hat(x_hat), with
    (x_hat, u_hat) = mapping(x, u), as functions on the jet space of the
    original variables, reduced on solutions of the original system.

    mapping : dict {x^i: x_hat^i(x, u), ..., u^a: u_hat^a(x, u)}.
    Returns a list of expressions; all zero iff the mapping is a symmetry.
    """
    jet = system.jet
    X, U = jet.X, jet.U
    p = len(X)
    xh = [sp.sympify(mapping[v]) for v in X]
    uh = [sp.sympify(mapping[v]) for v in U]
    A = sp.Matrix(p, p, lambda i, j: jet.total_derivative(xh[j], i))
    Ainv = A.inv()

    cache = {}

    def hatted(a, J):
        J = tuple(J)
        if (a, J) in cache:
            return cache[(a, J)]
        if not any(J):
            val = uh[a]
        else:
            j = max(k for k, n in enumerate(J) if n > 0)
            prev = hatted(a, jet.add(J, j, -1))
            val = sum(Ainv[j, i] * jet.total_derivative(prev, i) for i in range(p))
        cache[(a, J)] = val
        return val

    out = []
    for (a, J0), rhs in system.equations.items():
        subs = {v: h for v, h in zip(X, xh)}
        for s in _jet_symbols(jet, rhs):
            b, J = jet.info(s)
            subs[s] = hatted(b, J)
        expr = hatted(a, J0) - rhs.subs(subs, simultaneous=True)
        out.append(system.reduce(sp.expand(sp.together(expr))))
    return out


def _is_zero(e):
    n = sp.numer(sp.together(sp.expand(e)))
    n = sp.expand(sp.powsimp(sp.expand(n), combine="exp"))
    return n == 0 or sp.simplify(n) == 0


def is_discrete_symmetry(system, mapping):
    """Does the point transformation `mapping` map solutions to solutions?"""
    return all(_is_zero(e) for e in transformed_equations(system, mapping))


def reflections(system):
    """
    All sign changes x^i -> +-x^i, u^a -> +-u^a (other than the identity)
    that are symmetries of the system.
    """
    jet = system.jet
    vs = list(jet.X) + list(jet.U)
    out = []
    for signs in itertools.product((1, -1), repeat=len(vs)):
        if all(s == 1 for s in signs):
            continue
        m = {v: s * v for v, s in zip(vs, signs)}
        if is_discrete_symmetry(system, m):
            out.append(m)
    return out


# ----------------------------------------------------------------------
# Hydon's method
# ----------------------------------------------------------------------
def _constants(algebra):
    n = algebra.n
    C = [[[0] * n for _ in range(n)] for _ in range(n)]
    for (i, j), v in algebra.structure_constants().items():
        for k in range(n):
            C[i][j][k] = v[k]
            C[j][i][k] = -v[k]
    return C


def automorphism_equations(algebra, B=None):
    """c_lm^k b_il b_jm = c_ij^l b_lk for all i < j, k. Returns (eqs, B)."""
    n = algebra.n
    if B is None:
        B = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"b{i + 1}{j + 1}"))
    C = _constants(algebra)
    eqs = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(n):
                lhs = sum(C[l][m][k] * B[i, l] * B[j, m] for l in range(n) for m in range(n))
                rhs = sum(C[i][j][l] * B[l, k] for l in range(n))
                e = sp.expand(lhs - rhs)
                if e != 0:
                    eqs.append(e)
    return eqs, B


def automorphisms(algebra):
    """
    The automorphisms of the algebra, as matrices B (row i: the image of
    X_i) with free parameters; families with det B = 0 are dropped.
    """
    eqs, B = automorphism_equations(algebra)
    sols = sp.solve(eqs, list(B), dict=True) if eqs else [{}]
    out = []
    for s in sols:
        M = B.subs(s)
        if sp.simplify(M.det()) != 0:
            out.append(M)
    return out


def is_automorphism(algebra, B):
    """Does the matrix B (row i: the image of X_i) preserve the brackets?"""
    eqs, _ = automorphism_equations(algebra, sp.Matrix(B))
    return all(sp.simplify(e) == 0 for e in eqs)


def inner_automorphism(algebra, i, eps):
    """Matrix of Ad(exp(eps X_i)) in the convention of `automorphisms`."""
    n = algebra.n
    ad = sp.zeros(n, n)          # ad X_i: X_j -> [X_i, X_j]
    C = _constants(algebra)
    for j in range(n):
        for k in range(n):
            ad[j, k] = C[i][j][k]
    return sp.simplify((-eps * ad).exp())


def hydon_equations(algebra, B, mapping):
    """
    X_i(z_hat^s) - sum_l b_il zeta_l^s(z_hat) for all i, s: zero iff the
    mapping is compatible with the automorphism B.
    """
    vs = algebra.variables
    zh = [sp.sympify(mapping[v]) for v in vs]
    hat = dict(zip(vs, zh))
    out = []
    for i, Xi in enumerate(algebra.basis):
        for s, z in enumerate(zh):
            lhs = sum(c * sp.diff(z, v) for c, v in zip(Xi, vs))
            rhs = sum(B[i, l] * sp.sympify(algebra.basis[l][s]).subs(hat, simultaneous=True)
                      for l in range(algebra.n))
            out.append(sp.expand(lhs - rhs))
    return out


def solve_hydon_linear(algebra, B, parameters=()):
    """
    Solve the Hydon equations for z_hat = M z + m (M, m constant) together
    with any symbols in B listed in `parameters`. Returns a list of mappings
    (dicts) with det M != 0, possibly containing free constants.
    """
    vs = algebra.variables
    d = len(vs)
    M = sp.Matrix(d, d, lambda i, j: sp.Symbol(f"m{i + 1}{j + 1}"))
    m0 = sp.symbols(f"n1:{d + 1}")
    mapping = {v: sum(M[s, r] * vs[r] for r in range(d)) + m0[s] for s, v in enumerate(vs)}
    eqs = []
    for e in hydon_equations(algebra, B, mapping):
        if e != 0:
            eqs.extend(sp.Poly(e, *vs).coeffs())
    unknowns = list(M) + list(m0) + list(parameters)
    sols = sp.solve(eqs, unknowns, dict=True) if eqs else [{}]
    out = []
    for s in sols:
        mp = {v: sp.expand(expr.subs(s)) for v, expr in mapping.items()}
        J = sp.Matrix(d, d, lambda i, j: sp.diff(mp[vs[i]], vs[j]))
        if sp.simplify(J.det()) != 0:
            out.append((mp, {p: s[p] for p in parameters if p in s}))
    return out


# ----------------------------------------------------------------------
# Hydon's method, automated
# ----------------------------------------------------------------------
def reduce_by_inner(algebra, B, max_steps=30):
    """
    Simplify an automorphism family B by composing with inner automorphisms
    Ad(exp eps X_k) on either side (B -> B A or A B), choosing eps to make
    one more entry zero, while keeping existing zeros. Returns the reduced B.
    """
    eps = sp.Symbol("_eps")
    n = algebra.n
    inner = [inner_automorphism(algebra, k, eps) for k in range(n)]
    B = sp.Matrix(B)

    def zeros(M):
        return {(i, j) for i in range(n) for j in range(n) if sp.simplify(M[i, j]) == 0}

    for _ in range(max_steps):
        z0 = zeros(B)
        done = False
        for A in inner:
            for M in (B * A, A * B):
                for i in range(n):
                    for j in range(n):
                        if (i, j) in z0 or not M[i, j].has(eps):
                            continue
                        for val in sp.solve(M[i, j], eps):
                            if not val.is_real and val.is_real is not None:
                                continue
                            M2 = sp.simplify(M.subs(eps, val))
                            if zeros(M2) > z0:
                                B, done = M2, True
                                break
                        if done:
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                break
        if not done:
            return B
    return B


def hydon_discrete_symmetries(system, algebra):
    """
    Hydon's method end to end, for algebras whose automorphisms reduce (by
    inner automorphisms) to a family that is diagonal up to the free
    parameters:

      1. all automorphisms B (`automorphisms`);
      2. composition with inner automorphisms (`reduce_by_inner`); free
         parameters that remain are set to zero if they occupy entries that
         inner automorphisms could clear;
      3. Hydon's equations with a linear ansatz (`solve_hydon_linear`);
      4. the conditions for the mapping to preserve the equation;
      5. one representative per sign pattern of the parameters (each
         nonzero parameter keeps its sign along the identity component),
         taken with the parameters equal to +-1, each checked with
         `is_discrete_symmetry`.

    Returns the list of mappings other than the identity, one per component
    found. This is exact for the scaling-type families it targets; for
    others it may miss components (the result is still checked).
    """
    out = []
    for B in automorphisms(algebra):
        B = reduce_by_inner(algebra, B)
        params = sorted(B.free_symbols, key=str)
        # parameters only in off-diagonal entries: set to 0 (inner-removable)
        diag = set().union(*(sp.sympify(B[i, i]).free_symbols for i in range(algebra.n)))
        B = B.subs({p: 0 for p in params if p not in diag})
        params = sorted(B.free_symbols, key=str)
        for mapping, _ in solve_hydon_linear(algebra, B, tuple(params)):
            free = sorted(set().union(*(sp.sympify(v).free_symbols for v in mapping.values()))
                          - set(algebra.variables), key=str)
            for signs in itertools.product((1, -1), repeat=len(free)):
                m = {v: sp.expand(e.subs(dict(zip(free, signs)))) for v, e in mapping.items()}
                if all(m[v] == v for v in m):
                    continue
                if m in out:
                    continue
                if is_discrete_symmetry(system, m):
                    out.append(m)
    return out
