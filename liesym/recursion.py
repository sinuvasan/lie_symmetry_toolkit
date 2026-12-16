"""
Extensions (Chapter 17, part 1): recursion operators.

A *recursion operator* R of an evolution equation u_t = K maps generalized
symmetries to generalized symmetries: if Q is a characteristic, so is R Q
(Olver 1986, Ch. 5). Starting from a seed such as u_x, it generates a whole
hierarchy. Typical recursion operators are pseudo-differential:

    KdV  u_t + u u_x + u_xxx = 0 :  R = D_x^2 + (2/3) u + (1/3) u_x D_x^{-1}
    Burgers  u_t = u_xx + u u_x  :  R = D_x + u/2 + (1/2) u_x D_x^{-1}

Here an operator is given by its parts

    R Q = sum_k a_k D_x^k Q + sum_j b_j D_x^{-1}(c_j Q),

and D_x^{-1} is applied exactly when its argument is a total x-derivative
(with zero constant of integration); otherwise R Q is nonlocal and an error
is raised. `hierarchy` applies R repeatedly and checks every member with
`generalized.is_generalized_symmetry`.

Verifying that R is a recursion operator for *all* symmetries means checking
an operator identity (R_t = [K_*, R]); that is not done here -- the
hierarchy is checked member by member instead.

`derive_recursion_operator` (Chapter 18) finds R instead of taking it as
given: a weighted ansatz D_x^n + sum a_k D_x^k + sum c G D_x^{-1} gamma, with
the constants fixed by requiring R Q to be a symmetry for seed symmetries Q.
"""
from dataclasses import dataclass, field

import sympy as sp

from .conservation_laws import _integrate_direction
from .generalized import is_generalized_symmetry
from .noether import total_derivative


@dataclass
class RecursionOperator:
    """
    R Q = sum_k local[k] * D_x^k Q + sum_(b, c) in nonlocal: b * D_x^{-1}(c * Q).

    local    : dict {k: a_k}
    nonlocal : list of pairs (b, c)
    """
    system: object
    local: dict
    nonlocal_terms: list = field(default_factory=list)
    x_index: int = 0

    def inverse_dx(self, expr):
        """D_x^{-1}(expr), zero constant; ValueError if not a total x-derivative."""
        jet = self.system.jet
        expr = sp.expand(self.system.reduce(sp.expand(expr)))
        if expr == 0:
            return sp.Integer(0)
        B = _integrate_direction(jet, expr, self.x_index)
        if sp.expand(total_derivative(jet, B, self.x_index) - expr) != 0:
            raise ValueError(f"{expr} is not a total x-derivative")
        return B

    def __call__(self, Q):
        jet = self.system.jet
        Q = sp.sympify(Q)
        out = sp.Integer(0)
        for k, a in self.local.items():
            out += sp.sympify(a) * total_derivative(jet, Q, self.x_index, k)
        for b, c in self.nonlocal_terms:
            out += sp.sympify(b) * self.inverse_dx(sp.sympify(c) * Q)
        return sp.expand(self.system.reduce(sp.expand(out)))


def kdv_recursion_operator(system):
    """R = D^2 + 2u/3 + (u_x/3) D^{-1} for u_t + u u_x + u_xxx = 0."""
    jet = system.jet
    u = jet.U[0]
    x = jet.X[0]
    return RecursionOperator(system, {2: 1, 0: sp.Rational(2, 3) * u},
                             [(jet.d(u, x) / 3, 1)])


def burgers_recursion_operator(system):
    """R = D + u/2 + (u_x/2) D^{-1} for u_t = u_xx + u u_x."""
    jet = system.jet
    u = jet.U[0]
    x = jet.X[0]
    return RecursionOperator(system, {1: 1, 0: u / 2}, [(jet.d(u, x) / 2, 1)])


def hierarchy(system, R, seed, n, check=True):
    """
    [seed, R seed, R^2 seed, ...] (n + 1 characteristics). With check=True
    each is verified to be a generalized symmetry; a member whose
    D_x^{-1} is nonlocal stops the hierarchy (ValueError).
    """
    out = [sp.expand(sp.sympify(seed))]
    for _ in range(n):
        out.append(R(out[-1]))
    if check:
        for k, Q in enumerate(out):
            if not is_generalized_symmetry(system, Q):
                raise RuntimeError(f"member {k} of the hierarchy is not a symmetry: {Q}")
    return out


# ----------------------------------------------------------------------
# deriving a recursion operator from an ansatz (Chapter 18)
# ----------------------------------------------------------------------
def _evolution(system):
    jet = system.jet
    if len(jet.X) != 2 or len(jet.U) != 1 or len(system.equations) != 1:
        raise NotImplementedError("one evolution equation u_t = K in u(x, t) only")
    ((a, J), K), = system.equations.items()
    if J != (0, 1):
        raise ValueError("write the equation as u_t = K(x, u, u_x, ...)")
    return jet, jet.X[0], jet.U[0], sp.sympify(K)


def scaling_weights(system):
    """
    Weight w of u for which u_t = K is homogeneous, with D_x of weight 1
    (u_{x^j} has weight w + j). Returns (w, weight of K); ValueError when
    the monomials of K do not fix w.
    """
    jet, x, u, K = _evolution(system)
    w = sp.Symbol("w")
    weights = []
    for term in sp.Add.make_args(sp.expand(K)):
        if term.free_symbols & {x, jet.X[1]}:
            raise ValueError("K depends explicitly on x or t")
        tw = 0
        for s, e in term.as_powers_dict().items():
            inf = jet.info(s) if isinstance(s, sp.Symbol) else None
            if inf is not None:
                tw += e * (w + inf[1][0])
        weights.append(sp.expand(tw))
    sols = sp.solve([weights[0] - c for c in weights[1:]], w, dict=True)
    if len(sols) != 1 or w not in sols[0]:
        raise ValueError("the scaling weight of u is not determined by K; pass weight_u")
    wu = sols[0][w]
    return wu, sp.expand(weights[0].subs(w, wu))


def _monomials(jet, u, x, wu, W):
    """Monomials in u, u_x, u_xx, ... of weight exactly W."""
    gens = []
    j = 0
    while wu + j <= W:
        gens.append((jet.sym(0, (j, 0)), wu + j))
        j += 1
    out = []

    def rec(i, rest, mono):
        if rest == 0:
            out.append(mono)
            return
        if i == len(gens):
            return
        s, ws = gens[i]
        k = 0
        while k * ws <= rest:
            rec(i + 1, rest - k * ws, mono * s**k)
            k += 1
    if W >= 0 and wu > 0:
        rec(0, W, sp.Integer(1))
    return out


def _weight(jet, expr, wu):
    """Weight of a homogeneous expression (None if not homogeneous)."""
    ws = set()
    for term in sp.Add.make_args(sp.expand(expr)):
        tw = 0
        for s, e in term.as_powers_dict().items():
            inf = jet.info(s) if isinstance(s, sp.Symbol) else None
            if inf is not None:
                tw += e * (wu + inf[1][0])
        ws.add(sp.nsimplify(tw))
    return ws.pop() if len(ws) == 1 else None


def derive_recursion_operator(system, order, symmetries=None, cosymmetries=None,
                              weight_u=None, seeds=None):
    """
    Look for a recursion operator of u_t = K of the form

        R = D_x^n + sum_{k<n} a_k D_x^k + sum c_ij G_i D_x^{-1} gamma_j

    with n = `order`, a_k polynomials in u, u_x, ... of weight n - k
    (scaling weights from `scaling_weights`, D_x of weight 1) with unknown
    constant coefficients, G_i known symmetries (default u_x and K) and
    gamma_j cosymmetries (default: the multipliers of order 0 free of x, t),
    a pair being used when its weight is n.

    The unknown constants are fixed by requiring that R Q is a symmetry for
    each seed Q (default: u_x and K). R Q is linear in the constants, so
    this is a linear system. Returns (R, free): R a RecursionOperator with
    the solution (free parameters left as symbols), free the list of them;
    None when there is no solution.
    """
    from .conservation_laws import multipliers
    from .generalized import linearisation

    jet, x, u, K = _evolution(system)
    t = jet.X[1]
    if weight_u is None:
        weight_u, _ = scaling_weights(system)
    wu = sp.nsimplify(weight_u)
    ux = jet.d(u, x)
    if symmetries is None:
        symmetries = [ux, K]
    if cosymmetries is None:
        basis, _ = multipliers(system, 0)
        cosymmetries = [m[0] for m in basis if not (sp.sympify(m[0]).free_symbols & {x, t})]
    if seeds is None:
        seeds = [ux, K]

    unknowns = []
    local = {order: sp.Integer(1)}
    for k in range(order):
        terms = []
        for m in _monomials(jet, u, x, wu, order - k):
            c = sp.Symbol(f"a{k}_{len(terms)}")
            unknowns.append(c)
            terms.append(c * m)
        if terms:
            local[k] = sum(terms)
    nonlocal_terms = []
    for G in symmetries:
        wG = _weight(jet, G, wu)
        for g in cosymmetries:
            wg = _weight(jet, g, wu) if g.free_symbols else 0
            if wG is None or wg is None or wG - 1 + wg != order:
                continue
            c = sp.Symbol(f"c{len(nonlocal_terms)}")
            unknowns.append(c)
            nonlocal_terms.append((c * G, g))

    R = RecursionOperator(system, local, nonlocal_terms)
    eqs = []
    for Q in seeds:
        RQ = R(Q)                                 # ValueError if nonlocal
        for e in linearisation(system, RQ):
            e = sp.expand(sp.numer(sp.together(e)))
            if e == 0:
                continue
            syms = sorted(set(_jet_symbols_of(jet, e)) | {x, t}, key=str)
            eqs.extend(sp.Poly(e, *syms).coeffs())
    if not eqs:
        return R, unknowns
    if not unknowns:
        return None                     # D_x^n alone does not work
    sol = sp.linsolve(eqs, unknowns)
    if sol == sp.EmptySet:
        return None
    (values,) = sol
    sub = dict(zip(unknowns, values))
    free = sorted(set().union(*[sp.sympify(v).free_symbols for v in values]) & set(unknowns),
                  key=str)
    local = {k: sp.expand(sp.sympify(a).subs(sub)) for k, a in local.items()}
    local = {k: a for k, a in local.items() if a != 0}
    nonlocal_terms = [(sp.expand(b.subs(sub)), c) for b, c in nonlocal_terms]
    nonlocal_terms = [(b, c) for b, c in nonlocal_terms if b != 0]
    return RecursionOperator(system, local, nonlocal_terms), free


def _jet_symbols_of(jet, expr):
    from .noether import _jet_symbols
    return _jet_symbols(jet, expr)
