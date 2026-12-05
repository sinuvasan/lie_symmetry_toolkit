"""
Core engine, Module 9: optimal systems of one-dimensional subalgebras.

See Chapter 9 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

Every one-dimensional subalgebra <v>, v = sum a_i X_i, gives invariant
solutions (Module 7). If v and w = Ad(g) v are related by the adjoint action
of the symmetry group, the invariant solutions of w are the images under g
of those of v, so it is enough to take one representative of each class:
an *optimal system* (Ovsiannikov; Olver 1986, sec. 3.3).

What is automated here, and what is not
---------------------------------------
* `adjoint_table`: Olver's table of Ad(exp(eps X_i)) X_j.
* `optimal_system_1d`: Olver's simplification procedure, carried out
  mechanically. Starting from the general element, it repeatedly

    - uses one Ad(exp(eps X_i)) to make one coefficient zero, if eps can be
      solved for without dividing by anything that might vanish;
    - otherwise splits into cases "a_k = 0" / "a_k != 0";
    - finally scales the remaining coefficients to +-1 with v -> lambda v and
      the adjoint maps that act diagonally.

  Every element of the algebra is equivalent to one of the representatives
  returned (the list is *complete*). It need not be *minimal*: two
  representatives may still be equivalent by a transformation the greedy
  procedure does not find (e.g. one that needs a square root). A second
  pass reduces every numerical representative again, now allowing such
  square roots, and merges what it can.
* `separate`: proves that two representatives are *not* equivalent where
  polynomial invariants of the adjoint action (computed on the whole algebra
  and on the ideals of its derived series) distinguish them. Pairs it cannot
  separate are reported, not silently assumed inequivalent.
"""

import itertools

import sympy as sp

from .algebra import LieAlgebra, _span


EPS = sp.Symbol("epsilon")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _is_nonzero(expr, conds):
    """True if expr is certainly non-zero, given the symbols in conds != 0."""
    expr = sp.sympify(expr)
    if expr == 0:
        return False
    if expr.is_number:
        return bool(expr != 0)
    num = sp.factor(sp.numer(sp.together(expr)))
    for f in sp.Mul.make_args(num):
        base = f.base if f.is_Pow else f
        if base.is_number and base != 0:
            continue
        if base.is_Symbol and base in conds:
            continue
        if isinstance(base, sp.exp):
            continue
        return False
    return True


def _acceptable(sol, conds, allow_roots):
    """A solution eps that is real and well-defined under the assumptions."""
    if sol.has(sp.I, sp.log, sp.LambertW, sp.zoo, sp.oo, sp.nan):
        return False
    if sol.is_number:
        return bool(sol.is_real)
    if any(p.exp.is_Rational and not p.exp.is_integer for p in sol.atoms(sp.Pow)):
        if not allow_roots:
            return False
    den = sp.denom(sp.together(sol))
    return den.is_number or _is_nonzero(den, conds)


def _support(v):
    return [k for k in range(len(v)) if sp.simplify(v[k]) != 0]


class _Case:
    """A branch of the case analysis: current element, assumptions, history."""

    def __init__(self, v, conds, history, params):
        self.v = sp.Matrix(v)
        self.conds = frozenset(conds)
        self.history = list(history)
        self.params = list(params)


# ----------------------------------------------------------------------
# the main class
# ----------------------------------------------------------------------
class OptimalSystem:
    """
    Optimal system of one-dimensional subalgebras of a LieAlgebra.

    >>> opt = OptimalSystem(LieAlgebra(basis, [x, t, u]))
    >>> opt.optimal_system_1d()
    """

    def __init__(self, algebra):
        if not isinstance(algebra, LieAlgebra):
            raise TypeError("expected a LieAlgebra")
        self.L = algebra
        self.n = algebra.n
        self._Ad = {}
        self._counter = itertools.count()

    # -------------------------- adjoint action ------------------------
    def Ad(self, i):
        """Matrix of Ad(exp(epsilon X_i)) (Olver's convention)."""
        if i not in self._Ad:
            self._Ad[i] = self.L.adjoint_action(i, EPS)
        return self._Ad[i]

    def adjoint_table(self):
        """n x n Matrix: entry (i, j) is Ad(exp(eps X_i)) X_j in terms of X1..Xn."""
        T = sp.zeros(self.n, self.n)
        for i in range(self.n):
            A = self.Ad(i)
            for j in range(self.n):
                col = A[:, j]
                T[i, j] = sum(sp.simplify(col[k]) * self.L.symbols[k] for k in range(self.n))
        return T

    def act(self, v, i, eps):
        """Ad(exp(eps X_i)) v for a coordinate vector v."""
        return (self.Ad(i).subs(EPS, eps) * sp.Matrix(v)).applyfunc(sp.simplify)

    def _diagonal_actions(self, support):
        """
        Generators X_i whose adjoint action on span{X_k : k in support} is
        diagonal: [X_i, X_k] = d_k X_k. Returns list of (i, {k: d_k}).
        """
        out = []
        for i in range(self.n):
            adi = self.L.ad(i)
            d, ok = {}, True
            for k in support:
                col = adi[:, k]
                for m in range(self.n):
                    if m != k and col[m] != 0:
                        ok = False
                d[k] = col[k]
            if ok and any(val != 0 for val in d.values()):
                out.append((i, d))
        return out

    # -------------------------- reduction steps -----------------------
    def _fresh(self, nonzero):
        return sp.Symbol(f"b{next(self._counter)}", real=True)

    def _single_moves(self, v, conds, allow_roots, slack=0):
        """
        All single maps Ad(exp(eps X_i)) that make one non-zero coefficient
        vanish without increasing the number of non-zero coefficients.
        Yields (score, i, eps, new_v).
        """
        support = _support(v)
        for k in support:
            for i in range(self.n):
                w = self.Ad(i) * v
                target = sp.simplify(w[k])
                if not target.has(EPS):
                    continue
                try:
                    sols = sp.solve(target, EPS)
                except NotImplementedError:
                    continue
                for sol in sols:
                    if not _acceptable(sol, conds, allow_roots):
                        continue
                    new = (w.subs(EPS, sol)).applyfunc(lambda e: sp.simplify(sp.factor(e)))
                    if any(e.has(sp.zoo, sp.nan, sp.oo) for e in new):
                        continue
                    m = len(_support(new))
                    if m > len(support) + slack:
                        continue
                    yield (m, sp.count_ops(sol), i, k), i, sol, new

    def _find_move(self, v, conds, allow_roots=False, depth=3):
        """
        Shortest sequence (at most `depth`) of single maps after which fewer
        coefficients are non-zero -- as in Olver's hand procedure, where one
        map may clear a coefficient while creating another that the next map
        removes. Returns (steps, new_v, new_conds) or None.
        """
        start = len(_support(v))
        frontier = [([], sp.Matrix(v), set(conds))]
        seen = {tuple(_support(v))}
        for _ in range(depth):
            nxt = []
            for steps, w, cw in frontier:
                # intermediate steps may create one extra term, which a
                # later step must remove again
                moves = sorted(self._single_moves(w, cw, allow_roots,
                                                  slack=start + 1 - len(_support(w))),
                               key=lambda m: m[0])
                for score, i, sol, new in moves:
                    label = f"Ad(exp({sp.sstr(sol)}*{self.L.names[i]}))"
                    if allow_roots:
                        new_c = set(cw)
                    else:
                        new, new_c = self._rename(new, cw)
                    if score[0] < start:
                        return steps + [label], new, new_c
                    key = tuple(_support(new))
                    if key not in seen:
                        seen.add(key)
                        nxt.append((steps + [label], new, new_c))
            frontier = nxt
            if not frontier:
                return None
        return None

    def _rename(self, v, conds):
        """Replace composite coefficients by fresh parameter symbols."""
        v = sp.Matrix(v)
        conds = set(conds)
        for k in range(self.n):
            e = v[k]
            if e == 0 or e.is_number or e.is_Symbol:
                continue
            nz = _is_nonzero(e, conds)
            b = self._fresh(nz)
            if nz:
                conds.add(b)
            v[k] = b
        return v, conds

    def _split_symbol(self, case):
        """Choose the coefficient symbol to split on (a_k = 0 / a_k != 0)."""
        free = [(k, case.v[k]) for k in range(self.n)
                if case.v[k].is_Symbol and case.v[k] not in case.conds]
        if not free:
            return None
        # linear invariants first (coefficients no Ad can change), then
        # symbols whose non-vanishing makes a move possible
        def score(item):
            k, s = item
            invariant = all(self.L.ad(i)[k, :] == sp.zeros(1, self.n) for i in range(self.n))
            enables = self._find_move(case.v, case.conds | {s}, depth=1) is not None
            return (not invariant, not enables, k)
        return min(free, key=score)[1]

    def _normalise(self, case):
        """
        Scale the surviving coefficients to +-1 using v -> lambda v and the
        diagonal adjoint maps. Returns a list of final cases (sign branches).
        Coefficients that cannot be scaled away become parameters a, b, ...
        (for a numerical v their values are computed instead).
        """
        v = case.v
        support = _support(v)
        if not support:
            return []
        diag = self._diagonal_actions(support)
        # effect on log|a_k|: + log|lambda| - sum_i eps_i d_ik
        rows = [{k: sp.Integer(1) for k in support}]
        rows += [{k: -d[k] for k in support} for _, d in diag]
        # normalise first the elements that the algebra acts on most, so
        # that central elements are left as parameters (X4 + a X1, not X1 + a X4)
        weight = {k: sum(1 for i in range(self.n) if self.L.ad(i)[:, k] != sp.zeros(self.n, 1))
                  for k in support}
        chosen = []
        for k in sorted(support, key=lambda k: (-weight[k], k)):
            M = sp.Matrix([[r[c] for c in chosen + [k]] for r in rows])
            if M.rank() > len(chosen):
                chosen.append(k)
        chosen.sort()
        numeric = all(sp.sympify(x).is_number for x in v)
        if numeric:
            # solve for (log|lambda|, eps_i) so that |a_k| = 1 for chosen k
            unknowns = sp.symbols(f"l0:{len(rows)}")
            eqs = [sum(unknowns[r] * rows[r][k] for r in range(len(rows)))
                   + sp.log(sp.Abs(v[k])) for k in chosen]
            sol = sp.solve(eqs, unknowns, dict=True)[0]
            sol = {u: sp.sympify(sol.get(u, u)).subs({w: 0 for w in unknowns}) for u in unknowns}
            sign = sp.sign(v[chosen[0]])
            w = sp.zeros(self.n, 1)
            for k in support:
                w[k] = sp.nsimplify(sp.simplify(sign * v[k] * sp.exp(
                    sum(sol[unknowns[r]] * rows[r][k] for r in range(len(rows))))))
            hist = case.history + [f"scale to {self.L.format_vector(w)}"]
            return [_Case(w, case.conds, hist, [])]
        signs = []
        for k in chosen[1:]:
            ratio = sp.simplify(v[k] / v[chosen[0]])
            signs.append([sp.sign(ratio)] if ratio.is_number else [sp.Integer(1), sp.Integer(-1)])
        names = iter(sp.symbols("a b c d e f", real=True))
        out = []
        for combo in itertools.product(*signs):
            w = sp.zeros(self.n, 1)
            w[chosen[0]] = 1
            for k, sgn in zip(chosen[1:], combo):
                w[k] = sgn
            params = []
            for k in support:
                if k not in chosen:
                    p = next(names)
                    w[k] = p
                    params.append((p, _is_nonzero(v[k], case.conds)))
            names = iter(sp.symbols("a b c d e f", real=True))
            hist = case.history + [f"scale to {self.L.format_vector(w)}"]
            out.append(_Case(w, case.conds, hist, params))
        return out

    # -------------------------- the procedure -------------------------
    def reduce(self, v, conds=(), allow_roots=False):
        """
        Simplify one element as far as single adjoint maps allow.
        Returns (v_reduced, history). Works for numerical or symbolic v.
        """
        v = sp.Matrix(v)
        conds = set(conds)
        history = []
        while True:
            move = self._find_move(v, conds, allow_roots)
            if move is None:
                return v, history
            steps, v, conds = move
            history.extend(steps)

    def optimal_system_1d(self, merge=True):
        """
        Representatives of all one-dimensional subalgebras up to the adjoint
        action and scaling. Returns a list of dicts with keys
          'element' : coordinate vector (may contain parameters a, a1, ...),
          'vector'  : the same as a combination of X1..Xn,
          'params'  : [(symbol, must_be_nonzero)],
          'history' : the steps that led there.
        """
        a = sp.symbols(f"A0:{self.n}", real=True)
        stack = [_Case(sp.Matrix(a), (), [], [])]
        finals = []
        while stack:
            case = stack.pop()
            move = self._find_move(case.v, case.conds)
            if move is not None:
                steps, v, conds = move
                stack.append(_Case(v, conds, case.history + steps, []))
                continue
            s = self._split_symbol(case)
            if s is not None:
                zero = case.v.subs(s, 0)
                stack.append(_Case(zero, case.conds, case.history + [f"{s} = 0"], []))
                stack.append(_Case(case.v, case.conds | {s}, case.history + [f"{s} != 0"], []))
                continue
            finals.extend(self._normalise(case))
        reps = self._second_pass(finals)
        if merge:
            reps = self._merge(reps)
        reps.sort(key=lambda c: (len(_support(c.v)), [-int(bool(x != 0)) for x in c.v]))
        return [{"element": c.v, "vector": self.L.format_vector(c.v),
                 "params": c.params, "history": c.history} for c in reps]

    def _second_pass(self, finals):
        """
        Reduce numerical representatives again, allowing square roots; drop
        those that reduce to (a multiple of) another representative.
        """
        keep = []
        for c in finals:
            if c.params:
                keep.append(c)
                continue
            w, hist = self.reduce(c.v, allow_roots=True)
            if hist:
                sub = self._normalise(_Case(w, (), c.history + hist, []))
                if len(sub) == 1:
                    c = sub[0]
            if not any(self._same(c, d) for d in keep):
                keep.append(c)
        # merge numerical representatives related by an explicit map
        merged = []
        for c in sorted(keep, key=lambda c: (bool(c.params), len(_support(c.v)))):
            if not c.params:
                hit = None
                for d in merged:
                    if d.params:
                        continue
                    cert = self.find_equivalence(c.v, d.v)
                    if cert is not None:
                        hit = (d, cert)
                        break
                if hit is not None:
                    d, (y, eps, lam) = hit
                    d.history.append(f"also covers {self.L.format_vector(c.v)}: "
                                     f"Ad(exp({sp.sstr(eps)}*({self.L.format_vector(y)}))) maps it to "
                                     f"{sp.sstr(lam)}*({self.L.format_vector(d.v)})")
                    continue
            merged.append(c)
        return merged

    def _directions(self):
        """Basis elements and X_i +- X_j: the one-parameter groups tried
        when looking for an explicit equivalence."""
        out = [self.L.unit(i) for i in range(self.n)]
        for i, j in itertools.combinations(range(self.n), 2):
            for sgn in (1, -1):
                out.append(self.L.unit(i) + sgn * self.L.unit(j))
        return out

    def _Ad_dir(self, y):
        key = tuple(y)
        if not hasattr(self, "_Ad_cache"):
            self._Ad_cache = {}
        if key not in self._Ad_cache:
            A = self.L.adjoint_action(sp.Matrix(y), EPS)
            A = A.applyfunc(lambda e: sp.simplify(e.rewrite(sp.cos)) if e.has(sp.I) else e)
            self._Ad_cache[key] = None if A.has(sp.I) else A
        return self._Ad_cache[key]

    def find_equivalence(self, v, w):
        """
        Look for one map Ad(exp(eps Y)), Y from `_directions`, with
        Ad(exp(eps Y)) v = lambda w. v, w numerical. Returns (Y, eps, lambda),
        Y as a coordinate vector
        -- an exact certificate, checked -- or None (which proves nothing).
        """
        v, w = sp.Matrix(v), sp.Matrix(w)
        k0 = next(k for k in range(self.n) if w[k] != 0)
        for y in self._directions():
            A = self._Ad_dir(y)
            if A is None:
                continue
            z = A * v
            # z parallel to w: z_k w_k0 - z_k0 w_k = 0 for all k
            eqs = [sp.simplify(z[k] * w[k0] - z[k0] * w[k]) for k in range(self.n) if k != k0]
            eqs = [e for e in eqs if e != 0]
            if not eqs or not any(e.has(EPS) for e in eqs):
                continue
            first = min((e for e in eqs if e.has(EPS)), key=sp.count_ops)
            try:
                sols = sp.solve(first, EPS)
            except NotImplementedError:
                continue
            for sol in sols:
                if not sol.is_real:
                    continue
                zz = z.subs(EPS, sol).applyfunc(sp.simplify)
                lam = sp.simplify(zz[k0] / w[k0])
                if lam != 0 and (zz - lam * w).applyfunc(sp.simplify) == sp.zeros(self.n, 1):
                    return sp.Matrix(y), sol, lam
        return None

    def representative_of(self, v, reps):
        """
        Which representative in `reps` (from optimal_system_1d) is the
        numerical element v equivalent to? Returns (index, parameter values,
        steps) or None if no explicit equivalence was found.
        """
        w, hist = self.reduce(sp.Matrix(v), allow_roots=True)
        cands = self._normalise(_Case(w, (), hist, []))
        if len(cands) != 1:
            return None
        c = cands[0]
        for idx, r in enumerate(reps):
            e = r["element"]
            params = [p for p, _ in r["params"]]
            if not params:
                if c.v == e:
                    return idx, {}, c.history
                continue
            sol = sp.solve(list(c.v - e), params, dict=True)
            for s_ in sol:
                if all(s_[p].is_real and (s_[p] != 0 or not nz)
                       for p, nz in r["params"]):
                    return idx, s_, c.history
        for idx, r in enumerate(reps):
            if not r["params"]:
                cert = self.find_equivalence(c.v, r["element"])
                if cert is not None:
                    return idx, {}, c.history + [
                        f"Ad(exp({sp.sstr(cert[1])}*({self.L.format_vector(cert[0])})))"]
        return None

    @staticmethod
    def _same(c, d):
        if c.params or d.params:
            return False
        r = sp.Matrix.hstack(c.v, d.v).rank()
        return r == 1

    def _merge(self, reps):
        """Merge 'X + a Y (a != 0)' with 'X' into 'X + a Y, a arbitrary'."""
        out = []
        for c in reps:  # identical vectors: keep the weaker conditions
            twin = next((d for d in out if d.v == c.v), None)
            if twin is None:
                out.append(c)
            else:
                twin.params = [(p, f1 and f2) for (p, f1), (_, f2) in zip(twin.params, c.params)]
        changed = True
        while changed:
            changed = False
            for c in out:
                if len(c.params) != 1 or not c.params[0][1]:
                    continue
                p = c.params[0][0]
                base = c.v.subs(p, 0)
                for d in out:
                    if d is not c and not d.params and d.v == base:
                        out.remove(d)
                        c.params = [(p, False)]
                        changed = True
                        break
                if changed:
                    break
        return out

    # -------------------------- invariants ----------------------------
    @staticmethod
    def _coordinate_symbols(m, on_subspace):
        """a1..am on the whole algebra, b1..bm on an ideal."""
        return sp.symbols(f"{'b' if on_subspace else 'a'}1:{m + 1}", real=True)

    def invariants(self, degree, subspace=None):
        """
        Polynomial invariants of the adjoint action of the given degree.
        With `subspace` (a list of coordinate vectors spanning an ideal), the
        invariants are polynomials in coordinates b_1, ..., b_m on that ideal.
        Returns a list of expressions in the symbols a1.. (or b1..).
        """
        if subspace is None:
            B = sp.eye(self.n)
        else:
            B = sp.Matrix.hstack(*subspace)
        m = B.shape[1]
        b = self._coordinate_symbols(m, subspace is not None)
        monos = sorted(sp.itermonomials(b, degree, degree), key=sp.default_sort_key)
        cs = sp.symbols(f"k0:{len(monos)}")
        P = sum(c * mo for c, mo in zip(cs, monos))
        v = B * sp.Matrix(b)
        # coordinates on the subspace: B^+ (pseudo-inverse) maps back
        Binv = (B.T * B).inv() * B.T
        eqs = []
        for i in range(self.n):
            w = Binv * (self.L.ad(i) * v)  # infinitesimal action on b
            expr = sp.expand(sum(w[r] * sp.diff(P, b[r]) for r in range(m)))
            eqs.extend(sp.Poly(expr, *b).coeffs())
        sol = sp.solve(eqs, cs, dict=True)
        sol = sol[0] if sol else {c: 0 for c in cs}
        general = sp.expand(P.subs(sol))
        free = [c for c in cs if general.has(c)]
        return [sp.factor(general.coeff(c)) for c in free]

    def _ideals(self):
        """Ideals of g: derived and lower central series, radical, centre."""
        if getattr(self, "_ideal_cache", None) is not None:
            return self._ideal_cache
        out = [self.L._all()]
        for B in (self.L.radical(), self.L.center()):
            if B and len(B) < self.n and not any(
                    len(B) == len(I) and self._contains(I, B) for I in out):
                out.append(B)
        for step in (self.L.derived_algebra, lambda A: self.L.bracket_span(self.L._all(), A)):
            A = self.L._all()
            while True:
                B = step(A)
                if not B or len(B) == len(A):
                    break
                if not any(len(B) == len(I) and self._contains(I, B) for I in out):
                    out.append(B)
                A = B
        self._ideal_cache = out
        return out

    def _contains(self, I, vectors):
        r = sp.Matrix.hstack(*I).rank()
        return all(sp.Matrix.hstack(*I, sp.Matrix(v)).rank() == r for v in vectors)

    def _chains(self):
        """Pairs (I, J), J an ideal inside I (J = [] for the zero ideal)."""
        ideals = self._ideals()
        pairs = []
        for I in ideals:
            inner = [J for J in ideals if len(J) < len(I) and self._contains(I, J)]
            pairs.append((I, []))
            pairs.extend((I, J) for J in inner)
        return pairs

    def _quotient(self, I, J):
        """
        Coordinates on I/J. Returns (coords, M): coords(v) gives the
        quotient coordinates of v in I (None if v is not in I), M[i] is the
        matrix of ad X_i on I/J.
        """
        Jm = list(J)
        Q = []
        for vec in I:
            if sp.Matrix.hstack(*(Jm + Q + [vec])).rank() > len(Jm) + len(Q):
                Q.append(vec)
        basis = sp.Matrix.hstack(*(Q + Jm))
        m = len(Q)

        def coords(v):
            v = sp.Matrix(v)
            if sp.Matrix.hstack(basis, v).rank() > basis.shape[1]:
                return None
            sol = (basis.T * basis).inv() * basis.T * v
            return sol[:m, 0]

        M = [sp.Matrix.hstack(*[coords(self.L.bracket(self.L.unit(i), q)) for q in Q])
             for i in range(self.n)]
        return coords, M, m

    def semi_invariants(self, I, J, degree):
        """
        Polynomials P(q) in quotient coordinates q on I/J that the adjoint
        action multiplies by a positive factor: X_i . P = chi_i P.
        Returns list of (P, chi, symbols). chi = 0 means a true invariant.
        """
        coords, M, m = self._quotient(I, J)
        q = sp.symbols(f"q1:{m + 1}", real=True)
        monos = sorted(sp.itermonomials(q, degree, degree), key=sp.default_sort_key)
        if not monos:
            return []
        qv = sp.Matrix(q)
        S = []
        for Mi in M:
            flow = -Mi * qv  # d q / d eps under Ad(exp(eps X_i))
            rows = []
            for mono in monos:
                image = sp.expand(sum(flow[r] * sp.diff(mono, q[r]) for r in range(m)))
                poly = sp.Poly(image, *q) if image != 0 else None
                rows.append([poly.coeff_monomial(mo) if poly else 0 for mo in monos])
            S.append(sp.Matrix(rows).T)  # columns: images of monomials
        out = []
        eigs = [list(Si.eigenvals().keys()) for Si in S]
        for chi in itertools.product(*eigs):
            if any(not c.is_real for c in chi):
                continue
            K = sp.Matrix.vstack(*[Si - c * sp.eye(len(monos)) for Si, c in zip(S, chi)])
            for vec in K.nullspace():
                P = sp.expand(sum(c * mo for c, mo in zip(vec, monos)))
                out.append((P, chi, q, coords))
        return out

    def _in(self, I, v):
        """Is v (free of parameters) in span(I)? None if v has parameters."""
        if any(e.free_symbols for e in v):
            return None
        return sp.Matrix.hstack(*I, v).rank() == sp.Matrix.hstack(*I).rank()

    def separate(self, reps, max_degree=3):
        """
        Try to prove the representatives pairwise inequivalent.

        Uses, for ideals J inside I (from the derived and lower central
        series), semi-invariants P on I/J: polynomials with
        Ad(exp(eps X_i)) P = exp(chi_i eps) P. For <v> ~ <w> (both in I) there
        must be lambda != 0 and positive c with P(w) = c lambda^d P(v) for
        every P of degree d, and c = 1 when P is a true invariant (chi = 0).
        So the zero pattern must agree, the signs must agree up to
        sign(lambda)^d, and the invariants must agree up to lambda^d.
        Returns (separated_pairs, unseparated_pairs) as index pairs; a pair
        is only reported separated when this is proved.
        """
        tests = []
        for I, J in self._chains():
            for d in range(1, max_degree + 1):
                tests.extend((d,) + item for item in self.semi_invariants(I, J, d))
        lam = sp.Symbol("lambda", real=True, nonzero=True)
        separated, unseparated = [], []
        vecs = [r["element"] for r in reps]
        for p, q in itertools.combinations(range(len(reps)), 2):
            v, w = vecs[p], vecs[q]
            mem = [(self._in(I, v), self._in(I, w)) for I in self._ideals()]
            if any(a is not None and b is not None and a != b for a, b in mem):
                separated.append((p, q))
                continue
            if any(e.free_symbols for e in list(v) + list(w)):
                unseparated.append((p, q))
                continue
            possible = []
            for sign in (1, -1):
                ok, eqs = True, []
                for d, P, chi, qs, coords in tests:
                    cv, cw = coords(v), coords(w)
                    if cv is None or cw is None:
                        continue
                    Pv = sp.simplify(P.subs(dict(zip(qs, cv))))
                    Pw = sp.simplify(P.subs(dict(zip(qs, cw))))
                    if (Pv == 0) != (Pw == 0):
                        ok = False
                        break
                    if Pv == 0:
                        continue
                    if sp.sign(Pw) != sign**d * sp.sign(Pv):
                        ok = False
                        break
                    if all(c == 0 for c in chi):
                        eqs.append(Pw - lam**d * Pv)
                if not ok:
                    continue
                if eqs:
                    sols = sp.solve(eqs, lam, dict=True)
                    ok = any(sol[lam].is_real and sp.sign(sol[lam]) == sign for sol in sols)
                possible.append(ok)
            if not any(possible):
                separated.append((p, q))
            else:
                unseparated.append((p, q))
        return separated, unseparated
