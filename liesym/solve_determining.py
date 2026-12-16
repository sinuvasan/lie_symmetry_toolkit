"""
Core engine, Module 4 (part 1): solving the determining equations.

See Chapter 4 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

Module 3 (determining_equations.py) turns an ODE into a linear,
overdetermined system of PDEs for xi(x, y) and eta(x, y). This module
solves that system, the same way you would by hand:

  1. **Integrate trivial equations.**  An equation like xi_yy = 0 says xi is
     linear in y:  xi = f1(x) + f2(x) * y.  More generally, if an equation
     reads  d^k F / dv^k = (stuff not involving F, and not depending on v),
     we can integrate it k times in v, picking up k new "constants of
     integration" that are arbitrary functions of the remaining variables.

  2. **Split.**  After substituting, an equation may depend on y explicitly
     (e.g. as a polynomial y^2 * f1''(x) + y * f2'(x) + ...) while none of
     the unknown functions depend on y any more. Then it must hold for every
     y, so each coefficient of the polynomial is separately zero.

  3. **Eliminate algebraically.**  If some unknown appears undifferentiated
     and only linearly in an equation, solve for it and substitute.

  4. **Solve linear ODEs.**  Once an equation involves a single unknown
     function of one variable, hand it to SymPy's dsolve.

  5. **Solve for constants.**  Equations involving only constants are a
     plain linear system. If such an equation still depends on x or y in a
     non-polynomial way (c1*sin(x) + c2*cos(x) = 0), it must hold at every
     point, so we evaluate it at sample points and check the result.

These rules are applied repeatedly until nothing is left. The answer is xi
and eta written in terms of a set of arbitrary constants c1, c2, ...;
differentiating with respect to each constant gives a basis of the Lie
algebra of point symmetries (one generator per constant).

This is not a complete algorithm (no general PDE solver is), but it handles
the determining equations of ODEs of order >= 2 from the standard textbook
examples. For first-order ODEs the system is underdetermined (one equation,
two unknowns) and cannot be solved in general -- that is a mathematical
fact, not a limitation of the code -- so the solver will stop with an
unsolved equation left over.
"""

import itertools

import sympy as sp
from sympy.core.function import AppliedUndef

from .determining_equations import determining_equations


def _norm(e):
    """
    Expand and merge powers of the same base. Without powsimp SymPy keeps
    u**sigma * u**(sigma - 1) apart from u**(2*sigma - 1), and an expression
    that is really zero can then look non-zero (and be divided by).
    """
    return sp.expand(sp.powsimp(sp.expand(e)))


class _System:
    """Bookkeeping for one run of the solver."""

    def __init__(self, eqs, unknowns, variables, parameters=()):
        self.variables = list(variables)
        # Arbitrary functions of the *equation* (e.g. K(u) in u_t = (K u_x)_x),
        # as opposed to unknowns of the symmetry. They are assumed non-zero,
        # but nothing else: the solver never divides by K', K - u K', etc.,
        # because those vanish for special K -- exactly the cases group
        # classification is looking for.
        self.parameters = list(parameters)
        # parameters may also be plain symbols, e.g. sigma in K = u**sigma.
        # Dividing by an expression in them is allowed, but recorded: each
        # recorded divisor, set to zero, is a candidate special case.
        self.divisors = set()
        self.eqs = list(eqs)
        # The answer we are building: original unknown -> expression.
        self.solution = {u: u for u in unknowns}
        # Current unknown functions (AppliedUndef objects) and constants.
        self.unknowns = set(unknowns)
        self.constants = []
        self._fcount = itertools.count(1)
        self._ccount = itertools.count(1)

    # -- creating fresh unknowns -------------------------------------------

    def new_function(self, args):
        """A fresh arbitrary function of `args` (or a constant if no args)."""
        if not args:
            return self.new_constant()
        f = sp.Function(f"f{next(self._fcount)}")(*args)
        self.unknowns.add(f)
        return f

    def new_constant(self):
        c = sp.Symbol(f"c{next(self._ccount)}")
        self.constants.append(c)
        return c

    # -- inspecting expressions --------------------------------------------

    def is_unknown_object(self, e):
        """Is e an unknown function, or a derivative of one?"""
        if isinstance(e, sp.Derivative):
            return e.expr in self.unknowns
        return e in self.unknowns

    def has_parameters(self, expr):
        return any(expr.has(P) for P in self.parameters)

    def has_function_parameters(self, expr):
        return any(expr.has(P) for P in self.parameters
                   if not isinstance(P, sp.Symbol))

    def safe(self, expr, record=False):
        """
        May we divide by `expr`? Yes if it contains no parameter function, or
        is a product of powers of parameter functions themselves (assumed
        non-zero) and parameter-free factors. Never if it contains a
        derivative of a parameter function, or a sum involving one.
        Factors involving only symbol parameters (e.g. sigma + 4/3) are
        allowed; with record=True they are added to self.divisors.
        """
        to_record = []
        for factor in sp.Mul.make_args(expr):
            base = factor.base if isinstance(factor, sp.Pow) else factor
            if not self.has_parameters(base):
                continue
            if base in self.parameters and not isinstance(base, sp.Symbol):
                continue
            if self.has_function_parameters(base):
                return False
            to_record.append(base)
        if record:
            self.divisors.update(sp.factor(b) for b in to_record)
        return True

    def unknowns_in(self, expr):
        return {a for a in expr.atoms(AppliedUndef) if a in self.unknowns}

    def constants_in(self, expr):
        return expr.free_symbols & set(self.constants)

    def linear_parts(self, eq):
        """
        Split a linear equation into {unknown-object: coefficient}, with the
        key 1 holding the part that involves no unknown function.
        Returns None if eq is not linear in the unknown functions.
        """
        parts = {}
        for term in sp.Add.make_args(sp.expand(eq)):
            obj = None
            coeff = sp.Integer(1)
            for factor in sp.Mul.make_args(term):
                if self.is_unknown_object(factor):
                    if obj is not None:
                        return None
                    obj = factor
                elif self.unknowns_in(factor):
                    return None  # e.g. f(x)**2 or exp(f(x))
                else:
                    coeff *= factor
            key = obj if obj is not None else sp.Integer(1)
            parts[key] = parts.get(key, 0) + coeff
        return parts

    # -- substitution -------------------------------------------------------

    def substitute(self, old, new):
        """Replace unknown function `old` by expression `new` everywhere."""
        self.unknowns.discard(old)
        self.eqs = [_norm(e.subs(old, new).doit()) for e in self.eqs]
        self.solution = {k: _norm(v.subs(old, new).doit())
                         for k, v in self.solution.items()}

    def substitute_constants(self, values):
        self.eqs = [_norm(e.subs(values)) for e in self.eqs]
        self.solution = {k: _norm(v.subs(values))
                         for k, v in self.solution.items()}
        self.constants = [c for c in self.constants if c not in values]

    # -- the individual rules -----------------------------------------------

    def clean(self):
        """Clear denominators, drop trivially-satisfied equations."""
        new = []
        for e in self.eqs:
            e = _norm(sp.numer(sp.together(_norm(e))))
            if e == 0:
                continue
            # drop overall factors that cannot vanish and carry no unknowns
            e = sp.factor_terms(e)
            indep, dep = e.as_independent(*self.unknowns, *self.constants,
                                          as_Add=False)
            if dep != 1 and indep != 0:
                # keep any factor we may not assume to be non-zero
                keep = [f for f in sp.Mul.make_args(indep)
                        if not self.safe(f, record=True)]
                e = sp.expand(dep * sp.Mul(*keep))
            if e not in new:
                new.append(e)
        self.eqs = new

    def rule_constants(self):
        """
        Equations that involve only constants and no variables: solve them
        as a linear system.
        """
        const_eqs = [e for e in self.eqs if not self.unknowns_in(e)
                     and not (e.free_symbols & set(self.variables))
                     and not self.has_function_parameters(e)]
        if not const_eqs:
            return False
        if any(self.has_parameters(e) for e in const_eqs):
            # eliminate one constant at a time, recording what we divide by
            e = const_eqs[0]
            consts = sorted(self.constants_in(e), key=str)
            if not consts:
                # e.g. (sigma + 4/3) = 0 alone: only possible for special sigma
                self.divisors.add(sp.factor(e))
                raise ValueError(f"Inconsistent unless {e} = 0")
            coeffs = {c: sp.expand(e).coeff(c) for c in consts}
            c = min(consts, key=lambda c: (self.has_parameters(coeffs[c]),
                                           sp.count_ops(coeffs[c])))
            self.safe(coeffs[c], record=True)
            value = sp.expand(-(e - coeffs[c] * c) / coeffs[c])
            self.eqs.remove(e)
            self.substitute_constants({c: value})
            return True
        consts = sorted(set().union(*(self.constants_in(e) for e in const_eqs)),
                        key=str)
        if not consts:
            raise ValueError(f"Inconsistent determining equations: {const_eqs[0]} = 0")
        sol = sp.solve(const_eqs, consts, dict=True)
        if not sol:
            raise ValueError("Inconsistent determining equations "
                             f"(no solution for {const_eqs})")
        self.eqs = [e for e in self.eqs if e not in const_eqs]
        self.substitute_constants(sol[0])
        return True

    def rule_sample(self):
        """
        An equation  c1*g1(x,y) + c2*g2(x,y) + ... + g0(x,y) = 0  involving
        only constants, that rule_split could not handle because it is not
        polynomial (e.g. c1*sin(x) + c2*cos(x) = 0). It must hold at every
        point, so evaluating it at enough sample points gives a linear system
        for the constants. The result is checked symbolically afterwards.
        """
        for e in self.eqs:
            if self.unknowns_in(e) or not (e.free_symbols & set(self.variables)) \
                    or self.has_function_parameters(e):
                continue
            consts = sorted(self.constants_in(e), key=str)
            if not consts:
                raise ValueError(f"Inconsistent determining equations: {e} = 0")
            points = [sp.Rational(p, q) for p, q in
                      [(3, 2), (5, 3), (7, 4), (11, 5), (13, 7), (17, 6),
                       (19, 8), (23, 9), (29, 10), (31, 11), (37, 12)]]
            samples = []
            for i in range(len(consts) + 3):
                vals = {v: points[(i + 3 * j) % len(points)] + j
                        for j, v in enumerate(self.variables)}
                samples.append(sp.nsimplify(e.subs(vals)))
            sol = sp.solve(samples, consts, dict=True)
            if not sol:
                raise ValueError(f"Inconsistent determining equations: {e} = 0")
            if sp.simplify(e.subs(sol[0])) != 0:
                continue  # sampling was not enough; leave the equation alone
            self.substitute_constants(sol[0])
            return True
        return False

    def rule_split(self):
        """
        If an equation depends polynomially on a variable v, but none of the
        unknowns (functions or constants) in it depend on v, every
        coefficient of the polynomial in v must vanish separately.
        """
        for i, e in enumerate(self.eqs):
            for v in self.variables:
                if v not in e.free_symbols:
                    continue
                if any(v in u.args for u in self.unknowns_in(e)):
                    continue
                if any(v in P.args and e.has(P) for P in self.parameters):
                    continue  # e.g. K(u): not polynomial in u
                try:
                    poly = sp.Poly(e, v)
                except sp.PolynomialError:
                    continue
                if poly.degree() < 1:
                    continue
                coeffs = [c for c in poly.all_coeffs() if c != 0]
                self.eqs[i:i + 1] = [sp.expand(c) for c in coeffs]
                return True
        return False

    def rule_split_functions(self):
        """
        Like rule_split, but for non-polynomial dependence on v: write the
        equation as  sum_i g_i(v) * C_i = 0  with the C_i free of v. If the
        g_i are linearly independent functions of v (their Wronskian is not
        identically zero), every C_i must vanish. Example: u**sigma * A + B = 0
        splits into A = 0, B = 0 -- but only if sigma != 0, so the factor
        sigma of the Wronskian is recorded as a divisor.
        """
        for i, e in enumerate(self.eqs):
            for v in self.variables:
                if v not in e.free_symbols:
                    continue
                if any(v in u.args for u in self.unknowns_in(e)):
                    continue
                if any(v in P.args and e.has(P) for P in self.parameters
                       if not isinstance(P, sp.Symbol)):
                    continue
                groups = {}
                for term in sp.Add.make_args(sp.expand(e)):
                    c, g = term.as_independent(v, as_Add=False)
                    groups[g] = groups.get(g, 0) + c
                if len(groups) < 2 or len(groups) > 6:
                    continue
                gs = list(groups)
                W = sp.simplify(sp.wronskian(gs, v))
                if W == 0:
                    continue
                num = sp.factor(sp.numer(sp.together(W)))
                for f in sp.Mul.make_args(num):
                    base = f.base if isinstance(f, sp.Pow) else f
                    if self.has_parameters(base) and v not in base.free_symbols:
                        self.divisors.add(sp.factor(base))
                self.eqs[i:i + 1] = [sp.expand(groups[g]) for g in gs]
                return True
        return False

    def antiderivative(self, expr, v):
        """
        Integrate `expr` with respect to v, where expr may contain derivatives
        of unknown functions:  integral of c * d^m U/dv^m  is  c * d^(m-1) U/dv^(m-1)
        (for c free of v). Returns None if this is not possible in closed form.
        """
        parts = self.linear_parts(expr)
        if parts is None:
            return None
        result = sp.Integer(0)
        for obj, coeff in parts.items():
            if obj == 1:
                term = sp.integrate(coeff, v)
                if term.has(sp.Integral):
                    return None
                result += term
                continue
            F = obj.expr if isinstance(obj, sp.Derivative) else obj
            if v not in F.args:
                # obj does not depend on v: it is a "constant" for this integral
                term = sp.integrate(coeff, v)
                if term.has(sp.Integral):
                    return None
                result += term * obj
                continue
            if v in coeff.free_symbols or not isinstance(obj, sp.Derivative) \
                    or v not in obj.variables:
                return None
            counts = dict(obj.variable_count)
            counts[v] -= 1
            spec = [(w, n) for w, n in counts.items() if n > 0]
            result += coeff * (sp.Derivative(obj.expr, *spec) if spec else obj.expr)
        return result

    def rule_integrate(self):
        """
        An equation of the form  c * d^k F/dv^k + rest = 0, where F appears
        nowhere else in the equation: integrate k times in v, picking up k
        arbitrary functions of F's other arguments. `rest` may contain other
        unknowns, provided they can be integrated in closed form (e.g. it is
        a derivative of another unknown with respect to v).
        """
        for e in self.eqs:
            parts = self.linear_parts(e)
            if parts is None:
                continue
            for obj, coeff in parts.items():
                if not isinstance(obj, sp.Derivative) or not self.safe(coeff):
                    continue
                F = obj.expr
                vars_counts = obj.variable_count
                if len(vars_counts) != 1:
                    continue  # mixed derivative: leave it for other rules
                v, k = vars_counts[0]
                rest = sp.expand(e - coeff * obj)
                if F in self.unknowns_in(rest):
                    continue
                integral = sp.expand(-rest / coeff)
                for _ in range(k):
                    integral = self.antiderivative(integral, v)
                    if integral is None:
                        break
                if integral is None:
                    continue
                if integral.has(sp.Piecewise):
                    continue  # e.g. integral of u**(sigma-1): case split needed
                # F only depends on its own arguments: the result must too
                # (otherwise e.g. F(x)'' = g(t) would give F = x**2 g(t)/2)
                if not (integral.free_symbols & set(self.variables)) <= set(F.args):
                    continue
                if any(not set(w.args) <= set(F.args)
                       for w in self.unknowns_in(integral)):
                    continue
                self.safe(coeff, record=True)
                others = tuple(a for a in F.args if a != v)
                new = sp.expand(integral) + sum(
                    v**j * self.new_function(others) for j in range(k))
                self.substitute(F, new)
                return True
        return False

    def rule_mixed(self):
        """
        A single-term equation with a *mixed* derivative, e.g. F_xt = 0 or
        F_xxy = 0. Its general solution is a sum of pieces, one per variable
        v in the derivative, each "missing" that variable:

            d^a/dv^a d^b/dw^b F = 0   ==>
            F = sum_{j<a} v^j G_j(args without v) + sum_{j<b} w^j H_j(args without w)

        (e.g. F_xt = 0 gives F = G(t, ...) + H(x, ...)).
        """
        for e in self.eqs:
            parts = self.linear_parts(e)
            if parts is None or len(parts) != 1:
                continue
            (obj,) = parts
            if not self.safe(parts[obj]):
                continue
            if not isinstance(obj, sp.Derivative) or len(obj.variable_count) < 2:
                continue
            self.safe(parts[obj], record=True)
            F = obj.expr
            new = sp.Integer(0)
            for v, k in obj.variable_count:
                others = tuple(a for a in F.args if a != v)
                new += sum(v**j * self.new_function(others) for j in range(k))
            self.substitute(F, new)
            return True
        return False

    def rule_algebraic(self):
        """
        An unknown function that appears in an equation only undifferentiated
        (and linearly, with a coefficient free of unknowns): solve for it.
        Prefer the substitution that leaves the smallest expression.
        """
        best = None
        for e in self.eqs:
            parts = self.linear_parts(e)
            if parts is None:
                continue
            for obj, coeff in parts.items():
                if obj == 1 or isinstance(obj, sp.Derivative) or not self.safe(coeff):
                    continue
                if any(isinstance(o, sp.Derivative) and o.expr == obj
                       for o in parts):
                    continue
                rest = e - coeff * obj
                new = sp.expand(-rest / coeff)
                # the replacement must not depend on more variables than obj
                if not set(new.free_symbols) & set(self.variables) <= set(obj.args):
                    continue
                if any(not set(u.args) <= set(obj.args)
                       for u in self.unknowns_in(new)):
                    continue
                size = sp.count_ops(new)
                if best is None or size < best[0]:
                    best = (size, obj, new, coeff)
        if best is None:
            return False
        self.safe(best[3], record=True)
        self.substitute(best[1], best[2])
        return True

    def rule_dsolve(self):
        """An equation in a single unknown function of one variable: dsolve it."""
        candidates = []
        for e in self.eqs:
            us = self.unknowns_in(e)
            if len(us) != 1 or self.has_function_parameters(e):
                continue
            (F,) = us
            if len(F.args) != 1:
                continue
            candidates.append((sp.ode_order(e, F), e, F))
        candidates.sort(key=lambda t: (-t[0], sp.count_ops(t[1])))
        for _, e, F in candidates:
            try:
                sols = sp.dsolve(e, F)
            except (NotImplementedError, ValueError):
                continue
            if isinstance(sols, list):
                continue
            new = sols.rhs
            # dsolve always calls its constants C1, C2, ...: rename them so
            # they do not clash with constants from earlier dsolve calls.
            renaming = {s: self.new_constant() for s in
                        sorted(new.free_symbols - set(self.variables)
                               - set(self.constants), key=str)
                        if s.name.startswith("C")}
            self.substitute(F, sp.expand(new.subs(renaming)))
            return True
        return False

    def rule_dsolve_partial(self):
        """
        An equation in a single unknown F(w, y1, ...) in which F is only
        differentiated with respect to one variable w, and the coefficients
        do not involve the other variables y: an ODE in w with the y as
        parameters. dsolve it; the integration constants become arbitrary
        functions of the y. (E.g. phi_v + 2 phi_vv = 0 gives
        phi = f1(x, t) + f2(x, t) exp(-v/2).)
        """
        candidates = []
        for e in self.eqs:
            us = self.unknowns_in(e)
            if len(us) != 1 or self.has_function_parameters(e) or self.has_parameters(e):
                continue
            (F,) = us
            if len(F.args) < 2:
                continue
            ders = [d for d in e.atoms(sp.Derivative) if d.expr == F]
            wrt = {v for d in ders for v, _ in d.variable_count}
            if len(wrt) != 1:
                continue
            (w,) = wrt
            others = [a for a in F.args if a != w]
            bare = e.subs({d: sp.Dummy() for d in ders}).subs(F, sp.Dummy())
            coeff_syms = bare.free_symbols - {w}
            if coeff_syms & set(others):
                continue
            candidates.append((max(dict(d.variable_count)[w] for d in ders), e, F, w, others))
        candidates.sort(key=lambda c: (-c[0], sp.count_ops(c[1])))
        for _, e, F, w, others in candidates:
            G = sp.Function("G_tmp")(w)
            ode = e.subs(F, G).doit()
            if ode.has(F):
                continue
            try:
                sols = sp.dsolve(ode, G)
            except (NotImplementedError, ValueError):
                continue
            if isinstance(sols, list):
                continue
            new = sols.rhs
            cs = sorted((s for s in new.free_symbols if s.name.startswith("C")
                         and s not in self.constants and s not in self.variables), key=str)
            if new.has(sp.Integral) or new.has(G):
                continue
            new = new.subs({c: self.new_function(others) for c in cs})
            self.substitute(F, sp.expand(new))
            return True
        return False

    # -- driver --------------------------------------------------------------

    def run(self, max_steps=500, verbose=False):
        rules = [self.rule_split, self.rule_constants, self.rule_sample,
                 self.rule_split_functions,
                 self.rule_integrate, self.rule_mixed, self.rule_algebraic,
                 self.rule_dsolve, self.rule_dsolve_partial]
        for _ in range(max_steps):
            self.clean()
            if not self.eqs:
                break
            for rule in rules:
                if rule():
                    if verbose:
                        print(f"{rule.__name__}: {len(self.eqs)} equations left")
                    break
            else:
                break  # no rule applies any more
        self.clean()
        return self


def solve_determining_equations(eqs, unknowns, variables, verbose=False,
                                parameters=()):
    """
    Solve a linear system of determining equations.

    Parameters
    ----------
    eqs : list of sympy expressions (each = 0)
    unknowns : list of the unknown functions, e.g. [xi(x, y), eta(x, y)]
    variables : list of the independent variables, e.g. [x, y]
    parameters : arbitrary functions appearing in the equation itself, e.g.
        [K(u)] (used for group classification, Module 6). The solver assumes
        they are non-zero but never divides by anything else built from
        them; equations it cannot resolve without such a division are
        returned in `remaining` -- these are the classifying equations.

    Returns
    -------
    solution : dict {unknown: expression in arbitrary constants c1, c2, ...
        (and possibly arbitrary functions f1, f2, ...)}
    constants : list of the arbitrary constants that appear
    remaining : list of equations the solver could not resolve
        (empty if the system was solved completely)
    """
    system = _System(eqs, unknowns, variables, parameters).run(verbose=verbose)
    used = set().union(*(v.free_symbols for v in system.solution.values()))
    constants = [c for c in system.constants if c in used]
    return system.solution, constants, system.eqs


def generator_basis(solution, constants, unknowns):
    """
    Turn a general solution xi = sum c_i xi_i, eta = sum c_i eta_i into the
    list of basis generators [(xi_1, eta_1), (xi_2, eta_2), ...].
    """
    basis = []
    for c in constants:
        gen = tuple(sp.simplify(sp.diff(solution[u], c)) for u in unknowns)
        if all(g == 0 for g in gen):
            continue
        # cosmetic: scale so the first non-zero component has no numerical
        # factor in front, e.g. (3*x**2/4, 3*x*y/2) -> (x**2, 2*x*y)
        lead = next(g for g in gen if g != 0)
        scale = sp.factor_terms(lead).as_coeff_Mul()[0]
        basis.append(tuple(sp.simplify(g / scale) for g in gen))
    basis.sort(key=lambda g: (sum(sp.count_ops(c) for c in g), str(g)))
    return basis


def lie_point_symmetries(rhs, x, y, order, verbose=False):
    """
    Find the Lie point symmetries of the ODE  y^(order) = rhs.

    This chains Module 3 (derive the determining equations) with the solver
    above and returns the basis of the symmetry algebra.

    Returns
    -------
    list of (xi, eta) pairs, one per basis generator
        X_i = xi_i(x, y) d/dx + eta_i(x, y) d/dy.

    Raises
    ------
    RuntimeError if the determining equations could not be solved
    completely (always the case for first-order ODEs).
    """
    eqs = determining_equations(rhs, x, y, order)
    xi = sp.Function("xi")(x, y)
    eta = sp.Function("eta")(x, y)
    solution, constants, remaining = solve_determining_equations(
        eqs, [xi, eta], [x, y], verbose=verbose)
    if remaining:
        raise RuntimeError(
            "Could not solve all determining equations; left over:\n  "
            + "\n  ".join(f"{e} = 0" for e in remaining))
    leftover_functions = set().union(
        *(v.atoms(AppliedUndef) for v in solution.values()))
    if leftover_functions:
        raise RuntimeError(
            "The symmetry algebra is infinite-dimensional (arbitrary "
            f"functions {leftover_functions} remain): {solution}")
    return generator_basis(solution, constants, [xi, eta])


def is_symmetry(xi, eta, rhs, x, y, order):
    """
    Independent check that X = xi d/dx + eta d/dy is a symmetry of
    y^(order) = rhs, using the Module 2 prolongation code directly:
    X^(order) (y_order - rhs) must vanish once y_order = rhs.
    """
    from .prolongation import prolong_ode_generator

    jet, etas = prolong_ode_generator(sp.sympify(xi), sp.sympify(eta), x, y, order)
    F = jet[order] - rhs
    expr = xi * sp.diff(F, x) + eta * sp.diff(F, y)
    for k in range(1, order + 1):
        expr += etas[k] * sp.diff(F, jet[k])
    return sp.simplify(expr.subs(jet[order], rhs)) == 0
