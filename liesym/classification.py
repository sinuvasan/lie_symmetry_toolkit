"""
Core engine, Module 6: group classification.

See Chapter 6 of the companion book (lie_symmetry_book/) for the theory
and hand-worked examples behind this code.

Many equations of physics contain an arbitrary function or parameter: the
nonlinear diffusion equation

    u_t = (K(u) u_x)_x,

the nonlinear wave equation u_tt = (c(u)^2 u_x)_x, Emden-Fowler y'' = x^n y^m,
and so on. Group classification asks: for which choices of the arbitrary
element does the equation have *more* symmetries than in general?

The answer has two parts.

  * The **kernel** (principal Lie algebra): symmetries admitted for *every*
    choice. At a given point, K(u), K'(u), K''(u), ... can take any values
    independently, while the infinitesimals xi, phi of a kernel symmetry do
    not know which K we picked. So we may treat K, K', K'', ... as
    independent symbols k0, k1, k2, ... and split the determining equations
    in them as well.

  * The **extensions**: special choices of K with extra symmetries. While
    solving the determining equations with K left arbitrary, we may divide
    by K (the equation would degenerate if K = 0) but never by K', K - u K',
    ...: those vanish for special K, and dividing would silently discard
    exactly the cases we are looking for. The equations that cannot be
    resolved without such a division are the **classifying equations**.

For a family with a *symbolic parameter* (e.g. K = u**sigma) the solver may
divide by expressions in sigma, but records each one; every root of a
recorded divisor (sigma = 0, sigma = -4/3, ...) is a candidate special case
and is examined separately. This finds the special parameter values
automatically.
"""

import sympy as sp
from sympy.core.function import AppliedUndef

from .solve_determining import _System, generator_basis


def _solve(system, parameters=(), verbose=False, extra_variables=(), eqs=None):
    """Run the Module 4 solver on a PDESystem's determining equations."""
    xis, phis = system.unknowns()
    unknowns = xis + phis
    if eqs is None:
        eqs = system.determining_equations(xis, phis)
    variables = system.jet.X + system.jet.U + list(extra_variables)
    solver = _System(eqs, unknowns, variables, parameters).run(verbose=verbose)
    return solver, unknowns


def _basis(solver, unknowns):
    used = set().union(*(v.free_symbols for v in solver.solution.values()))
    constants = [c for c in solver.constants if c in used]
    return generator_basis(solver.solution, constants, unknowns)


def kernel(system, K, verbose=False):
    """
    The kernel of the symmetry algebra: generators admitted for every choice
    of the arbitrary function K (an applied function such as K(u)).

    Returns a list of generators (xi^1, ..., xi^p, phi^1, ..., phi^q).
    """
    xis, phis = system.unknowns()
    eqs = system.determining_equations(xis, phis)
    # replace K, K', K'', ... by independent symbols k0, k1, k2, ...
    (v,) = K.args
    order = max([d.derivative_count for e in eqs
                 for d in e.atoms(sp.Derivative) if d.expr == K] + [0])
    ks = sp.symbols(f"k0:{order + 1}")
    subs = [(sp.Derivative(K, (v, n)), ks[n]) for n in range(order, 0, -1)]
    subs.append((K, ks[0]))
    eqs = [sp.expand(e.subs(subs)) for e in eqs]
    solver, unknowns = _solve(system, verbose=verbose, extra_variables=ks, eqs=eqs)
    if solver.eqs:
        raise RuntimeError("could not solve the kernel equations:\n  "
                           + "\n  ".join(f"{e} = 0" for e in solver.eqs))
    return _basis(solver, unknowns)


def classifying_equations(system, K, verbose=False):
    """
    Solve the determining equations as far as possible with K arbitrary.

    Returns (solution, remaining): the infinitesimals in terms of whatever
    unknown functions are left, and the classifying equations -- the ones
    that involve K and cannot be solved without assuming something about K.
    """
    solver, unknowns = _solve(system, parameters=[K], verbose=verbose)
    return {u: solver.solution[u] for u in unknowns}, solver.eqs


def symmetries_with_divisors(system, parameter, verbose=False):
    """
    Symmetries of an equation containing a symbolic parameter, valid for
    generic values of it, together with the set of expressions in the
    parameter that the solver divided by (each root is a candidate special
    case).
    """
    try:
        solver, unknowns = _solve(system, parameters=[parameter], verbose=verbose)
    except ValueError:
        # "inconsistent unless ... = 0": no generic solution beyond trivial
        raise
    if solver.eqs:
        raise RuntimeError("could not solve the determining equations:\n  "
                           + "\n  ".join(f"{e} = 0" for e in solver.eqs))
    return _basis(solver, unknowns), solver.divisors


def classify_parameter(build, parameter, verbose=False):
    """
    Group classification for a one-parameter family of equations.

    Parameters
    ----------
    build : function taking a value of the parameter (a sympy expression,
        possibly the symbol itself) and returning a PDESystem.
    parameter : the sympy Symbol.

    Returns
    -------
    dict {value: basis}, where the key `parameter` itself stands for the
    generic case and the other keys are the special values found.
    """
    basis, divisors = symmetries_with_divisors(build(parameter), parameter, verbose)
    cases = {parameter: basis}
    special = set()
    for d in divisors:
        for root in sp.solve(d, parameter):
            if root.is_real is not False and not root.free_symbols:
                special.add(sp.nsimplify(root))
    for value in sorted(special, key=lambda r: float(r)):
        system = build(value)
        special_basis, infinite = system.symmetries(verbose=verbose)
        cases[value] = (special_basis, infinite) if infinite else special_basis
    return cases


def extension(full_basis, kernel_basis):
    """
    The generators in `full_basis` that are not in the span of
    `kernel_basis` (over the constants). Returns a list of generators.
    """
    def independent(vecs):
        """Rank over the constants, from values at several generic points."""
        if not vecs:
            return 0
        symbols = sorted(set().union(*(c.free_symbols for g in vecs for c in g)),
                         key=str)
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        points = [{s: sp.Rational(primes[(i + 3 * k) % 12], primes[(2 * i + k + 1) % 12]) + i
                   for k, s in enumerate(symbols)} for i in range(6)]
        rows = [[sp.nsimplify(c.subs(pt)) for pt in points for c in g] for g in vecs]
        return sp.Matrix(rows).rank()

    extra = []
    current = list(kernel_basis)
    for g in full_basis:
        if independent(current + [g]) > independent(current):
            extra.append(g)
            current.append(g)
    return extra


def classification_table(cases, parameter):
    """
    Summarise classify_parameter's result: a list of rows
    (value, dimension, has_infinite_part, is_extension), where is_extension
    says whether this special value really gives more symmetries than the
    generic case (some candidate values turn out to give nothing new).
    """
    def split(v):
        return v if isinstance(v, tuple) else (v, None)

    generic_basis, _ = split(cases[parameter])
    n0 = len(generic_basis)
    rows = [(parameter, n0, False, False)]
    for value, v in cases.items():
        if value == parameter:
            continue
        basis, infinite = split(v)
        rows.append((value, len(basis), infinite is not None,
                     len(basis) > n0 or infinite is not None))
    return rows
