"""
Module 16: a validation library of worked examples.

Each case recomputes a result that is known from the literature (or derived
by hand in the companion book) and compares it with the expected value. Run

    python -m liesym.validation

for a table, or call `run()` / `report()`. The test suite runs every case.

A case is a `Case(name, module, compute, expected, source)`: `compute()`
returns a value (usually a count or a set) and the case passes if it equals
`expected`.
"""
import time
from dataclasses import dataclass
from typing import Any, Callable

import sympy as sp

x, t, u, y, eps = sp.symbols("x t u y epsilon")


@dataclass
class Case:
    name: str
    module: int
    compute: Callable[[], Any]
    expected: Any
    source: str


def _evolution(rhs):
    from .pde import PDESystem
    S = PDESystem([x, t], [u])
    S.set_equations({S.jet.d(u, t): rhs(S.jet)})
    return S


def _kdv():
    return _evolution(lambda j: -u * j.d(u, x) - j.d(u, x, x, x))


def _burgers():
    return _evolution(lambda j: j.d(u, x, x) + u * j.d(u, x))


def _heat():
    return _evolution(lambda j: j.d(u, x, x))


KDV_BASIS = [(1, 0, 0), (0, 1, 0), (t, 0, 1), (x, 3 * t, -2 * u)]


# ----------------------------------------------------------------------
# the cases
# ----------------------------------------------------------------------
def _ode_dim(rhs, order):
    from .solve_determining import lie_point_symmetries
    return len(lie_point_symmetries(rhs, x, y, order))


def _pde_dim(S):
    basis, infinite = S.symmetries()
    return len(basis), infinite is not None


def _mkdv():
    return _evolution(lambda j: -u**2 * j.d(u, x) - j.d(u, x, x, x))


def _kdv_optimal():
    from .algebra import LieAlgebra
    from .optimal_system import OptimalSystem
    basis = [(0, 1, 0), (1, 0, 0), (t, 0, 1), (x, 3 * t, -2 * u)]
    O = OptimalSystem(LieAlgebra(basis, [x, t, u]))
    return len(O.optimal_system_1d())


def _kdv_algebra():
    from .algebra import LieAlgebra
    L = LieAlgebra(KDV_BASIS, [x, t, u])
    return (L.is_solvable(), L.is_nilpotent())


def _kdv_multipliers():
    from .conservation_laws import multipliers
    basis, infinite = multipliers(_kdv(), order=2)
    return len(basis)


def _free_particle_noether():
    from .noether import noether_symmetries
    from .pde import Jet
    q = sp.Symbol("q")
    J = Jet([t], [q])
    found, _ = noether_symmetries(J, J.d(q, t)**2 / 2)
    return sorted(str(r["gauge"][0]) for r in found)


def _kdv_fifth_order():
    from .generalized import kind, polynomial_symmetries
    S = _kdv()
    j = S.jet
    found = polynomial_symmetries(S, [u] + [j.d(u, *[x] * k) for k in range(1, 6)], 3)
    return sorted(kind(S, m) for m in found)


def _ode3_contact():
    from .generalized import generalized_symmetries, kind
    from .pde import PDESystem
    S = PDESystem([x], [u])
    S.set_equations({S.jet.d(u, x, x, x): 0})
    basis, _ = generalized_symmetries(S, order=1)
    kinds = [kind(S, m) for m in basis]
    return (kinds.count("point"), kinds.count("contact"))


def _nld_potential():
    from .pde import PDESystem
    from .potential import potential_symmetries
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t): j.total_derivative(u**-2 * j.d(u, x), 0)})
    found, infinite = potential_symmetries(S, u, -u**-2 * j.d(u, x))
    return sum(f["kind"] == "potential" for f in found)


def _nagumo_nonclassical():
    from .nonclassical import nonclassical_symmetries, polynomial_ansatz
    a = sp.Symbol("a")
    S = _evolution(lambda j: j.d(u, x, x) + u * (1 - u) * (u - a))
    xi, cx = polynomial_ansatz(u, 1, "p")
    phi, cp = polynomial_ansatz(u, 3, "q")
    return sum(not r["classical"] for r in nonclassical_symmetries(S, xi, phi, cx + cp))


def _kdv_reflections():
    from .discrete import reflections
    return [tuple(m.values()) for m in reflections(_kdv())]


def _heat_appell():
    from .discrete import is_discrete_symmetry
    return is_discrete_symmetry(_heat(), {x: x / t, t: -1 / t,
                                          u: sp.sqrt(t) * sp.exp(x**2 / (4 * t)) * u})


def _kdv_variational():
    from .noether import variational_subalgebra
    from .pde import Jet
    v = sp.Symbol("v")
    J = Jet([x, t], [v])
    vx, vt, vxx = J.d(v, x), J.d(v, t), J.d(v, x, x)
    L = vx * vt / 2 + vx**3 / 6 - vxx**2 / 2
    gens = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (t, 0, x), (x, 3 * t, -v)]
    basis = variational_subalgebra(J, L, gens)
    return len(basis)


def _approx_heat_u2():
    from .approximate import approximate_symmetries
    heat_basis = [(1, 0, 0), (0, 1, 0), (0, 0, u), (x, 2 * t, 0), (2 * t, 0, -x * u),
                  (4 * x * t, 4 * t**2, -(x**2 + 2 * t) * u)]
    return len(approximate_symmetries(_heat(), u**2, eps, heat_basis))


def _kdv_hierarchy_orders():
    from .generalized import order
    from .recursion import hierarchy, kdv_recursion_operator
    S = _kdv()
    return [order(S, Q) for Q in hierarchy(S, kdv_recursion_operator(S), S.jet.d(u, x), 3)]


def _nagumo_general():
    from .nonclassical import nonclassical_symmetries_general
    a = sp.Symbol("a")
    S = _evolution(lambda j: j.d(u, x, x) + u * (1 - u) * (u - a))
    return sum(1 for r in nonclassical_symmetries_general(S)
               if not r["remaining"] and r["classical"] is False)


def _kdv_hydon():
    from .algebra import LieAlgebra
    from .discrete import hydon_discrete_symmetries
    L = LieAlgebra(KDV_BASIS, [x, t, u])
    return [tuple(m.values()) for m in hydon_discrete_symmetries(_kdv(), L)]


def _approx_second_order():
    from .approximate import approximate_symmetries
    heat_basis = [(0, 0, u)]
    S = _heat()
    (r,) = approximate_symmetries(S, S.jet.d(u, x)**2, eps, heat_basis, order=2)
    return r["corrections"]


def _two_potentials():
    from .pde import PDESystem
    from .potential import multi_potential_symmetries
    S = PDESystem([x, t], [u])
    j = S.jet
    S.set_equations({j.d(u, t): j.total_derivative(u**-2 * j.d(u, x), 0)})
    laws = [(u, -u**-2 * j.d(u, x)), (x * u, -x * u**-2 * j.d(u, x) - 1 / u)]
    found, _, _ = multi_potential_symmetries(S, laws)
    return sum(len(f["uses"]) == 2 for f in found)


def _pkdv_generalized_noether():
    from .noether import generalized_noether_symmetries
    from .pde import PDESystem
    v = sp.Symbol("v")
    S = PDESystem([x, t], [v])
    j = S.jet
    vx, vt, vxx = j.d(v, x), j.d(v, t), j.d(v, x, x)
    S.set_equations({j.d(v, x, t): -vx * vxx - j.d(v, x, x, x, x)})
    found, _ = generalized_noether_symmetries(
        S, vx * vt / 2 + vx**3 / 6 - vxx**2 / 2,
        variables=[j.sym(0, (n, 0)) for n in range(1, 6)], degree=3)
    return sorted(r["kind"] for r in found)


def _damped_oscillator_lagrangian():
    from .inverse import find_lagrangians
    from .pde import Jet
    k = sp.Symbol("k")
    J = Jet([x], [y])
    ((M, L),) = find_lagrangians(J, J.d(y, x, x) + k * J.d(y, x) + y)
    return sp.simplify(M), sp.simplify(L - M * (y**2 - J.d(y, x)**2) / 2) == 0


def _mkdv_recursion():
    from .recursion import derive_recursion_operator
    S = _evolution(lambda j: j.d(u, x, x, x) + 6 * u**2 * j.d(u, x))
    R, free = derive_recursion_operator(S, 2)
    return R.local, R.nonlocal_terms, free



def _fractional_diffusion():
    from .fractional import FractionalEquation
    eq = FractionalEquation([x], t, u, sp.Symbol("alpha", positive=True))
    basis, inf = eq.set_rhs(eq.jet.d(u, x, x)).symmetries()
    return len(basis), inf is not None


def _fractional_kdv_scaling():
    from .fractional import FractionalEquation
    al = sp.Symbol("alpha", positive=True)
    eq = FractionalEquation([x], t, u, al)
    eq.set_rhs(-u * eq.jet.d(u, x) - eq.jet.d(u, x, x, x))
    basis, _ = eq.symmetries()
    return len(basis), eq.is_symmetry((x, 3 * t / al, -2 * u)), eq.is_symmetry((0, 1, 0))



def _fractional_diffusion_laws():
    from .fractional import FractionalEquation
    from .fractional_conservation import check_on_solution, conservation_laws
    al = sp.Symbol("alpha", positive=True)
    eq = FractionalEquation([x], t, u, al)
    eq.set_rhs(eq.jet.d(u, x, x))
    sol = x**2 * t**(al - 1) / sp.gamma(al) + 2 * t**(2 * al - 1) / sp.gamma(2 * al)
    laws = conservation_laws(eq)
    return len(laws), all(check_on_solution(eq, law, sol) for law in laws)



def _fractional_kepler_noether():
    from .fractional_noether import FractionalLagrangian
    q1, q2 = sp.symbols("q1 q2")
    F = FractionalLagrangian(t, [q1, q2], sp.Symbol("alpha", positive=True))
    F.set_lagrangian((F.D(q1)**2 + F.D(q2)**2) / 2 + 1 / sp.sqrt(q1**2 + q2**2))
    basis, _ = F.noether_symmetries()
    return basis, sp.expand(F.classical_check(basis[0]))



def _fractional_burgers_invariant_solution():
    from .fractional import FractionalEquation
    from .fractional_reduction import power_solutions, similarity_reduction
    x, u = sp.symbols("x u")
    al = sp.Symbol("alpha", positive=True)
    eq = FractionalEquation([x], t, u, al)
    eq.set_rhs(eq.jet.d(u, x, x) + u * eq.jet.d(u, x))
    (f, sol), = power_solutions(similarity_reduction(eq, (x, 2 * t / al, -u)))
    return sp.simplify(sol - sp.gamma(1 - al) / sp.gamma(1 - 2 * al) * x * t**(-al)) == 0


def _caputo_loses_projective():
    from .fractional import fractional_symmetries
    u = sp.Symbol("u")
    al = sp.Symbol("alpha", positive=True)
    p = (1 + al) / (1 - al)
    rl, _ = fractional_symmetries([], t, u, al, u**p)
    cap, _ = fractional_symmetries([], t, u, al, u**p, derivative="caputo")
    return len(rl), len(cap)



def _fractional_classification_minus_four_thirds():
    from .fractional_classification import classification_table, classify_parameter, nonlinear_diffusion
    x, u = sp.symbols("x u")
    al, sg = sp.Symbol("alpha", positive=True), sp.Symbol("sigma")
    rows = classification_table(classify_parameter(
        lambda v: nonlinear_diffusion(u**v, [x], t, u, al), sg), sg)
    return [r[3] for r in rows if r[0] == sp.Rational(-4, 3)][0]


def _fractional_phi_t_law():
    from .fractional import FractionalEquation
    from .fractional_conservation import adjoint_substitutions, check_on_solution, conserved_vector
    x, u = sp.symbols("x u")
    al = sp.Symbol("alpha", positive=True)
    eq = FractionalEquation([x], t, u, al)
    eq.set_rhs(eq.jet.d(u, x, x))
    phi = adjoint_substitutions(eq, levels=1)[0][0]
    sol = x**2 * t**(al - 1) / sp.gamma(al) + 2 * t**(2 * al - 1) / sp.gamma(2 * al)
    return check_on_solution(eq, conserved_vector(eq, (0, 0, u), phi), sol)


def _fractional_free_particle_scaling():
    from .fractional_noether import FractionalLagrangian
    q = sp.Symbol("q")
    F = FractionalLagrangian(t, [q], sp.Symbol("alpha", positive=True))
    F.set_lagrangian(F.D(q)**2 / 2)
    g = next(g for g in F.noether_symmetries_extended() if g["tau"] == t)
    return sp.expand(F.classical_check_extended(g))


def _l1_order():
    import numpy as np
    from .fractional import FractionalEquation
    from .fractional_numerics import max_error, solve
    x, u = sp.symbols("x u")
    al = sp.Symbol("alpha", positive=True)
    e = FractionalEquation([x], t, u, al, "caputo")
    e.set_rhs(e.jet.d(u, x, x) - 2 + 2 * t**(2 - al) / sp.gamma(3 - al))
    errs = [max_error(*solve(e, 0, 1, 1, 16, M, x**2, t**2, 1 + t**2,
                             alpha_value=sp.Rational(1, 2)), x**2 + t**2, x, t) for M in (20, 40)]
    return bool(1.3 < np.log2(errs[0] / errs[1]) < 1.7)


def _fractional_system_rotation():
    from .fractional_systems import FractionalSystem
    x, u, v = sp.symbols("x u v")
    S = FractionalSystem([x], t, [u, v], sp.Symbol("alpha", positive=True))
    S.set_rhs([-S.jet.d(v, x, x), S.jet.d(u, x, x)])
    return (0, 0, v, -u) in S.symmetries()[0]


CASES = [
    Case("y'' = 0: point symmetries", 4, lambda: _ode_dim(sp.Integer(0), 2), 8,
         "Olver (1986), Ch. 2: sl(3)"),
    Case("y''' = 0: point symmetries", 4, lambda: _ode_dim(sp.Integer(0), 3), 7,
         "Olver (1986); Hydon (2000)"),
    Case("Ermakov-Pinney y'' = y^-3: point symmetries", 4,
         lambda: _ode_dim(y**-3, 2), 3, "sl(2); Hydon (2000)"),
    Case("heat equation: dimension, infinite part", 5, lambda: _pde_dim(_heat()), (6, True),
         "Olver (1986), Ch. 2"),
    Case("Burgers: dimension", 5, lambda: _pde_dim(_burgers()), (5, False),
         "Olver (1986), Ch. 2"),
    Case("KdV: dimension", 5, lambda: _pde_dim(_kdv()), (4, False),
         "Olver (1986), Ch. 2"),
    Case("mKdV: dimension", 5, lambda: _pde_dim(_mkdv()), (3, False),
         "translations and scaling"),
    Case("KdV algebra: solvable, not nilpotent", 8, _kdv_algebra, (True, False),
         "Book, Chapter 8"),
    Case("KdV: optimal system of 1-d subalgebras", 9, _kdv_optimal, 6,
         "Book, Chapter 9; Olver (1986), Ch. 3"),
    Case("potential KdV: variational symmetries", 10, _kdv_variational, 4,
         "Book, Chapter 10 (all but the scaling)"),
    Case("free particle: Noether symmetries and gauges", 10, _free_particle_noether,
         ["0", "0", "0", "q", "q**2/2"], "Book, Chapter 10; Olver (1986), Ch. 4"),
    Case("KdV: multipliers of order <= 2", 11, _kdv_multipliers, 4,
         "mass, momentum, energy, Galilean law"),
    Case("u_t = (u^-2 u_x)_x: potential symmetries", 12, _nld_potential, 2,
         "Bluman, Reid & Kumei (1988)"),
    Case("y''' = 0: point / contact characteristics", 13, _ode3_contact, (7, 3),
         "10-dimensional contact algebra"),
    Case("KdV: polynomial characteristics (degree <= 3)", 13, _kdv_fifth_order,
         ["generalized", "point", "point"], "Olver (1986), Ch. 5"),
    Case("Nagumo: nonclassical symmetries", 14, _nagumo_nonclassical, 2,
         "Nucci & Clarkson (1992)"),
    Case("KdV: sign-change symmetries", 15, _kdv_reflections, [(-x, -t, u)],
         "Hydon (2000)"),
    Case("heat: Appell inversion", 15, _heat_appell, True, "Appell transformation"),
    Case("u_t = u_xx + eps u^2: stable symmetries", 15, _approx_heat_u2, 3,
         "Baikov, Gazizov & Ibragimov (1989)"),
    Case("KdV hierarchy from u_x: orders", 17, _kdv_hierarchy_orders, [1, 3, 5, 7],
         "Olver (1986), Ch. 5"),
    Case("Nagumo, general coefficients: nonclassical", 17, _nagumo_general, 2,
         "Nucci & Clarkson (1992)"),
    Case("KdV: Hydon's method, automated", 17, _kdv_hydon, [(-x, -t, u)], "Hydon (2000)"),
    Case("u_t = u_xx + eps u_x^2: u d_u to O(eps^2)", 17, _approx_second_order,
         [(0, 0, -u**2 / 2), (0, 0, u**3 / 6)], "(1 - e^{-eps u})/eps, from w = e^{eps u}"),
    Case("u_t = (u^-2 u_x)_x, two potentials: symmetries using both", 17, _two_potentials, 2,
         "Book, Chapter 17"),
    Case("potential KdV: generalized Noether symmetries (degree <= 3)", 18,
         _pkdv_generalized_noether, ["generalized", "generalized", "point", "point"],
         "mass, momentum, energy and the next KdV law; Book, Chapter 18"),
    Case("damped oscillator: multiplier and Lagrangian", 18, _damped_oscillator_lagrangian,
         (sp.exp(sp.Symbol("k") * x), True), "Caldirola-Kanai Lagrangian; Book, Chapter 18"),
    Case("mKdV: recursion operator derived", 18, _mkdv_recursion,
         ({2: 1, 0: 4 * u**2}, [(4 * sp.Symbol("u_x"), u)], []),
         "R = D^2 + 4u^2 + 4u_x D^-1 u; Book, Chapter 18"),
    Case("time-fractional diffusion: dimension, infinite part", 19, _fractional_diffusion,
         (3, True), "Gazizov, Kasatkin & Lukashchuk (2009)"),
    Case("time-fractional KdV: scaling, no time translation", 19, _fractional_kdv_scaling,
         (2, True, False), "Book, Chapter 19"),
    Case("time-fractional diffusion: conservation laws, exact check", 20,
         _fractional_diffusion_laws, (6, True), "Lukashchuk (2015); Book, Chapter 20"),
    Case("fractional Kepler: rotation, angular momentum at alpha = 1", 21,
         _fractional_kepler_noether,
         ([(-sp.Symbol("q2"), sp.Symbol("q1"))],
          sp.Symbol("q1") * sp.Symbol("q2_t") - sp.Symbol("q1_t") * sp.Symbol("q2")),
         "Frederico & Torres (2007); Book, Chapter 21"),
    Case("fractional Burgers: invariant solution c x t^-alpha", 22,
         _fractional_burgers_invariant_solution, True,
         "Buckwar & Luchko (1998); Book, Chapter 22"),
    Case("D^alpha u = u^((1+alpha)/(1-alpha)): RL 2 symmetries, Caputo 1", 23,
         _caputo_loses_projective, (2, 1), "Book, Chapter 23"),
    Case("fractional phi(x, t) law with the J term (diffusion)", 20,
         _fractional_phi_t_law, True, "Lukashchuk (2015); Book, Chapter 20"),
    Case("fractional free particle: time scaling, alpha = 1 limit", 21,
         _fractional_free_particle_scaling,
         sp.Symbol("q") * sp.Symbol("q_t") / 2 - t * sp.Symbol("q_t")**2 / 2, "Book, Chapter 21"),
    Case("D^alpha u = (u^sigma u_x)_x: sigma = -4/3 adds x^2 d_x - 3xu d_u", 24,
         _fractional_classification_minus_four_thirds,
         [(sp.Symbol("x")**2, 0, -3 * sp.Symbol("u") * sp.Symbol("x"))], "Book, Chapter 24"),
    Case("L1 scheme: order 2 - alpha on a smooth solution", 25, _l1_order, True,
         "Book, Chapter 25"),
    Case("fractional system u, v: rotation v d_u - u d_v", 26,
         _fractional_system_rotation, True, "Book, Chapter 26"),
]


# ----------------------------------------------------------------------
# running
# ----------------------------------------------------------------------
def run(cases=None, verbose=False):
    """Run the cases; returns a list of dicts with the outcome of each."""
    out = []
    for c in cases or CASES:
        t0 = time.time()
        try:
            got = c.compute()
            ok = got == c.expected
            error = None
        except Exception as e:     # a failure is reported, not raised
            got, ok, error = None, False, f"{type(e).__name__}: {e}"
        r = {"case": c, "got": got, "passed": ok, "error": error, "seconds": time.time() - t0}
        out.append(r)
        if verbose:
            print(_line(r))
    return out


def _line(r):
    c = r["case"]
    status = "ok  " if r["passed"] else "FAIL"
    extra = "" if r["passed"] else f"   expected {c.expected!r}, got {r['got']!r} {r['error'] or ''}"
    return f"{status} M{c.module:<2d} {c.name:<48s} {r['seconds']:5.1f}s{extra}"


def report(results=None):
    """A plain-text table of the results."""
    results = results if results is not None else run()
    lines = [_line(r) for r in results]
    n = sum(r["passed"] for r in results)
    lines.append(f"{n}/{len(results)} cases passed")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(run(verbose=False)))
