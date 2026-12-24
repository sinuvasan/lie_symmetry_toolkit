"""
liesym -- Lie symmetry analysis of differential equations with SymPy.

The modules follow the syllabus of the companion book (lie_symmetry_book/):

    prolongation, determining_equations, solve_determining, canonical  ODEs
    pde, classification, invariant_solutions                            PDEs
    algebra, optimal_system                                             Lie algebras
    noether, conservation_laws, potential                               conservation laws
    generalized, nonclassical, discrete, approximate                    extensions
    recursion, inverse                                                  further extensions
    fractional, fractional_conservation, fractional_noether,
    fractional_reduction, fractional_classification, fractional_numerics,
    fractional_systems, fractional_space                                fractional equations
    validation                                                          worked examples

The most used names are re-exported here.
"""

__version__ = "1.0.0"

from .algebra import LieAlgebra
from .conservation_laws import density_flux, multipliers
from .fractional import FractionalEquation, fractional_symmetries
from .fractional_conservation import conservation_laws as fractional_conservation_laws
from .fractional_noether import FractionalLagrangian
from .fractional_reduction import power_solutions, series_solution, similarity_reduction, wright_solutions
from .fractional_space import SpaceFractionalEquation
from .fractional_systems import FractionalSystem
from .generalized import generalized_symmetries
from .inverse import find_lagrangians, is_euler_lagrange, lagrangian
from .invariant_solutions import invariant_solutions, reduce_pde
from .noether import (euler_lagrange, generalized_noether_symmetries, noether_current,
                      noether_symmetries)
from .optimal_system import OptimalSystem
from .pde import Jet, PDESystem
from .recursion import derive_recursion_operator
from .solve_determining import lie_point_symmetries, solve_determining_equations

__all__ = [
    "Jet", "PDESystem", "LieAlgebra", "OptimalSystem",
    "lie_point_symmetries", "solve_determining_equations",
    "invariant_solutions", "reduce_pde",
    "euler_lagrange", "noether_current", "noether_symmetries", "multipliers", "density_flux",
    "generalized_symmetries", "generalized_noether_symmetries",
    "is_euler_lagrange", "lagrangian", "find_lagrangians", "derive_recursion_operator",
    "FractionalEquation", "fractional_symmetries", "fractional_conservation_laws",
    "FractionalLagrangian", "similarity_reduction", "power_solutions", "series_solution",
    "wright_solutions", "FractionalSystem", "SpaceFractionalEquation",
    "__version__",
]
