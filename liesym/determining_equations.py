"""
Core engine, Module 3: deriving the determining equations for the Lie point
symmetries of an ODE.

See Chapter 3 of the companion book (lie_symmetry_book/) for the full
derivation. Summary of the method:

  1. Write the ODE solved for its highest derivative: y_n = rhs(x,y,y1,...,y_{n-1}).
  2. Build the invariance criterion X^(n) F |_{F=0} = 0, where F = y_n - rhs,
     using the SAME prolongation recursion from Module 2 (prolongation.py) --
     except now xi and eta are *unknown* functions of (x,y), not known
     expressions.
  3. Substitute y_n = rhs to eliminate it, leaving an identity in the free
     variables x, y, y1, ..., y_{n-1}.
  4. Because eta^(k) is always polynomial in y1,...,yk, that identity is a
     polynomial in y1,...,y_{n-1}. It must vanish identically, so every
     coefficient must separately be zero -- these coefficients are the
     determining equations: a linear system of PDEs in xi(x,y), eta(x,y).

Note the implementation difference from prolongation.py: there, xi and eta
were concrete known expressions in the plain symbols x,y, and we prolonged
them by temporarily treating y as a function of x. Here xi and eta are
*unknown* functions of x AND y -- so instead we implement the total
derivative D_x directly as the operator

    D_x = d/dx + y1 d/dy + y2 d/dy1 + y3 d/dy2 + ...

applied literally to expressions built from x, y, y1, y2, ... (all
independent jet-space symbols) and from xi(x,y), eta(x,y) (SymPy Function
objects, left undetermined).
"""

import sympy as sp


def total_derivative(expr, x, jet_symbols):
    """
    D_x acting on `expr`, where jet_symbols = [y, y1, y2, ..., ym] are the
    independent jet-space coordinates. `expr` should only involve
    jet_symbols[:-1] for the result to be the exact total derivative (the
    last symbol is only used as the "next" derivative appearing on output).
    """
    result = sp.diff(expr, x)
    for lower, higher in zip(jet_symbols, jet_symbols[1:]):
        result += higher * sp.diff(expr, lower)
    return result


def prolong_symbolic(xi, eta, x, y, order):
    """
    Same recursion as prolongation.prolong_ode_generator, but for xi, eta
    that are *unknown* sympy Functions of (x, y) rather than known
    expressions in plain symbols.

    Returns
    -------
    jet_symbols : [y, y1, ..., y_order]
    etas : dict {0: eta, 1: eta^(1), ..., order: eta^(order)}
    """
    # one extra symbol (y_{order+1}) is needed internally so D_x is exact
    # at the very last step of the recursion
    jet_symbols = [y] + [sp.Symbol(f"y{k}") for k in range(1, order + 2)]

    etas = {0: eta}
    prev = eta
    for k in range(1, order + 1):
        Dxi = total_derivative(xi, x, jet_symbols)
        Dprev = total_derivative(prev, x, jet_symbols)
        yk = jet_symbols[k]
        eta_k = sp.expand(Dprev - yk * Dxi)
        etas[k] = eta_k
        prev = eta_k

    return jet_symbols[:order + 1], etas


def determining_equations(rhs, x, y, order):
    """
    Derive the Lie point symmetry determining equations for the ODE

        d^order y / dx^order = rhs(x, y, y1, ..., y_{order-1})

    Parameters
    ----------
    rhs : sympy expression for the right-hand side, in terms of `x`, `y`,
        and the plain symbols y1, ..., y_{order-1} (matching the naming
        used internally: y1 = y', y2 = y'', ...).
    x, y : sympy Symbols for the independent/dependent variable.
    order : the ODE's order.

    Returns
    -------
    list of sympy expressions; each one set equal to zero is one
    determining equation. For order >= 2 these come from splitting a
    polynomial in y1, ..., y_{order-1} into its separate coefficients.
    For order == 1 there is nothing to split (a single, underdetermined
    equation is returned).
    """
    xi = sp.Function("xi")(x, y)
    eta = sp.Function("eta")(x, y)

    jet_symbols, etas = prolong_symbolic(xi, eta, x, y, order)
    y_order = jet_symbols[order]

    F = y_order - rhs
    invariance_expr = xi * sp.diff(F, x) + eta * sp.diff(F, y)
    for k in range(1, order):
        invariance_expr += etas[k] * sp.diff(F, jet_symbols[k])
    invariance_expr += etas[order] * sp.diff(F, y_order)  # = etas[order] * 1

    # Step: eliminate the highest derivative using the ODE itself
    invariance_expr = sp.expand(invariance_expr.subs(y_order, rhs))

    remaining_jets = jet_symbols[1:order]  # y1, ..., y_{order-1}
    if not remaining_jets:
        # order 1: nothing to split on -- return the single (underdetermined) equation
        return [sp.simplify(invariance_expr)]

    poly = sp.Poly(invariance_expr, *remaining_jets)
    return [sp.simplify(c) for c in poly.coeffs()]
