"""
Core engine, Module 2: total derivatives and prolongation of infinitesimal
generators for ordinary differential equations.

See Chapter 2 of the companion book (lie_symmetry_book/) for the full
by-hand derivation this code implements: the recursive formula

    eta^(k) = D_x( eta^(k-1) ) - y_k * D_x(xi),      eta^(0) := eta

where D_x is the total derivative with respect to x.

A practical wrinkle in turning that formula into code: xi(x,y) and eta(x,y)
are naturally written using y as a *plain symbol* (that's how you'd write
the generator on paper). But D_x is a chain-rule operation, which only
makes sense if y is recognised as a genuine *function* of x. So internally
we temporarily swap the plain symbol y for a real sympy Function y(x),
apply the chain rule automatically via sympy's own diff(), and then swap
back to plain symbols y, y1, y2, ... at the end for a readable result.
"""

import sympy as sp


def prolong_ode_generator(xi, eta, x, y, order):
    """
    Compute the prolonged infinitesimals of a point symmetry generator

        X = xi(x, y) d/dx + eta(x, y) d/dy

    for an ODE, up to the given derivative order.

    Parameters
    ----------
    xi, eta : sympy expressions for xi(x,y) and eta(x,y), written using the
        plain symbols `x` and `y` (not sympy Functions).
    x : sympy Symbol, the independent variable.
    y : sympy Symbol, the dependent variable.
    order : int, highest derivative order to prolong to (e.g. 2 to also get
        eta^(2), needed for symmetries of a 2nd-order ODE).

    Returns
    -------
    jet_symbols : list [y, y1, y2, ..., y_order] of plain symbols
        representing y, y', y'', ... as independent jet-space coordinates.
    etas : dict {0: eta, 1: eta^(1), 2: eta^(2), ...} of prolonged
        infinitesimals, expressed in terms of `jet_symbols`.
    """
    # Step 1: switch y -> a genuine function of x, so sympy's diff() applies
    # the chain rule (i.e. acts as D_x) correctly.
    Y = sp.Function(y.name)(x)
    xi_f = xi.subs({y: Y})
    eta_f = eta.subs({y: Y})

    etas_f = {0: eta_f}
    prev = eta_f
    for k in range(1, order + 1):
        yk = sp.diff(Y, x, k)
        eta_k = sp.simplify(sp.diff(prev, x) - yk * sp.diff(xi_f, x))
        etas_f[k] = eta_k
        prev = eta_k

    # Step 2: translate back from Y, Y', Y'', ... to plain, readable symbols
    # y, y1, y2, .... Derivatives must be substituted before Y itself (or
    # simultaneously), otherwise Y inside a Derivative would already be gone.
    jet_symbols = [y] + [sp.Symbol(f"y{k}") for k in range(1, order + 1)]
    subs_list = [(sp.diff(Y, x, k), jet_symbols[k]) for k in range(order, 0, -1)]
    subs_list.append((Y, y))

    etas = {0: eta}
    for k in range(1, order + 1):
        etas[k] = sp.simplify(etas_f[k].subs(subs_list, simultaneous=True))

    return jet_symbols, etas


def prolonged_generator_string(xi, eta, x, y, order):
    """
    Convenience: build a human-readable string 'X^(n) = xi d/dx + eta d/dy +
    eta^(1) d/dy1 + ...' for display/teaching purposes.
    """
    jet_symbols, etas = prolong_ode_generator(xi, eta, x, y, order)
    terms = [f"({xi}) d/d{x}", f"({eta}) d/d{y}"]
    for k in range(1, order + 1):
        terms.append(f"({etas[k]}) d/d{jet_symbols[k]}")
    return "X^({}) = ".format(order) + " + ".join(terms)
