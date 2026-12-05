# Lie Symmetry Toolkit

A Python package (in progress) for symmetry analysis of differential equations —
built as a from-scratch, open-source equivalent of Mathematica's **SYM** and
Maple's **GeM**.

This is a ~6-month learning-and-building project. Every module below starts
with a full theory lesson (definitions, intuition, a hand-worked example)
before any code is written, anchored on **Bluman & Kumei, *Symmetries and
Differential Equations*** (Springer, Applied Mathematical Sciences vol. 81,
1989) — the foundational text of the field. Goal: eventually cover the range
of problems found across the standard symmetry-analysis textbooks, not just a
minimal Lie-point-symmetry tool.

## Syllabus / build order

1. One-parameter Lie groups & infinitesimal generators *(theory only)*
2. Prolongation formula & jet space
3. Lie point symmetries of ODEs — determining equations
4. Solving determining equations, canonical coordinates, reduction of order
5. Generalize to PDE systems
6. Group classification
7. Group-invariant (similarity) solutions & reduction of PDEs
8. Lie algebra structure — commutator table
9. Optimal system of subalgebras
10. Noether's theorem — variational symmetries & conservation laws
11. General conservation laws — multiplier method / self-adjointness
12. Potential symmetries
13. Contact & higher-order (generalized/Lie-Bäcklund) symmetries
14. Nonclassical (conditional) symmetries
15. Discrete symmetries & a note on approximate symmetries
16. Packaging, docs, and a comprehensive worked-example validation library

## Project layout

```
lie_symmetry_toolkit/
├── venv/            # isolated Python environment — DO NOT edit by hand
├── liesym/          # the actual package source code (grows phase by phase)
├── notebooks/        # Jupyter notebooks — this is where you'll do your work
├── examples/         # worked textbook examples used to validate the code
├── tests/            # automated checks that the math is correct
├── lie_symmetry_book/ # the companion study book (LaTeX), one chapter per module
└── README.md
```

## Setting up on a new Mac (once per machine)

`venv/` is not stored in git, so each computer builds its own. After cloning:

```bash
git clone https://github.com/sinuvasan/lie_symmetry_toolkit.git
cd lie_symmetry_toolkit
python3 -m venv venv
venv/bin/pip install sympy numpy matplotlib jupyter ipykernel pytest
venv/bin/python -m ipykernel install --user --name lie-symmetry-toolkit --display-name "Lie Symmetry Toolkit"
```

## How to open your workspace (do this every time)

Open the Terminal app, go to the folder where you cloned the project
(e.g. `~/Documents/GitHub/lie_symmetry_toolkit`), get the latest changes, and
start Jupyter:

```bash
cd ~/Documents/GitHub/lie_symmetry_toolkit
git pull
venv/bin/jupyter notebook
```

When you finish a session, save your work to GitHub so the other Mac can get it:

```bash
git add .
git commit -m "describe what you did"
git push
```

This opens a browser tab with a file list. Click into `notebooks/` and open
any notebook. Inside, make sure the kernel (top-right corner) says
**"Lie Symmetry Toolkit"** — that's the one with SymPy installed.

To stop the server when you're done, go back to the Terminal window and press
`Control + C` (then press `y` and Enter if it asks for confirmation).

## Status

- **Phase 0 (environment setup): done.** `notebooks/00_getting_started.ipynb`
  runs end-to-end and confirms SymPy, Jupyter, NumPy, and Matplotlib are all
  working correctly.
- **Module 1 (Lie groups & infinitesimal generators): done.**
- **Module 2 (prolongation & jet space): done.** `liesym/prolongation.py`
  implements the prolongation recursion; `notebooks/01_prolongation.ipynb`
  checks it against three hand-worked examples and confirms $y''=0$ is
  rotation-invariant.
- **Module 3 (ODE determining equations): done.**
  `liesym/determining_equations.py` automatically derives the determining
  equations for a given ODE; `notebooks/02_determining_equations.ipynb`
  checks it against $y'=y$, $y''=0$, and the harmonic oscillator.
- **Module 4 (solving determining equations, canonical coordinates,
  reduction of order): done.** `liesym/solve_determining.py` solves the
  determining equations (integrate / split / eliminate / dsolve) and returns
  a basis of symmetry generators; `liesym/canonical.py` finds canonical
  coordinates, reduces the order of an ODE by one, and solves first-order
  ODEs by quadrature. `notebooks/03_solving_and_reduction.ipynb` works
  through the theory and examples ($y''=0$: 8 symmetries, $y'''=0$: 7,
  Ermakov–Pinney, Blasius, …). Known limitation: variable-coefficient linear
  ODEs such as Airy's $y''=xy$ leave an unsolved ODE for `dsolve`.
- **Module 5 (PDEs and systems): done.** `liesym/pde.py` handles any
  number of independent and dependent variables: multi-index jet space,
  total derivatives $D_i$, the prolongation formula, reduction to
  parametric derivatives on the solution manifold, and the determining
  equations, solved with the Module 4 solver (now also handling mixed
  derivatives such as $F_{xt}=0$). `notebooks/04_pde_symmetries.ipynb`:
  heat equation (6 symmetries + superposition), Burgers (5), KdV (4),
  mKdV (3), and the nonlinear Schrödinger system (5). Known limitation:
  infinite-dimensional algebras such as the wave equation's are found in
  structure, but their constraint equations are left unsolved.
- Module 6 (group classification) not started yet.

## The companion book

`lie_symmetry_book/` is the written half of the project: one LaTeX chapter
per module (theory, hand-worked examples, then how the code does it), with
the current source code printed in an appendix. Build it with

```bash
cd lie_symmetry_book
latexmk main.tex
```

The PDF appears at `lie_symmetry_book/build/main.pdf` (the `build/` folder is
not stored in git; rebuild on each machine). Chapters 1–5 cover Modules 1–5.

## Running the tests

`tests/` checks the code against known results (symmetry-algebra
dimensions from the literature, each generator verified independently via
the Module 2 prolongation code):

```bash
venv/bin/python -m pytest
```
