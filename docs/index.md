# JAX-RANS

Compressible flow solver in JAX for aerodynamics: Euler, laminar Navier-Stokes
and Spalart-Allmaras RANS on structured multi-block grids, 2D, 2.5D (swept)
and 3D, on one or several GPUs, with exact derivatives of the forces.

- **Grids**: generated around an airfoil (sharp or blunt trailing edge) or a
  multi-element section, or read from Plot3D and CGNS files.
- **Cases**: two JSON files, the problem and the method.
- **Results**: CGNS and Tecplot files for ParaView and Tecplot, a CSV history.

```bash
pip install "jax-rans @ git+https://github.com/giovannicatalani/jax-rans"
jaxrans mesh  examples/clarky_sa                    # build and check the grid
jaxrans run   examples/clarky_sa                    # solve
jaxrans sweep examples/clarky_sa --alpha -2 10 2    # a polar
```

On a GPU, install JAX with CUDA first
([JAX installation](https://docs.jax.dev/en/latest/installation.html),
[troubleshooting](install-troubleshooting.md)). Or try a transonic airfoil and
its derivatives in the browser:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannicatalani/jax-rans/blob/main/notebooks/quickstart.ipynb)

**Start here**

1. [Setting up a case](case-setup.md): the two JSON files, the freestream in physical units.
2. [Running cases](guide.md): the three commands, what they print, sweeps, several GPUs.
3. [Outputs](outputs.md): the files, their variables, opening them in ParaView and Tecplot.
4. [Good practice](good-practice.md): grids, settings per flow type, judging convergence, troubleshooting.

**Geometry and grids**

- [Your own airfoil](own-airfoil.md)
- [A multi-element airfoil](multi-element.md)
- [A 3D wing](wing-3d.md)
- [Overset grids](overset.md)
- [A swept wing section (2.5D)](swept.md)
- [Boundary conditions](boundary-conditions.md)

**Reference**

- [Case reference](case_reference.md): every key, its default and meaning
- [Derivatives](gradients.md): dCL/dalpha and friends from a converged run
- [Equations and method](theory.md)
- [Install troubleshooting](install-troubleshooting.md)
- [Developer guide](developer.md) and [design notes](dev/notes.md)

Licensed under the GNU GPL v3.
