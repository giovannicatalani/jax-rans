# Changelog

## Unreleased

- **Overset grids, 2D and 3D** ([docs/overset.md](docs/overset.md)): grids that
  overlap instead of meeting node to node. A side with the new condition
  `overset` ends inside another grid; the solver cuts the holes, interpolates
  two layers of cells inside the residual and refuses a grid with cells it
  cannot serve. `domain.grid` `overset_elements` builds a high-lift section
  that way (`background_spacing`), so a flap moves without a new grid; in 3D
  several grids may describe one skin (a wing, a fuselage and their collar).
  `volume.cgns` gains `Status` on such grids. Still being validated.
- **The canvas of a 3D grid of several blocks is rounded up to a multiple of 4**
  along the index split over GPUs, so `--devices 2` and `4` always fit. Results
  agree to round-off.
- **A per-cell CFL, `implicit.local_cfl` (off by default).** A cell whose
  update hits `max_relative_update` gets its own CFL, cut by `cfl_cutback`
  and grown back by `cfl_growth`; the rest of the grid keeps the global one.
  It stops a few cells, where the linear solve is poor at high CFL, from
  drifting a step at a time into a state that is positive but meaningless
  and then holding the whole run. SuperWing 0 L0 (4.1M cells, M 0.77,
  2.3 deg) from the freestream: collapsed and stalled at 2.2 orders without
  it, settled with it (5.96 orders, CL within 2e-6 of a grid-sequenced run);
  with grid sequencing too, 21 % faster. Cases that already converged:
  same forces, the same number of steps or fewer. Set in the ONERA M6
  example; recommended for fine 3D grids (good-practice).
- **README front figure: the NASA CRM wing-body (DPW-5)**, wall pressure
  with streamlines; `scripts/plot_readme_dpw.py` draws it, and the
  skin-friction magnitude, from a half-model result.
- **A step whose linear solve barely reduced anything cuts the CFL**
  (reduction 0.9 or above), with every Jacobian. Before, such a step was
  accepted and the CFL held: DPW-5 L1 at `cfl_max` 1e4 took null steps
  from step 350 on. Runs that never reach 0.9 are unchanged.
- **Docs: grid sequencing for 3D cases** (good-practice): DPW-5 L1 with 3
  levels settles 1.4 times faster, CL within 1e-3 2.8 times faster.
- **Where a run is held back.** `history.csv` gains, per iteration, the
  share of cells whose update was bounded (`Bound_Share`), where the
  smallest factor was (`Bound_X/Y/Z`) and which quantity set it
  (`Bound_Var`: density, pressure, `nu~`), and the largest residual of every
  equation with its location (`Res_Max_<equation>`); columns appended at the
  end.
- **Settled forces are judged over a fixed window**,
  `convergence.settle_window` (500 iterations, at least four blocks),
  instead of the last quarter of the run: a slow monotone drift no longer
  keeps a long run open as the window grows with it. A run shorter than the
  window never settles (before: 16 blocks).

- **A case split over several GPUs reads its monitors reliably.** The
  per-step reports are now returned replicated on every device; before, the
  compiler could leave one without a sharding on large grids (SuperWing L0,
  3.7M cells, four A100s) and the run failed reading it after the first
  block. Results unchanged.
- **The residual norm measures the rate R / V.** `Res_<equation>`, the
  console's `res rho` and the convergence tests (`tol`, `settle_orders`) use
  the volume-weighted L2 norm of each cell's net flux divided by its volume
  (the pseudo-time derivative); `res max` and `Res_Max_X/Y/Z` the largest
  such rate. Before, the net flux itself was weighted by the volume: a cell
  counted ~V^3 in terms of its rate, and on a wing grid (volumes spanning
  1e11) the far field made up 99.998% of the norm, blind to the wall cells.
  Residual values and orders differ from earlier runs and documentation
  excerpts; forces at convergence do not.
- **A restart is judged against the run it continues.** `summary.json`
  records `convergence.residual_peak` (and `residual_norm`); `jaxrans run
  --restart` starts the running peak there, so `tol` and `settle_orders`
  count from the source run's peak. Before, a restart started from its own,
  already low residual and could not settle (a 1.39M-cell wing ran 1800
  steps with flat forces).
- **The step bound is per cell** (`implicit.relaxation`, default `cell`;
  `global` keeps the old behaviour): `max_relative_update` bounds each
  cell's update by its own factor instead of one factor set by the worst
  cell, and the CFL keeps growing while at most 0.1% of the cells are
  bounded. A few cells (a wing tip's trailing edge) no longer hold every
  other cell's step and the CFL back. Same converged forces; measured with
  bound 0.2: CRM 450k settled in 1840 steps (global: stalled at 1.2 orders
  after 6000); SuperWing 467k in 800 (global: unsettled at 4000); ONERA M6
  135k in 480 (1560); NACA 0012 and RAE 2822 identical forces, as many or
  fewer steps. Not a fix for flows that do not settle (30P30N).

Breaking: the output files, the command line and the temperature keys changed.

- **Outputs for ParaView and Tecplot.** A result folder holds `volume.cgns`
  (every block, its boundary patches as families, and cell fields: density,
  velocity, pressure, temperature, Mach, Cp, SA variable, eddy-viscosity
  ratio, wall distance, and the residual left in every equation),
  `surface.dat` (Tecplot, one zone per body: Cp, Cf, wall shear, y+),
  `history.csv` (one row per iteration, written while the run goes: residual
  of every equation, largest residual and where, CFL, linear solve,
  relaxation, CL, CD, CM), `summary.json` and `log.txt`. They replace
  `*_fields.npz`, `*_surface.dat`, `*_residual.dat`, `*_lift.dat`,
  `*_metadata.json` and the 3D `.vts` files. `jaxrans.io.results` reads them
  back. h5py is now a dependency.
- **`--tecplot`** (`run`, `sweep`, `mesh`; off by default) also writes the
  volume as a native Tecplot ASCII file, `volume.dat` (`grid.dat`): a zone
  per block with cell-centred fields, and a zone per boundary patch with the
  values of the cells along it. Tecplot's CGNS loader aborts on the
  boundaries of 2D CGNS zones with cell values; its own format loads in
  every plot type. `Result.write` and `Sweep.write` take `tecplot=True`.
- **One command line**: `jaxrans mesh | run | sweep CASE`. `mesh` replaces
  `--check` and writes `grid.cgns` with per-cell quality fields (volume, cell
  angle, aspect ratio, growth) instead of `grid.png`. The console prints the
  same columns for a run, a grid-sequenced run and every sweep point, and the
  header shows the freestream in physical units and the estimated y+.
- **`polar` removed**: `jaxrans sweep` does the same and more (`--cold` for
  independent points). `sweep.csv` and `sweep.json` replace `sweep.dat` and
  `sweep_metadata.json`.
- **Freestream in physical units.** `freestream.temperature` is now
  `temperature_K` and `material_properties.sutherland_temperature` is
  `sutherland_temperature_K`, both in kelvin (an old file gets an error
  saying so). The Reynolds number can also come from `altitude_m` (standard
  atmosphere) or `pressure_Pa` and `temperature_K`, with `length_unit_m`.
  Sutherland's law is now the default viscosity law (288.15 K unless given).
  Implausible temperatures and Reynolds numbers are flagged.
- **C-grids**: the first cell height off the wake cut grows downstream from
  the wall spacing to the trailing-edge surface spacing (aspect ratios at the
  outflow fall from 1e6-1e7 to 1e4). Blunt trailing edges: the wake and base
  blocks are graded to meet the body block (the cell size jumped 60 to 300
  times across the cut), and the outer layers are smoothed more, so grids at
  wall spacings of 1e-6 (Re 30 million) no longer fold.
- Plotting moved out of the library to `scripts/plotting.py`.
- Docs reorganized: setting up a case, running cases, outputs, boundary
  conditions, good practice.
- **Blunt trailing edges on a C-grid** (contributed by Xavier Bertrand): a C-grid
  round a blunt section now keeps its base, with a block off the base and one in
  the wake (example `naca0012_blunt_sa`). `.hug` coordinate files give the two
  corners explicitly, and `domain.base_blocks` splits a multi-element grid's
  blunt layers at their bases. Sharp sections and closed trailing edges unchanged.
- **Swept wing sections (2.5D)** (`freestream.sweep_deg`, `domain.section`):
  an infinite swept wing on any 2D grid, the spanwise velocity a third
  component with no derivative along the span (docs/swept.md). The section is
  given streamwise (meshed normal to the sweep line, `x` scaled by
  `cos(sweep)`) or normal; forces in the wing frame, per unit span, with the
  spanwise force `CY`; the surface file adds `x_streamwise` and `cf_z`. Every
  model (Euler, laminar, SA, SA-QCR), both far fields, the implicit and
  explicit paths, polars, derivatives in alpha and Mach, several devices.
  Verified against the 3D operator on a periodic extrusion (to 1e-11, every
  model), and inviscid against the 2D solution at the in-plane Mach number
  (to 4e-13, converged, transonic). Unswept 2D and 3D results unchanged
  bitwise. New example `rae2822_swept_sa`.
- Validation reduced to six main cases (flat plate, NACA 0012 at 10 deg, RAE 2822
  case 6, the 30P30N on JAXA's and on the generated grid, ONERA M6), with one
  page of results, `validation/README.md`. The gallery and `validation/report.py`
  are gone; `compare_surface.py --plot` draws Cp against the references.
- The Karman-Trefftz grid generator moved to `tests/`, its only user.
- `docs/multi-element.md` explains the multi-block template and what it takes.

## 0.2.0

- **Renamed to JAX-RANS**: distribution `jax-rans`, import `jaxrans`, command
  `jaxrans` (formerly `jax-aero`, `jaxaero`; nothing had been released under
  the old name, so there is no alias).
- **Derivatives of the forces** (`jaxrans.sensitivity(result, outputs,
  parameters)`): dCL, dCD, dCM and the friction drag with respect to the
  angle of attack and the Mach number (at fixed Reynolds number), exact for
  the discrete solution, one linear solve per parameter on the exact Jacobian
  of the converged residual, iterated with the implicit solver's own Newton
  step (docs/gradients.md). Verified against central finite differences to
  4e-6 (laminar NACA 0012) and 6e-7 (SA Clark Y) in dCL/dalpha;
  `validation/check_sensitivity.py` repeats the check on any case. The force
  coefficients are one JAX function now (`force_coefficients`),
  `integrate_forces` its float conversion: the same values to 1e-15.
  New limiter `van_albada_smooth` (van Albada's original form, no cut at
  extrema): differentiable, for derivatives of a flow with a shock.
- **Quickstart notebook** (`notebooks/quickstart.ipynb`, with an Open in
  Colab badge): a transonic NACA 0012 solved on a generated grid, its Mach
  field and Cp, and its derivatives checked against finite differences. CI
  executes it on every push. Committed without outputs.
- **Multi-block 3D grids**: any number of point-matched blocks, from Plot3D or
  CGNS (HDF5; 3D zones read whole, with their families, BC types and 1-to-1
  interfaces). Interfaces are found from coincident faces in any relative
  orientation of the blocks, partial faces included; three or five blocks may
  meet along an edge. The line preconditioner runs normal to each block's
  wall, whatever its index; the ghost fill repeats its three stages where an
  interface permutes index directions (docs/dev/notes.md). Single-block 3D
  results unchanged bitwise. Verified by splitting the ONERA M6 grid into
  re-indexed blocks (the same residual to 4e-15) and on a three-block prism.
  New validation case `adodg_crm_wing` (the NASA CRM wing, 26 blocks);
  `scripts/adf2hdf.py` converts ADF CGNS files.
- **Generated multi-element grids** (`domain.grid = "multi_element"`): a slat,
  main element and flap meshed from their coordinates, optionally re-placed by
  deflection, gap and overlap (docs/multi-element.md). New example
  `main_flap_sa`; validation case `gen_30p30n_a5p5` (the 30P30N on generated
  grids); `scripts/plot_blocks.py` draws a grid's blocks.
- **One case over several GPUs** (`jaxrans CASE --devices N`, `run(case,
  devices=...)`): the grid split in slabs along its first index. The
  residual's stencils exchange two rows with each neighbour per evaluation
  (`shard_map`), the rest of the step is partitioned by XLA. ONERA M6 1.08M:
  1.8x faster on four V100s than on one, a quarter of the memory each; the
  8.65M grid fits on four 32 GB GPUs. All of it in `numerics/slabs.py` and
  behind `--devices`: a one-GPU run executes the code it did before. Works on
  multi-block grids too: the NASA CRM wing on 3.6M cells (26 blocks) runs on
  two A100s (24 GB each; 35 GB of temporaries alone on one), 2.2 s a step.
- **Faster implicit solver on GPUs.** The line preconditioner solves its
  block-tridiagonal chains by cyclic reduction instead of a sequential Thomas
  sweep: on an A100 a Newton step takes 21.5 ms instead of 136 on RAE 2822,
  127 instead of 186 on the ONERA M6 135k grid. Same solutions to round-off.
- **Runs stop when their forces have settled** (`convergence.forces_tol`,
  default 1e-4; `null` for the old behaviour): RAE 2822 in 940 iterations
  instead of 6000 (57 s instead of 841 on an A100), with the same forces. New
  exit reasons `settled` and `stalled` (no step accepted in a whole block).
  Polars are unchanged (every angle to `tol` or `max_iters`).
- **Grid sequencing** (`convergence.grid_sequencing`): solve first on the case's
  grid coarsened by taking every other node, then start the finer grid from
  it. On the ONERA M6 1.08M grid, 2.8x fewer fine-grid iterations to settled
  forces. Single runs only; the grid must coarsen evenly.

- `domain.trailing_edge = "close"` closes an open trailing edge so that a
  C-grid can be built round a downloaded coordinate file.
- Airfoils are scaled to unit chord with the leading edge at the origin, so
  coordinates in other units give correct coefficients.
- `jaxrans CASE --check` builds the grid, prints its patches, conditions and
  bodies, writes `grid.png` and stops.
- New examples: `clarky_sa` (a UIUC coordinate file as downloaded) and
  `30p30n_sa` (a multi-block grid from file).
- Documentation: walkthroughs for your own airfoil and for a multi-element
  airfoil.
- **3D**: one code for 2D and 3D -- the dimension is the
  grid's. Single-block 3D grids from Plot3D files (O seams and poles found
  from the coordinates, patches named by box rules with z bounds), Euler,
  laminar and SA in 3D, 3D forces (`domain.reference_area`,
  `domain.moment_centre`), ParaView output (`.vts`); `muscl_kappa` (the
  unlimited kappa = 1/3 reconstruction, as CFL3D runs the M6). Validated on the M6,
  Euler and SA (CL +0.19%, CD -1.74% vs CFL3D on the same 1.08M grid).
  Example `onera_m6_sa` (its grid in the example directory) and the
  walkthrough [docs/wing-3d.md](docs/wing-3d.md).
  2D results unchanged (to 5e-15). Limits: single-block 3D grids from Plot3D;
  `jaxrans.plot` is 2D only (3D wings: `scripts/plot_wing.py` or ParaView).
- Internal API (Python users of library internals; JSON cases unaffected):
  Riemann fluxes take an area vector `S (d, ...)`; state conversions take
  `dim`; `Grid` stores `nodes`, `centres`, `volume`, `faces`.

## 0.1.0 -- first release

2D steady compressible flow on structured grids, run from two JSON files.

- **Physics**: Euler, laminar Navier-Stokes (constant or Sutherland
  viscosity), Spalart-Allmaras RANS (SA-noft2, SA-neg).
- **Numerics**: cell-centred finite volume; MUSCL with minmod, van Albada or
  no limiter; HLLC and Roe fluxes; diamond face gradients. Explicit
  multistage Runge-Kutta, or pseudo-transient Newton-Krylov with
  right-preconditioned GMRES and a line-implicit preconditioner.
- **Grids**: O- and C-grids generated round any airfoil (NACA 4-digit or a
  coordinate file: Selig, Lednicer, plain); any structured grid from Plot3D
  (every variant) or CGNS/HDF5, single- or multi-block, interfaces found from
  the coordinates; a quality report before every run.
- **Boundary conditions per named patch**: slip and no-slip walls, symmetry,
  characteristic far field (optionally with the point vortex), total-condition
  inflow, static-pressure outflow.
- **Polars**: every angle in one batched run, split over GPUs.
- **Case files**: strict schema; unknown keys, wrong types and unimplemented
  options are errors naming the key; the reference page is generated from the
  schema.
- **Validation** against NASA TMR (NACA 0012, flat plate), NPARC/AGARD
  AR-138 (RAE 2822) and JAXA (30P30N high-lift) in `validation/`.
