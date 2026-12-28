# Outputs

Every run writes one folder: `<case>/results/<case_name>/`, or the `--out`
directory. A sweep writes one such folder per point, plus a table.

| file | format | content |
|---|---|---|
| `volume.cgns` | CGNS (HDF5) | every block: nodes, boundary patches, cell fields |
| `surface.dat` | Tecplot ASCII | wall distributions, one zone per body |
| `history.csv` | CSV | one row per iteration, written while the run goes |
| `summary.json` | JSON | forces, convergence, timing, grid, the case files as run, provenance |
| `log.txt` | text | what the console printed |
| `volume.dat` | Tecplot ASCII | only with `--tecplot`: `volume.cgns` for Tecplot (below) |

`jaxrans mesh CASE` writes `grid.cgns`: the same layout as `volume.cgns`, with
grid-quality fields instead of flow fields (below), and `grid.dat` with
`--tecplot`. `jaxrans run --restart`
reads a result's `volume.cgns` to start from it.

## Opening the files

**ParaView.** Open `volume.cgns` with the CGNS reader. Tick *Load
Boundary Patches* to get each patch (wall, far field, ...) as its own block.
Velocity components appear as one vector. Open `surface.dat` with the Tecplot
reader.

**Tecplot 360.** Run with `--tecplot` and load `volume.dat` (or `grid.dat`)
directly, as a Tecplot file: one zone per block (nodes `X`, `Y` [, `Z`],
every field per cell), then one zone per boundary patch of every block,
named `Block1 wall`, `Block2 farfield`, ..., holding the values of the cells
along it (a line in 2D, a surface in 3D). Keep a 2D result in the *2D
Cartesian* plot type: in *3D Cartesian* Tecplot draws the third variable as
the height. In 3D, Tecplot draws each block's outer faces: activate only the
`wall` zones (*Zone Style*) to see the wing, or cut slices.

`volume.cgns` also loads with Tecplot's CGNS loader, but in 2D only with
*Load BCs* unticked: Tecplot (2020 R2 at least) aborts with *Invalid
PointIndex argument* building the boundaries of a 2D zone with cell values.
Load `surface.dat` directly. `history.csv` loads with the *General Text*
loader, or plot it in any spreadsheet.

**Python.**

```python
from jaxrans.io.results import load_result, read_volume, read_surface

saved = load_result("examples/naca0012_sa/results/naca0012_sa")
saved.summary["forces"]["cl"]            # the final coefficients
saved.history["Res_Density"]             # one value per iteration
saved.surface[0]["CoefPressure"]         # body 0, one value per wall face
blocks = read_volume(saved.volume)       # per block: "nodes" and the cell fields
```

`python scripts/plotting.py RESULT_DIR` draws quick-look PNGs (Mach and Cp
fields, wall Cp and Cf, convergence) into `RESULT_DIR/figures/`.

## Units: what the solver writes

**Every field and wall value is nondimensional**, as the solver computes it.
Only the force coefficients and `CoefPressure`, `CoefFriction` are the usual
coefficients. The scales are the freestream density `rho_inf`, speed of sound
`a_inf`, temperature `T_inf`, and the grid's length unit (the chord, for a grid
of unit chord):

| written | is | in the freestream |
|---|---|---|
| `Density` | rho / rho_inf | 1 |
| `VelocityX/Y/Z` | V / a_inf | the Mach number (speed) |
| `Pressure` | p / (rho_inf a_inf^2) | 1 / gamma (0.714 for air) |
| `Temperature` | T / T_inf | 1 |
| `WallShear` | tau_w / (rho_inf a_inf^2) | |
| `X`, `Y`, `Z`, `WallDistance` | length / grid unit | |
| `NuTildeRatio` | nu~ / nu_inf (SA variable over the freestream kinematic viscosity) | `freestream_nu_tilde_ratio` (3) |
| `Mach`, `ViscosityEddyRatio`, `YPlus` | dimensionless already | |
| `CoefPressure`, `CoefFriction` | (p - p_inf) / q_inf, tau_w / q_inf, with q_inf = rho_inf V_inf^2 / 2 | 0 |

**To physical units**, multiply by the freestream values in `summary.json`
(`freestream`): `temperature_K` always, and `pressure_Pa`, `density` and
`length_unit_m` when the case gave `altitude_m` or `pressure_Pa`. With air,
`a_inf = sqrt(1.4 * 287.05 * T_inf)`.

| quantity | physical value | needs |
|---|---|---|
| temperature | `Temperature * T_inf` (K) | `temperature_K` |
| velocity | `Velocity * a_inf` (m/s) | `temperature_K` |
| pressure | `Pressure * gamma * p_inf` (Pa), or `Pressure * rho_inf a_inf^2` | `pressure_Pa` |
| density | `Density * rho_inf` (kg/m^3) | `density` |
| wall shear | `WallShear * gamma * p_inf` (Pa) | `pressure_Pa` |
| lengths | `X * length_unit_m` (m) | `length_unit_m` |

With only `reynolds` given, the pressure and density levels are not set (any
pair with that Reynolds number gives the same flow): use `CoefPressure` and
`p / p_inf = gamma * Pressure`.

## `volume.cgns` fields

All values are at cell centres.

| field | meaning |
|---|---|
| `Density`, `VelocityX`, `VelocityY` (`VelocityZ` in 3D and 2.5D), `Pressure`, `Temperature` | the flow |
| `Mach` | local Mach number |
| `CoefPressure` | pressure coefficient |
| `NuTildeRatio` | SA variable over the freestream kinematic viscosity, `nu~ / nu_inf` (SA only) |
| `ViscosityEddyRatio` | eddy viscosity over laminar viscosity, `mu_t / mu` (SA only) |
| `WallDistance` | distance to the nearest wall (viscous only) |
| `Status` | 1 solved, -1 interpolated, 0 cut out ([overset grids](overset.md) only) |
| `Res_Density`, `Res_MomentumX`, ... | what is left of each equation: the cell's net flux |

The residual fields show where the solution is not yet converged. When the
residual stalls, look at where `Res_Density` is largest: a shock, a trailing
edge, a bad cell. They are each cell's net flux, not divided by its volume:
compare places within one run, not values between runs or grids.

The base also holds `ReferenceState` (Mach, angle of attack, Reynolds
number, sweep).

## `grid.cgns` quality fields

Written by `jaxrans mesh`, per cell, with the grid's patches:

| field | meaning | aim |
|---|---|---|
| `Volume` | cell area (2D) or volume (3D); not positive means folded | > 0 |
| `MinAngle` | smallest angle between the cell's index directions, degrees | above 45 near walls, never below 20 |
| `AspectRatio` | longest over shortest width | large is normal at walls; extreme values far from walls are not |
| `Growth` | largest size ratio to a neighbour in the same block | below 1.2 near walls and shocks, never above 1.5 |

## `surface.dat` variables

2D: one point per wall face (its midpoint), in order round each body from
the trailing edge. 3D: one quadrilateral per wall face. One zone per body;
bodies are numbered by leading-edge position, front to back (a three-element
airfoil: slat 0, main 1, flap 2).

| variable | meaning |
|---|---|
| `X`, `Y` (`Z`) | position |
| `X_Streamwise` | 2.5D only: `x / cos(sweep)` |
| `CoefPressure`, `Pressure` | pressure coefficient, static pressure |
| `CoefFriction` | 2D: skin friction along the wall, negative where the flow is separated |
| `CoefFrictionX/Y/Z` | 3D: skin-friction vector; 2.5D: `CoefFrictionZ` is the spanwise part |
| `WallShear` | magnitude of the wall shear stress |
| `YPlus` | `y+` of the first cell centre |
| `Block`, `I`, `K` | 3D: block and face indices on the wall, for cutting sections |

## `history.csv` columns

| column | meaning |
|---|---|
| `Iteration` | counts on across grid-sequencing levels |
| `Level` | grid-sequencing level: 0 is the case's grid, `k` is `2^k` times coarser |
| `Time_s` | seconds since the start (interpolated inside a block of iterations) |
| `Res_<equation>` | each equation's residual rate (net flux / cell volume, the pseudo-time derivative): its volume-weighted L2 norm |
| `Res_Max`, `Res_Max_X/Y/Z` | the largest density residual rate of any cell, and where |
| `CFL` | the pseudo-time step's CFL number |
| `Linear_Reduction` | how far the linear solve reduced its residual (implicit solver; smaller is better) |
| `Relaxation` | the fraction of the Newton update taken (1 is a full step) |
| `CL`, `CD`, `CM` | force coefficients after the iteration |
| `Res_Max_<equation>`, `Res_Max_<equation>_X/Y/Z` | the largest residual rate of each other equation (momentum, energy, `NuTilde`), and where |
| `Bound_Share` | implicit, `relaxation: cell`: the share of cells whose update was bounded by `max_relative_update` |
| `Bound_X/Y/Z` | the centre of the cell with the smallest factor (`Relaxation`); empty when no cell was bounded |
| `Bound_Var` | the quantity that set that factor: 0 density, 1 pressure, 2 `nu~`; -1 when no cell was bounded |

`Res_Density` is the residual that decides convergence (`convergence.tol`).

A run whose residual stops falling while `Bound_Share` stays above zero is
held back by a few cells: `Bound_X/Y/Z` and `Bound_Var` say which and why.

## `summary.json`

`forces` (CL, CD, friction drag, CM, per body), `convergence` (exit reason,
iterations, orders of residual drop, CL spread), `timing`, `grid` (source,
cells, quality), `flow` (the solver's nondimensional freestream), `freestream`
(the same in physical units: Reynolds number, temperature, and pressure,
density, velocity and viscosity when known), `case_files` (the two JSON
files as run, overrides included), `resolved` (every setting after defaults)
and `provenance` (git commit, library versions, device).

**The force coefficients.** Drag along the freestream velocity, lift normal
to it, both over `q_inf` times the reference area (`domain.reference_area` in
3D; in 2D per unit span, over `domain.reference_length`, 1 by default). CM is
about `domain.moment_centre` (default the quarter chord), nose-up positive,
over `q_inf` times area times length: pressure only in 2D, pressure and
friction in 3D. `cd_friction` is the friction part of CD. With several bodies,
`bodies` gives each one's CL, CD, CM, numbered as in `surface.dat`. Swept
cases (2.5D) add `cy`, the spanwise force.

## Sweeps

A sweep folder holds `sweep.csv`, one row per point (`Point, Alpha, Mach, CL,
CD, CD_Friction, CM, Orders, Iterations, CL_Spread, Exit, Continued`),
`sweep.json` (chains, timing, provenance), `log.txt`, and one result folder
per point named `M0.7300_a+2.50`. `Continued` is 1 when the point started
from the previous point's solution, 0 when it started from the freestream.
