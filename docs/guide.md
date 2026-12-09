# Running cases

A case is a directory with two files:

- `case.json`: the problem (grid, freestream, gas, turbulence model, boundary conditions);
- `numerical.json`: the method (flux, limiter, solver, iterations).

[Setting up a case](case-setup.md) explains both; every key is in the
[case reference](case_reference.md).

## The three commands

```bash
jaxrans mesh  CASE [options]     # build the grid, report it, write grid.cgns; no solve
jaxrans run   CASE [options]     # solve one case
jaxrans sweep CASE [options]     # solve many angles and Mach numbers
```

`CASE` is the case directory (the one holding `case.json` and
`numerical.json`). `jaxrans CASE` is short for `jaxrans run CASE`.
`jaxrans COMMAND --help` prints the options below.

### Options of every command

| option | value | default | what it does |
|---|---|---|---|
| `--set` | `FILE.SECTION.KEY=VALUE` | none | Changes one key of the case files for this run only; the files on disk are untouched, the changed values are saved in `summary.json`. `FILE` is `case` or `numerical`. `VALUE` is read as JSON (`12`, `1e-6`, `null`, `[0.25, 0]`, `true`), else as text (`van_albada`). Repeat it to change several keys. Example: `--set case.freestream.alpha_deg=12 --set numerical.convergence.max_iters=8000` |
| `--out` | a directory | `<case>/results/<case_name>` (`<case_name>_sweep` for a sweep) | Where the results go; created if missing. Files already there are overwritten. The default root is the case's `general.save_path` |
| `--tecplot` | | off | Also writes the volume as a native Tecplot file: `volume.dat` next to `volume.cgns` (`grid.dat` for `mesh`; every point of a sweep). An ASCII file several times larger than the CGNS one; ask for it when you plot in Tecplot (see [Outputs](outputs.md#opening-the-files)) |
| `-h`, `--help` | | | Prints the options and stops |

### `jaxrans mesh`

Only the options above. Builds the grid exactly as a run would, prints the
flow in physical units, every patch with its condition and face count, each
body's extent, the grid quality and warnings (including the estimated `y+`),
and writes `grid.cgns` with the quality fields per cell. It solves nothing.

### `jaxrans run`

| option | value | default | what it does |
|---|---|---|---|
| `--restart` | a result directory | none (start from the freestream) | Starts from a written result (its `volume.cgns`) instead of the freestream: to add iterations to a run that hit `max_iters` (raise `max_iters` with `--set`), or to start nearby conditions (another angle or Mach number, via `--set`) from an old solution. The result must be on the same grid; grid sequencing is skipped |
| `--devices` | a number N | 1 | Splits this one case over N GPUs, in slabs along the grid's first index: for grids too large or too slow for one GPU. The first grid index (ghost cells included) must divide by N |
| `--quiet` | | off | No line per block while iterating; the header and the final summary are still printed, and `log.txt` and `history.csv` are still written |

Example: `jaxrans run examples/rae2822_transonic_sa --restart examples/rae2822_transonic_sa/results/rae2822_transonic_sa --set numerical.convergence.max_iters=4000 --out results/rae_more`

### `jaxrans sweep`

| option | value | default | what it does |
|---|---|---|---|
| `--alpha` | `START STOP STEP` (degrees) | the case's `alpha_deg` only | The angles START, START+STEP, ... up to STOP included. A negative STEP sweeps down (`--alpha 10 -2 -1`). A negative START is fine (`--alpha -2 10 1`) |
| `--mach` | one or more Mach numbers | the case's `mach` only | The Mach numbers, in the order given (`--mach 0.70 0.72 0.74`) |
| `--cold` | | off | Every point starts from the freestream instead of the previous point's solution. Each point then forms its own chain, so the points can run side by side |
| `--split` | a number N | 1 | Cuts each chain into N shorter chains that run side by side: more points at once, fewer started from a neighbour. Pays only when one case leaves the GPU partly idle (small grids) |
| `--devices` | a number N | all visible GPUs, at most one per chain | How many GPUs the chains are spread over |
| `--quiet` | | off | No line per block and point while iterating; the final table is still printed |

How `--alpha` and `--mach` combine into chains (points in a chain run one
after another, each starting from the previous one's solution; chains run
side by side):

| given | chains |
|---|---|
| `--alpha` only | one chain: the angles at the case's Mach number |
| `--mach` only | one chain: the Mach numbers at the case's angle |
| both, several angles | one alpha chain per Mach number |
| `--cold` | every point a chain of its own |

Example: `jaxrans sweep examples/rae2822_transonic_sa --alpha -2 6 1 --mach 0.70 0.73 --out results/rae_polars`
(two polars of nine angles, side by side).

### Ctrl-C and exit status

Ctrl-C stops a run cleanly: it still writes its result folder, with the exit
reason `interrupted`, so you can look at it and `--restart` from it. An
interrupted sweep writes nothing.

The command returns 0 when every run converged or settled, 1 when one did
not, 2 for an input error (the message names the key), 130 when
interrupted.

Always run `jaxrans mesh` on a new case first: it prints the patches and
their conditions, the bodies, the grid quality, the estimated `y+`, and any
input that looks wrong.

## What a run prints

The header says what is about to be solved: the flow (with the Reynolds
number, temperature and velocity in physical units), the grid and its
quality, the method, and warnings. Then one line per block of iterations:

```
    iter    res rho orders    res max      at x         y      CFL         CL         CD         CM   time s
     380  6.868e-07   2.15  8.737e-06    0.5208    0.2339      907  +0.718568  +0.012406  -0.087753     31.4
```

(`examples/rae2822_transonic_sa` on a V100, which settles after 760
iterations: the largest residual sits in the supersonic region over the
upper surface, by the shock.)

| column | meaning |
|---|---|
| `res rho` | L2 norm of the density residual (what convergence is judged on) |
| `orders` | how far it has fallen from its peak, in powers of ten |
| `res max`, `at x y` | the largest residual of any cell, and where it is: it shows where the solution is still changing (a shock, a trailing edge, a bad cell). It is each cell's net flux divided by its volume (the rate of change), so it points at the cells that are still moving, whatever their size |
| `CFL` | the pseudo-time step; it grows while the solver succeeds |
| `CL`, `CD`, `CM` | the force coefficients now |

A sweep prints the same lines, each starting with its point (`M0.7290_a+2.00`).
Everything printed also goes to `log.txt`, and every iteration to
`history.csv` ([outputs](outputs.md)).

## When a run stops

At the first of:

| exit | meaning |
|---|---|
| `converged` | the density residual fell by a factor `convergence.tol` (default 1e-12) from its peak |
| `settled` | CL, CD and CM each varied by less than `convergence.forces_tol` (1e-4) over the last quarter of the run, and the residual is at least `convergence.settle_orders` (2) orders below its peak |
| `max_iters` | `convergence.max_iters` reached |
| `stalled` | a whole block of iterations changed nothing (every step rejected) |
| `non_finite` | the solution blew up |
| `interrupted` | Ctrl-C (the result is still written) |

[Good practice](good-practice.md) says how to judge a run.

**Grid sequencing.** `"convergence": {"grid_sequencing": 1}` solves first on
the grid with every other node, then starts the case's grid from that
solution. On generated C-grids it was 1.6 to 2.4 times faster with the same
forces; if a case does not settle with it, run without. Not for high-lift
sections ([why](good-practice.md#2-the-numerics)). Every block's cell
counts must be even: some grids read from files (JAXA's 30P30N) are refused.

## Sweeps: polars and Mach sweeps

```bash
jaxrans sweep examples/rae2822_transonic_sa --alpha -1 4 1                 # a polar
jaxrans sweep examples/rae2822_transonic_sa --mach 0.70 0.72 0.74          # a Mach sweep
jaxrans sweep examples/rae2822_transonic_sa --alpha -1 4 1 --mach 0.70 0.73
```

The points form **chains**: one in alpha (in the order given; a negative
step sweeps down), one in Mach for a single angle, or one alpha chain per
Mach number. Each point starts from the previous point's solution
(continuation), which saves about a third of the iterations on attached
flow. A point that fails is not used to start the next one. Each point stops
by the same tests as a single run.

Several chains run side by side on the GPU(s) ([below](#how-runs-use-the-gpus)).

Near separation, the solution reached can depend on where a point starts:
compare the last points with `--cold`. Transonic polars past about 4 degrees
may need a larger linear solver (`krylov_subspace` 30, `krylov_restarts` 3;
see [good practice](good-practice.md)).

The sweep writes `sweep.csv` (a row per point) and a result folder per point
([outputs](outputs.md)).

## How runs use the GPUs

| command | GPUs | what runs at the same time |
|---|---|---|
| `jaxrans run CASE` | 1 | one case |
| `jaxrans run CASE --devices 4` | 4 | one case, its grid cut into 4 slabs along its first index, one per GPU |
| `jaxrans sweep` with **one** chain (a polar at one Mach number) | 1 | one point at a time: each angle starts from the previous one's solution |
| `jaxrans sweep` with **several** chains (several Mach numbers, `--split N`, or `--cold`) | up to all visible, at most one per chain | the chains, batched in one compiled program; inside a chain, one point after another |

- **One case on several GPUs** is for grids too large or too slow for one.
  The first grid index (ghost cells included) must divide by the number of
  devices. On four V100s the ONERA M6 (1.08 million cells) ran 1.8 times
  faster than on one.
- **Batching chains** pays when one case does not fill a GPU (small 2D
  grids): several chains cost less than the same points one by one. A 2D
  grid of 20 to 50 thousand cells already keeps a GPU busy, so there a long
  polar is fastest as one chain, and `--split` mostly trades continuation
  for nothing.
- Choose the GPUs with `CUDA_VISIBLE_DEVICES`, e.g.
  `CUDA_VISIBLE_DEVICES=0,1 jaxrans sweep ...`.

## From Python

```python
from jaxrans import RunLog, load_case, run

case = load_case("examples/naca0012_sa", overrides=("case.freestream.alpha_deg=12",))
result = run(case, log=RunLog())          # RunLog() prints; leave it out for silence
result.write("results/naca0012_a12")
print(result.forces.cl, result.forces.cd, result.history.reason)
```

```python
from jaxrans.sweep import Point, run_sweep

sweep = run_sweep(case, [[Point(a, 0.15) for a in (0, 4, 8, 12)]])
sweep.write("results/naca0012_polar")
```

`run(case, grid, initial=previous.U)` starts a run from a solution on the
same grid; `jaxrans.io.results.read_state(RESULT_DIR, grid, gamma)` reads one
from a result folder.

## Examples

The [examples](https://github.com/giovannicatalani/jax-rans/tree/main/examples)
cover Euler, laminar and RANS, sharp and blunt trailing edges, swept
sections, multi-element airfoils and a 3D wing; their README lists the flow
and grid of each, and which grids must be downloaded.
