# Good practice

What to check and choose so that a result can be trusted. Values marked
**measured** come from runs of this code; the others are standard CFD
guidance.

## 1. The grid

Run `jaxrans mesh CASE` and read the report. Open `grid.cgns` in ParaView and
colour by `AspectRatio`, `Growth` and `MinAngle` ([outputs](outputs.md)).

| check | aim | why |
|---|---|---|
| first-cell height (RANS) | `y+` about 1 | SA is integrated to the wall; with `y+` above 2 to 3 the skin friction and the separation point are wrong |
| growth between neighbouring cells | below 1.2 near walls and shocks, never above 1.5 | sudden size changes add numerical error and slow convergence |
| cell angles | above 45 degrees near the wall, never below 20 | skewed cells degrade the gradients |
| far field | 100 chords; with `"model": "point_vortex"`, 20 to 50 chords | a near outer boundary changes the lift by several counts |
| cells along the wall | 200 or more around an airfoil, clustered at the leading and trailing edges | suction peaks and shocks need them |

**First-cell height.** `jaxrans mesh` estimates `y+` from a flat-plate
correlation and suggests a `wall_spacing` (in chords). As a start, `y+ ≈ 1`
needs about `5e-6` at Re 6.5 million and `1e-6` at Re 30 million. After a
run, check the real value: the `YPlus` column of `surface.dat`. It is
largest under the suction peak, often 2 to 3 times the estimate.

**Grid convergence.** For a new kind of case, run three grids, each with
twice the cells of the last in each direction and half the wall spacing:

```bash
jaxrans run my_case --out results/coarse --set case.domain.cells_airfoil=128 --set case.domain.cells_wake=32 \
    --set case.domain.cells_normal=48 --set case.domain.wall_spacing=1e-5
jaxrans run my_case --out results/medium --set case.domain.cells_airfoil=256 --set case.domain.cells_wake=64 \
    --set case.domain.cells_normal=96 --set case.domain.wall_spacing=5e-6
jaxrans run my_case --out results/fine --set case.domain.cells_airfoil=512 --set case.domain.cells_wake=128 \
    --set case.domain.cells_normal=192 --set case.domain.wall_spacing=2.5e-6
```

Compare CL and CD in each `summary.json`. The change from medium to fine is
an estimate of the medium grid's discretization error. Drag usually needs
the finer grids.

## 2. The numerics

| flow | `limiter` | other settings |
|---|---|---|
| subsonic, attached | `none` | defaults |
| transonic (a shock) | `van_albada` | `"implicit": {"max_relative_update": 0.2}` |
| shock, with derivatives wanted | `van_albada_smooth` | as above |
| high incidence, separation | `van_albada` | as above |
| Euler (inviscid) | `minmod` or `van_albada` | defaults |

The implicit solver is the default for viscous cases, the explicit one for
inviscid cases. `minmod` holds shocks but stalls viscous convergence at a
few orders: prefer `van_albada` with a boundary layer.

**Speed (measured).**

- `"convergence": {"grid_sequencing": 1}` solves first on a grid with half
  the nodes each way. On generated C-grids it was 1.6 to 2.4 times faster in
  7 of 8 cases, with the same forces. If a case does not settle with it, run
  it without. **Not for high-lift sections**: on coarsened 30P30N grids the
  flow settled separated (CL 1.5 to 1.6, CD 0.3 to 0.4), and the fine grid
  then took thousands of iterations to wash it out; start those from the
  freestream.
- `"implicit": {"krylov_subspace": 30, "krylov_restarts": 3}` makes each
  iteration 2 to 3 times more expensive. It paid off only on transonic
  polars past about 4 degrees (RAE 2822: every angle to 7 degrees settled,
  where the default stalled at 5 and 6). Elsewhere it was slower.

## 3. Judging convergence

A run stops as `converged` (the residual fell by `convergence.tol`),
`settled` (CL, CD and CM each moved less than `convergence.forces_tol` over
the last quarter of the run, with the residual at least
`convergence.settle_orders`, 2, orders down), or one of `max_iters`,
`stalled`, `non_finite`, `interrupted` ([running cases](guide.md#when-a-run-stops)).

A `settled` run is a usable answer: its forces have stopped changing, and
the residual is low enough that they are not frozen on an unconverged
field. **Measured**: transonic RANS with `van_albada` typically settles 2.5
to 3.5 orders down, with forces that do not change if it goes on. Between 2
and 3 orders, look before trusting the drag:

1. `history.csv`: `CL` and `CD` flat over the last few hundred iterations,
   `Res_Density` not rising.
2. Where the largest residual sits (`Res_Max_X/Y` in `history.csv`, or
   `Res_Density` in `volume.cgns`): at a shock or in a wake it is usually
   harmless; on the wall or in a bad cell, it is not.
3. `summary.json`: `orders_dropped`, `cl_spread`.

A run that hit `max_iters` close to settling can continue from where it
stopped: `jaxrans run CASE --restart RESULT_DIR --set numerical.convergence.max_iters=...`.

## 4. Sweeps

Use `jaxrans sweep` for polars and Mach sweeps. Each point starts from the
previous one's solution, which saves about a third of the iterations on
attached flow (**measured**, RAE 2822). Near separation, the solution reached
can depend on where a point starts: run the last points again with `--cold`
and compare.

## 5. Special cases

**Blunt trailing edges (measured).** A generated C-grid keeps a blunt base
(`"trailing_edge": "as_given"`, the default) with a block off the base and
one in the wake, graded to meet the grid around the airfoil. On NACA 0012 and
VR-15 sections with 0.24 to 0.25 % bases, SA, M 0.2 to 0.84, Re 6.5 to 30
million, every case from the freestream:

- every case settled with the defaults, 4.6 to 5.5 orders down; at Re 30
  million in 4500 to 8000 iterations;
- `grid_sequencing` 1 was 1.6 to 2.4 times faster on 7 of the 8;
- the larger linear solver was 1.3 to 4 times slower;
- closing the trailing edge (`"trailing_edge": "close"`, the geometry moved
  by at most half the gap) gives a one-block grid that settled in 1400 to
  2000 iterations.

A thick base (1 % of the chord) sheds vortices: the lift then moves in the
fourth decimal and the largest residual sits in the wake behind the base.
The steady solution is an approximation there; the forces are still usable.

**Unsteady flow.** Past buffet onset or with massive separation the flow is
unsteady, and a steady solver cannot give its answer. Signs: the lift
wanders by more than 0.01 over hundreds of iterations, the largest residual
stays at the shock or in the separated region, the CFL stops growing.
(**Measured**: NACA 2412 with a 1 % base at M 0.73 and 2.3 degrees did not
settle with any setting, and its lift depended on the settings.)

## 6. Troubleshooting

| symptom | likely cause | try |
|---|---|---|
| residual stalls 2 to 3 orders down, forces steady | limiter switching at a shock | `"convective_fluxes": {"limiter": "van_albada"}` instead of `minmod`; accept if CL and CD have settled |
| lift wanders slowly, largest residual at the shock or in a separated region | probably unsteady flow | compare with `--cold`; treat the case as not converged |
| largest residual at the trailing edge | trailing edge poorly resolved, or a bad cell there | check `Growth` and `AspectRatio` there in `grid.cgns`; more `cells_wake`, smaller `trailing_edge_spacing` |
| `stalled` | every step rejected: the state left the physical range | `"implicit": {"max_relative_update": 0.2, "cfl": 5}` |
| CFL stuck low, `Relaxation` small every step (`history.csv`) | a few cells limit the step | keep `"relaxation": "cell"` (the default); `global` makes the worst cell set every cell's step |
| `non_finite` | the solution blew up | as above; check the grid for folded or very skewed cells |
| CFL stays low, `Linear_Reduction` near 1 (`history.csv`) | the linear solve does not converge | `"implicit": {"krylov_subspace": 30, "krylov_restarts": 3}` |
| transonic points at high incidence hit `max_iters` | linear solve too weak | as above |
| `max_iters` with forces almost settled | too few iterations | `--restart RESULT_DIR` with a larger `max_iters` |
| blunt trailing edge at high Reynolds number is slow | many iterations on the fine grid | `"convergence": {"grid_sequencing": 1}` |
| skin friction noisy, separation too early | first cell too thick | lower `wall_spacing`; check `YPlus` in `surface.dat` |
| lift depends on the far-field distance | outer boundary too close | `far_field` 100, or `"model": "point_vortex"` on the far field |
