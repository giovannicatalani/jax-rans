# Design notes

Why some things are done the way they are, with the measurements behind
each choice, grouped by module.

## solvers/implicit.py

- **Defect correction is the default Jacobian.** On 112x32 over 400 steps, a
  limited second-order residual dropped 0.06 orders with the exact Jacobian
  and 2.8 with the first-order one; an unlimited residual gave 4.9 orders
  exact. The exact Jacobian of a limited scheme carries the limiter's kinks.
- **The CFL ramp keys off the linear solve, not the residual history.** A
  stagnated GMRES returns a null update, which leaves the residual unchanged
  and looks like success to a residual-based test; a freestream start makes
  the residual rise through the transient, which looks like failure to
  textbook SER (Mulder and van Leer, J. Comput. Phys. 59 (1985)). The linear
  reduction is measured instead, from the action GMRES already has (the
  Arnoldi relation ``A M^-1 V_m y = V_{m+1} H y``), times the relaxation
  factor: no extra Jacobian product.
- **GMRES products.** The residual ending a cycle starts the next one, and the
  Newton solve takes ``A x`` from the Arnoldi relation; the Hessenberg least
  squares is unrolled Givens rotations rather than ``lstsq`` (a cuSOLVER SVD
  per cycle on GPUs). On the RAE 2822 NPARC grid (23.5k cells, SA, FP64, one
  A100) these with the line-solve block products below took a Newton step
  from 13.2 to 9.8 ms. The run took the same 760 iterations and CL agreed
  to 1e-6. With forces integrated by one compiled kernel (post/forces.py),
  a whole run went from 43.1 to 12.0 ms per iteration.
- **`max_relative_update`.** Rejection alone only stops steps that leave the
  physical domain. On TMR NACA 0012 at 15 deg, 449x129, accepted steps built
  an odd-even checkerboard in nu~ and rho within 600 steps, after which every
  step was rejected; bounding the relative change (0.2) cured it.
- **The bound is per cell (Dec 2026).** One global factor let a handful of
  cells set every cell's step and freeze the CFL (it grows only on a full
  step): CRM 450k at 1.2 orders after 6000 steps (omega 0.04 every step, nu~
  checkerboard in ten tip-TE cells), SuperWing 467k at CFL ~30 and omega
  0.03-0.12 for 4000 steps, a 1.39M wing with its CFL collapsing to ~1.
  `relaxation: cell` scales each cell by min(1, f / its relative change),
  judges the linear solve unscaled, and lets the CFL grow while <= 0.1% of
  the interior cells are bounded (`implicit.CELL_SHARE`). Same fixed point.
  Bound 0.2, same cases: CRM settled in 1840 steps (CL 0.502870, CD
  0.022494; unbounded 2840, 0.502866 / 0.022494); SuperWing 467k 800
  (CD 0.013431; unbounded restart 0.013430); 1.39M settled in 1240 steps,
  33 min on an A100 (CL 0.219173, CD 0.012519; global: 5000 steps with the
  CFL collapsing to ~1, then a 3000-step Krylov restart to 0.219127 /
  0.012521, ~3.5 h; 1.45 s/step against 0.79 then, node load not checked); M6 135k 480 (global 1560, CD
  0.022996 vs 0.022988); NACA 0012 260/720/1340 (global 300/720/1500), RAE
  2822 780 (760), forces identical. 30P30N on JAXA's fine grid does not
  settle either way (CL swings 0.13-0.19): the flow, not the bound. Next if
  needed: a per-cell CFL (FUN3D HANIM, DLR TAU/CODA) instead of scaling
  after the solve.
- **Fine levels without sequencing: the grid's worst cells decide (Dec
  2026).** SuperWing 0, cond. 3, cold start, bound 0.2. With the tip cap's
  ring cells re-spaced along the rounded tip (wingmesher; largest growth
  between neighbours 3.22 -> 2.12 on L1): L1 504k settled in 620 steps,
  643 s (CL 0.219364, CD 0.013382) against 780, 664 s on the old 467k grid
  (0.219599 / 0.013416), `res max` no longer pinned to one tip cell. L0 on
  four A100s: the old 3.73M grid peaked at 3.7 orders, then one cell at the
  tip trailing edge grew until the CFL fell from 568 to 0.5 and the run
  stalled at 1200 steps (3.04 orders, CD 0.010986, wrong); the new 4.03M
  grid settled in 2320 steps, 77 min (5.97 orders, CL 0.218627, CD
  0.011757). Steps still grow with the grid (620 -> 2320), and on L0 the
  CFL was at its cap of 1000 from step 400: most of them are the
  defect-correction tail (~1.25 orders per 1000 steps), not the transient.
- **The residual norm is of the rate R/V (Dec 2026).** `sqrt(sum V R^2 /
  sum V)` with R the flux sum counted a cell ~V^3 in its rate; on a wing grid
  (volumes 1e-9 to 5e2) 0.99998 of the norm came from the outer half of the
  layers, and `res max` sat at the far field. Now `sqrt(sum R^2/V / sum V)`
  and `res max` is the largest |R|/V. Forces unchanged (NACA 0012, RAE 2822,
  flat plate identical to 4-5 digits); the SER ramp reads the norm, so step
  counts move a little (NACA 0012 300/720/1500 vs 440/880/1580 before).
  Restarts start from `summary.json` `convergence.residual_peak` (same norm
  only), so a restart can settle.
- **What holds the DPW-5 tail (Dec 2026).** CRM WB L1 639k, restarted from
  its 4700-step result for 500 steps with the `Bound_*` monitors and a
  per-cell dump of the bound (removed after): in every step at the CFL cap some cell is bounded,
  always by `nu~` (never density or pressure), ~65 cells (0.01%), median
  factor 0.34, smallest 0.02. Two places, both in the first four cells off
  the wall: the tip trailing edge (x 6.47-6.81, y 4.12-4.20) and the
  wing-root trailing edge at the body (x 5.26-5.36, y 0.43-0.70, the
  side-of-body corner flow). No cell has `nu~ < 0` (`nu~/nu_inf` ~1-4 where
  bounded): not an SA-neg matter. The residual stays at 5.15 orders.

- **A per-cell CFL does not cure the DPW-5 tail (Dec 2026).** A first
  `local_cfl` (a bounded cell's CFL cut by `cfl_cutback`, grown back by
  `cfl_growth`): DPW-5 L1 restart, 500 steps: bounded cells halve (median
  65 -> 32 per step) but every step at the cap still has one, and the
  residual stays at 5.12-5.15 orders. SuperWing 0 L1 cold: the CFL reaches
  its cap at ~140 instead of 238, the residual then tracks the default
  (1.6e-7 vs 1.7e-7 at 620). Neutral on the tail; removed then, back for
  the collapse below.
- **What collapses a fine 3D run, and the per-cell CFL that stops it (Dec
  2026).** SuperWing 0 L0 (4.12M cells, M 0.767, 2.27 deg), from the
  freestream: the CFL never passed ~350 and fell to 0.5 at step 1200,
  `stalled` at 2.2 orders. In the stalled field a cluster of cells in a
  tip-cap block at the tip trailing edge (one block, two cells across, from
  the wall out ~25 layers) held pressure down to 1e-10, density 0.08 to 15
  between neighbours and nu~/nu_inf alternating +560/-535; the rest of the
  field was converged. The cells are sound (angles 58-65 deg, growth
  1.1-1.2); the Jacobian is not singular there (its nu~ diagonal positive,
  within 10 % of the preconditioner's). Taking the SA production out of the
  Jacobian made it collapse sooner (step 600). One Newton step from the
  stalled field: at CFL 294 the requested relative changes there reach
  1e11, at CFL 0.5 they are sensible. So the per-cell bound (`relaxation:
  cell`) lets a cell whose solve is poor drift 20 % a step into a state that
  is positive but meaningless; it then holds the residual, the CFL is cut
  and SER cannot raise it again. `local_cfl` gives such a cell its own small
  step, where its solve is accurate: the same case settled in 2160 steps
  (5.96 orders, CL -0.245279 vs -0.245277 with `grid_sequencing` 2); with
  sequencing as well, 1080 steps on L0 instead of 1600 (5040 s vs 6400 s).
  At 6.84 deg (no collapse): 2020 steps vs 2220, the same forces. Kept, off
  by default.
- **Second-order Jacobians in the tail: the linear solve is the limit (Dec
  2026).** From freestream, GMRES as stated, `line_j` throughout; orders
  from the peak (the frozen-limiter rows: the second-order Jacobian with the
  limiter's coefficients held fixed, and Newton on the residual with them
  frozen and refrozen every 100 or 20 steps; both removed):

  | | NACA 0012 SA 10 deg 113x33, van Albada, 1200 steps | same, minmod | RAE 2822 case 6, van Albada, 2000 steps |
  |---|---|---|---|
  | first order (defect correction), 10x2 | 3.86 | 3.70 | 11.55 |
  | exact, 10x2 | 6.56 | 6.57 | 8.91 |
  | exact, 30 / 1e-3 | 7.25 | 7.29 | 5.34 (GMRES fails, CL off 1.4e-4) |
  | frozen-limiter Jacobian, 30 / 1e-3 | 4.85 | 3.56 | 4.08 |
  | frozen residual, refreeze 100 | 3.90 | 3.42 | 3.30 |
  | frozen residual, refreeze 20 | 4.54 | 3.39 | 3.50 |

  With `van_albada_smooth` (no switch anywhere) defect correction still
  stalls on the NACA case (3.73) and RAE (5.40), and exact 10x2 gives 6.80
  and 9.19: the defect-correction stall there is the J1/J2 gap, not limiter
  switching. Every second-order operator is solved badly: GMRES reduces its
  residual by 0.3-0.8 (defect correction: ~0.01), the first-order line
  preconditioner being too far from J2. The frozen-limiter Jacobian of the
  true residual stalls where the limiter is active (4.85 with GMRES at
  9e-4): its Newton direction misses the limiter's switching.
- **Krylov-accelerated defect correction: tried, removed (Dec 2026).**
  Flexible GMRES (Saad 1993) on the second-order system, each iteration
  preconditioned by the defect-correction solve, the outer rows weighted by
  1/sqrt(V) and per equation by 1/its norm (unweighted, one far-field nu~
  cell or the nu~ equation was all the minimization saw, and it returned
  null updates). In 2D it cures the stall: NACA 0012 113x33 10.3-12.2
  orders in 1200 steps against 3.7-3.9; RAE 2822 10 orders at 379-580
  steps against 1630, same wall time; forces to 8 digits. A switch from
  defect correction once it slowed at the CFL cap cost nothing where it
  never fired (RAE 2822, SuperWing L1). In 3D it gave a deeper residual
  but not faster forces: DPW-5 L1 from freestream with the switch settled
  at 5733 s against 4317 (1.3e-8 against a 6e-7 plateau), CL within 1e-4
  at the same time (3252 s against 3373); SuperWing L1 always accelerated
  was behind (4.9 orders in 1768 s against 5.65 in 643). 4.7 s/step
  against 1.04. Removed as not useful for settled forces; the 2D gain was
  where defect correction stalls only after the forces have settled.
- **What limits the time to settled forces in 3D (Dec 2026).** Not the
  linear solve. SuperWing L1 (GMRES reduction 0.77 at CFL 1000 with
  line_j): `krylov_subspace` 30 brings it to 0.06 and settles in 700 steps
  instead of 960, but at 2.8 s/step against 0.8, 2075 s against 874.
  DPW-5 L1 at `cfl_max` 1e4 (with the cut below): CL within 1e-4 at 3785 s
  against 3373 s at 1000, settled at 4460 steps; ten times the CFL bought
  nothing, the flow's own transient is what takes the steps. A linear
  multigrid preconditioner (line_j-smoothed V-cycle on the sequencing grids,
  coarse operator the rediscretized first-order residual: consistent with
  the Galerkin product to 0.2 %) did not beat line_j alone on NACA 0012
  113x33 at CFL 1e3-1e5 and was removed. Grid sequencing, which runs the
  transient on the coarse grids, is what helps: DPW-5 L1 with
  `grid_sequencing` 3 (1248, 9984, 79872 cells, 284 s together) reaches CL
  within 1e-3 at 612 s (1701), within 1e-4 at 2166 s (3373), settled at
  3097 s (4317), CL 0.503667 against 0.503680. SuperWing L1 allows one
  level (45 spanwise cells below): 471 s against 545 to CL within 1e-4,
  settled at 893 s against 874-911. Of the four 3D histories, SuperWing L1
  and L0 converge steadily (3 and 1 orders per 1000 steps at the end), CRM
  450k slowly and not monotonically (1.6 per 1000, from 4.3 back to 3.5
  orders), DPW-5 L1 stalls at 5.15 orders; in all four the forces settle
  first.
- **A step that barely solves its system cuts the CFL (Dec 2026)**, any
  Jacobian: linear reduction 0.9 or above. With `cfl_max` 1e4 defect
  correction on DPW-5 L1 reached CFL 6040, where line_j-preconditioned
  GMRES reduced 0.94, then 0.999999: accepted (below 1), so the CFL was
  held, and the run took null steps from step 350 on (CL frozen). The
  baselines never reach 0.9 (DPW-5 L1 0.32, SuperWing 0.86, CRM 0.88):
  unchanged there; RAE 2822 and NACA 0012 identical within a few steps.

## solvers/driver.py

- **Forces judged over a fixed window (Dec 2026)**, `settle_window` 500
  iterations, not the last quarter of the run. Replayed on recorded
  histories: DPW-5 L1 stops at 4020 instead of 4700 (CL within 1.6e-5),
  CRM 450k 2620 (2840), SuperWing L0 2240 (2320). CL was not settled at
  2500 on DPW L1, as had been read: its spread over 500 steps was 8e-4
  there and halved every ~500 steps, the slow tail itself. Short runs are
  judged more strictly: the 620-step SuperWing L1 and 1020-step M6 runs had
  stopped on a 155-255-step quarter; they now need 500 flat steps.
- **Force-based stopping is the default** (`convergence.forces_tol` 1e-4,
  the gallery's settledness bar, applied to CL, CD and CM). On the M6 1.08M
  level from freestream it stops at 2540 steps with the forces within 3e-6 of
  the 3000-step values; 1e-5 did not stop within 3000 (the last-quarter
  window still holds the early drift). RANS residuals stall at
  round-off 10-11 orders down, and some cases at 2-3 (30P30N L1, NACA 0012
  at 0 deg) with the forces settled to six digits long before. On RAE 2822
  the run stops at 940 of 6000 steps with the 6000-step forces to every
  printed digit; on the M6 135k level at 1600, the same forces to six digits
  whatever the Krylov settings.
- **A frozen run stops as `stalled`, never `settled`.** When every step is
  rejected the state does not move, so the forces are flat and would pass
  the settledness test (a mis-started 1.08M M6 run stopped as settled after
  260 steps that way). A block whose residual is bitwise constant is no
  progress, whatever the equations.

- **Convergence is judged from the running peak.** Started from uniform
  freestream, the first residual is near zero (every cell away from the wall
  is in equilibrium), so normalising by it reports a residual that appears
  to grow through the transient.

## core/config.py

- **float64 only.** A float32 path existed and was removed. The 5.9x
  double-precision penalty on a 4 GB laptop card is real,
  but every verification gate must run in double: a suite that cannot tell a
  bug from round-off is no use, and no result was ever quoted from
  the single-precision path.
- **HLLC by default**: it resolves a stationary contact exactly and needs no
  entropy fix, so the scheme carries no tunable dissipation.
- **Krylov sizes.** The Arnoldi loop (solvers/krylov.py) runs to full length
  whether or not it has converged, testing only between restarts, so a large
  subspace is paid in full every step: small subspace (10), two restarts.
  Measured on an A100, every point cold: 30x3 settled RAE 2822 SA at 5 and 6
  degrees, where 10x2 stalled at 6000 steps (whole 2.31-7 degree set 210 s
  against 238 s), but ran NACA 0012 SA at 10 degrees, Clark-Y, the flat plate
  and NACA 0012 laminar 1.6-2.4x slower, and did not settle 30P30N in 8000
  steps (1537 s against 165 s); 20x2 lay between. Ending a cycle as soon as
  the tolerance is met (tried from Xavier Bertrand's branch) saved no steps
  on RAE 2822 and cost more per step; `krylov_tol` 0.06 took up to 5x more
  steps at 7 degrees. So 30x3 is a per-case setting for transonic incidence
  (docs/guide.md, Polars), not the default.
  Inexact Newton tolerance 1e-2 (Eisenstat and Walker, SIAM J. Sci. Comput.
  17 (1996)).
- **CFL ramp defaults.** Start at 10 (five times what the explicit path
  tolerates); growth capped at 1.3 per step and earned by the residual
  reduction; `cfl_max` is a backstop, not a tuning knob: the ramp settles at
  whatever the preconditioner sustains, limited in practice by
  `krylov_success`.

## numerics/riemann.py

- **Why HLLC.** Roe's scheme is shock-unstable on high-aspect-ratio cells, and
  the TMR grids reach such ratios at the shock foot: on 448x128 at M 0.8 the
  transonic shock never settled (CL oscillating 0.04-0.28), curable only by
  an entropy-fix coefficient large enough to bias CL by 16%. HLLC takes its
  dissipation from wave-speed estimates, has no vanishing eigenvalue, and
  needs no fix. On the O-grid at M 0.8, alpha 1.25, 128 squared, the two agree
  to three digits (CL 0.33567 vs 0.33585, CD 0.025711 vs 0.025698, observed
  orders 0.94/1.37 vs 0.92/1.33), so Roe stays as the independent check, 15%
  cheaper per iteration.
- **Contact resolution is required**: a slip wall has `vn = 0` along its
  length, so a flux that smears contacts smears exactly where CL and CD are
  computed. A Rusanov entry was built and removed for that reason.

## numerics/reconstruction.py, numerics/limiters.py

- **Raw index differences, not spacing-weighted gradients.** Limiting a
  gradient over the real cell spacings is the formally correct second-order
  form on a graded grid; it was built, measured and removed. On the strongly
  graded TMR C-grids it lost badly (transonic CL 0.1854 against 0.2461,
  oscillation 4.5x larger): the TVD region of a limiter depends on the spacing
  ratio and these limiters ignore it. On the mildly graded conformal O-grids
  it lost marginally, for no gain in order (CD 0.003103 against 0.002831 at
  128 squared, observed order 1.16 against 1.13). The weighted variant is in
  the git history.
- **Limiters take differences `(a, b)`, not ratios**: no 0/0 on a flat field,
  no guard epsilon. Every limiter must return exactly `a` at `a == b` (second
  order in smooth flow); this is unit-tested.
- **minmod vs van Albada.** On the explicit path on TMR's C-grids minmod held
  a transonic shock where van Albada reached 2.29 orders against minmod's
  4.39 (later confounded by those grids' own limit cycle). Van Albada came
  back for RAE 2822: smooth where active, close to the central
  slope in smooth flow. Van Leer is in the git history.
- **Venkatakrishnan is deliberately absent**: it is a smooth Barth-Jespersen
  for unstructured grids, not a slope-ratio limiter; fed `r = a/b` it returns
  `phi(1) = 3/4`, quietly losing second order.

## numerics/slabs.py (one case over several GPUs)

- **Explicit halo exchange for the stencils, automatic partitioning for the
  rest.** Left to XLA (GSPMD), the split step made one exchange per shifted
  array, ~1000 per step body: on the M6 1.08M grid, four A100s were 3.2x
  slower than one (all four GPUs talk over PCIe and the socket link, no
  NVLink). `block_residual` inside `shard_map`, each device taking `g` rows
  from either neighbour once per evaluation, brought it to 32 exchanges and
  four V100s 1.83x faster than one (2196 -> 1201 ms per step), a quarter of
  the memory each. The residual's stencils reach `g` cells, which is why
  `g` rows suffice and the unsplit edge padding reproduces the canvas ends.
- **No whole-canvas gather on a split canvas**: a flat gather of a split
  array is an all-gather (a copy of the state to every device). So the split
  atlas fills ghosts and face-average neighbours by gathering only the cells
  that move, and the line chains of a single 3D block are slices, run over
  every canvas row (ghost rows inert) so the split axis is never sliced. The
  unsplit atlas keeps the flat gathers: one code path each, same values.
- **Only the case's own grid is split**; grid-sequencing levels are small and
  run on one device (with the default allocator device 0 then keeps their
  memory: `XLA_PYTHON_CLIENT_ALLOCATOR=platform` for a sequenced split run).
- **The block's reports are replicated explicitly** (`out_shardings` of
  `make_block`). Left to the compiler, the SuperWing L0 grid (3.7M cells,
  four A100s) got a `Monitors` field back with no sharding at all and
  reading it failed (`UnspecifiedValue ... is_fully_replicated`); the M6
  135k and SuperWing L1 splits over two and four V100s had not. With
  `P()` the same L0 case ran on four A100s, 1.7-1.9 s per step.

## mesh/coarsen.py

- **Grid sequencing coarsens the case's own grid** (every other node, the
  segments' indices halved), so it needs no second grid file and works for
  generated, file and multi-block grids alike. Injection (each child takes its
  parent's value) is enough: from the settled 135k M6 level, the 1.08M level
  had its forces within 1e-4 of the 3000-step values for good from step 620,
  against 1760 from freestream. The canvas padding cells must keep the
  freestream start (a zero density there fails every step's physicality test).

## core/linalg.py

- **The line solve is block cyclic reduction**, Thomas kept as the reference
  in the tests. A Thomas sweep is `2L` dependent steps per application
  (`L` the chain length), each a small kernel: on an A100 the preconditioner
  was 89% of an RAE 2822 Newton step (121.7 against 13.6 ms with full-length
  GMRES). Odd-even reduction is `ceil(log2 L)` levels for about twice the
  flops: per apply 3.52 -> 0.136 ms on RAE 2822 (flow chains of 128), 2.08 ->
  0.24 ms on M6 135k, and still faster at 1.08M cells (4.81 -> 2.89 ms) once
  the power-of-two padding was dropped (with it, 1.08M was no faster).
  `lax.scan(unroll=8)` gave only 2-4x and was dropped.

## solvers/krylov.py

- **Right preconditioning.** On TMR's 112x32 C-grid at CFL 1000, ten
  left-preconditioned GMRES iterations returned a true residual 3.1x larger
  than they started with; ten right-preconditioned ones 0.47x (0.18x with the
  lines continued through the wake cut).

## derivatives.py, solvers/sensitivity.py

- **Defect correction, not Krylov, for the tangent solves.** On the
  converged `naca0012_laminar` and a 128x64 `clarky_sa`, GMRES on the exact
  second-order Jacobian, right-preconditioned by the line solves, stalls:
  GMRES(50) at 4.0e-4 (laminar) and 5.8e-3 (SA) relative residual, flat
  from 4000 iterations on; 800 unrestarted vectors 4.1e-3; GCROT(30, 20) and
  LGMRES 5e-3 and 2e-2 after 6200 products; an outer flexible GMRES around
  the Newton solve 3e-4. The system is consistent (`A^T r` of the stalled
  residual is not small) and its Ritz values have positive real parts
  (smallest 0.008): the line preconditioner, a first-order upwind Jacobian,
  does not see what the second-order one adds. Iterating the implicit
  solver's own Newton solve, `x <- x + G (b - A x)`, converges instead,
  about half an order every 50 steps: 1e-10 in ~1100 steps on SA. The
  derivatives then match central differences to 6e-7 (SA dCL/dalpha) and
  4e-6 (laminar).
- **No adjoint yet.** The transposed iteration, `lambda <- lambda + G^T
  (g - A^T lambda)` with `G^T` GMRES on the transposed Newton operator (the
  line preconditioner's transpose from `jax.linear_transpose`, exact), stalls
  at 0.62 for dCL/dU on the SA case after two steps: its inner GMRES makes no
  progress on residuals concentrated in the second wall cell. A linear `G`
  (the line solve alone, whose transpose would converge exactly as the
  tangent) diverges at CFL 20. Reverse mode also needs the face-gradient
  solve (numerics/gradients.py) guarded on degenerate canvas faces, whose
  `1/det` is masked forward but gives `0 * inf` backward.
- **A smooth limiter for derivatives.** `van_albada` cuts the slope to 0 at
  `a*b <= 0`, a kink in its derivative. On a transonic NACA 0012 (Euler,
  M 0.75, 2 deg, 96x48) the tangent then misses central differences by
  2e-3 in dCL/dalpha whatever the step; with the unclipped form
  (`van_albada_smooth`, `eps^2 = 1e-12`) by 5e-7 against differences
  extrapolated from 0.005 and 0.0025 deg (7.7e-5 at 0.01, all truncation).
- **Forces through one function.** `integrate_forces` converts
  `force_coefficients` (JAX, traceable in the freestream); against the
  NumPy sums it replaced, 1.1e-15 relative at most (2D, multi-body, 3D).

## mesh/atlas.py

- **Line chains stop at other blocks.** Continued through every interface,
  30P30N L1 ran 2.1x slower per step (chains of 190 cells instead of 66) for
  no convergence gain; only a block's own j-cut (the C-grid wake) is crossed.

## mesh/overset.py, mesh/sharedwalls.py, geometry/search.py (overset grids)

- **The fringe is made of block cells, not ghosts.** Two layers of a grid's
  own cells are interpolated, filled before the ghost stages: ghosts beside a
  fringe, interface copies included, then follow with no special case, and a
  solved cell's stencil is the same as anywhere else. The ghosts beyond an
  `overset` side are inert.
- **Coupling is implicit in the operator, explicit in the preconditioner.**
  The interpolation is inside the residual, so its Jacobian-vector products
  carry the other grid's change; the line chains stop at the fringe.
  Manufactured solution, box and rotated patch against the box alone, Newton
  steps to 1e-13: 135 / 126 (96^2 box), 289 / 254 (192^2), 642 / 509 (384^2).
- **Primitives, weights in [0, 1]**: density and pressure stay positive.
  Mass, momentum and energy are not conserved across the overlap. A fringe
  cell without a donor (an orphan) is an error.
- **Order.** Same case, box 48^2 to 384^2 (one H200 slice): L2 orders at the
  last refinement 1.99, 2.13, 1.98, 1.98 (rho, u, v, p). The max error sits in
  the solved row beside a fringe; its order between levels is 1.7 to 2.3, the
  pressure's lowest (1.73, 1.79, 1.69; the box alone: 1.87, 1.95).
- **Hole cutting (2D).** A cell is unusable if its centre is inside another
  component's walls (winding number). Where components overlap, the thinner
  cell (volume over largest face) is solved, except at like thickness (below)
  and that wall cells are always kept. By volume, a background took over inside the boundary layer of
  the 30P30N's main element: its cells there are thin but long. Two fringe layers
  are then laid round what is solved, and a fringe cell whose donors are not
  all solved promotes them, or itself, to solved until every one is served.
  What is left without a donor is an orphan and an error. The cut's outline
  follows the cell sizes, so it can be ragged; it need not be smooth.
- **Outputs see the interpolated state.** The marching state holds stale
  values in the fringe; forces, files and the next grid level take
  `with_fringe(U)`. Residual fields are zero in cells that are not solved,
  and `Status` (1 solved, -1 interpolated, 0 cut) is written.
- **Judge it on a grid that resolves the wake.** The first study used
  O-grids. Behind a sharp trailing edge their cells fan out: on 512 x 256
  cells (M 0.5, 2 deg, Re 5000) u at x = 1.1 was +0.017 at its lowest, a
  C-grid's -0.058, and CL 0.0652 against 0.0387. Shifting the outer half of
  the O-grid by half a cell moved CL by 0.011, more than on the coarser
  levels: the wake's error, not a test of the interpolation.
- **High lift: one layer per element, over a background** (`overset_elements`).
  Each layer is built without looking at the others, so a moved element
  carries its layer along: 20 flap settings (-10 to +8 deg, gaps 0.95 to 2 %)
  cut without orphans from one set of layers. Each layer must be about four
  background cells thick everywhere. What limits it is the main element's
  cove step: layers from 0.03 on fold there.
- **At like thickness the body's own grid is solved** (`LIKE`). Decided by
  the thinner cell alone, a C-grid cut into two overlapping parts of the same
  resolution changed over right behind the trailing edge: laminar CL +14 %
  (NACA 0012, M 0.5, 2 deg, Re 5000), -0.13 % with the preference.
- **3D bodies** are found by the solid angle their wall turns round a point;
  a half model is closed by its image in the symmetry plane. ONERA M6, 189k
  near-body cells cut 0.3 off the wing over a background of 0.04: 819k cells
  solved, 13k interpolated, no orphans, about 80 s on one CPU.
- **Donors may be mirror images.** The first cells of two grids lie at
  different distances from a symmetry plane, so a donor hexahedron can need
  the cells behind it: a donor is then the cell reflected, its normal velocity
  negated (`Fringe.mirror`). Interpolation stays exact there for a normal
  velocity linear in the distance.
- **Walls that overlap** (`mesh/sharedwalls.py`, 3D): several grids describe
  one skin, as a wing, a fuselage and the collar between them. Cells of like
  thickness there are chosen by their largest face, so whole lines off the wall
  are kept or cut; a cell is looked for in the other grid from that grid's own
  wall; forces count each piece of skin once (`Walls.weight`).
- **Which wall, exactly, matters.** Cells see bilinear faces, not the two
  triangles of each, and donors, interpolated between centres, see the surface
  through the faces' centres. On a cylinder (radius 0.5, first cell 1e-4) donors
  sought from the triangles gave a receiver up to 29 times its wall distance,
  with nothing to show for it; from their own surface, within 2 %
  (`test_donors_see_the_receivers_wall_distance`).
- **Under a wing's root the walls turn half round** (`INSIDE_SHARED`): the wing's own
  wall is open there, so fuselage cells beneath it measure 0.49, not 1; in the
  open it is 0. The limit is 1/4.
- **A donor may not be far thicker than what it serves.** A far-field cell can
  hold a whole fuselage between its corners, none of them inside: no hole is
  cut, and it is a valid donor for cells on the wall. Beyond `COARSER` a cell is
  solved itself; at a grid's edge, beyond `COARSEST`, it is an orphan. Without
  this the workshop wing-body at every 4th node reported no orphans, with a
  median donor to receiver volume ratio of 2300.
- **Coarsening an overset grid by dropping nodes thins its overlaps.** The same
  grid's orphans: 9814 of 30159 fringe cells at every 4th node, 13628 of 135028
  at every 2nd, most of them within two cells of the neighbour's edge,
  3848 of 605421 on the whole grid, and none after the two points above and the
  next. Keep every node across an overlap instead, each grid its own way
  (`validation/overset_wingbody.py --stride`), and keep the background as fine as
  the outer cells of the layers it feeds.
- **The last orphans take the nearest point of a donor beside them** (`BEYOND`,
  half a cell): they lie in a solvable cell, but not between the centres of
  solvable ones. 121 cells on the whole workshop grid, nearly all at one spot of
  the wing tip; `describe` counts them.
- **Checked in a flow**: laminar cylinder (M 0.2, Re 40), its wall in two
  overlapping arcs against one ring: CD -0.07 % with a first cell of 0.01,
  -0.53 % with 0.0005 (the ring's own CD differs by 2 % between the two).
- **Inside or not is asked once per region**: neighbours nearer each other than
  one of them is to a wall lie on the same side of it.
- **Not there yet**: several grid files in one case.

## mesh/highlift.py, mesh/blocking.py (multi-element grids)

Measured on the 30P30N's elements at 150 wall cells per chord (75.9k cells
main + flap, 113k all three), quality as `tests/unit/test_highlift.py`
measures it.

- **One chain template, not three.** An O-layer's outer contour is rounded at
  every trailing edge (and the 30P30N's are blunt), so a cut leaving the nose
  tip meets the contour tangentially: blocks cannot be split there. The
  families are compositions per element pair: a slot block over the
  downstream element (left side the gap cut and the upstream base, top the
  upstream wake), a cove block (upstream lip to base, gap cut, downstream
  nose, mouth), a drop from every lip. Fill blocks have `j` from a wall where
  they touch one.
- **The gap is a side, never a chain member.** With the gap cut in the
  chain of one block over everything, 80 i-lines packed into the 0.005 gap
  ran up to the middle loop and Winslow's `psi` lost authority there (cells
  of 0.004-0.007 against 3e-4 wanted, 95x across the cut). As a side of both
  the cove and the slot it is 5-6x at worst, median 3.
- **Wakes are offsets of the slot's floor.** A Hermite wake from a slat's
  trailing edge cannot follow the main element's surface; the floor (the
  downstream contour and wake) offset node for node, by the gap growing 10 %
  per unit length, does, and gives the slot straight near-normal lines. The
  normals are smoothed over two offsets and the curve over one, then the
  nodes put back at their arc fractions (averaging alone slid them: 12.7x
  at the main element's base); unsmoothed, the flap's base creased the main
  wake (17-24x across it).
- **Connectors fixed, each block smoothed alone.** Smoothing all blocks at
  once with the connectors' nodes free (stencils across blocks) let corners
  collapse where three blocks meet (the slat cusp folded); anchoring the
  cuts' ends folded where anchored met free. Fixed Hermite cuts with spacing
  matched at their ends: no fold in any family.
- **Spacing control, iterated.** Thomas-Middlecoff `psi` interpolated from a
  block's sides ignores the layer it sits on (first cells 10-20x the layer's
  last step mid-block). `psi` from the heights wanted off the bottom and top
  (per j line, from its end nodes alone) fixed the medians; three
  GRAPE-style rounds (heights rescaled by sqrt(wanted/got)) brought the
  concave-corner peak from 26.6x to 22.8x and medians to 1.1-1.4; more
  rounds skewed the cove and slot (12 rounds: 11 deg) and cost 100 s.
- **Near-wall layer.** Hyperbolic marching folds into a concave corner
  (the main element's cove step) at any thickness above about a wall cell:
  its smoothing is raised 31x there, ramped from zero at the wall so the
  first steps stay normal; a residual fold halves the thickness round it and
  marches again. A sharp convex corner (the slat cusp, 18 deg) twisted its
  first cells until the corner's two neighbours were placed equally far
  (the step is normal to the chord through them). The march's smoothing at
  the wall tilted the first step 5-8 deg on the slat and main noses; from
  zero at the wall (except within two nodes of a convex corner, whose fan
  needs it) the wall is orthogonal to 0.05 deg. The first cell is
  re-marched until within 1 % of the wall spacing (up to 6 passes; the
  marching's area smoothing moved it 3-12 %).
- **Sharp trailing edges.** A sharp trailing edge is the layer's seam node:
  the convex-corner test (heading jumps, unwrapped) missed it, the wall got
  no smoothing there and the layer folded, then was thinned to the floor
  and refused (every sharp main element with a flap). Turning is taken from
  each node's two edges instead, and the edge's two neighbours placed equally
  far, as at the slat cusp. NACA-based sections then build at 22-38 deg.
- **Targets not met yet.** Smallest angle 20 deg: 17.4 deg at the
  main element's concave cove corner (one layer cell), 12.9 deg where the
  cove narrows into the flap gap (66 cells), 16.4 deg where the slot's left
  side turns from the gap cut onto the upstream base. Interface growth 1.3:
  22.8x at the concave corner (the layer is thinned there and the cove's
  lines fan), 5-7x round the gap; medians 1.1-1.4. Tried and dropped:
  splitting the cove at its corner (to the downstream nose in proportion, or
  at its nearest point: slivers of 0.1-7.5 deg), and starting the slot where
  the channel narrows to three gaps (its left side then ran along the
  ceiling, parallel to its floor, and folded).

## 3D

- **Face vectors from the diagonals' cross product**, `S = (x_c - x_a) x
  (x_d - x_b) / 2`: the vector area of every surface the face's edges bound,
  so a cell's six vectors sum to zero exactly on warped faces and a
  collapsed face (a pole) is exactly zero. Volumes `(1/3) sum S . x_f`
  equal the trilinear hexahedron's (tested against Gauss quadrature).
- **Face gradients: the 2D diamond generalized** (centre-to-centre vector
  plus the face's two diagonals, node values and positions both averaged
  from the 8 surrounding centres), not Green-Gauss on a dual cell: exact
  for linear fields on any hexahedra, the same property and code as 2D.
- **The pole is an interface**, `i_min` facing itself half a turn round the
  O seam: the ghost across the axis is the diametrically opposite cell. Its
  faces have zero area, so it only feeds slopes and gradients.
- **Plane-reflection ghosts on skewed cells** (walls, symmetry; 2D and 3D):
  the face state is off by O(h tan theta) on a cell skewed by theta, an
  O(1) local truncation error. Measured with the 3D MMS on a warped cube:
  first order in the solution with Dirichlet ghosts placed that way, second
  order with ghosts at the cells of linearly extrapolated nodes (a point
  reflection through the face midpoint). Kept for the physical conditions
  (standard; the M6 wall is within 2 deg of orthogonal except at the sharp
  trailing edge and the leading-edge seam); the MMS uses the latter.
- **3D incidence is in x-z, span y** (TMR's wing grids): `freestream_primitive(flow, 3)`
  is `M (cos a, 0, sin a)`; a 2D grid extruded in z needs the freestream
  passed explicitly (tests/verification/test_extruded.py does).

## Multi-block 3D (mesh/assemble3d.py, mesh/atlas3d.py)

- **Interfaces from the geometry, orientation from the corners.** Each
  boundary quad is matched to the one whose four corners coincide under one
  of the eight orientations of a quadrilateral (KD-tree on centroids,
  tolerance 5% of the shorter of the face's shortest edge and its cell's
  width, as in 2D). The orientation gives `axes` and `flip` of the
  `InterfaceRect`, so a one-cell-wide interface is oriented too, and partial
  faces and C-cuts come out of the same code. The CGNS `Transform` is not
  read; the file's 1-to-1 ranges only cross-check the matching.
- **Blocks keep the file's index order.** The wall-normal index is chosen in
  the atlas (`line_axis`: the normal of the wall faces, else of the
  far-field faces), where the conditions are known; the preconditioner's
  links index the canvas faces of all families concatenated. Transposing
  blocks on reading would have needed the conditions at assembly time.
- **Fill order per block, wall-normal pair first.** A ghost between two
  physical sides is filled by one condition applied to the other's ghost,
  and its centre reflected through two planes; two reflections commute only
  for orthogonal planes. With the stages in fixed index order (`j, i, k`), a
  re-indexed M6 split differed from the single block by 5e-4 (laminar) at
  the wall-symmetry edge; with the wall pair first, then by 4e-7 at the far
  field of the outer blocks (no wall: still `j` of their own frame); with the
  far-field normal as their line axis, 4e-15. Corners between two physical
  sides that are both off the line axis (e.g. symmetry and inflow) still
  depend on the index order: none of the grids here has one.
- **Repeated fill passes.** A stage extends each side over the ghosts of the
  stages before it, reading the partner's ghosts there. Across an interface
  that maps my `k` to its `i`, that partner ghost belongs to the same stage
  and is not filled yet. The three stages are repeated until a pass reads
  filled cells only, found once in NumPy (`_passes`): 1 pass for a single
  block (bitwise as before), 2 for the CRM grid and the permuted M6 splits.
  The edge ghosts round a vertex of three blocks become copies of one of
  them, value and centre together, so the diamond gradients stay exact for
  linear fields there (tests/verification/test_irregular3d.py).
- **Packing**: tiles in the plane of two canvas axes (the 2D `_pack`), as
  deep as the deepest along the third, choosing the axis that gives the
  smallest canvas. CRM: 1.70x the cells at 450k, 1.41x at 3.6M (ghost rings
  and gaps). A better packer only if memory requires it.
- **Measured (CPU)**: CRM 450k, assembly 7 s, atlas plans 14 s, freestream
  residual 1e-13 off the wall.
- **CRM 450k, `max_relative_update` off** (`adodg_crm_wing`). With the M6's
  0.2 the run reached `max_iters` (6000 steps) at 1.2 orders, the forces
  still drifting: the CFL never left its starting 10. GMRES was not the
  cause (linear reduction 0.001 at CFL 10, against 0.5 to succeed); the
  global relaxation was: omega = 0.04 every step, set by nu~ in ten cells
  of the first layers at the wing tip's trailing edge (an odd-even
  checkerboard there, the smallest and most skewed cells of the grid), and
  the CFL grows only on omega = 1. Copying the three-block edge ghosts from
  another neighbour left the residual there unchanged to five digits: not
  the vertex treatment. Without the bound the same case settles in 2940
  steps (3.95 orders): CL 0.502865, CD 0.022494. A bound applied per cell
  (or to the SA row alone) would keep both; a solver change, not made.
- **Memory**: 9.7 GB on one A100 for the CRM 450k canvas (0.77M cells),
  12.6 kB per canvas cell (nvidia-smi's peak, preallocation off; the M6's
  7.8 kB was XLA's compile-time estimate of temporaries, a different
  measure). The 3.6M level's canvas (5.07M cells) would need ~64 GB.
