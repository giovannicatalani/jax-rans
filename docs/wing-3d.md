# A 3D wing

The solver runs 3D grids with the same two JSON files as 2D: the dimension is
the grid's. It does not generate 3D grids: make a structured grid with your
mesher and point the case at the file. The worked example is
`examples/onera_m6_sa`, the ONERA M6 wing at NASA's Turbulence Modeling
Resource conditions (case 2308), on a small grid that ships with the example.

## 1. What the grid file must be

- **Format**: Plot3D with three index directions (formatted or binary, single
  or double precision), or CGNS in HDF5 storage (`scripts/adf2hdf.py`
  converts the older ADF storage).
- **One block or many**, point-matched: a face of one block meets whole faces
  of others, node for node (a block side may face several blocks).
- **What lies on each block side** is found from the coordinates:
    - faces whose four corners coincide become an interface, in whatever
      orientation the two blocks' indices have (between blocks, or within one:
      the seam of an O-grid round the wing section). The file's 1-to-1
      interfaces, if it has any, must agree;
    - a side collapsed to a line (every face of zero area) becomes a **pole**,
      provided it lies round a seam of the same block with an even number of
      cells. The rounded tip of the example grid closes this way;
    - every other face is named by the file (CGNS families, then BC types),
      else by the box rules of `domain.patches` (section 2).
- **Axes**: `x` along the chord, `y` along the span, `z` up. The angle of
  attack turns the freestream in the `x`-`z` plane.
- **Any index may be wall-normal.** The implicit solver's preconditioner
  solves along lines through each block normal to its wall (to its far
  field, for blocks without one), which is what makes thin wall cells
  affordable; lines stop at the block's ends.
- A block that is left-handed is reversed in `k` on reading. A folded grid
  (a cell of non-positive volume) is refused.

A half model with the root on a symmetry plane, as in the example, is the
usual set-up.

## 2. case.json

```json
{
    "general": {"case_name": "onera_m6_sa"},
    "domain": {
        "grid": "file",
        "file": "om6_strct_16x44x24.ufmt",
        "patches": [
            {"name": "symmetry", "y_max": 1e-9},
            {"name": "wall", "x_min": -1.0, "x_max": 3.0, "y_max": 3.0, "z_min": -1.0, "z_max": 1.0},
            {"name": "farfield"}
        ],
        "reference_area": 1.15315084119,
        "reference_length": 0.8016729585,
        "moment_centre": [0.0, 0.0, 0.0]
    },
    "boundary_conditions": {
        "wall": {"type": "no_slip_wall"},
        "farfield": {"type": "far_field"},
        "symmetry": {"type": "symmetry"}
    },
    "freestream": {"mach": 0.84, "alpha_deg": 3.06, "reynolds": 14.6e6, "temperature_K": 300.0},
    "material_properties": {"sutherland_temperature_K": 110.3333},
    "turbulence": {"model": "sa_noft2"}
}
```

**Patches.** A Plot3D file has no boundary names, so each boundary face takes
the name of the first rule whose box contains its midpoint; a bound left out
is unbounded. Here the root plane `y = 0` is `symmetry`, the faces inside a
box round the wing are `wall`, and the last rule, with no bounds, takes
everything left: the far field. A face that matches no rule is an error, so
end with a rule without bounds.

**Reference values.** `reference_area` is required in 3D: lift, drag and side
force are per `q_inf * reference_area`. For a half model give the half
model's area. `reference_length` and `moment_centre` are for the pitching
moment: about the `y` axis through `moment_centre`, nose-up positive, per
`q_inf * reference_area * reference_length`, pressure and friction together.

**Reynolds number.** Per unit length of the grid. The example grid has a root
chord of 1, so 14.6e6 is the Reynolds number per root chord. Use
`coordinate_scale` if your grid is in other units.

For Euler, leave out `reynolds`, `material_properties` and `turbulence` and
make the wall a `slip_wall`.

## 3. numerical.json

```json
{
    "convective_fluxes": {"limiter": "van_albada"},
    "implicit": {"max_relative_update": 0.2},
    "convergence": {"max_iters": 1500}
}
```

(The implicit solver is the default for viscous cases. Finer levels need more
iterations: raise `max_iters` to 3000 or more, section 6.)

`van_albada` is the robust choice with a shock. On coarse grids it costs
accuracy: on the 135,168-cell level of this wing it gave a drag 21% above
NASA's CFL3D on the same grid. CFL3D runs this case without a limiter and with
the third-order upwind-biased reconstruction, which here is

```json
"convective_fluxes": {"riemann_solver": "hllc", "limiter": "none", "muscl_kappa": 0.3333333333333333}
```

With it the same level is within 5.6% in drag and 0.8% in lift, and the
1,081,344-cell level within 1.74% and 0.19%. Without a limiter the residual
can stall at a few orders while the forces are steady; judge by the forces.

## 4. Check the grid

```bash
jaxrans mesh examples/onera_m6_sa
```

It prints each patch with its condition and number of faces, the wall's
extent and the grid quality, and writes `grid.cgns`: open it in ParaView
with *Load Boundary Patches* to see the wall, symmetry plane and far field.

```
grid     file om6_strct_16x44x24.ufmt: 1 block(s), 16896 cells, 1 body(ies)
         grid quality: 16896 cells, min area 1.84e-11, min angle 4.3 deg, max growth 5.42, ...
           warning: cells as skewed as 4.3 deg (under 20)
           warning: neighbouring cells growing by up to 5.42x (over 1.5)
warning  first cell up to 4.61e-05 high: y+ about 23.6 at Re 1.46e+07; for y+ about 1 use 2.0e-06
patch    'wall': no_slip_wall, 384 faces
patch    'farfield': far_field, 384 faces
patch    'symmetry': symmetry, 1056 faces
body     0: x 0.0000 to 1.4147, y -0.0000 to 1.5012, z -0.0460 to 0.0460, 384 wall faces
```

Check that every patch you expect is there with a plausible number of faces,
and that the wall's extent is the wing's, in the units of your Reynolds
number. A seam or a pole does not appear: only the faces left for the rules
do. The warnings say what this level is: a workflow test, far too coarse at
the tip and at the wall (`y+` about 24) for the values to mean much.

## 5. Run

```bash
jaxrans run examples/onera_m6_sa
```

On one V100 (excerpt):

```
    iter    res rho orders    res max      at x         y      CFL         CL         CD         CM   time s
     340  2.667e-06   1.70  1.663e-05   86.3168    4.3141      202  +0.224326  +0.039153  -0.167024     46.1
     ...
     480  2.647e-08   3.71  1.546e-07   86.3168    4.3141    1e+03  +0.221071  +0.038973  -0.163561     49.5
result   settled after 480 iterations, residual peak 1.343636e-04 -> 2.647342e-08 (3.71 orders from peak)
         CL = +0.221071   CD = +0.038973 (friction +0.005306)   CM = -0.163561   CY = +0.000664
time     46.5 s, compile ~36.9 s, 20.07 ms/iteration
```

Most of the 47 seconds is compilation; the run stops once the forces have
settled. `CY` is the side force. This level is far too coarse for the values
to mean much (NASA's finest grids give CL 0.2693, CD 0.01696): it is there
to try the workflow.

The result directory holds:

| file | content |
|---|---|
| `volume.cgns` | the whole field, every block, with its boundary patches, for ParaView or Tecplot |
| `surface.dat` | the wall as quadrilaterals: `CoefPressure`, the skin-friction vector `CoefFrictionX/Y/Z`, `YPlus`, and each face's block and indices `I K` |
| `history.csv`, `summary.json` | every iteration's residuals and forces; the forces, the case as run and provenance |

([Outputs](outputs.md) lists every variable.) For a quick look,
`python scripts/plot_wing.py RESULT_DIR` draws the pressure on the upper and
lower surfaces, with the sonic line, and a 3D view:

![ONERA M6, wall pressure on the example grid](figures/wing_onera_m6.png)

(The script assumes the layout of this grid family: the wall on `j = 0`, `i`
along the span, `k` round the section from the leading edge.)

Any grid layout: `python scripts/plot_readme_dpw.py RESULT_DIR --out DIR`
draws the whole aircraft from a half-model result (mirrored about `y = 0`),
the wall pressure with streamlines (the figure at the top of the README) and
the skin-friction magnitude. Here the DPW-5 CRM wing-body, M 0.85, 2.25 deg,
on the workshop's L1 grid:

![NASA CRM wing-body, skin-friction magnitude](figures/dpw_cf.png)

## 6. Cost

Measured on this wing (SA, case 2308), from the freestream:

| cells | device | per iteration | iterations | total |
|---|---|---|---|---|
| 16,896 | V100 | 20 ms | 480 (settled) | 47 s, 37 s of it compilation |
| 135,168 | V100 | 290 ms | 1500 (forces flat to 1e-6 from about 1300) | 8 min |
| 1,081,344 | A100 40 GB | 1.32 s | 2,520 (settled) | 57 min (an earlier version) |

The 8.65-million-cell level of the family does not fit on a 40 GB GPU; split
over four (`jaxrans run CASE --devices 4`) it needs about 33 GB on each.

Forces are steady after roughly 500 to 2500 iterations, more on finer grids:
raise `max_iters` accordingly (the example's 1500 is for its coarse level).
`history.csv` is written while the run goes, so a long run can be followed;
Ctrl-C stops it and still writes the result, and `--restart` continues it.

On a fine grid, `"convergence": {"grid_sequencing": 1}` (or 2, ...) solves first
on the grid with every other node, and starts the case's grid from that
solution: on the 1,081,344-cell level the forces settled within 1e-4 of their
final values 2.8 times sooner in fine-grid iterations (620 against 1760).
Every cell count, and every patch and interface limit, must stay even.

## 7. Polars and restarts

Sweeps and restarts work in 3D as in 2D. On the example (one V100):

```bash
jaxrans sweep examples/onera_m6_sa --alpha 2 4 1
```

settles the three angles in 65 s: 480 iterations for the first, 260 for each
of the next two, which start from the previous angle's solution.
`jaxrans run examples/onera_m6_sa --restart RESULT_DIR --set numerical.convergence.max_iters=...`
continues a run from its result.

## 8. Finer grids of the example

NASA does not ship the ONERA M6 grids but the program that makes them.
`data/grids/README.md` gives the recipe (two Fortran files, a few minutes) and
the names of the levels: 135,168 and 1,081,344 cells are the ones NASA's
reference results are quoted on. Point `domain.file` at a level, or

```bash
jaxrans run examples/onera_m6_sa --set case.domain.file=data/grids/onera_m6/om6_strct_32x88x48.ufmt \
    --set numerical.convergence.max_iters=3000
```

## 9. Limits

- Blocks meet node to node or overlap ([overset grids](overset.md)); no patched
  interfaces. A pole must close round a seam of its own block. No 3D grid generation.
- `scripts/plotting.py` draws 2D results only (`scripts/plot_wing.py` for wings).
- The far field is plain characteristic (no point-vortex correction in 3D):
  put it far away, as here (100 chords).
