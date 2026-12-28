# Overset grids

Overset (Chimera) grids overlap freely instead of meeting node to node: one
grid per body, or per part of a body, over a background. The solver finds by
itself which cells lie inside a body, which grid solves where two overlap,
and where the others are interpolated. Use them where one point-matched grid
is hard to make or has to be remade for every setting: a flap that moves, a
wing-fuselage junction.

Where a point-matched grid exists, prefer it: interpolation between grids
does not conserve mass, momentum and energy exactly.

## 1. A high-lift section

`"grid": "overset_elements"` builds one near-wall layer per element and a
Cartesian background from the coordinates alone:

```json
"domain": {
    "grid": "overset_elements",
    "elements": [{"role": "main", "file": "main.dat"},
                 {"role": "flap", "file": "flap.dat", "deflection_deg": 5.0, "gap": 0.015}],
    "wall_spacing": 1.5e-05,
    "cells_per_chord": 150,
    "layer_cells": 36,
    "layer_thickness": 0.025,
    "background_spacing": 0.0025
}
```

The elements and the other keys are those of the
[multi-element grids](multi-element.md#case-keys), but the elements
need not stand as the point-matched template expects; exactly one is the main one. Each layer is built without
looking at the others, so a slat or flap may be re-placed over a wide range
(`deflection_deg`, `gap`, `overlap`) with the same layers.

- `background_spacing`: about the size of a layer's outermost cells, and at
  most a quarter of the smallest gap the layers leave between them.
- `layer_thickness`: at least four background cells everywhere. Layers that
  are too thick fold in concave corners (on the 30P30N from 0.03 chords on).

A complete case: `validation/cases/overset_30p30n_a5p5`.

## 2. Your own grids

`"grid": "file"`, one CGNS file, 2D or 3D, holding every grid:

- Blocks that meet node to node belong to one grid, as always
  ([multi-element](multi-element.md#what-the-grid-file-must-be),
  [3D](wing-3d.md#1-what-the-grid-file-must-be)). Blocks that do not are
  different grids and may overlap.
- Name every outer side that ends inside another grid `overset`: a
  `BC_t` of that name or family. The patch takes the `overset` condition by
  itself; another name needs it in `boundary_conditions`. Plot3D has no names,
  and box rules (`domain.patches`) seldom fit the curved outer side of a
  near-wall grid: convert to CGNS.
- **Overlap by about four cells** of the coarser grid at least.
- **Like sizes where grids overlap**: the background as fine as the outermost
  cells of the grid it takes over from.
- **Do not coarsen by dropping nodes**: the overlaps thin out with the cells.
  For the same reason `grid_sequencing` may fail on grids that overlap by
  little; set it to 0.
- Hole cutting that comes with the file (iblank, donor lists) is not used.

**Several grids on one skin (3D).** A wing, a fuselage and a collar round
their junction may each carry their own piece of the wall. Nothing has to be
declared: each point of the wall is solved by one grid and counted once in the
forces. In 2D, walls may not overlap.

A complete example, the DPW-6 Common Research Model wing-body with eight
grids: `validation/overset_wingbody.py`.

## 3. Check the holes

`jaxrans mesh CASE` cuts the holes and prints one more line:

```
overset: 4 grids, 272829 cells solved, 3252 interpolated, 17391 cut; donor to receiver volume ratio 2.9 (median), 2.1e+02 (largest)
```

A median ratio far above 10 means that the grids differ too much in size
where they overlap. `... beside their donor` counts cells that lie up to half
a cell outside the one they are interpolated from: a few are harmless, many
mean too little overlap.

After a run, `Status` in `volume.cgns` is 1 in solved cells, -1 in
interpolated ones and 0 in the holes, whose state means nothing. In ParaView,
a *Threshold* on `Status` from 1 to 1 shows the solved cells alone.

| message | meaning |
|---|---|
| *... fringe cells have no donor (orphans), at ...* | the grids overlap by too little at the points listed: extend the grid there, or refine the coarser one |
| *... wall faces lie on hole or fringe cells* | two walls overlap in 2D, or a body reaches into another |
| *... ask for a thinner layer_thickness than ...* | the layer round an element folds |

## 4. How it works, and its limits

Two layers of cells round every solved region are interpolated from the other
grid inside the residual, in primitive variables, with weights between 0 and
1. The implicit solver's Jacobian contains that coupling; its preconditioner
does not, so a case may take more iterations than on one grid. The scheme
stays second-order across an overlap (a manufactured solution,
`tests/verification/test_overset.py`).

- Keep overlaps out of boundary layers and away from shocks where you can.
- Every grid in one file; no moving grids.
- Sensitivities (`jaxrans.sensitivity`) have not been checked on overset grids.
- The holes are cut on the CPU once, before the run: seconds in 2D, minutes
  for a few million cells in 3D.

Accuracy measured so far: [validation](https://github.com/giovannicatalani/jax-rans/blob/main/validation/README.md).
Why it is built this way: [design notes](dev/notes.md).
