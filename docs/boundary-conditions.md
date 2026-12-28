# Boundary conditions

Every boundary face of the grid belongs to a **patch**, a name such as
`wall` or `farfield`. The case gives each patch a **condition** in its
`boundary_conditions` section. A patch the case does not name takes the
default for its name (table below), so most cases need no
`boundary_conditions` section at all.

```json
"boundary_conditions": {
    "wall":     {"type": "no_slip_wall"},
    "farfield": {"type": "far_field", "model": "point_vortex"}
}
```

## The conditions

| condition | imposes | use it for | default for the patch named |
|---|---|---|---|
| `no_slip_wall` | zero velocity, no heat flux (adiabatic): the only viscous wall | solid walls, viscous flow | `wall` (viscous case) |
| `slip_wall` | no flow through the wall; the flow slides along it | solid walls, inviscid flow | `wall` (inviscid case) |
| `far_field` | the freestream, entering or leaving by characteristics (Riemann invariants) | the outer boundary round a body | `farfield` |
| `symmetry` | mirror plane | the root plane of a half wing | `symmetry` |
| `inflow_total` | freestream total pressure and total temperature, in the freestream direction | the inlet of a duct or tunnel | `inflow` |
| `outflow_static` | freestream static pressure | the outlet of a duct or tunnel | `outflow` |
| `overset` | nothing: the two outer layers of cells are interpolated from the grid that overlaps them | the outer side of a grid that ends inside another ([overset grids](overset.md)) | `overset` |

**The far field and its distance.** A `far_field` patch may add
`"model": "point_vortex"`: the freestream plus the compressible vortex of the
current lift, centred at the quarter chord of the longest body. Without it,
put the outer boundary about 100 chords away (the generated grids' default);
with it, 20 to 50 chords are enough, which is common with grids from files.
It is available in 2D and for swept sections (2.5D), not in 3D. One model
applies to the whole case.

The freestream must be subsonic. For a swept case, this means the Mach
number in the grid's plane.

**Limits of the conditions.**

- Walls are adiabatic. A CGNS wall typed `BCWallViscousIsothermal` or
  `BCWallViscousHeatFlux` becomes `wall` like any other: the file's wall
  temperature or heat flux is ignored.
- `inflow_total` and `outflow_static` take their values from the freestream:
  there is no key for another total pressure, total temperature or back
  pressure, so a duct with a given pressure ratio cannot be set up.

## Patch names of the generated grids

| grid (`domain.grid`) | patches |
|---|---|
| `o_grid` | `wall` (the airfoil), `farfield` (the outer circle) |
| `c_grid` | `wall` (the airfoil, and a blunt trailing edge's base), `farfield` (the outer C and the outflow plane) |
| `multi_element` | `wall` (every element), `farfield` |
| `overset_elements` | `wall` (every element), `overset` (each layer's outer side), `farfield` |

Faces shared by two blocks, or by two parts of one block (the wake cut of a
C-grid, the seam of an O-grid, every block-to-block face of a multi-block
grid), are interfaces, not patches: the solver connects the cells on both
sides, and you never declare them.

## Patches of a grid read from a file

- **CGNS.** Each `BC_t` gives its patch name: its family name if it has one,
  otherwise its CGNS type (`BCWall*` becomes `wall`, `BCFarfield` becomes
  `farfield`, `BCSymmetryPlane` becomes `symmetry`, inflow and outflow types
  become `inflow` and `outflow`), otherwise the node's name. Faces shared by
  two blocks are matched automatically.
- **Plot3D.** The format has no boundary information. Faces shared by two
  blocks are found by matching nodes. Every other face is named by
  `domain.patches`: rules with a bounding box, first match wins. A face no
  rule matches is named by the loop it lies on in 2D (`wall` round a body,
  `farfield` for the outer boundary); in 3D it is an error, so end the rules
  with one without bounds ([a 3D wing](wing-3d.md)).

```json
"patches": [
    {"name": "symmetry", "y_max": 1e-9},
    {"name": "farfield"}
]
```

## Your own patch names

Any name works, as long as the case gives it a condition. Names other than
`wall`, `farfield`, `symmetry`, `inflow`, `outflow` and `overset` have no default, so
they must appear in `boundary_conditions`. For example, an airfoil in a 2D
wind-tunnel grid (Plot3D, test section from x = -5 to 10, walls at y = +-1),
with inviscid tunnel walls:

```json
"domain": {
    "grid": "file", "file": "tunnel.x",
    "patches": [
        {"name": "tunnel", "y_min": 0.99},
        {"name": "tunnel", "y_max": -0.99},
        {"name": "inflow", "x_max": -4.99},
        {"name": "outflow", "x_min": 9.99}
    ]
},
"boundary_conditions": {
    "tunnel": {"type": "slip_wall"}
}
```

A rule takes the faces whose midpoint lies in its box (a bound left out is
unbounded), first match first. `inflow` and `outflow` take their default
conditions; the airfoil's faces match no rule and, being a closed loop
inside the domain, become `wall` (2D only: in 3D every face needs a rule).

`jaxrans mesh CASE` prints every patch with its condition and number of
faces, and writes `grid.cgns`. In ParaView, *Load Boundary Patches* shows each
patch so you can check where it lies. Always check this on a new grid before
solving.

## Common mistakes

| symptom | likely cause |
|---|---|
| `a patch the grid does not have` | a name in `boundary_conditions` that the grid does not use; the error lists the grid's patches |
| lift drifts with the far-field distance | outer boundary nearer than about 100 chords without `point_vortex` |
| flow leaks through a wall, or the wall's face count is too low | a box rule meant for another patch also caught wall faces (rules are tried in order, first match wins); check the face counts with `jaxrans mesh` and the patches in ParaView |
| `faces ... match no patch rule` (3D) | a boundary face no rule covers: end the rules with one without bounds |
| `no_slip_wall in an inviscid case` | a no-slip wall in a case without `reynolds`, `altitude_m` or `pressure_Pa` |
