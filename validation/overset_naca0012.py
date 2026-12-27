#!/usr/bin/env python3
"""What overset grids change, on the NACA 0012: three grids, one near-body part.

``single``   a C-grid out to 100 chords.
``split``    the same C-grid in two overlapping parts, cut half a chord from
             the airfoil and across the wake, the outer part's nodes shifted by
             a third of a coarsest-level cell. Same resolution everywhere: the
             difference to ``single`` is the interpolation's. A third, because
             it is a third or two thirds of a cell on every level (a half
             would be a quarter on the next), so the levels compare.
``overset``  the inner part over a stretched Cartesian background, the usual
             arrangement; its difference also holds the background's error.

A C-grid because its wake is resolved: behind a sharp trailing edge an
O-grid's cells fan out, and its wake error hides everything else.

Holes are cut by the solver. Every grid is made once, at the finest level, and
coarsened by taking every other node.

    python validation/overset_naca0012.py laminar            # M 0.5, 2 deg, Re 5000
    python validation/overset_naca0012.py sa --levels 2 1    # M 0.15, 10 deg, Re 6e6; level 0 the finest

Case directories and results go to ``results/validation/overset_naca0012_*``;
the table is printed, and written there as ``comparison.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jaxrans import load_case, run  # noqa: E402
from jaxrans.geometry.airfoil import naca4  # noqa: E402
from jaxrans.io.cgns import mesh_families, mesh_zones, write_cgns  # noqa: E402
from jaxrans.mesh.block import Boundary, Grid, Interface, rectangle_sides  # noqa: E402
from jaxrans.mesh.coarsen import coarsen  # noqa: E402
from jaxrans.mesh.generate import c_grid, cartesian  # noqa: E402
from jaxrans.mesh.overset import describe  # noqa: E402

FAR, REACH, EVEN = 100.0, 0.5, 8
OVERLAP = 32
"""Rows the two parts of ``split`` share, finest level (8 on the coarsest of three)."""
SHIFT = 4.0 / 3.0
"""Of the outer part's nodes, in finest-level cells."""
FLOWS = {
    # cells on the airfoil, along the wake and off the wall, first cell (finest level); the case's sections
    "laminar": ((512, 128, 384, 2.5e-5), {
        "freestream": {"mach": 0.5, "alpha_deg": 2.0, "reynolds": 5000.0},
        "material_properties": {"dynamic_viscosity": "constant", "prandtl_number": 0.72}}),
    "sa": ((512, 128, 320, 1e-6), {
        "freestream": {"mach": 0.15, "alpha_deg": 10.0, "reynolds": 6e6, "temperature_K": 300.0},
        "material_properties": {"dynamic_viscosity": "sutherland", "sutherland_temperature_K": 110.33333333},
        "turbulence": {"model": "sa_noft2", "freestream_nu_tilde_ratio": 3.0}}),
}
GRIDS = ("single", "split", "overset")
SPACING = 1.0 / 128
"""Of the background round the airfoil and its near wake, finest level."""


def c_sides(ni: int, nj: int, wake: int, ends: str, outer: str):
    """A C-grid block, ``wake`` cells along each side of its cut."""
    return rectangle_sides(ni, nj, j_max=outer, i_min=ends, i_max=ends, j_min=[
        Interface(0, wake, 0, "j_min", ni - wake, True), Boundary("wall", wake, ni - wake),
        Interface(ni - wake, ni, 0, "j_min", 0, True)])


def shifted(a: np.ndarray) -> np.ndarray:
    """Nodes ``SHIFT`` cells on along both index directions: towards the
    leading edge from both ends (the two sides of the wake cut stay matched),
    outward from the cut; no shift at the ends, the cut and the leading edge."""
    ni, nj = a.shape[0] - 1, a.shape[1] - 1
    i, j = np.arange(ni + 1.0), np.arange(nj + 1.0)
    ti = i + SHIFT * np.clip(np.minimum(i, ni - i) / 16, 0, 1) * np.clip((0.5 * ni - i) / (ni / 16), -1, 1)
    tj = j + SHIFT * np.clip(np.minimum(j, nj - j) / 16, 0, 1)
    return RectBivariateSpline(i, j, a)(ti, tj)


def grids(flow: str) -> dict[str, tuple[Grid, ...]]:
    """The finest level of all three."""
    (cells, wake, nj, first), _ = FLOWS[flow]
    x, y = c_grid(naca4("0012"), cells, wake, nj, first, FAR)
    ni = x.shape[0] - 1
    tail, nose = slice(wake, ni - wake + 1), slice(wake, ni - wake + 1, 4)
    reach = [np.hypot(x[tail, j, None] - x[None, nose, 0], y[tail, j, None] - y[None, nose, 0]).min()
             for j in range(nj + 1)]
    cut = int(np.ceil(np.searchsorted(reach, REACH) / EVEN)) * EVEN
    a = int(np.searchsorted(-x[:wake + 1, 0], -(1.0 + REACH)) // EVEN) * EVEN
    inner = Grid.from_nodes(x[a:ni - a + 1, :cut + 1], y[a:ni - a + 1, :cut + 1],
                            c_sides(ni - 2 * a, cut, wake - a, "overset", "overset"))
    xs, ys = shifted(x), shifted(y)
    low, end = cut - OVERLAP, a + OVERLAP
    # Lower wake, round the inner part, upper wake: blocks 1, 2, 3 of the mesh.
    lower = rectangle_sides(end, nj, i_min="farfield", j_max="farfield", j_min=[Interface(0, end, 3, "j_min", 0, True)],
                            i_max=[Boundary("overset", 0, low), Interface(low, nj, 2, "i_min", 0, False)])
    upper = rectangle_sides(end, nj, i_max="farfield", j_max="farfield", j_min=[Interface(0, end, 1, "j_min", 0, True)],
                            i_min=[Boundary("overset", 0, low), Interface(low, nj, 2, "i_max", 0, False)])
    middle = rectangle_sides(ni - 2 * end, nj - low, j_min="overset", j_max="farfield",
                             i_min=[Interface(0, nj - low, 1, "i_max", low, False)],
                             i_max=[Interface(0, nj - low, 3, "i_min", low, False)])
    part = lambda i, j, sides: Grid.from_nodes(xs[i, j], ys[i, j], sides)  # noqa: E731
    outer = (part(slice(0, end + 1), slice(None), lower), part(slice(end, ni - end + 1), slice(low, None), middle),
             part(slice(ni - end, None), slice(None), upper))
    X, Y = cartesian((-0.5, -0.5), (2.5, 0.5), SPACING, FAR, growth=1.08, multiple=EVEN)
    background = Grid.from_nodes(X, Y, rectangle_sides(
        X.shape[0] - 1, X.shape[1] - 1, **dict.fromkeys(("i_min", "i_max", "j_min", "j_max"), "farfield")))
    return {"single": (Grid.from_nodes(x, y, c_sides(ni, nj, wake, "farfield", "farfield")),),
            "split": (inner, *outer), "overset": (inner, background)}


def write_case(directory: Path, flow: str, name: str, mesh, sequencing: int, max_iters: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    write_cgns(directory / "grid.cgns", mesh_zones(mesh), cell_dim=2, physical_dim=2, families=mesh_families(mesh))
    kinds = {"wall": "no_slip_wall", "farfield": "far_field"}
    if name != "single":
        kinds["overset"] = "overset"
    case = {"general": {"case_name": directory.name}, "domain": {"grid": "file", "file": "grid.cgns"},
            "boundary_conditions": {patch: {"type": kind} for patch, kind in kinds.items()}, **FLOWS[flow][1]}
    numerical = {"convective_fluxes": {"riemann_solver": "hllc", "limiter": "none"},
                 "time_integration": {"solver": "implicit"}, "implicit": {"max_relative_update": 0.2},
                 "convergence": {"max_iters": max_iters, "tol": 1e-10, "block_iters": 20, "forces_tol": None,
                                 "grid_sequencing": sequencing}}
    (directory / "case.json").write_text(json.dumps(case, indent=2))
    (directory / "numerical.json").write_text(json.dumps(numerical, indent=2))
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flow", choices=sorted(FLOWS))
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 1, 0], help="0 the finest (default: 2 1 0)")
    parser.add_argument("--max-iters", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=Path("results/validation"))
    parser.add_argument("--grids", nargs="+", default=list(GRIDS), choices=GRIDS)
    args = parser.parse_args()

    root = args.out / f"overset_naca0012_{args.flow}"
    meshes = {name: mesh for name, mesh in grids(args.flow).items() if name in args.grids}
    table = {}
    for level in range(max(args.levels) + 1):
        for name, mesh in meshes.items():
            if level in args.levels:
                table[level, name] = write_case(root / f"{name}_L{level}", args.flow, name, mesh, 2 - level,
                                                args.max_iters)
        meshes = {name: coarsen(mesh) for name, mesh in meshes.items()}
    rows = []
    for level in sorted(args.levels, reverse=True):
        row = {"level": level}
        for name in meshes:
            case = load_case(table[level, name])
            grid = case.grid()
            if grid.fringe is not None:
                print(describe(grid), flush=True)
            r = run(case, grid)
            r.write(table[level, name] / "result")
            f, h = r.forces, r.history
            row[name] = {"cells": grid.cells, "cl": f.cl, "cd": f.cd, "cd_friction": f.cd_friction, "cm": f.cm,
                         "iterations": h.n_iters, "orders": h.orders_dropped, "exit": h.reason,
                         "seconds": r.seconds, "cl_spread": r.cl_spread}
            print(level, name, row[name], flush=True)
        for name in ("split", "overset"):
            if name in row and "single" in row:
                a, b = row["single"], row[name]
                b["cl_percent"], b["cd_counts"] = 100.0 * (b["cl"] / a["cl"] - 1.0), 1e4 * (b["cd"] - a["cd"])
                print(f"level {level}: {name} - single: CL {b['cl_percent']:+.3f} %, CD {b['cd_counts']:+.2f} counts",
                      flush=True)
        rows.append(row)
        (root / "comparison.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
