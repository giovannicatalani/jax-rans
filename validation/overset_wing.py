#!/usr/bin/env python3
"""A wing's volume grid against its inner part over a Cartesian background.

``full``     the grid as given: every block marched from the wall (``k_min``)
             to the far field (``k_max``).
``overset``  the same blocks cut ``--reach`` from the wall, over a stretched
             box: the near-body cells are identical, so the difference in the
             forces is what the overlap and the background change.

    python validation/overset_wing.py L1.cgns --case examples/onera_m6_sa --spacing 0.04

The case gives the flow and the numerics; its grid is replaced. Patches of the
grid: a wall, a symmetry plane ``y = 0`` and an outer boundary, named by
``--patches wall,symmetry,outer``.
Results go to ``results/validation/overset_wing/{full,overset}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jaxrans import load_case, run  # noqa: E402
from jaxrans.io.cgns import mesh_families, mesh_zones, write_cgns  # noqa: E402
from jaxrans.mesh.assemble3d import load_grid_3d  # noqa: E402
from jaxrans.mesh.block import Grid  # noqa: E402
from jaxrans.mesh.block3d import SIDES_3D, BoundaryRect, Sides3D, box_sides  # noqa: E402
from jaxrans.mesh.generate import cartesian  # noqa: E402
from jaxrans.mesh.overset import describe  # noqa: E402

EVEN = 4


def inner(mesh, reach: float, outer: str) -> tuple[Grid, ...]:
    """Every block up to the first ``k`` layer wholly ``reach`` from its wall nodes."""
    far = np.min([np.linalg.norm(b.nodes - np.asarray(b.nodes)[..., :1], axis=0).min(axis=(0, 1)) for b in mesh], axis=0)
    nk = int(np.ceil(np.searchsorted(far, reach) / EVEN)) * EVEN
    out = []
    for block in mesh:
        shape = (*block.shape[:2], nk)

        def cut(side):
            if side == "k_max":
                return (BoundaryRect("overset", (0, 0), shape[:2]),)
            rects = block.sides.side(side)
            return rects if side == "k_min" else tuple(replace(r, stop=(r.stop[0], nk)) for r in rects)
        out.append(Grid.from_node_array(np.asarray(block.nodes)[..., :nk + 1], Sides3D(shape, *map(cut, SIDES_3D))))
    return tuple(out)


def background(mesh, spacing: float, margin: float, wake: float, far_field: float, symmetry: str, outer: str) -> Grid:
    walls = np.concatenate([np.asarray(b.nodes)[..., 0].reshape(3, -1) for b in mesh], axis=1)
    low, high = walls.min(axis=1) - margin, walls.max(axis=1) + margin
    low[1], high[0] = 0.0, high[0] + wake
    nodes = np.stack(cartesian(tuple(low), tuple(high), spacing, far_field, growth=1.3, multiple=EVEN, planes=(1,)))
    names = {**dict.fromkeys(SIDES_3D, outer), "j_min": symmetry}
    return Grid.from_node_array(nodes, box_sides(tuple(n - 1 for n in nodes.shape[1:]), **names))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("grid", type=Path)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--patches", default="wall,Sym,Far")
    p.add_argument("--reach", type=float, default=0.3, help="where the near-body grid is cut")
    p.add_argument("--spacing", type=float, default=0.04, help="of the background round the wing")
    p.add_argument("--margin", type=float, default=0.35, help="of the background's even part")
    p.add_argument("--wake", type=float, default=0.5, help="more of it downstream")
    p.add_argument("--far-field", type=float, default=100.0)
    p.add_argument("--grids", nargs="+", default=["full", "overset"], choices=["full", "overset"])
    p.add_argument("--max-iters", type=int, default=3000)
    p.add_argument("--forces-tol", type=float, default=1e-5)
    p.add_argument("--only-grid", action="store_true", help="cut the holes, report, do not solve")
    p.add_argument("--out", type=Path, default=Path("results/validation/overset_wing"))
    args = p.parse_args()
    wall, symmetry, outer = args.patches.split(",")
    full, _ = load_grid_3d(args.grid)
    meshes = {"full": full}
    if "overset" in args.grids:
        meshes["overset"] = (*inner(full, args.reach, outer),
                             background(full, args.spacing, args.margin, args.wake, args.far_field, symmetry, outer))
    table = {}
    for name in args.grids:
        mesh, directory = meshes[name], args.out / name
        directory.mkdir(parents=True, exist_ok=True)
        write_cgns(directory / "grid.cgns", mesh_zones(mesh), cell_dim=3, physical_dim=3, families=mesh_families(mesh))
        case, numerical = (json.loads((args.case / f"{f}.json").read_text()) for f in ("case", "numerical"))
        kept = ("reference_length", "reference_area", "moment_centre")
        case["domain"] = {"grid": "file", "file": "grid.cgns", **{k: v for k, v in case["domain"].items() if k in kept}}
        case["boundary_conditions"] = {n: {"type": t} for n, t in (
            (wall, "no_slip_wall"), (symmetry, "symmetry"), (outer, "far_field"))}
        if name == "overset":
            case["boundary_conditions"]["overset"] = {"type": "overset"}
        numerical["convergence"] = {**numerical.get("convergence", {}), "max_iters": args.max_iters,
                                    "forces_tol": args.forces_tol, "grid_sequencing": 0}
        (directory / "case.json").write_text(json.dumps(case, indent=2))
        (directory / "numerical.json").write_text(json.dumps(numerical, indent=2))
        loaded = load_case(directory)
        grid = loaded.grid()
        print(name, f"{grid.cells} cells solved on a canvas of {grid.interior.size}", flush=True)
        if grid.fringe is not None:
            print(describe(grid), flush=True)
        if args.only_grid:
            continue
        r = run(loaded, grid)
        r.write(directory / "result")
        table[name] = {"cells": grid.cells, "canvas": int(grid.interior.size), "cl": r.forces.cl, "cd": r.forces.cd,
                       "cd_friction": r.forces.cd_friction, "cm": r.forces.cm, "iterations": r.history.n_iters,
                       "orders": r.history.orders_dropped, "exit": r.history.reason, "seconds": r.seconds}
        print(name, table[name], flush=True)
        (args.out / "comparison.json").write_text(json.dumps(table, indent=2))
    if len(table) == 2:
        a, b = table["full"], table["overset"]
        print(f"overset - full: CL {100 * (b['cl'] / a['cl'] - 1):+.3f} %, CD {1e4 * (b['cd'] - a['cd']):+.2f} counts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
