#!/usr/bin/env python3
"""The Common Research Model wing-body on the overset grid of the 6th AIAA
Drag Prediction Workshop: eight grids, five of them describing one skin.

    python validation/overset_wingbody.py grid.in --devices 2 --near 0.5 --depth 28 \\
        --stride 2 collar=1,1,2 nose=1,1,2 wing=2,1,2 tip=1,1,2 body=1,1,2

``grid.in``: the workshop's multiple-grid PLOT3D file (big endian, with
iblank, inches). Its own hole cutting is not used. Mach 0.85, Reynolds number
5e6 per mean chord, SA; lengths in mean chords, half model. The workshop's
condition is CL = 0.5; ``--alpha`` sets the incidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jaxrans import RunLog, load_case, run  # noqa: E402
from jaxrans.io.cgns import mesh_families, mesh_zones, write_cgns  # noqa: E402
from jaxrans.mesh.block import Grid  # noqa: E402
from jaxrans.mesh.block3d import SIDES_3D, InterfaceRect, box_sides  # noqa: E402
from jaxrans.mesh.overset import describe  # noqa: E402

CHORD, AREA, MOMENT_CENTRE = 275.80, 297360.0, (1325.90, 0.0, 177.95)
NAMES = ("body", "nose", "wing", "collar", "tip", "box_near", "box_inner", "box_outer")
WALLED, OUTER = NAMES[:5], "box_outer"
SYMMETRY = {"body": ("j_min", "j_max", "i_max"), "nose": ("j_min",), "box_near": ("j_min",),
            "box_inner": ("j_min",), "box_outer": ("j_min",)}
CLOSED = ("wing", "collar")
"""Grids whose ``i`` lines go once round and meet themselves."""


def read_plot3d(path: Path) -> list[np.ndarray]:
    """Node arrays ``(3, ni, nj, nk)`` of a big-endian file with iblank."""
    with open(path, "rb") as f:
        def record() -> bytes:
            n = int(np.fromfile(f, ">i4", 1)[0])
            data = f.read(n)
            if len(data) != n or int(np.fromfile(f, ">i4", 1)[0]) != n:
                raise ValueError(f"{path}: not a big-endian PLOT3D file")
            return data
        zones = int(np.frombuffer(record(), ">i4")[0])
        shapes = np.frombuffer(record(), ">i4").reshape(zones, 3)
        return [np.frombuffer(record(), ">f8", 3 * int(np.prod(s))).astype(np.float64)
                .reshape(3, *s[::-1]).transpose(0, 3, 2, 1) for s in shapes]


def strides(words: list[str]) -> dict[str, tuple[int, int, int]]:
    """``["2", "wing=2,1,2"]``: one for all grids, then those of single grids."""
    out = dict.fromkeys(NAMES, (1, 1, 1))
    for word in words:
        name, _, value = word.rpartition("=")
        steps = tuple(int(v) for v in value.split(","))
        steps = steps * 3 if len(steps) == 1 else steps
        if len(steps) != 3 or (name and name not in out):
            raise ValueError(f"--stride {word}: expected N, I,J,K or GRID=I,J,K with GRID one of {', '.join(NAMES)}")
        out.update({name: steps} if name else dict.fromkeys(NAMES, steps))
    return out


def nodes_near(x: np.ndarray, body: np.ndarray, reach: float) -> tuple[np.ndarray, ...]:
    """Per axis of a box of straight lines, every node within ``reach`` of the
    fuselage's bounding box and every 2nd elsewhere."""
    out = []
    for axis in range(3):
        line, wall = np.moveaxis(x[axis], axis, 0)[:, 0, 0], body[axis, :, :, 0] / CHORD
        near = (line > wall.min() - reach) & (line < wall.max() + reach)
        out.append(np.flatnonzero(near | (np.arange(len(line)) % 2 == 0)))
    return tuple(out)


def blocks(path: Path, steps: dict[str, tuple[int, int, int]], reach: float | None = None,
           depth: int | None = None) -> tuple[Grid, ...]:
    """The grids with every ``steps``-th node; ``reach``: the near box instead
    by ``nodes_near``; ``depth``: the boxes in pieces of at most so many cells
    along ``k`` (a shallower canvas, less memory)."""
    out, zones = [], read_plot3d(path)
    for name, x in zip(NAMES, zones, strict=True):
        if name == "box_near" and reach is not None:
            x = x[(slice(None), *np.ix_(*nodes_near(x / CHORD, zones[0], reach)))] / CHORD
        else:
            x = x[(slice(None), *(slice(None, None, n) for n in steps[name]))] / CHORD
        shape = tuple(n - 1 for n in x.shape[1:])
        sides = dict.fromkeys(SIDES_3D, "farfield" if name == OUTER else "overset")
        sides.update(dict.fromkeys(SYMMETRY.get(name, ()), "symmetry"))
        if name in WALLED:
            sides["k_min"] = "wall"
        if name in CLOSED:
            x[:, -1] = x[:, 0]
            for side, other in (("i_min", "i_max"), ("i_max", "i_min")):
                sides[side] = (InterfaceRect((0, 0), shape[1:], len(out), other, (0, 0), (0, 1), (False, False)),)
        pieces = 1 if depth is None or name in WALLED else -(-shape[2] // depth)
        cuts, first = np.linspace(0, shape[2], pieces + 1).round().astype(int), len(out)
        for p, (low, high) in enumerate(zip(cuts[:-1], cuts[1:])):
            own = dict(sides)
            for side, other, there in (("k_min", "k_max", p - 1), ("k_max", "k_min", p + 1)):
                if 0 <= there < pieces:
                    own[side] = (InterfaceRect((0, 0), shape[:2], first + there, other, (0, 0), (0, 1), (False, False)),)
            out.append(Grid.from_node_array(x[..., low:high + 1], box_sides((*shape[:2], int(high - low)), **own)))
    return tuple(out)


def write_case(directory: Path, mesh, args) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_cgns(directory / "grid.cgns", mesh_zones(mesh), cell_dim=3, physical_dim=3, families=mesh_families(mesh))
    case = {
        "general": {"case_name": "crm_wing_body_overset"},
        "domain": {"grid": "file", "file": "grid.cgns", "reference_length": 1.0,
                   "reference_area": AREA / CHORD**2, "moment_centre": [x / CHORD for x in MOMENT_CENTRE]},
        "boundary_conditions": {"wall": {"type": "no_slip_wall"}, "farfield": {"type": "far_field"},
                                "symmetry": {"type": "symmetry"}, "overset": {"type": "overset"}},
        "freestream": {"mach": 0.85, "alpha_deg": args.alpha, "reynolds": 5e6, "temperature_K": 310.93},
        "material_properties": {"dynamic_viscosity": "sutherland", "sutherland_temperature_K": 110.33333333},
        "turbulence": {"model": "sa_noft2"}}
    numerical = {
        "convective_fluxes": {"riemann_solver": "hllc", "limiter": "van_albada"},
        "time_integration": {"solver": "implicit"},
        "implicit": {"max_relative_update": 0.2, "local_cfl": True},
        "convergence": {"max_iters": args.max_iters, "tol": 1e-10, "block_iters": 20,
                        "forces_tol": args.forces_tol, "grid_sequencing": 0}}
    (directory / "case.json").write_text(json.dumps(case, indent=2))
    (directory / "numerical.json").write_text(json.dumps(numerical, indent=2))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("grid", type=Path)
    p.add_argument("--stride", nargs="+", default=["1"], metavar="[GRID=]N[,N,N]",
                   help="keep every n-th node, of all grids and then of single ones: 2 wing=2,1,2. Grids overlap by "
                        "few cells: keep all nodes across an overlap")
    p.add_argument("--near", type=float, help="keep the near box's nodes only this close to the fuselage, in chords, "
                                              "every 2nd elsewhere")
    p.add_argument("--depth", type=int, help="cut the boxes into pieces of at most so many cells along k")
    p.add_argument("--devices", type=int, default=1, help="GPUs to split the case over")
    p.add_argument("--alpha", type=float, default=2.5)
    p.add_argument("--max-iters", type=int, default=5000)
    p.add_argument("--forces-tol", type=float, default=1e-4)
    p.add_argument("--only-grid", action="store_true", help="write the case and cut the holes, do not solve")
    p.add_argument("--out", type=Path, default=Path("results/validation/crm_wb"))
    args = p.parse_args()
    write_case(args.out, blocks(args.grid, strides(args.stride), args.near, args.depth), args)
    case = load_case(args.out)
    grid = case.grid()
    print(f"canvas {grid.interior.shape}, {grid.interior.size} cells")
    print(describe(grid), flush=True)
    if args.only_grid:
        return 0
    r = run(case, grid, RunLog(args.out / "result"), devices=jax.devices()[:args.devices] if args.devices > 1 else None)
    r.write(args.out / "result")
    f = r.forces
    print(f"CL {f.cl:.5f} CD {f.cd:.6f} (friction {f.cd_friction:.6f}) CM {f.cm:.5f}, {r.history.n_iters} iterations, "
          f"{r.history.reason}, {r.seconds:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
