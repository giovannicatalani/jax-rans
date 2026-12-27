"""The command line.

    jaxrans mesh  CASE [--set FILE.SECTION.KEY=VALUE ...] [--out DIR]
    jaxrans run   CASE [--set ...] [--out DIR] [--restart RESULT_DIR] [--devices N] [--quiet]
    jaxrans sweep CASE --alpha START STOP STEP [--mach M ...] [--split N] [--cold]
                       [--set ...] [--out DIR] [--devices N] [--quiet]

``CASE`` is a directory holding ``case.json`` and ``numerical.json``
(docs/case_reference.md). ``--set`` changes one key for this run; the files
as run are saved in ``summary.json``. ``jaxrans CASE`` is ``jaxrans run CASE``.

``run --restart RESULT_DIR`` starts from a written result on the same grid
(more iterations after ``max_iters``, or nearby conditions) instead of the
freestream. Ctrl-C stops a run and still writes its result (exit
``interrupted``).

``mesh`` builds the grid, reports its patches, bodies and quality, and
writes ``grid.cgns`` with per-cell quality fields (``Volume``, ``MinAngle``,
``AspectRatio``, ``Growth``) to open in ParaView or Tecplot. ``run`` solves
and writes a result directory (io/results.py). ``sweep`` solves many
operating points, each continued from the previous one (sweep.py).

Exit status: 0 when every run converged or settled, 1 otherwise, 2 for an
input error, 130 when interrupted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TextIO

import numpy as np

COMMANDS = ("mesh", "run", "sweep")


class Tee:
    """A text stream writing to several (the console and ``log.txt``)."""

    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, text: str) -> int:
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jaxrans", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("case", type=Path, help="case directory (case.json + numerical.json)")
        p.add_argument("--set", dest="overrides", action="append", default=[],
                       metavar="FILE.SECTION.KEY=VALUE", help="override one key; repeatable")
        p.add_argument("--out", type=Path, help="output directory (default: <save_path>/<case_name>"
                                                "[_sweep], next to the case)")
        p.add_argument("--tecplot", action="store_true",
                       help="also write the volume (grid.cgns for mesh) as a Tecplot ASCII file, "
                            "volume.dat (grid.dat)")
        return p

    common(commands.add_parser("mesh", help="build the grid, report it, write grid.cgns"))
    run = common(commands.add_parser("run", help="solve one case"))
    run.add_argument("--devices", type=int, default=1,
                     help="split this one case over N GPUs, in slabs along its first grid index (default 1)")
    run.add_argument("--restart", type=Path, metavar="RESULT_DIR",
                     help="start from this result (same grid) instead of the freestream")
    run.add_argument("--quiet", action="store_true",
                     help="no line per block while iterating (log.txt and history.csv are still written)")
    sweep = common(commands.add_parser("sweep", help="solve many angles and Mach numbers, continued"))
    sweep.add_argument("--alpha", type=float, nargs=3, metavar=("START", "STOP", "STEP"),
                       help="angles START..STOP (included) by STEP, degrees (negative STEP: down); "
                            "default: the case's")
    sweep.add_argument("--mach", type=float, nargs="+", help="Mach numbers, in order; default: the case's")
    sweep.add_argument("--split", type=int, default=1,
                       help="cut every chain into this many: more of the GPU busy, fewer continued points")
    sweep.add_argument("--cold", action="store_true",
                       help="start every point from the freestream; the points then run side by side")
    sweep.add_argument("--devices", type=int,
                       help="GPUs to spread the chains over (default: all visible, at most one per chain)")
    sweep.add_argument("--quiet", action="store_true", help="no lines while iterating")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "run")
    args = _parser().parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    from . import CaseError, load_case

    try:
        case = load_case(args.case, tuple(args.overrides))
        grid = case.grid()
        if args.command == "run" and case.sequencing:
            case.grid(coarsen=case.sequencing)       # fail now, not after the first levels
    except (CaseError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    default = case.output / (f"{case.name}_sweep" if args.command == "sweep" else case.name)
    out = args.out or default
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.txt", "w") as log:
        console = Tee(sys.stdout, log)
        for line in header(case, grid):
            print(line, file=console)
        return {"mesh": _mesh, "run": _run, "sweep": _sweep}[args.command](args, case, grid, out, console)


def header(case, grid) -> list[str]:
    """What is about to be solved: the case, the flow in physical units, the
    grid and its quality, the method; then anything worth a second look."""
    from .case.freestream import estimated_y_plus, wall_spacing_for
    from .mesh.quality import quality

    flow, numerics = case.flow, case.numerics
    lines = [f"case     {case.name}" + (f": {case.description}" if case.description else "")]
    model = ("" if flow.inviscid else f", {flow.turbulence}" if flow.turbulence else ", laminar")
    swept = f", sweep {flow.sweep_deg:g} deg (in-plane Mach {flow.in_plane_mach:.4g})" if flow.swept else ""
    lines.append(f"flow     Mach {flow.mach:g}, alpha {flow.alpha_deg:g} deg{swept}{model}")
    if case.freestream is not None:
        lines.extend("         " + line for line in case.freestream.lines(flow.mach, flow.gamma))
    report = quality(grid.mesh)
    lines.append(f"grid     {case.grid_spec.describe(case.directory)}: {len(grid.mesh)} block(s), "
                 f"{grid.cells} cells, {grid.walls.faces.bodies} body(ies)")
    lines.extend("         " + line for line in report.summary().splitlines())
    if grid.fringe is not None:
        from .mesh.overset import describe

        lines.append("         " + describe(grid))
    lines.append(f"method   {numerics.solver}, flux {numerics.flux}, limiter {numerics.limiter}, "
                 f"up to {numerics.max_iters} iterations")
    warnings = list(case.warnings)
    if flow.turbulence and report.wall_spacing[1] == report.wall_spacing[1]:
        y_plus = estimated_y_plus(report.wall_spacing[1], flow.reynolds)
        if y_plus > 1.5:
            warnings.append(f"first cell up to {report.wall_spacing[1]:.2e} high: y+ about {y_plus:.1f} at "
                            f"Re {flow.reynolds:.3g}; for y+ about 1 use {wall_spacing_for(1.0, flow.reynolds):.1e}")
    lines.extend(f"warning  {w}" for w in warnings)
    return lines


def _mesh(args, case, grid, out: Path, console) -> int:
    from .io.cgns import mesh_families, mesh_zones, write_cgns
    from .mesh.quality import cell_quality

    faces: dict[str, list] = {}
    for block in grid.mesh:
        for _, seg in block.sides.boundaries():
            n = int(np.prod(np.subtract(seg.stop, seg.start)))
            faces.setdefault(seg.patch, [seg.kind, 0])[1] += n
    for patch, (kind, n) in faces.items():
        print(f"patch    {patch!r}: {kind}, {n} faces", file=console)
    walls = grid.walls.faces
    points = walls.corners.reshape(-1, 3) if grid.dim == 3 else walls.a
    for body in range(walls.bodies):
        pick = np.repeat(walls.body == body, 4) if grid.dim == 3 else walls.body == body
        lo, hi = points[pick].min(axis=0), points[pick].max(axis=0)
        extent = ", ".join(f"{c} {a:.4f} to {b:.4f}" for c, a, b in zip("xyz", lo, hi))
        print(f"body     {body}: {extent}, {int((walls.body == body).sum())} wall faces", file=console)
    dim = np.asarray(grid.mesh[0].nodes).shape[0]
    fields = cell_quality(grid.mesh)
    title = f"{case.name}: {case.grid_spec.describe(case.directory)}"
    path = write_cgns(out / "grid.cgns", mesh_zones(grid.mesh, fields), cell_dim=dim,
                      physical_dim=dim, families=mesh_families(grid.mesh), description=title)
    print(f"written  {path}", file=console)
    if args.tecplot:
        from .io.results import write_volume_tecplot

        print(f"written  {write_volume_tecplot(out / 'grid.dat', grid.mesh, fields, title)}", file=console)
    return 0


def _run(args, case, grid, out: Path, console) -> int:
    import jax

    from .core.state import first_bad_cell
    from .io.monitor import RunLog
    from .simulation import run

    devices = jax.devices()[:args.devices] if args.devices > 1 else None
    if devices is not None and len(devices) < args.devices:
        print(f"error: --devices {args.devices}, but only {len(devices)} device(s) visible", file=sys.stderr)
        return 2
    initial, peak = None, 0.0
    if args.restart is not None:
        from .io.results import read_state, restart_peak

        try:
            initial = read_state(args.restart, grid, case.flow.gamma)
        except (FileNotFoundError, KeyError, ValueError) as error:
            print(f"error: --restart: {error}", file=sys.stderr)
            return 2
        peak = restart_peak(args.restart)
        print(f"restart  from {args.restart}" + (f", residual peak {peak:.3e}" if peak else
                                                ", no residual peak of this norm there: judged from its own"),
              file=console)
    result = run(case, grid, RunLog(out, console=None if args.quiet else console), devices=devices,
                 initial=initial, peak=peak)
    result.write(out, tecplot=args.tecplot)
    for k, level in enumerate(result.levels):
        print(f"level {len(result.levels) - k}: {level['cells']} cells, {level['exit_reason']} after "
              f"{level['iterations']} iterations, {level['seconds']:.1f} s", file=console)
    print(f"result   {result.history.summary()}", file=console)
    for line in result.forces.summary().splitlines():
        print(f"         {line}", file=console)
    print(f"time     {result.timing.summary()}", file=console)
    print(f"written  {out}", file=console)
    physical, cell = first_bad_cell(result.U, case.flow.gamma, grid.components)
    if not physical:
        at = ", ".join(f"{float(c):.4f}" for c in grid.grid.centres[(slice(None),) + cell])
        print(f"non-physical state, first at cell centre ({at})", file=sys.stderr)
    if result.history.reason == "interrupted":
        return 130
    return 0 if physical and result.history.reason in ("converged", "settled") else 1


def _sweep(args, case, grid, out: Path, console) -> int:
    import jax

    from .sweep import SUCCESS, chains_of, run_sweep

    if args.alpha is None:
        alphas = [case.flow.alpha_deg]
    else:
        start, stop, step = args.alpha
        if step == 0 or (stop - start) * step < 0:
            print("error: --alpha needs a nonzero STEP pointing from START to STOP", file=sys.stderr)
            return 2
        alphas = list(np.round(start + step * np.arange(int(np.floor((stop - start) / step + 1e-9)) + 1), 10))
    try:
        chains = chains_of(alphas, args.mach or [case.flow.mach], args.split)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.cold:                                  # nothing to continue from: every point side by side
        chains = [[point] for chain in chains for point in chain]
    print(f"sweep    {sum(map(len, chains))} points in {len(chains)} chain(s), "
          f"{'cold' if args.cold else 'continued'}, on {[str(d) for d in jax.devices()]}", file=console)
    sweep = run_sweep(case, chains, grid, continuation=not args.cold, devices=args.devices,
                      console=None if args.quiet else console)
    sweep.write(out, tecplot=args.tecplot)
    print(f"{'point':>16} {'CL':>10} {'CD':>10} {'CM':>10} {'orders':>6} {'iters':>6} {'CL spread':>9}  exit",
          file=console)
    for point, result in zip(sweep.points, sweep.results):
        f, h = result.forces, result.history
        print(f"{point.name:>16} {f.cl:+10.6f} {f.cd:+10.6f} {f.cm:+10.6f} {h.orders_dropped:6.2f} "
              f"{h.n_iters:6d} {result.cl_spread:9.1e}  {h.reason}", file=console)
    print(f"time     {sweep.timing.summary()}", file=console)
    print(f"written  {out}", file=console)
    return int(not all(r.history.reason in SUCCESS for r in sweep.results))


if __name__ == "__main__":
    raise SystemExit(main())
