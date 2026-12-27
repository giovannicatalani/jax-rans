"""Run a case: build the operator, march to steady state, write the result.

    from jaxrans import load_case, run

    case = load_case("examples/naca0012_euler")
    result = run(case)              # silent; run(case, log=RunLog()) prints
    result.write()                  # -> <case output>/<case name>/

``run`` composes the residual (discretization), the case's pseudo-time path
(solvers) and the shared device driver; it knows nothing about reference data
or validation, which live in ``validation/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import jax.numpy as jnp
import numpy as np
from jax import Array

from .mesh.atlas import Atlas
from .mesh.coarsen import prolong
from .mesh.quality import quality
from .numerics.residual import make_residual, swept_atlas, with_fringe
from .numerics.slabs import SlabAtlas
from .case import Case
from .post.forces import Forces, force_coefficients, integrate_forces, surface
from .io.monitor import RunLog, write_history_csv
from .io.results import (HISTORY, SUMMARY, SURFACE, VOLUME, VOLUME_TECPLOT, config_record, write_summary,
                         write_surface, write_volume, write_volume_tecplot)
from .post.fields import residual_and_distance, volume_fields, wall_fields
from .solvers import explicit, implicit
from .solvers.driver import ConvergenceHistory, ExitReason, run_to_steady
from .solvers.monitors import Monitors


SETTLED_CL_SPREAD = 1e-4
"""Largest CL range over the settling window for a run to count as settled:
most RANS runs stall at round-off (9.8-10.8 orders) before ``tol``."""


def window_blocks(numerics, block_iters: int) -> int:
    """Blocks in the settling window: ``numerics.settle_window`` iterations,
    and at least four blocks."""
    return max(4, -(-numerics.settle_window // block_iters))


def cl_spread(cl_history: np.ndarray, window: int = 4) -> float:
    """CL (or any per-block history's) range over its last ``window``
    samples; NaN with fewer, so a run shorter than the window is never
    settled. A fixed window, not a share of the run: a slow monotone drift
    must not keep a long run open as the window grows with it."""
    history = np.asarray(cl_history)
    tail = history[len(history) - window:] if len(history) >= window else history[:0]
    return float(tail.max() - tail.min()) if tail.size else float("nan")


@dataclass(frozen=True)
class Timing:
    """Wall clock of a run; the first block carries the compilation, the later
    ones give the steady cost. ``cases``: advanced together (a polar's angles)."""

    total: float
    first_block: float
    iterations: int
    block_iters: int
    cells: int
    cases: int = 1
    devices: int = 1

    @classmethod
    def of(cls, history: ConvergenceHistory, block_iters: int, cells: int, **batch) -> "Timing":
        return cls(history.seconds, history.first_block_seconds, history.n_iters, block_iters,
                   cells, **batch)

    @property
    def per_iteration(self) -> float:
        """Steady seconds per iteration (of the whole batch), from every block
        after the first; NaN for a single-block run."""
        later = self.iterations - self.block_iters
        return (self.total - self.first_block) / later if later > 0 else float("nan")

    @property
    def compile(self) -> float:
        """The first block minus its iterations at the steady rate."""
        return self.first_block - self.block_iters * self.per_iteration

    @property
    def case_iterations_per_second(self) -> float:
        return self.cases / self.per_iteration

    def record(self) -> dict[str, float]:
        return {"total_s": self.total, "compile_s": self.compile,
                "per_iteration_s": self.per_iteration,
                "case_iterations_per_s": self.case_iterations_per_second,
                "ns_per_cell_iteration": 1e9 / (self.case_iterations_per_second * self.cells),
                "iterations": self.iterations, "cells": self.cells,
                "cases": self.cases, "devices": self.devices}

    def summary(self) -> str:
        if not self.per_iteration == self.per_iteration:          # one block: no steady rate
            return f"{self.total:.1f} s (one block, compilation included)"
        return (f"{self.total:.1f} s, compile ~{self.compile:.1f} s, "
                f"{1e3 * self.per_iteration:.2f} ms/iteration"
                + (f" for {self.cases} cases on {self.devices} device(s)" if self.cases > 1
                   else f" on {self.devices} devices" if self.devices > 1 else ""))


@dataclass(frozen=True)
class Result:
    """A run: ``U`` on the atlas canvas, ``(nvar, NI, NJ)`` (``grid.unpack`` gives
    the blocks), and the lift at the end of every block, ``cl_history``;
    ``levels``, the coarser grids solved first (grid sequencing), coarsest first."""

    case: Case
    grid: Atlas
    U: Array
    forces: Forces
    history: ConvergenceHistory
    cl_history: np.ndarray
    timing: Timing
    levels: tuple[dict, ...] = ()
    table: tuple[tuple[str, ...], np.ndarray] = ((), np.zeros((0, 0)))
    """Every iteration's monitors (``io/monitor.py``), all grids of a sequence."""

    @property
    def seconds(self) -> float:
        return self.timing.total

    @property
    def cl_spread(self) -> float:
        """CL range over the settling window (``window_blocks``)."""
        return cl_spread(self.cl_history, window_blocks(self.case.numerics, self.case.block_iters))

    @property
    def cells(self) -> int:
        return self.grid.cells

    def surface(self) -> dict[str, np.ndarray]:
        """Wall distributions per face: ``x``, ``y``, ``body``, ``cp`` [, ``cf``]."""
        return surface(self.U, self.grid, self.case.flow)

    def write(self, directory: str | Path | None = None, extra: dict | None = None,
              tecplot: bool = False) -> Path:
        """Write ``volume.cgns``, ``surface.dat``, ``history.csv`` and
        ``summary.json`` (``io/results.py``) to ``directory`` (default:
        ``<case output>/<case name>``); ``extra`` joins the summary;
        ``tecplot`` also writes the volume as ``volume.dat`` (Tecplot ASCII).
        Returns the directory."""
        directory = Path(directory) if directory is not None else self.case.output / self.case.name
        directory.mkdir(parents=True, exist_ok=True)
        case, grid = self.case, self.grid
        residual, distance = residual_and_distance(case, grid, self.U)
        title = f"{case.name}: {case.description}" if case.description else case.name
        mesh = grid.mesh
        fields = volume_fields(case, grid, self.U, residual, distance)
        write_volume(directory / VOLUME, mesh, fields, case.flow, title)
        if tecplot:
            write_volume_tecplot(directory / VOLUME_TECPLOT, mesh, fields, title)
        write_surface(directory / SURFACE, wall_fields(case, grid, self.U, distance), grid.walls.faces, title)
        columns, rows = self.table
        if len(columns):
            write_history_csv(directory / HISTORY, columns, rows)
        write_summary(directory / SUMMARY, {
            "case": case.name, "description": case.description,
            "forces": {"cl": self.forces.cl, "cd": self.forces.cd, "cd_friction": self.forces.cd_friction,
                       "cm": self.forces.cm, **({"cy": self.forces.cy} if self.forces.cy else {}),
                       "bodies": [dict(zip(("cl", "cd", "cm"), b)) for b in self.forces.bodies]},
            "convergence": {"exit_reason": self.history.reason, "iterations": self.history.n_iters,
                            "orders_dropped": self.history.orders_dropped, "cl_spread": self.cl_spread,
                            "residual_peak": self.history.peak, "residual_norm": RESIDUAL_NORM,
                            **({"grid_sequencing": list(self.levels)} if self.levels else {})},
            "timing": self.timing.record(),
            "grid": {"source": case.grid_spec.describe(case.directory), "cells": self.cells,
                     "quality": quality(mesh).record()},
            "flow": asdict(case.flow),
            **({"freestream": asdict(case.freestream)} if case.freestream is not None else {}),
            "case_files": case.raw,
            "resolved": config_record(case),
            **(extra or {}),
        })
        return directory


def settled(numerics, coefficients: np.ndarray, peak: float, last: float, block_iters: int) -> bool:
    """Whether a run's forces have settled (``coefficients`` ``(3, n_blocks)``:
    CL, CD, CM at each block's end, ``block_iters`` apart) over the last
    ``numerics.settle_window`` iterations, on a residual at least
    ``numerics.settle_orders`` below its ``peak``."""
    if numerics.forces_tol is None or not (peak > 0.0 and last > 0.0):
        return False
    window = window_blocks(numerics, block_iters)
    return (np.log10(peak / last) >= numerics.settle_orders
            and all(cl_spread(h, window) < numerics.forces_tol for h in coefficients))


def make_stepper(case: Case, grid: Atlas, freestream: Array | None = None,
                 distance: Array | None = None, mu_inf: Array | None = None,
                 initial: Array | None = None, monitors: bool = False) -> tuple[Callable, object]:
    """``(step, initial state)`` of the case's pseudo-time path; ``freestream``
    (``(4,)`` primitives) and ``mu_inf`` (``M / Re``), possibly traced, are
    how a sweep maps it over angles and Mach numbers. ``initial``
    (a field on this grid) replaces the freestream start in the physical
    cells; ghosts and canvas gaps keep the new freestream, and the solver
    control (CFL, residual reference) starts afresh. ``monitors``: the step
    reports ``Monitors``, forces after the step included."""
    flow, numerics = case.flow, case.numerics
    operator = make_residual(grid, flow, numerics, freestream=freestream, distance=distance, mu_inf=mu_inf)
    if numerics.solver == "implicit":
        jacobian = None if case.implicit.jacobian == "exact" else make_residual(
            grid, flow, numerics, first_order=True, freestream=freestream, distance=operator.distance,
            mu_inf=mu_inf)
        step = implicit.make_newton_step(operator, case.implicit, jacobian, monitors=monitors)
        state = implicit.initial_state(operator, case.implicit, dtype=numerics.dtype)
    else:
        step = explicit.make_rk_step(operator, scheme=case.rk_scheme, monitors=monitors)
        state = explicit.initial_state(operator, dtype=numerics.dtype)
    if initial is not None:
        state = state._replace(U=warm_start(state.U, initial, grid))
    if not monitors:
        return step, state
    reference = case.grid_spec.force_reference()

    def with_forces(current):
        advanced, report = step(current)
        c = force_coefficients(advanced.U, grid, flow, reference, freestream=freestream, mu_inf=mu_inf)
        return advanced, report._replace(cl=c["cl"], cd=c["cd"], cm=c["cm"])

    return with_forces, state


def warm_start(fresh: Array, initial: Array, grid: Atlas) -> Array:
    """``initial`` in the physical cells of ``grid``, ``fresh`` (the freestream
    start) elsewhere: a solution continued to new conditions on the same grid."""
    initial = jnp.asarray(initial, dtype=fresh.dtype)
    if initial.shape != fresh.shape:
        raise ValueError(f"initial field must have shape {fresh.shape}, got {initial.shape}")
    return jnp.where(grid.interior, initial, fresh)


RESIDUAL_NORM = "rate"
"""What ``summary.json`` ``convergence.residual_peak`` measures (``ResidualOperator.norm``):
a restart continues from a peak only of the same norm."""


def run(case: Case, grid: Atlas | None = None, log: RunLog | None = None, devices: Sequence | None = None,
        *, initial: Array | None = None, peak: float = 0.0) -> Result:
    """March ``case`` to steady state on ``grid`` (default: ``case.grid()``),
    after its ``sequencing`` coarser grids, each started from the one before.
    ``log`` (default: silent) follows the run: console lines and
    ``history.csv`` (``io/monitor.py``). ``devices`` (two or more) split the
    state in slabs along the canvas's first axis, one per device
    (``numerics/slabs.py``). Only the case's own grid is split; its coarser
    levels, small, run on one device. ``initial``, a field on ``grid`` (a
    previous solution at nearby conditions), starts the run instead of the
    freestream, without grid sequencing (``make_stepper``); ``peak``, with
    it, the residual peak of the run it continues (``summary.json``
    ``convergence.residual_peak``), the reference of ``tol`` and of the
    settling test: a restart is judged against its source run's peak, not
    its own first residual."""
    grid = case.grid() if grid is None else grid
    log = RunLog(console=None) if log is None else log
    devices = tuple(devices) if devices is not None and len(devices) > 1 else None
    if initial is not None:
        return replace(_march(case, grid, log, None, devices, initial=initial, peak=peak), table=log.table())
    levels, start = [], None
    for level in range(case.sequencing, 0, -1):
        coarse = case.grid(coarsen=level)
        log.level(level, coarse)
        r = _march(case, coarse, log, start)
        levels.append({"cells": coarse.cells, "iterations": r.history.n_iters, "seconds": r.seconds,
                       "exit_reason": r.history.reason, "cl": r.forces.cl, "cd": r.forces.cd})
        if r.history.reason == ExitReason.INTERRUPTED:          # Ctrl-C: the coarse grid's result
            return replace(r, levels=tuple(levels[:-1]), table=log.table())
        start = (r.U, coarse)
    if levels:
        log.level(0, grid)
    return replace(_march(case, grid, log, start, devices), levels=tuple(levels), table=log.table())


def _march(case: Case, grid: Atlas, log: RunLog, start: tuple[Array, Atlas] | None,
           devices: Sequence | None = None, *, initial: Array | None = None, peak: float = 0.0) -> Result:
    """One grid to steady state, from freestream, from ``start``, a coarser
    grid's solution ``(U, atlas)``, or from ``initial`` on this grid."""
    flow, numerics = case.flow, case.numerics
    length = case.grid_spec.force_reference()
    if devices:
        grid = SlabAtlas.of(grid, devices)
    step, state = make_stepper(case, grid, initial=initial, monitors=True)
    if start is not None:
        state = state._replace(U=prolong(*start, grid, state.U))
    log.start(swept_atlas(grid, flow), state.U.shape[0], swept_atlas(grid, flow).components)

    cl_history: list[float] = []
    coefficients: list[tuple[float, float, float]] = []
    start_peak, peak = float(peak), [float(peak)]

    def on_block(index: int, current, monitors: Monitors) -> bool:
        residuals = monitors.residual
        finite = residuals[np.isfinite(residuals)]
        if finite.size:
            peak[0] = max(peak[0], float(finite.max()))
        last = (float(monitors.cl[-1]), float(monitors.cd[-1]), float(monitors.cm[-1]))
        cl_history.append(last[0])
        coefficients.append(last)
        log(index * case.block_iters, monitors, peak[0])
        # NaN (too few blocks) compares false: a short run never stops here.
        return settled(numerics, np.transpose(coefficients), peak[0], float(residuals[-1]), case.block_iters)

    state, history = run_to_steady(
        step, state,
        max_iters=numerics.max_iters, tol=numerics.tol, block_iters=case.block_iters,
        on_block=on_block, finite_check=lambda s: jnp.all(jnp.isfinite(s.U)), slabs=devices, peak=start_peak,
    )
    U = with_fringe(state.U, swept_atlas(grid, flow), flow.gamma)
    return Result(
        case=case, grid=grid, U=U,
        forces=integrate_forces(U, grid, flow, length),
        history=history, cl_history=np.asarray(cl_history),
        timing=Timing.of(history, case.block_iters, grid.cells, devices=len(devices) if devices else 1),
    )

