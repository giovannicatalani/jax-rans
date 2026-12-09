"""Following a run: the console lines and the history file.

One format for a single run, a grid-sequenced run and every point of a
sweep. The console shows one line per block of iterations; ``history.csv``
holds one row per iteration and is appended block by block while the run
goes, so ``tail -f``, a spreadsheet or a plotting script can follow it.

``history.csv`` columns (residuals are volume-weighted L2 norms of the rate
``R / V`` over the cells, ``numerics/residual.py`` ``ResidualOperator.norm``,
nondimensional; ``Res_Max`` the largest density rate ``|R / V|``, at the cell
centre ``Res_Max_X/Y[/Z]``):

    Iteration, Level, Time_s, Res_<equation> ..., Res_Max, Res_Max_X, Res_Max_Y[, Res_Max_Z],
    CFL, Linear_Reduction, Relaxation, CL, CD, CM

``Level`` is the grid-sequencing level (0: the case's grid; ``k``: ``2^k``
times coarser), ``Iteration`` counts on across levels, ``Time_s`` is
interpolated inside a block (the device runs a block without stopping).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TextIO

import numpy as np

from ..solvers.monitors import Monitors


def equation_names(nvar: int, components: int) -> tuple[str, ...]:
    """Names of the conserved equations: density, momentum, energy[, SA]."""
    names = ["Density"] + [f"Momentum{c}" for c in "XYZ"[:components]] + ["Energy"]
    return tuple(names + ["NuTilde"] * (nvar - len(names)))


def history_columns(equations: tuple[str, ...], dim: int) -> tuple[str, ...]:
    return (("Iteration", "Level", "Time_s") + tuple(f"Res_{e}" for e in equations)
            + ("Res_Max",) + tuple(f"Res_Max_{c}" for c in "XYZ"[:dim])
            + ("CFL", "Linear_Reduction", "Relaxation", "CL", "CD", "CM"))


def history_rows(first: int, level: int, times: np.ndarray, monitors: Monitors,
                 centres: np.ndarray) -> np.ndarray:
    """One row per iteration of a block of ``monitors`` (host arrays, one
    case), numbered from ``first + 1``; ``centres`` ``(dim, n)`` flat canvas
    centres for the location of the largest residual."""
    n = np.asarray(monitors.residual).shape[0]
    where = centres[:, np.asarray(monitors.max_cell, dtype=np.int64)].T
    columns = [np.arange(first + 1, first + n + 1), np.full(n, level), times,
               np.asarray(monitors.equations).reshape(n, -1), np.asarray(monitors.max_residual), where,
               *(np.asarray(getattr(monitors, k)) for k in ("cfl", "linear", "relaxation", "cl", "cd", "cm"))]
    return np.column_stack([np.asarray(c, dtype=np.float64).reshape(n, -1) for c in columns])


def write_history_csv(path: Path, columns: tuple[str, ...], rows: np.ndarray, append: bool = False) -> None:
    """Rows as CSV, the header first unless ``append``."""
    integer = {"Iteration", "Level"}
    formats = ["%d" if c in integer else "%.10e" for c in columns]
    with open(path, "a" if append else "w") as f:
        if not append:
            f.write(",".join(columns) + "\n")
        if len(rows):
            np.savetxt(f, rows, delimiter=",", fmt=formats)


CONSOLE_HEAD = (f"{'iter':>8} {'res rho':>10} {'orders':>6} {'res max':>10} {'at x':>9} {'y':>9} "
                f"{'CFL':>8} {'CL':>10} {'CD':>10} {'CM':>10} {'time s':>8}")


def console_line(iteration: int, monitors: Monitors, last: int, orders: float, at: np.ndarray,
                 seconds: float) -> str:
    """The console line of a block: its last iteration's values (``last``: index in the block)."""
    def value(name):
        return float(np.asarray(getattr(monitors, name))[last])

    return (f"{iteration:8d} {value('residual'):10.3e} {orders:6.2f} {value('max_residual'):10.3e} "
            f"{at[0]:9.4f} {at[1]:9.4f} {value('cfl'):8.3g} {value('cl'):+10.6f} {value('cd'):+10.6f} "
            f"{value('cm'):+10.6f} {seconds:8.1f}")


class RunLog:
    """Follows ``simulation.run``: keeps every iteration's row (``table``),
    prints a line per block on ``console`` (None: silent; ``label`` first,
    a sweep's point), and, with a ``directory``, appends the rows to
    ``history.csv`` there as the run goes."""

    def __init__(self, directory: Path | None = None, console: TextIO | None = sys.stdout, label: str = ""):
        self.directory = None if directory is None else Path(directory)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / "history.csv").unlink(missing_ok=True)
        self.console = console
        self.label = label
        self.columns: tuple[str, ...] | None = None
        self.rows: list[np.ndarray] = []
        self.current_level = 0
        self.offset = 0                      # iterations on the grids before this one
        self.done = 0                        # iterations on this grid
        self.started = time.perf_counter()
        self.last_time = 0.0
        self.centres: np.ndarray | None = None
        self.printed_head = False

    def say(self, text: str) -> None:
        """A line on the console, the point's label first."""
        if self.console is not None:
            print(f"{self.label}  {text}" if self.label else text, file=self.console, flush=True)

    def level(self, level: int, atlas) -> None:
        """``run``'s ``on_level``: a new grid of the sequence (0: the case's own)."""
        what = (f"level {level}, 1/{2 ** level} of the nodes in each direction" if level else "the case's grid")
        self.say(f"grid sequencing: {what}, {atlas.cells} cells")
        self.current_level = level

    def start(self, atlas, nvar: int, components: int) -> None:
        """A grid begins (``run`` calls it before its first block)."""
        self.offset += self.done
        self.done = 0
        self.printed_head = False
        # The canvas's own centres (atlas.grid), not the atlas's padded ones:
        # Monitors.max_cell is a flat index into the canvas.
        centres = np.asarray(atlas.grid.centres)
        if centres.shape[1:] != np.shape(atlas.interior):
            raise ValueError(f"cell centres {centres.shape[1:]} do not match the canvas {np.shape(atlas.interior)}")
        self.centres = centres.reshape(centres.shape[0], -1)
        columns = history_columns(equation_names(nvar, components), self.centres.shape[0])
        if self.columns is None and self.directory is not None:
            write_history_csv(self.directory / "history.csv", columns, np.zeros((0, len(columns))))
        self.columns = columns

    def __call__(self, done: int, monitors: Monitors, peak: float) -> None:
        """A block of iterations after ``done`` on the current grid; ``peak``,
        the largest residual so far on it (the reference of the orders)."""
        now = time.perf_counter() - self.started
        n = np.asarray(monitors.residual).shape[0]
        times = self.last_time + (now - self.last_time) * np.arange(1, n + 1) / n
        self.last_time = now
        first = self.offset + done
        self.done = done + n
        rows = history_rows(first, self.current_level, times, monitors, self.centres)
        self.rows.append(rows)
        if self.directory is not None:
            write_history_csv(self.directory / "history.csv", self.columns, rows, append=True)
        if self.console is None:
            return
        if not self.printed_head:
            self.say(CONSOLE_HEAD)
            self.printed_head = True
        last = float(np.asarray(monitors.residual)[-1])
        orders = float(np.log10(peak / last)) if peak > 0 and last > 0 else 0.0
        at = self.centres[:, int(np.asarray(monitors.max_cell)[-1])]
        self.say(console_line(first + n, monitors, n - 1, orders, at, now))

    def table(self) -> tuple[tuple[str, ...], np.ndarray]:
        """``(columns, rows)`` of every iteration so far."""
        columns = self.columns or ()
        return columns, (np.vstack(self.rows) if self.rows else np.zeros((0, len(columns))))
