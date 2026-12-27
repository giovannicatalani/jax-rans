"""O- and C-grids around an airfoil, by hyperbolic marching.

The wall line (O-grid: the closed contour; C-grid: lower wake, airfoil,
upper wake) is distributed by Vinokur's stretching -- clustered at the
leading and trailing edges -- and marched outward layer by layer, each layer
solving the linearized orthogonality and cell-area equations

    x_xi x_eta + y_xi y_eta = 0,      x_xi y_eta - y_xi x_eta = dV

(Steger and Chaussee, SIAM J. Sci. Stat. Comput. 1 (1980) 431-437), with
implicit second-difference smoothing of each step in ``xi`` (after Chan and
Steger, Appl. Math. Comput. 51 (1992) 181-205). Steps grow geometrically from
the wall spacing to the far-field distance. A C-grid's outflow planes are
kept straight and normal to the wake. A blunt trailing edge gets a C-grid of
three blocks: the same marching, a block off the base, a block in the wake.

What it is for: one body, convex or mildly concave. A deep concavity (a
slat cove, a flap gap) folds the marching; the quality report then refuses
the grid, and such geometry is meshed elsewhere and read from file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from ..geometry.airfoil import Airfoil


RAMP_GROWTH = 1.3
"""Largest cell growth in a blunt C-grid's ramps along the wall line."""

WAKE_GROWTH = 1.2
"""Growth per wake node of the first cell height off a wake line, from the
wall spacing at the trailing edge: the wall's resolution is not carried to
the outflow (aspect ratios of 1e6 to 1e7 there), and a blunt base's wake
block is graded to meet it."""

OUTER_SMOOTHING = 300.0
"""Blunt C-grids: smoothing added in proportion to the square of the layer's
fraction of the way out, so the far layers spread what the wall line
clusters at the base's corners instead of folding. Set on NACA 0012 (0.25 %
base), NACA 2412 (1 %) and the VR-15 (0.24 %, 43 points a side) at wall
spacings 5e-6 and 1e-6: none folded, cells within 60 degrees of orthogonal.
A sharp C-grid has no corners and takes none (on the RAE 2822 it raised the
growth from 1.36 to 1.9)."""

CORNER_SMOOTHING = 3000.0
"""Added smoothing at the corners of a blunt C-grid, far from the wall, where the
tightly spaced lines leaving the surface and the wake converge and fold (set on
NACA 0012, 2412 and 4415 sections, 0.25 to 1 % bases, wall spacings 1e-6 to 1e-4)."""


# --- Distributions -------------------------------------------------------------------


def vinokur(n: int, ds0: float, ds1: float) -> np.ndarray:
    """``n + 1`` points on [0, 1], first and last intervals close to ``ds0``
    and ``ds1`` (fractions of the length; the end slopes match exactly, the
    intervals to a few percent): Vinokur's two-sided tanh/tan stretching
    (J. Comput. Phys. 50 (1983) 215-234)."""
    xi = np.linspace(0.0, 1.0, n + 1)
    s0, s1 = 1.0 / (n * ds0), 1.0 / (n * ds1)
    a, b = np.sqrt(s0 / s1), np.sqrt(s0 * s1)
    if abs(b - 1.0) < 1e-6:
        u = xi
    elif b > 1.0:
        d = brentq(lambda d: np.sinh(d) / d - b, 1e-12, 50.0)
        u = 0.5 * (1.0 + np.tanh(d * (xi - 0.5)) / np.tanh(0.5 * d))
    else:
        d = brentq(lambda d: np.sin(d) / d - b, 1e-12, np.pi - 1e-12)
        u = 0.5 * (1.0 + np.tan(d * (xi - 0.5)) / np.tan(0.5 * d))
    s = u / (a + (1.0 - a) * u)
    s[0], s[-1] = 0.0, 1.0
    return s


def geometric(n: int, first: float, total: float) -> np.ndarray:
    """``n + 1`` points on [0, total], growing geometrically from ``first``."""
    if first * n >= total:
        raise ValueError(f"a first step of {first:g} over {n} steps already exceeds {total:g}")
    largest = min(10.0, 10.0 ** (300.0 / n))                    # r^n overflows beyond
    ratio = brentq(lambda r: first * (r**n - 1.0) / (r - 1.0) - total, 1.0 + 1e-12, largest)
    return np.concatenate([[0.0], first * np.cumsum(ratio ** np.arange(n))])


# --- The wall line ----------------------------------------------------------------------


@dataclass(frozen=True)
class Spacing:
    """Surface spacings, in chords: at the leading and the trailing edge."""

    leading_edge: float = 2e-3
    trailing_edge: float = 2e-3


def _arcs(airfoil: Airfoil, n: int, spacing: Spacing) -> np.ndarray:
    """``n + 1`` arc lengths round the contour, trailing edge to trailing edge,
    ``n / 2`` cells on each side of the leading edge (``n`` even)."""
    if n % 2:
        raise ValueError(f"cells round the airfoil must be even, got {n}")
    s_le, L = float(airfoil.s[airfoil.leading_edge]), airfoil.length
    c = airfoil.chord
    lower = s_le * vinokur(n // 2, spacing.trailing_edge * c / s_le, spacing.leading_edge * c / s_le)
    upper = s_le + (L - s_le) * vinokur(n // 2, spacing.leading_edge * c / (L - s_le),
                                         spacing.trailing_edge * c / (L - s_le))
    return np.concatenate([lower, upper[1:]])


def surface(airfoil: Airfoil, n: int, spacing: Spacing) -> tuple[np.ndarray, np.ndarray]:
    """``n + 1`` nodes round the contour, trailing edge to trailing edge,
    ``n / 2`` cells on each side of the leading edge (``n`` even)."""
    x, y = airfoil.points(_arcs(airfoil, n, spacing))
    if airfoil.sharp:
        x[-1], y[-1] = x[0], y[0]
    return x, y


def wake(airfoil: Airfoil, x_te: float, y_te: float, n: int, first: float, length: float):
    """``n + 1`` nodes from the trailing edge along the bisector of its two
    surface tangents, ``length`` long, the first step ``first``."""
    fx, fy = airfoil.spline()
    L = airfoil.length
    lower = np.array([fx(0.0, 1), fy(0.0, 1)])
    upper = -np.array([fx(L, 1), fy(L, 1)])
    direction = -(lower / np.linalg.norm(lower) + upper / np.linalg.norm(upper))
    direction /= np.linalg.norm(direction)
    s = geometric(n, first, length)
    return x_te + s * direction[0], y_te + s * direction[1], direction


# --- Marching -------------------------------------------------------------------------


def _derivative(a: np.ndarray, periodic: bool) -> np.ndarray:
    if periodic:
        return 0.5 * (np.roll(a, -1, axis=0) - np.roll(a, 1, axis=0))
    d = np.empty_like(a)
    d[1:-1] = 0.5 * (a[2:] - a[:-2])
    d[0], d[-1] = a[1] - a[0], a[-1] - a[-2]
    return d


def _second(a: np.ndarray, periodic: bool) -> np.ndarray:
    if periodic:
        return np.roll(a, -1, axis=0) - 2.0 * a + np.roll(a, 1, axis=0)
    d = np.zeros_like(a)
    d[1:-1] = a[2:] - 2.0 * a[1:-1] + a[:-2]
    return d


def march(line: np.ndarray, steps: np.ndarray, periodic: bool, outflow: np.ndarray | None = None,
          smoothing: float | np.ndarray = 3.0) -> np.ndarray:
    """Layers marched from ``line`` ``(n, 2)``, one per step of ``steps``
    (``(nj,)`` distances, or ``(n, nj)``: each node its own), ``(n, nj + 1, 2)``;
    ``smoothing`` a number, or per node ``(n,)``, or per node and step
    ``(n, nj)``. ``periodic``: a closed line (an O-grid, its last node not repeated). Otherwise the two end nodes stay
    on the lines through them along ``outflow`` (the wake direction), level
    with their neighbours."""
    n, nj = len(line), np.shape(steps)[-1]
    steps = np.broadcast_to(steps, (n, nj))
    layers = np.empty((n, nj + 1, 2))
    layers[:, 0] = line
    r = line.copy()
    for k, ds in enumerate(steps.T):
        r_xi = _derivative(r, periodic)
        length2 = np.sum(r_xi**2, axis=1)
        area = ds * np.sqrt(length2)
        for _ in range(2):                                   # smooth the target areas
            area = 0.5 * area + 0.25 * (np.roll(area, 1) + np.roll(area, -1)) if periodic else \
                np.concatenate([[area[0]], 0.5 * area[1:-1] + 0.25 * (area[:-2] + area[2:]), [area[-1]]])
        r_eta = (area / length2)[:, None] * np.stack([-r_xi[:, 1], r_xi[:, 0]], axis=1)
        x_xi, y_xi = r_xi[:, 0], r_xi[:, 1]
        x_eta, y_eta = r_eta[:, 0], r_eta[:, 1]
        # C = B^-1 A, g = B^-1 (0, 2 dV), B^-1 = [[x_xi, -y_xi], [y_xi, x_xi]] / |r_xi|^2.
        inv = 1.0 / length2
        C = np.empty((n, 2, 2))
        C[:, 0, 0] = inv * (x_xi * x_eta - y_xi * y_eta)
        C[:, 0, 1] = inv * (x_xi * y_eta + y_xi * x_eta)
        C[:, 1, 0] = inv * (y_xi * x_eta + x_xi * y_eta)
        C[:, 1, 1] = inv * (y_xi * y_eta - x_xi * x_eta)
        g = np.stack([-y_xi, x_xi], axis=1) * (inv * 2.0 * area)[:, None]
        # Smoothing acts on the step r(k+1) - r(k), never on the positions (a
        # stretched line -- a geometric wake -- has a large second difference
        # of its positions, and smoothing those drags its nodes sideways), and
        # is the same in every layer: grown from zero at the wall it let the
        # lines leaving an O-grid's sharp trailing edge cross (NACA 0012,
        # 128 x 96: 1622 folded cells at 0.2, none at a constant 3).
        eps = np.broadcast_to(smoothing, (n,)) if np.ndim(smoothing) < 2 else smoothing[:, k]
        rhs = g + r - eps[:, None] * _second(r, periodic)
        rows, cols, vals = [], [], []

        def put(i, j, block):
            for a in range(2):
                for b in range(2):
                    rows.append(2 * i + a), cols.append(2 * j + b), vals.append(block[a, b])

        eye = np.eye(2)
        interior = range(n) if periodic else range(1, n - 1)
        for i in interior:
            put(i, (i - 1) % n, -0.5 * C[i] - eps[i] * eye)
            put(i, i, (1.0 + 2.0 * eps[i]) * eye)
            put(i, (i + 1) % n, 0.5 * C[i] - eps[i] * eye)
        if not periodic:
            w = outflow / np.linalg.norm(outflow)
            m = np.array([-w[1], w[0]])
            for end, inner in ((0, 1), (n - 1, n - 2)):
                put(end, end, np.stack([w, m]))               # w . r_end = w . r_end(k)
                put(end, inner, np.stack([np.zeros(2), -m]))  # m . r_end = m . r_inner
                rhs[end] = [w @ r[end], 0.0]
        A = coo_matrix((vals, (rows, cols)), shape=(2 * n, 2 * n)).tocsc()
        r = spsolve(A, rhs.ravel()).reshape(n, 2)
        layers[:, k + 1] = r
    return layers


# --- The grids ----------------------------------------------------------------------------


def _reach(wall: np.ndarray, outer: np.ndarray) -> float:
    """Smallest distance from an outer node to a wall node."""
    d = np.hypot(outer[:, None, 0] - wall[None, ::4, 0], outer[:, None, 1] - wall[None, ::4, 1])
    return float(d.min())


def march_to(line, wall, cells_normal, first, far_field, iterations=4, **kwargs):
    """March so the outer layer lies ``far_field`` from the wall: the steps grow
    geometrically from ``first``; the linearized marching falls short where
    steps are large, so the total is corrected until it does (to 1%)."""
    total = far_field
    for _ in range(iterations):
        layers = march(line, np.diff(geometric(cells_normal, first, total)), **kwargs)
        reach = _reach(wall, layers[:, -1])
        if abs(reach - far_field) <= 0.01 * far_field:
            break
        total *= far_field / reach
    return layers


def o_grid(airfoil: Airfoil, cells_airfoil: int, cells_normal: int, wall_spacing: float,
           far_field: float = 100.0, spacing: Spacing = Spacing(), smoothing: float = 3.0):
    """Node arrays ``(ni + 1, nj + 1)`` of an O-grid: ``i`` round the body
    from the trailing edge (lower surface first), ``j`` outward; the seam
    node line repeated exactly. A blunt trailing edge gets its base as part
    of the contour, ``cells_airfoil // 32`` (at least 2) cells across it."""
    c = airfoil.chord
    x, y = surface(airfoil, cells_airfoil, spacing)
    if not airfoil.sharp:
        n_base = max(2, cells_airfoil // 32)
        t = np.linspace(0.0, 1.0, n_base + 1)[1:-1]
        x = np.concatenate([x, x[-1] + t * (x[0] - x[-1])])
        y = np.concatenate([y, y[-1] + t * (y[0] - y[-1])])
    else:
        x, y = x[:-1], y[:-1]
    line = np.stack([x, y], axis=1)
    layers = march_to(line, line, cells_normal, wall_spacing * c, far_field * c,
                      periodic=True, smoothing=smoothing)
    layers = np.concatenate([layers, layers[:1]], axis=0)
    return layers[..., 0], layers[..., 1]


def cartesian(low: tuple[float, ...], high: tuple[float, ...], spacing: float, far_field: float,
              growth: float = 1.15, multiple: int = 1, planes: tuple[int, ...] = ()) -> tuple[np.ndarray, ...]:
    """Node arrays of a background grid for overset components, 2D or 3D:
    ``spacing`` inside the box ``low`` to ``high``, then cells growing by at
    most ``growth`` out to ``far_field`` from the box on every side, but not
    below ``low`` along the axes ``planes`` (a symmetry plane). The box widens
    and the stretch adjusts so every count is a multiple of ``multiple``
    (``2^n``: the grid can be coarsened ``n`` times)."""
    lines = []
    up = lambda n: int(np.ceil(n / multiple - 1e-9)) * multiple  # noqa: E731
    for axis, (a, b) in enumerate(zip(low, high)):
        n = up((b - a) / spacing)
        start = a if axis in planes else 0.5 * (a + b) - 0.5 * n * spacing
        core = start + spacing * np.arange(n + 1)
        m = up(np.log1p(far_field / spacing * (growth - 1.0)) / np.log(growth))
        outer = geometric(m, spacing, far_field)[1:]
        below = [] if axis in planes else core[0] - outer[::-1]
        lines.append(np.concatenate([below, core, core[-1] + outer]))
    return tuple(np.meshgrid(*lines, indexing="ij"))


def c_grid(airfoil: Airfoil, cells_airfoil: int, cells_wake: int, cells_normal: int, wall_spacing: float,
           far_field: float = 100.0, spacing: Spacing = Spacing(), smoothing: float = 3.0):
    """Node arrays of a C-grid: ``i`` from the downstream end of the lower
    wake, round the airfoil (lower surface first), out along the upper wake;
    the two wake lines coincide (the cut). Needs a sharp trailing edge."""
    if not airfoil.sharp:
        raise ValueError(f"airfoil {airfoil.name!r} has a blunt trailing edge "
                         f"(gap {airfoil.trailing_edge_gap:.3g}); use blunt_c_grid or an O-grid, or close it "
                         f"(case key domain.trailing_edge = \"close\")")
    c = airfoil.chord
    x, y = surface(airfoil, cells_airfoil, spacing)
    first = np.hypot(x[1] - x[0], y[1] - y[0])
    wx, wy, direction = wake(airfoil, x[0], y[0], cells_wake, first, far_field * c)
    line_x = np.concatenate([wx[::-1], x[1:-1], wx])
    line_y = np.concatenate([wy[::-1], y[1:-1], wy])
    line = np.stack([line_x, line_y], axis=1)
    layers = march_to(line, np.stack([x, y], axis=1), cells_normal, wall_spacing * c, far_field * c,
                      periodic=False, outflow=direction, smoothing=smoothing)
    h = wake_heights(len(wx), wall_spacing * c, spacing.trailing_edge * c)
    layers = relax_lines(layers, np.concatenate([h[::-1], np.zeros(len(x) - 2), h]))
    return layers[..., 0], layers[..., 1]


def relax_lines(layers: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """``layers`` ``(n, nj + 1, 2)`` with each marched line ``i`` (wall to far
    field) re-spaced so no step is below ``heights[i]``: steps of
    ``max(step, heights[i])``, scaled to the line's length, nodes slid along
    the line itself. Lines that do not cross keep not crossing."""
    out = layers.copy()
    for i in np.flatnonzero(heights > 0):
        line = layers[i]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        steps = np.diff(s)
        if heights[i] <= steps[0] * (1.0 + 1e-9):
            continue
        t = np.concatenate([[0.0], np.cumsum(np.maximum(steps, heights[i]))])
        t *= s[-1] / t[-1]
        out[i] = np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], axis=1)
    return out


def wake_heights(n: int, first: float, cap: float) -> np.ndarray:
    """First-layer heights at ``n`` wake nodes from the trailing edge out:
    ``first`` there, growing by ``WAKE_GROWTH``, at most ``cap``."""
    return np.minimum(first * WAKE_GROWTH ** np.arange(n), max(cap, first))


def _ramp(first: float, last: float) -> np.ndarray:
    """Steps from ``first`` towards ``last``, growing by at most ``RAMP_GROWTH``,
    in a multiple of 4 cells (two grid-sequencing levels), at least 8."""
    n = 4 * max(2, int(np.ceil(abs(np.log(last / first)) / np.log(RAMP_GROWTH) / 4)))
    return first * (last / first) ** (np.arange(n) / n)


def _folded(layers: np.ndarray) -> bool:
    """Whether marched layers ``(ni + 1, nj + 1, 2)`` hold cells of both signs."""
    d1, d2 = layers[1:, 1:] - layers[:-1, :-1], layers[:-1, 1:] - layers[1:, :-1]
    return np.ptp(np.sign(d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0])) > 0.0


def blunt_c_grid(airfoil: Airfoil, cells_airfoil: int, cells_wake: int, cells_normal: int, wall_spacing: float,
                 far_field: float = 100.0, spacing: Spacing = Spacing(),
                 smoothing: float = 3.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Node arrays of a C-grid round a blunt trailing edge, by block: ``body``,
    as ``c_grid`` with its wake lines leaving the two corners; ``base``, off the
    base wall; ``wake``, between the wake lines. ``j`` is the stiff direction in
    each, the one line-implicit relaxation follows: off the wall, across the wake.

    The first step off the base is the wall spacing, so the wall line ramps down
    to it next to the corners, in cells added to ``cells_airfoil`` and ``cells_wake``.
    """
    if airfoil.sharp:
        raise ValueError(f"airfoil {airfoil.name!r} has a sharp trailing edge; use c_grid")
    c, L = airfoil.chord, airfoil.length
    first, last = wall_spacing * c, spacing.trailing_edge * c
    ramp = _ramp(first, last)
    near = np.cumsum(ramp)
    s_le = float(airfoil.s[airfoil.leading_edge])
    s = np.interp(_arcs(airfoil, cells_airfoil, spacing), [0.0, s_le, L], [near[-1], s_le, L - near[-1]])
    contour = np.stack(airfoil.points(np.concatenate([[0.0], near[:-1], s, L - near[-2::-1], [L]])), axis=1)
    lower, upper = contour[0], contour[-1]
    _, _, direction = wake(airfoil, *lower, cells_wake, last, far_field * c)
    along = np.concatenate([[0.0], near, near[-1] + geometric(cells_wake, last, far_field * c - near[-1])[1:]])
    lower_wake = lower + along[:, None] * direction
    line = np.concatenate([lower_wake[::-1], contour[1:-1], lower_wake + upper - lower])

    # Across the base and the wake: enough cells for both sides to grade from
    # the wall spacing at the corners to uniform by WAKE_GROWTH; the first
    # height off each wake line grows from the corner to that uniform size, and
    # at every station the cells across meet it (no size jump at the cut).
    gap = float(np.hypot(*(upper - lower)))
    half = np.log(0.5 * gap * (WAKE_GROWTH - 1.0) / first + 1.0) / np.log(WAKE_GROWTH)
    n_across = 4 * max(2, int(np.ceil(2.0 * np.ceil(half) / 4.0)))
    # Constant over the base block (its steps along the wake are the wall
    # spacing: a height growing there skews the cells), growing in the wake.
    h = np.concatenate([np.full(len(ramp), first), wake_heights(len(along) - len(ramp), first, gap / n_across)])

    corners = np.array([len(along) - 1, len(line) - len(along)])
    around = np.exp(-(np.abs(np.arange(len(line))[:, None] - corners).min(axis=1) / len(ramp)) ** 2)
    outward = (np.arange(cells_normal) / cells_normal) ** 2
    body = march_to(line, contour, cells_normal, first, far_field * c, periodic=False, outflow=direction,
                    smoothing=smoothing + (OUTER_SMOOTHING + CORNER_SMOOTHING * around[:, None]) * outward)
    body = relax_lines(body, np.concatenate([h[::-1], np.zeros(len(line) - 2 * len(along)), h]))
    if _folded(body):
        raise ValueError(f"the C-grid round the blunt trailing edge of {airfoil.name!r} folds at its corners; "
                         f"try more cells_wake (now {cells_wake}) or cells_normal (now {cells_normal})")

    across = np.stack([vinokur(n_across, min(hi / gap, 1.0 / n_across), min(hi / gap, 1.0 / n_across))
                       for hi in h])
    nodes = lower_wake[:, None] + across[:, :, None] * (upper - lower)
    blocks = {"body": body, "base": nodes[:len(ramp) + 1, ::-1].transpose(1, 0, 2), "wake": nodes[len(ramp):]}
    return {name: (b[..., 0], b[..., 1]) for name, b in blocks.items()}
