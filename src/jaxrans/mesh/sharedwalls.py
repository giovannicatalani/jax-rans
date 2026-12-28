"""Walls described by several overset grids at once (3D): a wing, the fuselage
and the collar round their junction each carry their own piece of one skin.

Two discretizations of a curved wall differ by about ``h^2 / 8 R`` (``h`` the
wall cell, ``R`` the radius), often many times the first cell's height: seen
from one grid, the other's first cells may lie inside the body, or far too high
in the boundary layer (the *double wall*; Schwarz, Ph.D., TU Braunschweig,
2005). So a cell is not looked for in another grid at its own centre ``c`` but
at

    c + f(d) (y - x),

``x`` the foot of ``c`` on its own wall, ``y`` the point of the other grid's
wall nearest to ``x``, ``d = |c - x|``; ``f`` is 1 near the wall and 0 from
``FADE`` times ``|y - x|`` on.

Donors are interpolated between cell centres, and those see the wall not at
its faces but at the surface through the faces' centres, again ``h^2 / 8 R``
off: for donors ``y`` is taken on that one.

``y`` counts only if the other grid describes the same skin there: close to
``x`` for the wall cell's size, beneath it (not beyond the edge of the other
grid's piece), its normal alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.search import nearest_on_quads

NEAR = 0.25
"""Two walls are one skin if closer than this fraction of the wall cell's size."""

EDGE = 0.03
"""A foot may lie this far beyond the edge of a piece of wall, in wall cells."""

ALIKE = 0.7
"""Least cosine between the normals of two descriptions of one skin."""

FADE = 40.0
"""The shift is gone at this many times its length from the wall (whole up to half of it)."""

LIFT = 0.3
"""Whether a cell is inside a body is asked at least this far off its own wall, in wall cells."""

SAMPLES = 4
"""Points per direction of a wall face at which the pieces of wall over it are counted."""


@dataclass(frozen=True)
class SharedWalls:
    """Every wall face ``(n,)``: its component, corners ``(n, 4, 3)`` turning
    alike seen from the fluid, unit normal into the fluid and size (the square
    root of its area)."""

    component: np.ndarray
    corners: np.ndarray
    normal: np.ndarray
    size: np.ndarray

    @classmethod
    def of(cls, corners: np.ndarray, inside_cell: np.ndarray, component: np.ndarray) -> SharedWalls:
        """From the faces' corners and the centres ``(n, 3)`` of the cells on them."""
        away = inside_cell - corners.mean(axis=1)
        area = 0.5 * np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
        turned = np.sum(area * away, axis=1) < 0.0
        corners = np.where(turned[:, None, None], corners[:, ::-1], corners)
        area = np.where(turned[:, None], -area, area)
        size = np.linalg.norm(area, axis=1)
        return cls(component, corners, area / np.maximum(size, 1e-300)[:, None], np.sqrt(size))

    @property
    def labels(self) -> np.ndarray:
        return np.unique(self.component)

    def triangles(self) -> np.ndarray:
        """``(2 n, 3, 3)``, the first ``n`` and last ``n`` one per face."""
        return np.concatenate([self.corners[:, [0, 1, 2]], self.corners[:, [0, 2, 3]]])

    def nearest(self, points: np.ndarray, label: int) -> tuple[np.ndarray, np.ndarray]:
        """The nearest point ``(m, 3)`` of component ``label``'s walls, and its face."""
        faces = np.flatnonzero(self.component == label)
        y, which = nearest_on_quads(points, self.corners[faces])
        return y, faces[which]

    def on(self, points: np.ndarray, faces: np.ndarray, label: int) -> tuple[np.ndarray, np.ndarray]:
        """``points (m, 3)`` of the wall ``faces (m,)`` on component
        ``label``'s wall ``(m, 3)``, and whether that is the same skin."""
        reach = NEAR * self.size[faces]
        close = np.flatnonzero(self.clearance(points, label) < reach)
        y, same = points.copy(), np.zeros(len(points), dtype=bool)
        y[close], same[close] = self._on(points[close], faces[close], label)
        return y, same

    def clearance(self, points: np.ndarray, label: int | None = None) -> np.ndarray:
        """A lower bound of the distance ``(m,)`` to the walls (of component
        ``label``): to the balls round the faces, those of like size together."""
        quads = self.corners if label is None else self.corners[self.component == label]
        middle = quads.mean(axis=1)
        radius = np.linalg.norm(quads - middle[:, None], axis=2).max(axis=1)
        octave = np.floor(np.log2(np.maximum(radius, 1e-300)))
        out = np.full(len(points), np.inf)
        for o in np.unique(octave):
            mine = octave == o
            out = np.minimum(out, cKDTree(middle[mine]).query(points, workers=-1)[0] - radius[mine].max())
        return out

    def _on(self, points: np.ndarray, faces: np.ndarray, label: int) -> tuple[np.ndarray, np.ndarray]:
        if not len(points):
            return points, np.zeros(0, dtype=bool)
        y, other = self.nearest(points, label)
        gap, n = y - points, self.normal[other]
        along = np.linalg.norm(gap - np.sum(gap * n, axis=1)[:, None] * n, axis=1)
        same = (np.linalg.norm(gap, axis=1) < NEAR * self.size[faces]) & (along < EDGE * self.size[faces]) \
            & (np.sum(n * self.normal[faces], axis=1) > ALIKE)
        return y, same

    def weights(self, counted: np.ndarray | None = None) -> np.ndarray:
        """Per wall face the share of it to count so that the ``counted`` faces
        (default all) cover the skin once: the mean over its sample points of
        one over the number of components with a counted face there; 0 for
        faces not counted."""
        counted = np.ones(len(self.size), dtype=bool) if counted is None else counted
        kept = SharedWalls(self.component[counted], self.corners[counted], self.normal[counted], self.size[counted])
        u = (np.arange(SAMPLES) + 0.5) / SAMPLES
        u, v = (a.ravel() for a in np.meshgrid(u, u, indexing="ij"))
        N = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])                # (4, s)
        points = np.einsum("ks,nkd->nsd", N, kept.corners).reshape(-1, 3)
        face = np.repeat(np.arange(len(kept.size)), len(u))
        pieces = np.ones(len(points))
        for label in kept.labels:
            mine = np.flatnonzero(kept.component[face] != label)
            pieces[mine] += kept.on(points[mine], face[mine], label)[1]
        out = np.zeros(len(self.size))
        out[counted] = (1.0 / pieces).reshape(len(kept.size), -1).mean(axis=1)
        return out


class Views:
    """Where each cell of the canvas is looked for by each component."""

    def __init__(self, walls: SharedWalls, centres: np.ndarray, component: np.ndarray):
        self.walls, self.centres, self.component = walls, centres, component
        n = len(centres)
        self.foot, self.face = np.full((n, 3), np.nan), np.full(n, -1)
        for label in walls.labels:
            mine = np.flatnonzero(component == label)
            self.foot[mine], self.face[mine] = walls.nearest(centres[mine], label)
        self.height = np.linalg.norm(centres - self.foot, axis=1)                   # nan: no wall of its own

    def seen_by(self, label: int, cells: np.ndarray, surface: np.ndarray | None = None) -> np.ndarray:
        """The points ``(m, 3)`` at which component ``label`` is asked for
        ``cells``, on its wall faces or on another ``surface (n, 4, 3)`` that
        stands for them."""
        out = self.centres[cells].copy()
        if label not in self.walls.labels:
            return out
        near = np.flatnonzero((self.face[cells] >= 0) & (self.component[cells] != label))
        near = near[self.height[cells[near]] < 0.5 * FADE * self.walls.size[self.face[cells[near]]]]
        c = cells[near]
        y, same = self.walls.on(self.foot[c], self.face[c], label)
        if surface is not None and len(surface) and same.any():
            z, n = nearest_on_quads(self.foot[c[same]], surface)[0], self.walls.normal[self.face[c[same]]]
            gap = z - self.foot[c[same]]
            beside = np.linalg.norm(gap - np.sum(gap * n, axis=1)[:, None] * n, axis=1)
            over = beside < EDGE * self.walls.size[self.face[c[same]]]
            y[np.flatnonzero(same)[over]] = z[over]
        shift = y - self.foot[c]
        length = np.maximum(np.linalg.norm(shift, axis=1), 1e-300)
        f = np.where(same, np.clip(2.0 - 2.0 * self.height[c] / (FADE * length), 0.0, 1.0), 0.0)
        out[near] += f[:, None] * shift
        return out

    def lifted(self, cells: np.ndarray) -> np.ndarray:
        """The centres ``(m, 3)``, those nearest their own wall moved out to ``LIFT`` wall cells."""
        out = self.centres[cells].copy()
        low = np.flatnonzero((self.face[cells] >= 0)
                             & (self.height[cells] < LIFT * self.walls.size[self.face[cells]]))
        c = cells[low]
        out[low] = self.foot[c] + (LIFT * self.walls.size[self.face[c]])[:, None] * self.walls.normal[self.face[c]]
        return out
