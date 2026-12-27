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

NEAR = 0.25
"""Two walls are one skin if closer than this fraction of the wall cell's size."""

EDGE = 0.03
"""A foot may lie this far beyond the edge of a piece of wall, in wall cells."""

ALIKE = 0.7
"""Least cosine between the normals of two descriptions of one skin."""

FADE = 40.0
"""The shift is gone at this many times its length from the wall (whole up to half of it)."""

INSIDE = 0.25
"""Turns of the walls round a point from which it is inside: 0 outside, 1 deep inside, but only 1/2 on a
piece of skin another body covers (the fuselage under a wing's root, whose own wall is open there)."""

LIFT = 0.3
"""Whether a cell is inside a body is asked at least this far off its own wall, in wall cells."""

CANDIDATES = 12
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


def nearest_on_quads(points: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest point ``(m, 3)`` of the bilinear faces ``quads (n, 4, 3)``,
    and its face. The face is found on its two triangles, the point on the
    face itself, the surface cells and donors see: on a twisted face the two
    differ by more than the first cell's height."""
    tree = cKDTree(quads.mean(axis=1))
    k = min(CANDIDATES, len(quads))
    out, which = np.empty(points.shape), np.empty(len(points), dtype=int)
    for part in np.array_split(np.arange(len(points)), len(points) // 50_000 + 1):
        near = tree.query(points[part], k, workers=-1)[1].reshape(len(part), k)
        p, row = points[part], np.arange(len(part))
        best, face = np.full(len(part), np.inf), np.zeros(len(part), dtype=int)
        for corners in ([0, 1, 2], [0, 2, 3]):
            t = quads[near][:, :, corners]
            d = np.linalg.norm(nearest_on_triangles(p[:, None], t[:, :, 0], t[:, :, 1], t[:, :, 2]) - p[:, None], axis=2)
            j = np.argmin(d, axis=1)
            face = np.where(d[row, j] < best, near[row, j], face)
            best = np.minimum(best, d[row, j])
        out[part], which[part] = nearest_on_bilinear(p, quads[face]), face
    return out, which


def nearest_on_bilinear(p: np.ndarray, quads: np.ndarray, iterations: int = 8) -> np.ndarray:
    """The nearest point ``(m, 3)`` to ``p`` on each face ``quads (m, 4, 3)``: Gauss-Newton in its coordinates."""
    a, b, c, d = np.moveaxis(quads, 1, 0)
    e, f, g = b - a, d - a, a - b + c - d                          # a + u e + v f + u v g
    dot = lambda x, y: np.sum(x * y, axis=1)  # noqa: E731
    u, v = np.full(len(p), 0.5), np.full(len(p), 0.5)
    at = lambda u, v: a + u[:, None] * e + v[:, None] * f + (u * v)[:, None] * g  # noqa: E731
    for _ in range(iterations):
        r, su, sv = p - at(u, v), e + v[:, None] * g, f + u[:, None] * g
        uu, vv, uv, ru, rv = dot(su, su), dot(sv, sv), dot(su, sv), dot(r, su), dot(r, sv)
        det = np.maximum(uu * vv - uv * uv, 1e-300)
        u = np.clip(u + (vv * ru - uv * rv) / det, 0.0, 1.0)
        v = np.clip(v + (uu * rv - uv * ru) / det, 0.0, 1.0)
    return at(u, v)


def nearest_on_triangles(p, a, b, c) -> np.ndarray:
    """The nearest point of each triangle ``a b c`` to ``p``, all ``(..., 3)``
    broadcast (Ericson, *Real-Time Collision Detection*, 2005, 5.1.5)."""
    dot = lambda u, v: np.sum(u * v, axis=-1)  # noqa: E731
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.maximum(dot(n, n), 1e-300)
    ap = p - a
    v, w = dot(np.cross(ap, ac), n) / nn, dot(np.cross(ab, ap), n) / nn
    inside = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
    out = a + v[..., None] * ab + w[..., None] * ac
    best = np.where(inside, 0.0, np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        edge = e - s
        t = np.clip(dot(p - s, edge) / np.maximum(dot(edge, edge), 1e-300), 0.0, 1.0)
        x = s + t[..., None] * edge
        d = dot(p - x, p - x)
        closer = ~inside & (d < best)
        best = np.where(closer, d, best)
        out = np.where(closer[..., None], x, out)
    return out


def clustered_winding(points: np.ndarray, triangles: np.ndarray, weight: np.ndarray, leaf: int = 16,
                      far: float = 3.0) -> np.ndarray:
    """``sum_t weight_t omega_t / 4 pi`` at each point, ``omega`` the solid
    angle of triangle ``t``, positive seen from behind. A cluster further than
    ``far`` times its radius counts as its dipole ``A . r / |r|^3``; a nearer
    one is halved, down to ``leaf`` triangles, which are summed exactly."""
    out = np.zeros(len(points))
    mid = triangles.mean(axis=1)
    area = 0.5 * np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    stack = [(np.arange(len(triangles)), np.arange(len(points)))]
    while stack:
        c, asked = stack.pop()
        if not len(asked) or not len(c):
            continue
        x = mid[c].mean(axis=0)
        radius = np.linalg.norm(triangles[c] - x, axis=2).max()
        r = x - points[asked]
        d = np.einsum("nd,nd->n", r, r)
        away = d > (far * radius) ** 2
        out[asked[away]] += r[away] @ (weight[c, None] * area[c]).sum(axis=0) / (d[away] * np.sqrt(d[away]))
        near = asked[~away]
        if len(c) > leaf:
            c = c[np.argsort(mid[c, np.argmax(np.ptp(mid[c], axis=0))], kind="stable")]
            stack += [(c[:len(c) // 2], near), (c[len(c) // 2:], near)]
            continue
        for part in np.array_split(near, len(near) * len(c) // 2_000_000 + 1):
            out[part] += solid_angles(points[part], triangles[c]) @ weight[c]
    return out / (4.0 * np.pi)


def solid_angles(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """``(n, m)``: van Oosterom and Strackee, IEEE Trans. Biomed. Eng. 30, 1983,

        tan(omega / 2) = a.(b x c) / (|a||b||c| + (a.b)|c| + (b.c)|a| + (c.a)|b|)."""
    a, b, c = (triangles[:, k] - points[:, None] for k in range(3))
    dot = lambda u, v: np.einsum("nmi,nmi->nm", u, v)  # noqa: E731
    la, lb, lc = np.sqrt(dot(a, a)), np.sqrt(dot(b, b)), np.sqrt(dot(c, c))
    return 2.0 * np.arctan2(dot(a, np.cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb)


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
