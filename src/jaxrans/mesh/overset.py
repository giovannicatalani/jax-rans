"""Overset (Chimera) grids: which cells are solved, which are interpolated.

Blocks joined by point-matched interfaces form a **component** (an airfoil's
O-grid, a background box); components overlap freely. Every cell of a block is

* **field**: solved, ``atlas.interior``;
* **fringe**: its state interpolated from field cells of another component,
  ``atlas.fringe`` (applied by ``numerics.boundary.fill_fringe``);
* **hole**: never read by a field cell (inside a body, or covered by a better grid).

A field cell must never read a hole, nor a ghost beyond an ``overset`` side.
The operators read, from a cell, two cells along each index direction (MUSCL)
and the ``3^d`` box round it (the node averages of the viscous gradients): the
cells whose stencil touches either are the fringe, two layers deep.

A fringe cell's donor is the hexahedron (2D: quadrilateral) of ``2^d`` cell
centres that contains its own centre ``p``, in another component, all field
cells. With the multilinear map of its corners ``x_k``,

    x(xi) = sum_k N_k(xi) x_k,    N_k(xi) = prod_a (xi_a if k_a else 1 - xi_a),

Newton gives ``x(xi) = p`` and the weights are ``w_k = N_k(xi)``: exact for a
linear field on any grid (``sum w_k x_k = p``), and in ``[0, 1]``, so density
and pressure stay positive. Interpolation is not conservative.

Everything is found once, in NumPy, on the canvas: the ghost cells across an
interface carry their partner's centre, so donors span block interfaces and
O-grid seams with no special case, and 2D and 3D are the same code.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from .atlas import Atlas, Fringe
from .block import Boundary
from .mesh import Mesh

INSIDE = 1e-9
"""Tolerance on ``0 <= xi <= 1``, in the donor's own coordinates."""

NEAREST = (8, 64)
"""Donors tried per point, nearest centres first, before every donor whose
bounding box holds the point (needed where cells are very thin)."""

PAIRS = 4_000_000
"""Point-donor pairs tested at once by the bounding-box search (bounds memory)."""


def is_overset(mesh: Mesh) -> bool:
    """True if any side of the mesh has the ``overset`` condition."""
    return any(seg.kind == "overset" for block in mesh for _, seg in block.sides.boundaries())


def components(mesh: Mesh) -> np.ndarray:
    """The component of every block: blocks linked by interfaces share one."""
    label = np.arange(len(mesh))
    for b, block in enumerate(mesh):
        sides = ("j_min", "j_max", "i_min", "i_max") + (("k_min", "k_max") if block.dim == 3 else ())
        for side in sides:
            for seg in block.sides.side(side):
                if not isinstance(seg, Boundary) and hasattr(seg, "block"):
                    a, c = label[b], label[seg.block]
                    label[label == max(a, c)] = min(a, c)
    return np.unique(label, return_inverse=True)[1]


def connect(atlas: Atlas, holes=()) -> Atlas:
    """``atlas`` with its fringe: ``interior`` limited to the field cells, the
    line chains cut at every other cell. ``holes``: one boolean array of the
    cell shape per block (none: no holes).

    Raises:
        ValueError: a fringe cell has no donor (an orphan), or a wall face
            lies on a cell that is not solved.
    """
    if atlas.g < 2:
        raise ValueError("overset grids need an atlas with 2 ghost layers")
    blocks = atlas.interior.ravel()
    hole = np.zeros(atlas.shape, dtype=bool)
    if len(holes):
        if len(holes) != len(atlas.mesh):
            raise ValueError(f"{len(holes)} hole masks for {len(atlas.mesh)} blocks")
        for window, mask in zip(atlas.windows, holes):
            hole[tuple(window)] = mask
    hole = hole.ravel()
    fringe = blocks & ~hole & _stencil_touches(_unusable(atlas, hole), atlas.shape)
    field = blocks & ~hole & ~fringe
    if np.any(~field[atlas.walls.cell]):
        raise ValueError(f"{int(np.sum(~field[atlas.walls.cell]))} wall faces lie on hole or fringe cells: "
                         f"overlapping walls are not supported")
    cells = np.flatnonzero(fringe)
    donors, weights = _donors(atlas, cells, field)
    orphans = donors[0] < 0
    if orphans.any():
        where = np.asarray(atlas.grid.centres).reshape(atlas.dim, -1)[:, cells[orphans]]
        shown = "; ".join("(" + ", ".join(f"{x:.4g}" for x in p) + ")" for p in where.T[:5])
        raise ValueError(f"{int(orphans.sum())} of {len(cells)} overset fringe cells have no donor (orphans), "
                         f"at {shown}{' ...' if orphans.sum() > 5 else ''}: the grids must overlap by about "
                         f"four cells of the coarser one")
    return replace(atlas, interior=field.reshape(atlas.shape), fringe=Fringe(cells, donors, weights),
                   lines=_cut(atlas.lines, field))


def _unusable(atlas: Atlas, hole: np.ndarray) -> np.ndarray:
    """Holes and the ghosts beyond overset sides, over the ghosted canvas."""
    flags = hole
    for stage in atlas.stages:
        parts = [flags] + [np.ones(len(source), dtype=bool) if kind == "overset" else flags[source]
                           for kind, source, _, _ in stage.conditions]
        flags = np.concatenate(parts)[stage.index]
    return flags


def _stencil_touches(flags: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Cells with a flagged cell in their stencil (module docstring). Rolls
    wrap round the canvas, but only through its outer ghost ring."""
    flags = flags.reshape(shape)
    dim = len(shape)
    offsets = {o for o in product((-1, 0, 1), repeat=dim)}
    offsets |= {tuple(s if a == axis else 0 for a in range(dim)) for axis in range(dim) for s in (-2, 2)}
    out = np.zeros(shape, dtype=bool)
    for offset in offsets:
        out |= np.roll(flags, offset, axis=tuple(range(dim)))
    return out.ravel()


def _cut(lines, field: np.ndarray):
    """The line chains without the cells that are not solved, nor the links to them."""
    solved = (lines.cells >= 0) & field[np.maximum(lines.cells, 0)]
    linked = solved & np.roll(solved, -1, axis=1)
    linked[:, -1] = False
    return replace(lines, cells=np.where(solved, lines.cells, -1), up_sign=np.where(linked, lines.up_sign, 0),
                   down_sign=np.where(linked, lines.down_sign, 0))


# --- Donors ---------------------------------------------------------------------------


def _donors(atlas: Atlas, cells: np.ndarray, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every canvas cell of ``cells``, the ``2^d`` donor cells and their
    weights, ``(2^d, n)`` each; -1 where there is none."""
    dim, shape = atlas.dim, atlas.shape
    n_canvas = field.size
    centres = np.asarray(atlas.grid.centres, dtype=np.float64).reshape(dim, -1).T
    # The block cell each canvas cell holds a copy of (-1: a condition's ghost).
    owner = np.where(atlas.interior.ravel(), np.arange(n_canvas), -1)
    for stage in atlas.stages:
        owner = np.concatenate([owner, np.full(sum(len(c[1]) for c in stage.conditions), -1)])[stage.index]
    component = np.full(n_canvas, -1)
    corners = []                                                  # of every quadrilateral of centres
    strides = np.array([int(np.prod(shape[a + 1:])) for a in range(dim)])
    offsets = np.array(list(product((0, 1), repeat=dim))) @ strides
    for label, window in zip(components(atlas.mesh), atlas.windows):
        index = np.meshgrid(*(np.arange(w.start - 1, w.stop) for w in window), indexing="ij")
        low = np.ravel_multi_index(tuple(index), shape).ravel()
        corners.append(low[:, None] + offsets)
        inside = np.meshgrid(*(np.arange(w.start, w.stop) for w in window), indexing="ij")
        component[np.ravel_multi_index(tuple(inside), shape).ravel()] = label
    corners = np.concatenate(corners)
    source = owner[corners]
    usable = np.all(source >= 0, axis=1) & np.all(field[np.maximum(source, 0)], axis=1)
    corners, source = corners[usable], source[usable]

    donors, weights = np.full((2 ** dim, len(cells)), -1), np.zeros((2 ** dim, len(cells)))
    for label in np.unique(component[cells]):
        mine = np.flatnonzero(component[cells] == label)
        other = np.flatnonzero(component[source[:, 0]] != label)
        if not other.size:
            continue
        found, w = locate(centres[cells[mine]], centres[corners[other]])
        hit = found >= 0
        donors[:, mine[hit]] = source[other[found[hit]]].T
        weights[:, mine[hit]] = w[hit].T
    return donors, weights


def locate(points: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every point ``(n, d)`` a hexahedron of ``boxes (m, 2^d, d)`` that
    contains it, and its weights ``(n, 2^d)``; -1 where none does. Corners in
    ``itertools.product((0, 1), repeat=d)`` order."""
    n, m = len(points), len(boxes)
    found, weights = np.full(n, -1), np.zeros((n, boxes.shape[1]))
    middle = boxes.mean(axis=1)
    tree = cKDTree(middle)

    def attempt(who: np.ndarray, which: np.ndarray) -> None:
        """Pairs (point, box), a point's best candidates first."""
        inside, w = multilinear_weights(points[who], boxes[which])
        who, which, w = who[inside], which[inside], w[inside]
        first, at = np.unique(who, return_index=True)
        found[first], weights[first] = which[at], w[at]

    for k in NEAREST:
        left = np.flatnonzero(found < 0)
        if left.size:
            k = min(k, m)
            near = np.asarray(tree.query(points[left], k=k)[1]).reshape(len(left), k)
            attempt(np.repeat(left, k), near.ravel())
    left = np.flatnonzero(found < 0)
    low, high = boxes.min(axis=1), boxes.max(axis=1)
    for chunk in np.array_split(left, max(1, -(-left.size * m // PAIRS))):
        if chunk.size:
            p = points[chunk][:, None]
            who, which = np.nonzero(np.all((p >= low) & (p <= high), axis=2))
            attempt(chunk[who], which)
    return found, weights


def multilinear_weights(p: np.ndarray, corners: np.ndarray, iterations: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Whether ``p (n, d)`` lies in each hexahedron ``corners (n, 2^d, d)``, and
    the weights ``N_k(xi)`` there, ``(n, 2^d)``: Newton on ``x(xi) = p`` from
    the centre."""
    dim = p.shape[1]
    bits = np.array(list(product((0, 1), repeat=dim)), dtype=float)              # (2^d, d)

    def factors(xi):
        return np.where(bits == 1.0, xi[:, None, :], 1.0 - xi[:, None, :])        # (n, 2^d, d)

    origin = corners[:, :1]
    x, target = corners - origin, p - origin[:, 0]                               # local: less round-off
    size = np.abs(x).max(axis=(1, 2)) + 1e-300
    xi = np.full(p.shape, 0.5)
    for _ in range(iterations):
        f = factors(xi)
        r = np.einsum("nk,nkd->nd", f.prod(axis=2), x) - target
        slopes = np.stack([np.prod(np.delete(f, a, axis=2), axis=2) * (2.0 * bits[:, a] - 1.0)
                           for a in range(dim)], axis=2)                         # dN_k / dxi_a
        jacobian = np.einsum("nka,nkd->nda", slopes, x)
        singular = np.abs(np.linalg.det(jacobian / size[:, None, None])) < 1e-14
        jacobian[singular] = np.eye(dim) * size[singular, None, None]
        xi = np.clip(xi - np.linalg.solve(jacobian, r[..., None])[..., 0], -1.0, 2.0)
    solved = np.linalg.norm(np.einsum("nk,nkd->nd", factors(xi).prod(axis=2), x) - target, axis=1) < 1e-10 * size
    inside = solved & np.all((xi >= -INSIDE) & (xi <= 1.0 + INSIDE), axis=1)
    return inside, factors(np.clip(xi, 0.0, 1.0)).prod(axis=2)
