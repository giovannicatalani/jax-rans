"""Overset (Chimera) grids: which cells are solved, which are interpolated.

Blocks joined by point-matched interfaces form a **component** (an airfoil's
O-grid, a background box); components overlap freely. Every cell of a block is

* **field**: solved, ``atlas.interior``;
* **fringe**: its state interpolated from field cells of another component,
  ``atlas.fringe`` (applied by ``numerics.boundary.fill_fringe``);
* **hole**: never read by a field cell (inside a body, or covered by a better grid).

**Hole cutting** (``connect`` without ``holes``) is implicit: where grids
overlap the thinnest cell is solved. A cell is *covered* when its centre lies
in a thinner cell of another component; cells inside a body are found by the
winding number of the body's wall. Neither may leave a fringe cell without
donors, so the solved region then grows: a fringe cell's donors are solved
if they can be, else the cell itself is, until every one is served.

A field cell must never read a hole, nor a ghost beyond an ``overset`` side.
The operators read, from a cell, two cells along each index direction (MUSCL)
and the ``3^d`` box round it (the node averages of the viscous gradients): the
unsolved cells in the stencil of a field cell are the fringe, two layers deep.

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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .atlas import Atlas, Fringe
from .block import Boundary
from .mesh import Mesh
from . import sharedwalls
from .sharedwalls import SharedWalls, Views, clustered_winding, solid_angles

INSIDE = 1e-9
"""Tolerance on ``0 <= xi <= 1``, in the donor's own coordinates."""

COARSER = 10.0
"""Donors at most this much thicker than the cell they serve, where it can be solved itself instead."""

COARSEST = 100.0
"""The same for a cell that cannot be solved, at a grid's edge: beyond this it is an orphan."""

BEYOND = 0.5
"""An orphan takes the values at the nearest point of a donor it lies outside of by up to this many cells:
in a solvable cell, but not between the centres of solvable ones."""

LIKE = 1.5
"""Cells of two grids are alike if their thicknesses are within this factor."""

BOXES = 50_000
"""Boxes searched at once by ``containing`` (bounds memory)."""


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


def connect(atlas: Atlas, holes=None) -> Atlas:
    """``atlas`` with its fringe: ``interior`` limited to the field cells, the
    line chains cut at every other cell. ``holes``: one boolean array of the
    cell shape per block, the only cells left out; default: cut automatically
    (module docstring).

    Raises:
        ValueError: a fringe cell has no donor (an orphan), or a wall face
            lies on a cell that is not solved.
    """
    if atlas.g < 2:
        raise ValueError("overset grids need an atlas with 2 ghost layers")
    blocks, component = atlas.interior.ravel(), _component_of_cells(atlas)
    views = _views(atlas, component) if holes is None else None
    if views is not None:
        hole = _inside_shared(atlas, views, component)
    elif holes is None:
        hole = _inside_bodies(atlas, component)
    else:
        if len(holes) != len(atlas.mesh):
            raise ValueError(f"{len(holes)} hole masks for {len(atlas.mesh)} blocks")
        hole = np.zeros(atlas.shape, dtype=bool)
        for window, mask in zip(atlas.windows, holes):
            hole[tuple(window)] = mask
        hole = hole.ravel()
    solvable = blocks & ~hole & ~_stencil_touches(_unusable(atlas, hole), atlas.shape)
    field = solvable.copy()
    if holes is None:
        covered, same = _covered(atlas, component, solvable, views)
        field &= ~covered
        kept = atlas.walls.cell[~same[atlas.walls.cell]]          # unless the same skin is solved by another grid
        field[kept] = solvable[kept]
    others = np.flatnonzero(blocks & ~hole & ~field)              # field cells are never interpolated
    rows, seen, all_donors, all_weights = _candidates(atlas, component, others, solvable, views)
    fringe, donors, weights, chosen = _serve(atlas.shape, field, solvable, others, (rows, all_donors, all_weights))
    if views is None and np.any(~field[atlas.walls.cell]):
        raise ValueError(f"{int(np.sum(~field[atlas.walls.cell]))} wall faces lie on hole or fringe cells: "
                         f"overlapping walls are not supported")
    orphans, beside = donors[0] < 0, 0
    if orphans.any():
        lost = np.searchsorted(others, fringe[orphans])
        more = _candidates(atlas, component, others[lost], solvable, views, BEYOND)
        rows, seen, donors, weights = (np.concatenate(v) for v in zip(
            (rows, seen, all_donors, all_weights), (lost[more[0]], *more[1:])))
        order = np.argsort(rows, kind="stable")
        rows, seen, donors, weights = rows[order], seen[order], donors[order], weights[order]
        fringe, donors, weights, chosen = _serve(atlas.shape, field, solvable, others, (rows, donors, weights))
        orphans = donors[0] < 0
        beside = int(np.isin(fringe[~orphans], others[lost]).sum())
    if orphans.any():
        where = np.asarray(atlas.grid.centres).reshape(atlas.dim, -1)[:, fringe[orphans]]
        shown = "; ".join("(" + ", ".join(f"{x:.4g}" for x in p) + ")" for p in where.T[:5])
        raise ValueError(f"{int(orphans.sum())} of {len(fringe)} overset fringe cells have no donor (orphans), "
                         f"at {shown}{' ...' if orphans.sum() > 5 else ''}: the grids must overlap by about "
                         f"four cells of the coarser one")
    _, normal, reverse = _images(atlas, views is not None)
    mirror, reverse = normal[:, seen[chosen].T], reverse[seen[chosen].T]
    walls = atlas.walls if views is None else replace(
        atlas.walls, weight=views.walls.weights(field[atlas.walls.cell]))
    return replace(atlas, interior=field.reshape(atlas.shape), walls=walls,
                   fringe=Fringe(fringe, donors, weights, mirror if mirror.any() else None,
                                 reverse if reverse.any() else None, beside),
                   lines=_cut(atlas.lines, field))


def status(atlas: Atlas) -> np.ndarray:
    """Per canvas cell, as the ``iblank`` of overset codes: 1 solved, -1
    interpolated, 0 hole (or no block cell)."""
    out = atlas.interior.astype(int).ravel()
    if atlas.fringe is not None:
        out[atlas.fringe.cells] = -1
    return out.reshape(atlas.shape)


def describe(atlas: Atlas) -> str:
    """One line: cells solved, interpolated and cut, and how unequal donor and
    receiver cells are (volume ratio, larger over smaller)."""
    total, fringe = sum(int(np.prod(b.shape)) for b in atlas.mesh), atlas.fringe
    volume = np.asarray(atlas.grid.volume).ravel()
    ratio = np.sum(fringe.weights * volume[fringe.donors], axis=0) / volume[fringe.cells]
    ratio = np.maximum(ratio, 1.0 / ratio) if ratio.size else np.ones(1)
    return (f"overset: {components(atlas.mesh).max() + 1} grids, {atlas.cells} cells solved, {fringe.cells.size} "
            f"interpolated, {total - atlas.cells - fringe.cells.size} cut; donor to receiver volume ratio "
            f"{np.median(ratio):.2g} (median), {ratio.max():.2g} (largest)"
            + (f"; {fringe.beside} beside their donor" if fringe.beside else ""))


def _component_of_cells(atlas: Atlas) -> np.ndarray:
    out = np.full(atlas.shape, -1)
    for label, window in zip(components(atlas.mesh), atlas.windows):
        out[tuple(window)] = label
    return out.ravel()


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


# --- Hole cutting ---------------------------------------------------------------------


def _inside_bodies(atlas: Atlas, component: np.ndarray) -> np.ndarray:
    """Cells whose centre lies inside the walls of another component."""
    inside = np.zeros(component.size, dtype=bool)
    faces = atlas.walls.faces
    if not faces.block.size:
        return inside
    centres = np.asarray(atlas.grid.centres).reshape(atlas.dim, -1).T
    owner = components(atlas.mesh)[faces.block]
    simplices = np.stack([faces.a, faces.b], axis=1) if atlas.dim == 2 else _wall_triangles(atlas)
    owner = np.tile(owner, len(simplices) // len(owner))
    for label in np.unique(owner):
        mine = simplices[owner == label]
        if atlas.dim == 3:
            mine = _reflected(atlas, label, mine)
        low, high = mine.min(axis=(0, 1)), mine.max(axis=(0, 1))
        cells = np.flatnonzero((component >= 0) & (component != label)
                               & np.all((centres >= low) & (centres <= high), axis=1))
        for chunk in np.array_split(cells, len(cells) * len(mine) // 4_000_000 + 1):
            inside[chunk] |= winding_number(centres[chunk], mine) > 0.5
    return inside


def _shared_walls(atlas: Atlas) -> SharedWalls:
    faces = atlas.walls.faces
    return SharedWalls.of(faces.corners, np.asarray(atlas.grid.centres).reshape(3, -1)[:, atlas.walls.cell].T,
                          components(atlas.mesh)[faces.block])


def _views(atlas: Atlas, component: np.ndarray) -> Views | None:
    """For 3D walls described by more than one component; None otherwise."""
    if atlas.dim != 3 or len(np.unique(components(atlas.mesh)[atlas.walls.faces.block])) < 2:
        return None
    return Views(_shared_walls(atlas), np.asarray(atlas.grid.centres, dtype=np.float64).reshape(3, -1).T, component)


def _inside_shared(atlas: Atlas, views: Views, component: np.ndarray) -> np.ndarray:
    """Cells inside the body the walls of all components make together, each
    face weighted by how many describe it. A cell near its own wall is asked
    a little off it: the skins differ by more than the first cells' height."""
    walls = views.walls
    triangles, weight = walls.triangles(), np.tile(walls.weights(), 2)
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    cells = np.flatnonzero(component >= 0)
    points = views.lifted(cells)
    within = np.all((points >= low) & (points <= high), axis=1)
    cells = cells[within]
    points, back = np.unique(points[within], axis=0, return_inverse=True)     # a line's lifted cells are one point
    back = back.ravel()
    # Neighbours nearer each other than one of them is to a wall are on the same side of it: one test, of the
    # point furthest from the walls, for all that are linked so.
    clearance, position = walls.clearance(points), np.full(component.size, -1)
    position[cells] = back
    position = position.reshape(atlas.shape)
    links = []
    for window in atlas.windows:
        block = position[tuple(window)]
        for axis in range(atlas.dim):
            one, two = (np.take(block, np.arange(k, block.shape[axis] - 1 + k), axis).ravel() for k in (0, 1))
            links.append(np.stack([one, two])[:, (one >= 0) & (two >= 0)])
    one, two = np.concatenate(links, axis=1)
    safe = np.linalg.norm(points[one] - points[two], axis=1) < np.maximum(clearance[one], clearance[two])
    count, region = connected_components(
        coo_matrix((np.ones(safe.sum()), (one[safe], two[safe])), shape=(len(points),) * 2), directed=False)
    tested = np.zeros(count, dtype=int)
    order = np.argsort(clearance)
    tested[region[order]] = order                                                      # the last, furthest one stays
    points = points[tested]
    inside = np.zeros(component.size, dtype=bool)
    turns = clustered_winding(points, triangles, weight)
    for x, n in _symmetry_planes(atlas, walls.labels):       # the body's image seen from a point: it from the image
        turns += clustered_winding(points - 2.0 * ((points - x) @ n)[:, None] * n, triangles, weight)
    inside[cells] = turns[region[back]] > sharedwalls.INSIDE
    return inside


def _wall_triangles(atlas: Atlas) -> np.ndarray:
    """Every 3D wall face as two triangles ``(2 n, 3, 3)``, all turning the
    same way seen from the fluid."""
    return _shared_walls(atlas).triangles()


def _symmetry_planes(atlas: Atlas, labels) -> list[tuple[np.ndarray, np.ndarray]]:
    """A point and the unit normal of every symmetry plane of the components ``labels``."""
    planes = []
    for block, owner in zip(atlas.mesh, components(atlas.mesh)):
        for side, seg in block.sides.boundaries():
            if owner in labels and seg.kind == "symmetry":
                axis = "ijk".index(side[0])
                p = np.take(np.asarray(block.nodes), 0 if side.endswith("min") else -1, axis=1 + axis).reshape(3, -1).T
                n = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][2]
                size = np.abs(p - p.mean(axis=0)).max()
                if not any(abs(abs(n @ m) - 1.0) < 1e-6 and abs((p[0] - x) @ m) < 1e-6 * size for x, m in planes):
                    planes.append((p.mean(axis=0), n))
    return planes


def _reflected(atlas: Atlas, label: int, triangles: np.ndarray) -> np.ndarray:
    """``triangles`` of component ``label`` with their images in its symmetry
    planes: half a body is open at the plane, where its winding number is
    neither 0 nor 1."""
    for x, n in _symmetry_planes(atlas, [label]):
        image = triangles - 2.0 * ((triangles - x) @ n)[..., None] * n
        triangles = np.concatenate([triangles, image[:, ::-1]])
    return triangles


def winding_number(points: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """How often a surface turns round each point ``(n, d)``: 1 inside a
    closed one, 0 outside, a fraction if it is open (Jacobson et al., ACM
    Trans. Graph. 32(4), 2013). ``simplices (m, d, d)``: segments ``a -> b``,
    the angles they subtend over ``2 pi``; or triangles, the solid angles over
    ``4 pi``."""
    if simplices.shape[1] == 2:
        p, q = (simplices[:, k] - points[:, None] for k in range(2))
        angle = np.arctan2(p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0], np.sum(p * q, axis=2))
        return np.abs(angle.sum(axis=1)) / (2.0 * np.pi)
    return np.abs(solid_angles(points, simplices).sum(axis=1)) / (4.0 * np.pi)


def _extents(atlas: Atlas) -> tuple[np.ndarray, np.ndarray]:
    """Per canvas cell its thickness, volume over largest face, and that face's
    area. Thickness, not volume, says how fine a cell is: a boundary layer's
    cells are thin but long, and a background of smaller volume would take
    over deep inside the layer."""
    largest = np.zeros(atlas.shape)
    for block, window in zip(atlas.mesh, atlas.windows):
        out = np.zeros(block.shape)
        for axis, f in enumerate(block.faces):
            area = np.moveaxis(np.linalg.norm(np.asarray(f), axis=0), axis, 0)
            out = np.maximum(out, np.moveaxis(np.maximum(area[1:], area[:-1]), 0, axis))
        largest[tuple(window)] = out
    volume = np.asarray(atlas.grid.volume)
    thickness = np.divide(volume, largest, out=np.full(atlas.shape, np.inf), where=largest > 0)
    return thickness.ravel(), largest.ravel()


def _covered(atlas: Atlas, component: np.ndarray, solvable: np.ndarray, views: Views | None):
    """Cells whose centre lies in a thinner, solvable cell of another
    component, and those of them covered by a like one. Where two grids
    describe one skin their cells are equally thin (within ``LIKE``) and the
    smaller largest face decides: it hardly changes along a line off the
    wall, so whole lines are kept or cut. The cells themselves are searched, not the hexahedra of
    centres: they reach the wall, so no cell between a wall and the first
    centres off it is missed."""
    dim, shape = atlas.dim, atlas.shape
    size, area = _extents(atlas)
    walled = np.zeros(component.max() + 1, dtype=bool)
    walled[component[atlas.walls.cell]] = True
    centres = np.asarray(atlas.grid.centres).reshape(dim, -1).T
    boxes, holder = [], []
    for block, window in zip(atlas.mesh, atlas.windows):
        nodes = np.asarray(block.nodes, dtype=np.float64)
        boxes.append(np.stack([nodes[(slice(None),) + tuple(slice(o, n + o) for o, n in zip(offset, block.shape))]
                               .reshape(dim, -1).T for offset in product((0, 1), repeat=dim)], axis=1))
        index = np.meshgrid(*(np.arange(w.start, w.stop) for w in window), indexing="ij")
        holder.append(np.ravel_multi_index(tuple(index), shape).ravel())
    boxes, holder = np.concatenate(boxes), np.concatenate(holder)
    covered, same = np.zeros(component.size, dtype=bool), np.zeros(component.size, dtype=bool)
    for label in np.unique(component[solvable]):
        # Points of every other component (each where this one is asked for it) in this one's cells.
        mine = np.flatnonzero(solvable & (component != label))
        points = centres[mine] if views is None else views.seen_by(label, mine)
        other = np.flatnonzero(solvable[holder] & (component[holder] == label))
        who, which, _ = containing(points, boxes[other])
        a, b = mine[who], holder[other[which]]
        alike = np.maximum(size[a], size[b]) < LIKE * np.minimum(size[a], size[b])
        like = (views is not None) & walled[component[a]] & walled[label] & alike
        # Between a body's grid and one without walls a like thickness is the body's: decided by small
        # differences, the grids would change over right behind a trailing edge.
        favour = LIKE ** (float(walled[label]) - walled[component[a]])
        better = np.where(like, area[b] < area[a], size[b] < favour * size[a])
        covered[a[better]] = True
        same[a[better & like]] = True
    return covered, same


# --- Donors ---------------------------------------------------------------------------


def _images(atlas: Atlas, walls: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The block cell each canvas cell shows (-1: none, a condition's ghost),
    and the unit normal ``(d, n)`` of the symmetry plane it shows it in (zero:
    a plain copy). With ``walls`` also the cells seen through a no-slip wall,
    and whether they are (velocity and scalars negated)."""
    owner = np.where(_component_of_cells(atlas) >= 0, np.arange(int(np.prod(atlas.shape))), -1)
    normal, reverse = np.zeros((atlas.dim, owner.size)), np.zeros(owner.size, dtype=bool)
    for stage in atlas.stages:
        owners, normals, reverses = [owner], [normal], [reverse]
        for kind, source, n, _ in stage.conditions:                              # never twice through the same
            if kind == "symmetry":
                shown = ~normal[:, source].any(axis=0)
                normals.append(np.asarray(n)), reverses.append(reverse[source])
            else:
                shown = (kind == "no_slip_wall") & walls & ~reverse[source]
                normals.append(normal[:, source]), reverses.append(np.ones(len(source), dtype=bool))
            owners.append(np.where(shown, owner[source], -1))
        owner, reverse = np.concatenate(owners)[stage.index], np.concatenate(reverses)[stage.index]
        normal = np.concatenate(normals, axis=1)[:, stage.index]
    return owner, normal, reverse


def _candidates(atlas: Atlas, component: np.ndarray, cells: np.ndarray, solvable: np.ndarray,
                views: Views | None = None, beyond: float = 0.0):
    """Every possible interpolation of ``cells``: ``(position in cells (m,),
    corners (m, 2^d), donor cells (m, 2^d), weights (m, 2^d))``, by cell and
    then smallest donors first. The corners are canvas cells, the donors the
    block cells they show, all solvable. ``beyond``: ``containing``; then the
    nearest donor comes first."""
    dim, shape = atlas.dim, atlas.shape
    centres = np.asarray(atlas.grid.centres, dtype=np.float64).reshape(dim, -1).T
    volume = np.asarray(atlas.grid.volume).ravel()
    owner, _, reverse = _images(atlas, views is not None)
    strides = np.array([int(np.prod(shape[a + 1:])) for a in range(dim)])
    offsets = np.array(list(product((0, 1), repeat=dim))) @ strides
    corners = []                                                  # of every hexahedron of centres
    for window in atlas.windows:
        index = np.meshgrid(*(np.arange(w.start - 1, w.stop) for w in window), indexing="ij")
        corners.append(np.ravel_multi_index(tuple(index), shape).ravel()[:, None] + offsets)
    corners = np.concatenate(corners)
    source = owner[corners]
    usable = np.all(source >= 0, axis=1) & np.all(solvable[np.maximum(source, 0)], axis=1)
    corners, source = corners[usable], source[usable]

    rows, seen, donors, weights, off = [], [], [], [], []
    for label in np.unique(component[source[:, 0]]):
        mine = np.flatnonzero(component[cells] != label)
        other = np.flatnonzero(component[source[:, 0]] == label)
        points = centres[cells[mine]] if views is None else \
            views.seen_by(label, cells[mine], _wall_between(centres, corners[other], reverse))
        who, which, w = containing(points, centres[corners[other]], beyond)
        at = np.einsum("nk,nkd->nd", w, centres[corners[other[which]]])
        off.append(np.linalg.norm(at - points[who], axis=1) if beyond else np.zeros(len(who)))
        rows.append(mine[who]), seen.append(corners[other[which]])
        donors.append(source[other[which]]), weights.append(w)
    if not rows:
        none = np.zeros((0, 2 ** dim), int)
        return np.zeros(0, int), none, none, np.zeros((0, 2 ** dim))
    rows, seen, donors, weights = (np.concatenate(v) for v in (rows, seen, donors, weights))
    off = np.concatenate(off)
    # A far coarser cell can hold a point next to a wall, the body between its corners: such cells are
    # solved themselves; those that cannot be (at a grid's edge) take the best there is up to COARSEST.
    thickness = _extents(atlas)[0]
    coarser = np.sum(weights * thickness[donors], axis=1) / thickness[cells[rows]]
    best = np.full(len(cells), np.inf)
    np.minimum.at(best, rows, coarser)
    allowed = np.where(solvable[cells], COARSER, np.clip(LIKE * best, COARSER, COARSEST))
    good = coarser <= allowed[rows]
    rows, seen, donors, weights = rows[good], seen[good], donors[good], weights[good]
    order = np.lexsort((volume[donors].sum(axis=1), off[good], rows))
    return rows[order], seen[order], donors[order], weights[order]


def _wall_between(centres: np.ndarray, corners: np.ndarray, reverse: np.ndarray) -> np.ndarray:
    """The wall ``(n, 4, 3)`` inside the hexahedra of centres ``corners (m,
    8)`` that have a cell on one side and its image (``reverse``) on the
    other: halfway between them, where the interpolated velocity vanishes."""
    behind, out = reverse[corners].reshape(-1, 2, 2, 2), []
    corners = corners.reshape(-1, 2, 2, 2)
    for axis in (1, 2, 3):
        one, two = (np.take(behind, k, axis).reshape(-1, 4) for k in (0, 1))
        across = (one.all(axis=1) & ~two.any(axis=1)) | (two.all(axis=1) & ~one.any(axis=1))
        ends = [centres[np.take(corners[across], k, axis).reshape(-1, 4)[:, [0, 1, 3, 2]]] for k in (0, 1)]
        out.append(0.5 * (ends[0] + ends[1]))
    return np.concatenate(out)


def _serve(shape, field: np.ndarray, solvable: np.ndarray, others: np.ndarray, candidates):
    """Grow ``field`` (in place) until every fringe cell it reads has donors
    in it: ``(fringe cells (n,), donors (2^d, n), weights (2^d, n), chosen
    candidate (n,))``, donor -1 for the orphans, which no growth can serve."""
    rows, donors, weights = candidates
    while True:
        read = _stencil_touches(field, shape)[others] & ~field[others]        # the fringe, in `others`
        ready = field[donors].all(axis=1)
        served = np.zeros(len(others), dtype=bool)
        served[rows[ready]] = True
        possible = np.zeros(len(others), dtype=bool)
        possible[rows] = True
        missing = read & ~served
        by_donors = missing[rows] & np.concatenate([[True], rows[1:] != rows[:-1]])[:len(rows)]
        by_itself = missing & ~possible & solvable[others]
        if not by_donors.any() and not by_itself.any():
            break
        field[donors[by_donors]] = True
        field[others[by_itself]] = True
    fringe = np.flatnonzero(read)
    best, first = np.unique(rows[ready], return_index=True)
    pick = np.full(len(others), -1)
    pick[best] = np.flatnonzero(ready)[first]
    pick = pick[fringe]
    donors, weights = np.append(donors, np.full((1, donors.shape[1]), -1), axis=0), \
        np.append(weights, np.zeros((1, weights.shape[1])), axis=0)
    return others[fringe], donors[pick].T, weights[pick].T, pick


def containing(points: np.ndarray, boxes: np.ndarray, beyond: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair of a point of ``points (n, d)`` and a hexahedron of ``boxes
    (m, 2^d, d)`` that contains it: ``(point, box, weights (pairs, 2^d))``.
    Corners in ``itertools.product((0, 1), repeat=d)`` order. Exhaustive: the
    points in the ball round each box are all tried. With ``beyond`` also the
    points up to that many cells outside, with the weights of the nearest point."""
    corners = boxes.shape[1]
    out = [(np.zeros(0, int), np.zeros(0, int), np.zeros((0, corners)))]
    if len(points) and len(boxes):
        # Only where the two sets meet: grids overlap over a small part of each.
        low, high = boxes.min(axis=1), boxes.max(axis=1)
        slack = (1e-6 + beyond) * (high - low)
        low, high = low - slack, high + slack
        kept = np.flatnonzero(np.all((high >= points.min(axis=0)) & (low <= points.max(axis=0)), axis=1))
        near = np.flatnonzero(np.all((points >= low[kept].min(axis=0, initial=np.inf))
                                     & (points <= high[kept].max(axis=0, initial=-np.inf)), axis=1))
        if kept.size and near.size:
            tree = cKDTree(points[near])
            for part in np.array_split(kept, len(kept) // BOXES + 1):
                middle = boxes[part].mean(axis=1)
                radius = np.linalg.norm(boxes[part] - middle[:, None], axis=2).max(axis=1) * (1.0 + 1e-6 + 2.0 * beyond)
                found = tree.query_ball_point(middle, radius)
                which = np.repeat(part, [len(v) for v in found])
                if not which.size:
                    continue
                who = near[np.concatenate([np.asarray(v, dtype=int) for v in found])]
                keep = np.all((points[who] >= low[which]) & (points[who] <= high[which]), axis=1)
                who, which = who[keep], which[keep]
                inside, w = multilinear_weights(points[who], boxes[which], beyond=beyond)
                out.append((who[inside], which[inside], w[inside]))
    return tuple(np.concatenate(v) for v in zip(*out))


def multilinear_weights(p: np.ndarray, corners: np.ndarray, iterations: int = 20,
                        beyond: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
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
    xi, left = np.full(p.shape, 0.5), np.arange(len(p))                          # left: not converged yet
    for _ in range(iterations):
        y, h = x[left], size[left, None, None]
        f = factors(xi[left])
        r = np.einsum("nk,nkd->nd", f.prod(axis=2), y) - target[left]
        slopes = np.stack([np.prod(np.delete(f, a, axis=2), axis=2) * (2.0 * bits[:, a] - 1.0)
                           for a in range(dim)], axis=2)                         # dN_k / dxi_a
        jacobian = np.einsum("nka,nkd->nda", slopes, y)
        singular = np.abs(np.linalg.det(jacobian / h)) < 1e-14
        jacobian[singular] = np.eye(dim) * h[singular]
        new = np.clip(xi[left] - np.linalg.solve(jacobian, r[..., None])[..., 0], -1.0, 2.0)
        moved = np.abs(new - xi[left]).max(axis=1) > 1e-12
        xi[left] = new
        left = left[moved]
        if not left.size:
            break
    solved = np.linalg.norm(np.einsum("nk,nkd->nd", factors(xi).prod(axis=2), x) - target, axis=1) < 1e-10 * size
    inside = solved & np.all((xi >= -INSIDE - beyond) & (xi <= 1.0 + INSIDE + beyond), axis=1)
    return inside, factors(np.clip(xi, 0.0, 1.0)).prod(axis=2)
