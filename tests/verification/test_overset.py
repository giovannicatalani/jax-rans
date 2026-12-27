"""Overset grids (mesh/overset.py): interpolation, and hole cutting.

Two components: a coarse Cartesian **box** with a hole, and a finer **patch**
rotated by 30 degrees over it, or an annulus whose seam the donors must cross.
Both sides interpolate from each other, as round a body.

* What a field cell reads: with every other cell and every ghost beyond an
  overset side set to NaN, the residual of the field cells is still finite.
* Interpolation is exact for linear fields; a uniform flow stays at round-off.
* The Jacobian-vector product carries the coupling between the grids.
* Second order across the overlap, by manufactured solutions.
* Holes cut automatically round a body, and a case run from files with them.
"""

from __future__ import annotations

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.config import FlowConditions, ImplicitConfig, NumericsConfig
from jaxrans.core.state import primitive_to_conservative, split
from jaxrans.mesh.atlas import build_atlas
from jaxrans.mesh.block import Grid, Interface, rectangle_sides
from jaxrans.mesh.block3d import InterfaceRect, box_sides
from jaxrans.mesh.mesh import as_mesh, assign_conditions
from jaxrans.mesh.overset import containing, multilinear_weights, status, winding_number
from jaxrans.numerics import boundary as bc
from jaxrans.numerics.residual import make_residual, primitive_from_conservative
from jaxrans.solvers import implicit
from jaxrans.solvers.driver import run_to_steady

from .test_mms import FLOW, GAMMA, manufactured, source

CENTRE, ANGLE = np.array([0.5, 0.0]), np.radians(30.0)
KINDS = {"farfield": "far_field", "overset": "overset", "wall": "slip_wall"}


def kinds(*names):
    return {name: KINDS[name] for name in names}


def rotated(x, y):
    """Patch coordinates to physical ones."""
    c, s = np.cos(ANGLE), np.sin(ANGLE)
    return CENTRE[0] + c * x - s * y, CENTRE[1] + s * x + c * y


def patch_coordinates(centres):
    c, s = np.cos(ANGLE), np.sin(ANGLE)
    x, y = np.asarray(centres[0]) - CENTRE[0], np.asarray(centres[1]) - CENTRE[1]
    return c * x + s * y, -s * x + c * y


def one_patch(n: int, name: str):
    return rectangle_sides(n, n, j_min=name, j_max=name, i_min=name, i_max=name)


def square(n: int, half: float):
    a = np.linspace(-half, half, n + 1)
    return np.meshgrid(a, a, indexing="ij")


def box(n: int, half: float = 4.0) -> Grid:
    x, y = square(n, half)
    return Grid.from_nodes(x + CENTRE[0], y + CENTRE[1], one_patch(n, "farfield"))


def patch_over_box(n: int):
    """``(mesh, holes)``: ``n^2`` cells over ``[-4, 4]^2``, ``(n/2)^2`` over a
    patch of half width 1.2, and the hole ``|x|, |y| < 0.4`` of its axes."""
    background = box(n)
    patch = Grid.from_nodes(*rotated(*square(n // 2, 1.2)), one_patch(n // 2, "overset"))
    a, b = patch_coordinates(background.centres)
    holes = ((np.abs(a) < 0.4) & (np.abs(b) < 0.4), np.zeros(patch.shape, dtype=bool))
    return assign_conditions(as_mesh((background, patch)), kinds("farfield", "overset")), holes


def annulus_over_box(n: int = 48, ni: int = 40, nj: int = 16):
    """An O-grid round a wall of radius 0.5 whose seam lies at angle 0."""
    angle, r = np.meshgrid(-2.0 * np.pi * np.arange(ni + 1) / ni, np.linspace(0.5, 1.8, nj + 1), indexing="ij")
    x, y = r * np.cos(angle), r * np.sin(angle)
    x[-1], y[-1] = x[0], y[0]
    sides = rectangle_sides(ni, nj, j_min="wall", j_max="overset", i_min=[Interface(0, nj, 0, "i_max", 0, False)],
                            i_max=[Interface(0, nj, 0, "i_min", 0, False)])
    ring = Grid.from_nodes(x + CENTRE[0], y + CENTRE[1], sides)
    background = box(n)
    r = np.hypot(*(np.asarray(background.centres) - CENTRE[:, None, None]))
    mesh = assign_conditions(as_mesh((ring, background)), kinds("farfield", "overset", "wall"))
    return mesh, (np.zeros(ring.shape, dtype=bool), r < 0.8)


@pytest.fixture(scope="module")
def patch_atlas():
    mesh, holes = patch_over_box(48)
    return build_atlas(mesh, 2, holes)


@pytest.fixture(scope="module")
def ring_atlas():
    mesh, holes = annulus_over_box()
    return build_atlas(mesh, 2, holes)


@pytest.fixture(scope="module")
def cut_atlas():
    """The annulus over the box, its holes cut by the library."""
    return build_atlas(annulus_over_box()[0], 2)


def linear_field(atlas):
    """Primitives linear in ``x, y`` at every canvas centre."""
    x = np.asarray(atlas.grid.centres).reshape(atlas.dim, -1)
    x = np.where(np.abs(x) > 100.0, 0.0, x)                      # gaps
    slopes = np.random.default_rng(0).uniform(-0.05, 0.05, (atlas.dim + 2, atlas.dim))
    return jnp.asarray((slopes @ x + 1.0).reshape(-1, *atlas.shape))


@pytest.mark.parametrize("name", ["patch_atlas", "ring_atlas", "cut_atlas"])
def test_donors_are_field_cells_of_the_other_component(name, request) -> None:
    atlas = request.getfixturevalue(name)
    fringe, field = atlas.fringe, atlas.interior.ravel()
    block = np.full(atlas.shape, -1)
    for b, window in enumerate(atlas.windows):
        block[tuple(window)] = b
    block = block.ravel()
    assert set(block[fringe.cells]) == {0, 1}                    # both ways
    assert field[fringe.donors].all() and not field[fringe.cells].any()
    assert (block[fringe.donors] != block[fringe.cells]).all()
    assert fringe.weights.min() >= 0.0 and np.allclose(fringe.weights.sum(axis=0), 1.0, atol=1e-14)


def test_donors_cross_the_seam_of_an_o_grid(ring_atlas) -> None:
    i = np.unravel_index(ring_atlas.fringe.donors, ring_atlas.shape)[0] - ring_atlas.windows[0][0].start
    in_box = np.zeros(ring_atlas.shape, dtype=bool)
    in_box[tuple(ring_atlas.windows[1])] = True
    receivers = in_box.ravel()[ring_atlas.fringe.cells]
    assert np.any(np.ptp(i[:, receivers], axis=0) > 30)          # both ends of i


@pytest.mark.parametrize("name", ["patch_atlas", "ring_atlas", "cut_atlas"])
def test_linear_fields_are_interpolated_exactly(name, request) -> None:
    atlas = request.getfixturevalue(name)
    q = linear_field(atlas)
    spoiled = jnp.where(atlas.interior, q, jnp.nan)
    cells = atlas.fringe.cells
    got = bc.fill_fringe(spoiled, atlas).reshape(q.shape[0], -1)[:, cells]
    assert np.abs(got - q.reshape(q.shape[0], -1)[:, cells]).max() < 1e-13


@pytest.mark.parametrize("name", ["patch_atlas", "ring_atlas", "cut_atlas"])
def test_field_cells_read_no_hole_and_no_overset_ghost(name, request, monkeypatch) -> None:
    """Every state the solver must not use is NaN; so are the overset ghosts."""
    monkeypatch.setitem(bc.CONDITIONS, "overset", lambda q, face, conditions: jnp.full_like(q, jnp.nan))
    atlas = request.getfixturevalue(name)
    operator = make_residual(atlas, FLOW, NumericsConfig())
    U = operator.initial_state() * (1.0 + 0.01 * jnp.sin(jnp.asarray(atlas.grid.centres[0])))
    U = jnp.where(atlas.interior, U, jnp.nan)
    assert np.isfinite(np.asarray(operator.residual(U))[:, atlas.interior]).all()
    assert np.isfinite(np.asarray(operator.time_step(U))[atlas.interior]).all()


@pytest.mark.parametrize("viscous", [False, True])
def test_freestream_is_preserved(patch_atlas, viscous) -> None:
    flow = FLOW if viscous else FlowConditions(mach=0.5, alpha_deg=1.0)
    operator = make_residual(patch_atlas, flow, NumericsConfig())
    U = jnp.where(patch_atlas.interior, operator.initial_state(), jnp.nan)
    R = np.asarray(operator.residual(U))[:, patch_atlas.interior]
    assert np.abs(R).max() < 1e-13


def test_jacobian_products_carry_the_coupling(patch_atlas) -> None:
    """Against central differences, with the patch alone perturbed: the box's
    residual responds, through its fringe only."""
    atlas = patch_atlas
    operator = make_residual(atlas, FLOW, NumericsConfig(limiter="none"))
    x, y = jnp.asarray(atlas.grid.centres)
    # Each variable its own way: with one factor the velocity is uniform, its differences are round-off,
    # and the fluxes sit on their kinks.
    waves = jnp.stack([jnp.sin((1.0 + 0.3 * k) * x + k) * jnp.cos((1.2 - 0.2 * k) * y - k) for k in range(4)])
    U = operator.initial_state() * jnp.where(atlas.interior, 1.0 + 0.02 * waves, 1.0)
    in_patch = np.zeros(atlas.shape, dtype=bool)
    in_patch[tuple(atlas.windows[1])] = True
    v = jnp.asarray(np.random.default_rng(1).normal(size=U.shape)) * (in_patch & atlas.interior)
    product = np.asarray(jax.jvp(operator.residual, (U,), (v,))[1])
    eps = 1e-6
    difference = np.asarray(operator.residual(U + eps * v) - operator.residual(U - eps * v)) / (2 * eps)
    box_field = atlas.interior & ~in_patch
    scale = np.abs(product[:, box_field]).max()
    assert scale > 1e-3
    assert np.abs(product - difference)[:, box_field].max() < 1e-6 * scale
    assert np.abs(product - difference).max() < 1e-6 * np.abs(product).max()


def test_orphans_are_an_error() -> None:
    mesh, holes = patch_over_box(48)
    with pytest.raises(ValueError, match="no donor"):             # the box emptied under the patch's rim
        a, b = patch_coordinates(mesh[0].centres)
        build_atlas(mesh, 2, ((np.abs(a) < 1.1) & (np.abs(b) < 1.1), holes[1]))
    with pytest.raises(ValueError, match="no donor"):             # nothing underneath
        build_atlas(mesh[1], 2)


def test_the_hole_covers_the_body(cut_atlas) -> None:
    """Inside the wall nothing of the box is solved or interpolated, every wall
    cell is solved, and where grids overlap neither is solved needlessly deep."""
    blank = status(cut_atlas)
    ring, box_ = (blank[tuple(w)] for w in cut_atlas.windows)
    r = np.hypot(*(np.asarray(cut_atlas.mesh[1].centres) - CENTRE[:, None, None]))
    assert (box_[r < 0.5] == 0).all() and (box_[r > 2.2] == 1).all()
    assert (ring[:, 0] == 1).all() and set(np.unique(box_)) == {-1, 0, 1}
    volume = np.asarray(cut_atlas.mesh[0].volume).max()          # the ring's cells are all smaller
    assert volume < np.asarray(cut_atlas.mesh[1].volume).min()
    assert (ring[:, :-2] == 1).all() and (ring[:, -2:] == -1).all()
    assert (box_[(r > 0.5) & (r < 0.9)] <= 0).all()


def test_equal_grids_overlap_without_orphans() -> None:
    """Cells of nearly one size: which is smaller changes from cell to cell,
    and the solved regions must grow until every fringe cell has donors."""
    mesh, _ = patch_over_box(48)
    n, half = 14, 7 * 8.0 / 48
    x, y = square(n, half)
    patch = Grid.from_nodes(*rotated(x + 0.03 * np.sin(5 * x), y + 0.03 * np.sin(4 * y)), one_patch(n, "overset"))
    atlas = build_atlas(assign_conditions(as_mesh((mesh[0], patch)), kinds("farfield", "overset")), 2)
    blank = [status(atlas)[tuple(w)] for w in atlas.windows]
    assert all(set(np.unique(b)) >= {-1, 1} for b in blank)       # each interpolates from the other
    assert atlas.interior.ravel()[atlas.fringe.donors].all()


def test_containing_finds_every_pair() -> None:
    """Against all pairs tested, thin cells included."""
    x, y = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 30) ** 4, indexing="ij")
    x, y = x + 0.2 * y, y + 0.05 * np.sin(6 * x)
    nodes = np.stack([x, y], axis=-1)
    boxes = np.stack([nodes[a:a + 8, b:b + 29].reshape(-1, 2) for a in (0, 1) for b in (0, 1)], axis=1)
    points = np.random.default_rng(3).uniform(-0.1, 1.2, (300, 2)) * [1.0, 0.3]
    who, which, w = containing(points, boxes)
    every, which_all = np.repeat(np.arange(300), len(boxes)), np.tile(np.arange(len(boxes)), 300)
    inside, _ = multilinear_weights(points[every], boxes[which_all])
    assert set(zip(who, which)) == set(zip(every[inside], which_all[inside])) and len(who) > 100
    assert np.abs(np.einsum("nk,nkd->nd", w, boxes[which]) - points[who]).max() < 1e-12


def test_winding_number() -> None:
    corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    loop = np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)
    points = np.array([[0.5, 0.5], [0.01, 0.99], [1.5, 0.5], [-1e-6, 0.5]])
    assert np.allclose(winding_number(points, loop), [1, 1, 0, 0], atol=1e-12)
    assert 0.5 < winding_number(points[:1], loop[:3])[0] < 1.0     # one side open
    tetrahedron = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = tetrahedron[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    points = np.array([[0.2, 0.2, 0.2], [0.01, 0.01, 0.01], [0.5, 0.5, 0.5], [-1e-6, 0.2, 0.2]])
    assert np.allclose(winding_number(points, faces), [1, 1, 0, 0], atol=1e-12)


def test_a_case_with_overset_grids_runs(tmp_path) -> None:
    """From a CGNS file of two overlapping zones, with grid sequencing: cut on
    each level, the outputs saying what each cell is."""
    from jaxrans import load_case, run
    from jaxrans.io.cgns import mesh_families, mesh_zones, write_cgns
    from jaxrans.io.results import read_state, read_volume

    mesh, _ = annulus_over_box(n=64, ni=48, nj=24)
    write_cgns(tmp_path / "grid.cgns", mesh_zones(mesh), cell_dim=2, physical_dim=2, families=mesh_families(mesh))
    (tmp_path / "case.json").write_text(json.dumps({
        "general": {"case_name": "cylinder"}, "domain": {"grid": "file", "file": "grid.cgns"},
        "boundary_conditions": {"wall": {"type": "no_slip_wall"}, "farfield": {"type": "far_field"},
                                "overset": {"type": "overset"}},
        "freestream": {"mach": 0.2, "alpha_deg": 0.0, "reynolds": 20.0}}))
    (tmp_path / "numerical.json").write_text(json.dumps({
        "time_integration": {"solver": "implicit"},
        "convergence": {"max_iters": 200, "tol": 1e-6, "block_iters": 20, "forces_tol": None, "grid_sequencing": 1}}))
    case = load_case(tmp_path)
    grid = case.grid()
    result = run(case, grid)
    assert result.history.reason == "converged" and result.levels[0]["exit_reason"] == "converged"
    assert abs(result.forces.cl) < 1e-3 < result.forces.cd         # symmetric flow
    zones = read_volume(result.write(tmp_path / "out") / "volume.cgns")
    fringe = np.concatenate([z["Pressure"][z["Status"] == -1] for z in zones])
    assert np.ptp(fringe) > 1e-3                                   # interpolated, not the freestream
    assert all((z["Res_Density"][z["Status"] != 1] == 0).all() for z in zones)
    restart = read_state(tmp_path / "out", grid, 1.4)
    assert np.abs(restart - np.asarray(result.U))[:, grid.interior].max() < 1e-12


def test_walls_must_be_solved() -> None:
    mesh, holes = annulus_over_box()
    hole = holes[0].copy()
    hole[3, 0] = True
    with pytest.raises(ValueError, match="wall faces"):
        build_atlas(mesh, 2, (hole, holes[1]))


def test_three_dimensions() -> None:
    """The same code on hexahedra: a box turned about two axes in a coarser one."""
    def cube(n, half, name, turn=np.eye(3)):
        a = np.linspace(-half, half, n + 1)
        nodes = np.einsum("ab,bijk->aijk", turn, np.stack(np.meshgrid(a, a, a, indexing="ij")))
        names = dict.fromkeys(("i_min", "i_max", "j_min", "j_max", "k_min", "k_max"), name)
        return Grid.from_node_array(nodes, box_sides((n,) * 3, **names))

    c, s = np.cos(0.4), np.sin(0.4)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    mesh = assign_conditions(as_mesh((cube(24, 2.0, "farfield"), cube(14, 1.0, "overset", turn))),
                             kinds("farfield", "overset"))
    x = np.abs(np.asarray(mesh[0].centres)).max(axis=0)
    atlas = build_atlas(mesh, 2, (x < 0.1, np.zeros(mesh[1].shape, dtype=bool)))
    q = linear_field(atlas)
    got = bc.fill_fringe(jnp.where(atlas.interior, q, jnp.nan), atlas).reshape(5, -1)[:, atlas.fringe.cells]
    assert np.abs(got - q.reshape(5, -1)[:, atlas.fringe.cells]).max() < 1e-13
    operator = make_residual(atlas, FLOW, NumericsConfig())
    R = operator.residual(jnp.where(atlas.interior, operator.initial_state(), jnp.nan))
    assert np.abs(np.asarray(R)[:, atlas.interior]).max() < 1e-13


def test_a_3d_body_between_symmetry_planes() -> None:
    """Holes cut in 3D round a cylinder open at both planes, and donors seen
    mirrored in a plane: the box's first cells lie nearer to it than the
    ring's, and still a velocity linear in the distance to it is exact."""
    ni, nj, nk = 32, 14, 4
    angle, r = -np.linspace(0, 2 * np.pi, ni + 1), np.linspace(0.5, 1.6, nj + 1)
    z = np.linspace(0.0, 2.0, nk + 1)
    A, R, Z = np.meshgrid(angle, r, z, indexing="ij")
    nodes = np.stack([R * np.cos(A), R * np.sin(A), Z])
    nodes[:, -1] = nodes[:, 0]
    seam = lambda side: (InterfaceRect((0, 0), (nj, nk), 1, side, (0, 0), (0, 1), (False, False)),)  # noqa: E731
    ring = Grid.from_node_array(nodes, box_sides((ni, nj, nk), i_min=seam("i_max"), i_max=seam("i_min"),
                                                 j_min="wall", j_max="overset", k_min="symmetry", k_max="symmetry"))
    n = 28
    a = np.linspace(-3.0, 3.0, n + 1)
    background = Grid.from_node_array(
        np.stack(np.meshgrid(a, a, np.linspace(0.0, 2.0, 11), indexing="ij")),
        box_sides((n, n, 10), k_min="symmetry", k_max="symmetry",
                  **dict.fromkeys(("i_min", "i_max", "j_min", "j_max"), "farfield")))
    atlas = build_atlas(assign_conditions(as_mesh((background, ring)),
                                          {**kinds("farfield", "overset", "wall"), "symmetry": "symmetry"}))
    x = np.asarray(background.centres)
    state = status(atlas)[tuple(atlas.windows[0])]
    assert np.all(state[np.hypot(x[0], x[1]) < 0.45] == 0) and np.all(state[np.hypot(x[0], x[1]) > 1.6] == 1)
    assert atlas.fringe.mirror is not None
    X = np.asarray(atlas.grid.centres)
    q = jnp.asarray(np.stack([1.0 + 0.1 * X[0], 0.2 * X[1], 0.3 * X[0], 0.4 * X[2], 2.0 + 0.1 * X[1]]))
    got = np.asarray(bc.fill_fringe(jnp.where(atlas.interior, q, jnp.nan), atlas)).reshape(5, -1)
    low = atlas.fringe.cells[X[2].ravel()[atlas.fringe.cells] < 1.0]
    assert np.abs(got[:, low] - np.asarray(q).reshape(5, -1)[:, low]).max() < 1e-12


def two_arcs(first: float, twist: float = 0.0):
    """A cylinder's wall in two arcs of unlike spacing that overlap at both
    ends, over a box: ``(atlas, wall distance of every canvas cell)``, the
    first layer ``first`` high, the arcs turned by ``twist`` over the span."""
    z, n, layers = np.linspace(0.0, 2.0, 9), 36, 28
    low, high = 1.0 + 1e-6, 3.0
    for _ in range(60):
        g = 0.5 * (low + high)
        low, high = (g, high) if first * (g**layers - 1.0) / (g - 1.0) < 1.1 else (low, g)
    d = first * (g ** np.arange(layers + 1) - 1.0) / (g - 1.0)

    def arc(start, stop, ni):
        A, D, Z = np.meshgrid(np.radians(np.linspace(start, stop, ni + 1)), d, z, indexing="ij")
        A = -(A + 0.5 * twist * Z)
        return Grid.from_node_array(np.stack([(0.5 + D) * np.cos(A), (0.5 + D) * np.sin(A), Z]), box_sides(
            (ni, layers, 8), i_min="overset", i_max="overset", j_min="wall", j_max="overset",
            k_min="symmetry", k_max="symmetry"))

    a = np.linspace(-3.0, 3.0, n + 1)
    background = Grid.from_node_array(
        np.stack(np.meshgrid(a, a, np.linspace(0.0, 2.0, 11), indexing="ij")),
        box_sides((n, n, 10), k_min="symmetry", k_max="symmetry",
                  **dict.fromkeys(("i_min", "i_max", "j_min", "j_max"), "farfield")))
    names = {"farfield": "far_field", "overset": "overset", "wall": "no_slip_wall", "symmetry": "symmetry"}
    atlas = build_atlas(assign_conditions(as_mesh((background, arc(-40, 220, 48), arc(180, 400, 34))), names))
    height = np.full(atlas.shape, np.nan)
    for block, window in zip(atlas.mesh[1:], atlas.windows[1:]):
        x = np.asarray(block.nodes)[:, :, 0]
        face = 0.25 * (x[:, :-1, :-1] + x[:, 1:, :-1] + x[:, :-1, 1:] + x[:, 1:, 1:])
        height[tuple(window)] = np.linalg.norm(np.asarray(block.centres) - face[:, :, None], axis=0)
    return atlas, height.ravel()


def test_two_grids_describe_one_skin() -> None:
    """No orphans, the counted faces cover the skin once, and no cell next to
    the wall is served by the box."""
    atlas, height = two_arcs(1e-2)
    faces, weight = atlas.walls.faces.corners, atlas.walls.weight
    area = 0.5 * np.linalg.norm(np.cross(faces[:, 2] - faces[:, 0], faces[:, 3] - faces[:, 1]), axis=1)
    assert np.all((weight >= 0) & (weight <= 1)) and np.any(weight == 0)
    assert abs((weight * area).sum() / (2.0 * np.pi * 0.5 * 2.0) - 1.0) < 5e-3
    X = np.asarray(atlas.grid.centres).reshape(3, -1)
    boxed = np.isnan(height)[atlas.fringe.donors].any(axis=0)
    assert np.hypot(*X[:2, atlas.fringe.cells[boxed]]).min() > 0.8


@pytest.mark.parametrize("twist", [0.0, 0.6])
def test_donors_see_the_receivers_wall_distance(twist) -> None:
    """The two walls differ by up to 30 times the first cell's height; still
    a quantity linear in the wall distance is interpolated to a few percent."""
    first = 1e-4
    atlas, height = two_arcs(first, twist)
    f = atlas.fringe
    near = (height[f.cells] < 30.0 * first) & ~np.isnan(height[f.donors]).any(axis=0)
    assert near.sum() > 100
    sign = np.where(np.asarray(f.reversed), -1.0, 1.0)
    seen = np.sum(f.weights * sign * height[f.donors], axis=0)[near] / height[f.cells[near]]
    assert 0.95 < seen.min() and seen.max() < 1.05


def test_an_orphan_takes_the_nearest_point_of_a_donor_beside_it() -> None:
    """Points up to half a cell outside a donor get weights in [0, 1] that sum
    to one, at its nearest corner or edge; further ones get none."""
    box = np.array([[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=float)
    points = np.array([[0.5, 0.5], [1.4, 0.5], [1.4, -0.4], [1.6, 0.5]])
    assert list(containing(points, box)[0]) == [0]
    who, _, w = containing(points, box, 0.5)
    order = np.argsort(who)
    assert list(who[order]) == [0, 1, 2]
    assert np.allclose(w[order] @ box[0], [[0.5, 0.5], [1.0, 0.5], [1.0, 0.0]], atol=1e-12)


def solve(n: int, fields):
    """The converged two-grid solution's error at the field cells, and their areas."""
    primitive, flux_x, flux_y = fields
    mesh, holes = patch_over_box(n)
    atlas = build_atlas(mesh, 2, holes)
    numerics = NumericsConfig(limiter="none")
    operator = make_residual(atlas, FLOW, numerics)
    s = jnp.where(atlas.interior, atlas.pack([jnp.asarray(source(b, flux_x, flux_y)) for b in mesh]), 0.0)
    operator = replace(operator, residual=lambda U, base=operator.residual: base(U) - s)
    exact = atlas.pack([jnp.asarray(primitive(*np.asarray(b.centres))) for b in mesh])
    start = operator.initial_state()
    packed = atlas.pack([primitive_to_conservative(*split(jnp.asarray(primitive(*np.asarray(b.centres))), 2), GAMMA)
                         for b in mesh])
    config = ImplicitConfig()
    state = implicit.initial_state(operator, config)._replace(U=jnp.where(atlas.interior, packed, start))
    step = implicit.make_newton_step(operator, config, make_residual(atlas, FLOW, numerics, first_order=True))
    # Stopping at 1e-10 of the peak residual instead changes the errors in their sixth digit.
    state, history = run_to_steady(step, state, max_iters=400, tol=1e-6, block_iters=20)
    assert history.residual[-1] < 1e-6 * np.max(history.residual), history.summary()
    error = np.asarray(primitive_from_conservative(state.U, GAMMA, 2) - exact)[:, atlas.interior]
    return error, np.asarray(atlas.grid.volume)[atlas.interior]


@pytest.mark.slow
def test_second_order_across_the_overlap() -> None:
    """L2 between the two finest grids; the max norm over the whole range: its
    peak sits in the solved row beside a fringe, where the interpolation error
    jumps from cell to cell with the donors' offsets, so the order between two
    levels scatters (1.7 to 2.3 from 48 to 384 cells, docs/dev/notes.md)."""
    fields, levels = manufactured(), np.array([48, 72, 108])
    linf, l2 = [], []
    for n in levels:
        e, area = solve(int(n), fields)
        linf.append(np.abs(e).max(axis=1))
        l2.append(np.sqrt((area * e**2).sum(axis=1) / area.sum()))
    print(f"Linf (rho, u, v, p) per level:\n{np.array(linf)}\nL2:\n{np.array(l2)}")
    order_l2 = np.log(l2[1] / l2[2]) / np.log(levels[2] / levels[1])
    order_linf = np.log(linf[0] / linf[2]) / np.log(levels[2] / levels[0])
    assert np.all(order_l2 > 1.8), order_l2
    assert np.all(order_linf > 1.8), order_linf
