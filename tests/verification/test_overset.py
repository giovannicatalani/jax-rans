"""Overset interpolation (mesh/overset.py), donors found, holes prescribed.

Two components: a coarse Cartesian **box** with a hole, and a finer **patch**
rotated by 30 degrees over it, or an annulus whose seam the donors must cross.
Both sides interpolate from each other, as round a body.

* What a field cell reads: with every other cell and every ghost beyond an
  overset side set to NaN, the residual of the field cells is still finite.
* Interpolation is exact for linear fields; a uniform flow stays at round-off.
* The Jacobian-vector product carries the coupling between the grids.
* Second order across the overlap, by manufactured solutions.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrans.core.config import FlowConditions, ImplicitConfig, NumericsConfig
from jaxrans.core.state import primitive_to_conservative, split
from jaxrans.mesh.atlas import build_atlas
from jaxrans.mesh.block import Grid, Interface, rectangle_sides
from jaxrans.mesh.block3d import box_sides
from jaxrans.mesh.mesh import as_mesh, assign_conditions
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


def linear_field(atlas):
    """Primitives linear in ``x, y`` at every canvas centre."""
    x = np.asarray(atlas.grid.centres).reshape(atlas.dim, -1)
    x = np.where(np.abs(x) > 100.0, 0.0, x)                      # gaps
    slopes = np.random.default_rng(0).uniform(-0.05, 0.05, (atlas.dim + 2, atlas.dim))
    return jnp.asarray((slopes @ x + 1.0).reshape(-1, *atlas.shape))


@pytest.mark.parametrize("name", ["patch_atlas", "ring_atlas"])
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


@pytest.mark.parametrize("name", ["patch_atlas", "ring_atlas"])
def test_linear_fields_are_interpolated_exactly(name, request) -> None:
    atlas = request.getfixturevalue(name)
    q = linear_field(atlas)
    spoiled = jnp.where(atlas.interior, q, jnp.nan)
    cells = atlas.fringe.cells
    got = bc.fill_fringe(spoiled, atlas).reshape(q.shape[0], -1)[:, cells]
    assert np.abs(got - q.reshape(q.shape[0], -1)[:, cells]).max() < 1e-13


@pytest.mark.parametrize("name", ["patch_atlas", "ring_atlas"])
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
    U = operator.initial_state() * jnp.where(atlas.interior, 1.0 + 0.02 * jnp.sin(x) * jnp.cos(y), 1.0)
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
