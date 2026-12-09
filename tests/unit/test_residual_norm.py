"""The convergence norm measures the rate R / V (``ResidualOperator.norm``).

R is a flux sum: it scales with the cell volume. A uniform rate must give
that rate whatever the cell sizes, and the largest residual is the cell with
the largest rate, not the largest cell.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxrans.mesh.mesh import assign_conditions, patches
from jaxrans.numerics.residual import make_residual
from jaxrans.solvers.monitors import report


def _operator(grid, flow, numerics):
    mesh = assign_conditions(grid, {p: "slip_wall" if p == "wall" else "far_field" for p in patches(grid)})
    return make_residual(mesh, flow, numerics)


def _residual(op, R: np.ndarray) -> jnp.ndarray:
    nvar = int(op.initial_state().shape[0])
    return jnp.asarray(np.broadcast_to(R, (nvar,) + R.shape).copy())


def test_a_uniform_rate_is_its_own_norm(coarse_grid, subsonic_flow, numerics) -> None:
    op = _operator(coarse_grid, subsonic_flow, numerics)
    volume = np.asarray(op.grid.volume)
    rate = 3.0e-4
    residual = _residual(op, rate * volume)
    for k in range(residual.shape[0]):
        assert abs(float(op.norm(residual, k)) - rate) < 1e-12 * rate


def test_the_largest_residual_is_the_largest_rate(coarse_grid, subsonic_flow, numerics) -> None:
    op = _operator(coarse_grid, subsonic_flow, numerics)
    interior = np.asarray(op.atlas.interior)
    volume = np.asarray(op.grid.volume)
    # R = V everywhere (rate 1); the smallest interior cell has rate 10,
    # though its R is far below the R of the largest cells.
    R = np.where(interior, volume, 0.0)
    small = np.unravel_index(np.argmin(np.where(interior, volume, np.inf)), volume.shape)
    R[small] = 10.0 * volume[small]
    assert R[small] < R[interior].max()
    residual = _residual(op, R)
    m = report(op, residual, op.norm(residual), 1.0, 0.0, 1.0)
    assert int(m.max_cell) == int(np.ravel_multi_index(small, volume.shape))
    assert abs(float(m.max_residual) - 10.0) < 1e-12 * 10.0
