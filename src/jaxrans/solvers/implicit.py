"""Pseudo-transient Newton-Krylov (JFNK) stepping.

Each step solves the backward-Euler system

    (V/dt I + dR/dU) dU = -R(U),        U <- U + dU

with the CFL that sets ``V/dt`` ramped up as the iteration succeeds. At low CFL
this is a robust implicit march; as ``V/dt -> 0`` it becomes Newton's method on
``R(U) = 0``. That is pseudo-transient continuation.

Jacobian-vector products from ``jax.linearize``, right-preconditioned GMRES
(``krylov.py``). ``ImplicitConfig.jacobian``: ``exact`` linearizes the residual
solved; ``first_order`` (default) the first-order one, the second-order
residual staying on the right-hand side (defect correction): same fixed point,
no limiter kinks in the operator, and the system the preconditioner
approximates.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..core.config import ImplicitConfig
from ..core.state import RHO, Rows, conservative_to_primitive, dot, is_physical
from ..numerics.residual import ResidualOperator, cell_wave_speed_sum
from . import explicit
from .monitors import report
from .krylov import gmres_right
from .preconditioners import get_preconditioner


class ImplicitState(NamedTuple):
    """``U (nvar, *canvas shape)``, the CFL and the previous ``|R|``: traced, so the ramp needs no recompilation."""

    U: Array
    cfl: Array
    residual_norm: Array


def initial_state(
    operator: ResidualOperator, config: ImplicitConfig, dtype=jnp.float64
) -> ImplicitState:
    """The explicit path's freestream start, at the starting CFL."""
    return ImplicitState(
        U=explicit.initial_state(operator, dtype=dtype).U,
        cfl=jnp.asarray(config.cfl, dtype=dtype),
        residual_norm=jnp.asarray(jnp.inf, dtype=dtype),
    )


CELL_SHARE = 1e-3
"""``relaxation: cell``: the CFL still grows while at most this share of the
interior cells has its update bounded."""


def change_ratio(dU: Array, U: Array, gamma: float, dim: int = 2) -> Array:
    """Per cell, the largest relative change ``dU`` makes: of density, of
    pressure, and of ``nu~`` over ``max(|nu~|, nu_inf)`` (``nu_hat`` is
    stored over ``nu_inf``, so the floor is 1). The pressure change is
    linearized, ``dp = (gamma - 1)(dE - V.d(rho V) + |V|^2/2 d rho)``, which is
    what a small step does to it. Shape: the canvas."""
    rows = Rows(dim)
    rho, velocity, p = conservative_to_primitive(U, gamma, dim)
    d_rho = dU[RHO]
    d_e = dU[rows.energy]
    for k in range(dim):
        d_e = d_e - velocity[k] * dU[1 + k]
    d_p = (gamma - 1.0) * (d_e + 0.5 * dot(velocity, velocity) * d_rho)
    ratio = jnp.maximum(jnp.abs(d_rho) / rho, jnp.abs(d_p) / p)
    if U.shape[0] > rows.n_flow:
        nu_hat = U[rows.nu] / rho
        d_nu_hat = (dU[rows.nu] - nu_hat * d_rho) / rho
        ratio = jnp.maximum(ratio, jnp.abs(d_nu_hat) / jnp.maximum(jnp.abs(nu_hat), 1.0))
    return ratio


def relax(dU: Array, U: Array, gamma: float, fraction: float | None, dim: int = 2) -> tuple[Array, Array]:
    """Scale ``dU`` by one global factor so no cell changes by more than
    ``fraction`` of itself (``change_ratio``). Returns ``(omega dU, omega)``;
    ``omega = 1`` when ``fraction`` is ``None``, and the update is then
    returned untouched."""
    one = jnp.ones((), dU.dtype)
    if fraction is None:
        return dU, one
    worst = jnp.max(change_ratio(dU, U, gamma, dim))
    omega = jnp.minimum(one, fraction / jnp.maximum(worst, 1e-300))
    return omega * dU, omega


def relax_cells(dU: Array, U: Array, gamma: float, fraction: float | None, interior: Array,
                dim: int = 2) -> tuple[Array, Array, Array]:
    """Scale each cell's ``dU`` by its own factor ``min(1, fraction /
    change_ratio)``: a few cells far from converged (a corner, a checkerboard)
    no longer shrink the step of every other cell. The fixed point is
    unchanged (near it no cell is bounded). Returns ``(scaled dU, smallest
    factor over the interior, share of interior cells bounded)``."""
    one = jnp.ones((), dU.dtype)
    if fraction is None:
        return dU, one, jnp.zeros((), dU.dtype)
    factor = jnp.minimum(1.0, fraction / jnp.maximum(change_ratio(dU, U, gamma, dim), 1e-300))
    factor = jnp.where(interior, factor, 1.0)
    bounded = jnp.sum(jnp.where(interior, factor < 1.0, False)) / jnp.maximum(jnp.sum(interior), 1)
    return factor[None] * dU, jnp.min(factor), bounded.astype(dU.dtype)


def make_newton_step(
    operator: ResidualOperator,
    config: ImplicitConfig = ImplicitConfig(),
    jacobian_operator: ResidualOperator | None = None,
    monitors: bool = False,
) -> Callable[[ImplicitState], tuple[ImplicitState, Array]]:
    """``step(state) -> (state, |R(U)| before the update)``; ``jacobian_operator``
    (a first-order residual: defect correction) supplies the linear operator,
    ``None`` linearizes ``operator`` itself. ``monitors``: report
    ``driver.Monitors`` instead of the norm alone."""
    gamma = operator.gamma
    prepare_preconditioner = get_preconditioner(config.preconditioner)(
        operator.atlas, gamma, operator.viscosity, operator.model, operator.distance
    )
    exact_jacobian = jacobian_operator is None
    jacobian_source = operator if exact_jacobian else jacobian_operator
    per_cell = config.relaxation == "cell"

    def step(state: ImplicitState) -> tuple[ImplicitState, Array]:
        U, cfl = state.U, state.cfl

        # One linearization serves the whole Krylov solve; the branch is
        # resolved at trace time, not in the loop.
        if exact_jacobian:
            residual, jvp = jax.linearize(operator.residual, U)
        else:
            residual = operator.residual(U)
            _, jvp = jax.linearize(jacobian_source.residual, U)
        norm = operator.norm(residual)

        lambdas = operator.wave_speeds(U)
        volume_over_dt = cell_wave_speed_sum(lambdas) / cfl

        def matvec(dU: Array) -> Array:
            """Action of ``V/dt I + dR/dU``."""
            return volume_over_dt[None] * dU + jvp(dU)

        # Right preconditioning, so GMRES minimizes the true linear residual
        # that the ramp below is judged on (solvers/krylov.py).
        dU, action = gmres_right(
            matvec,
            -residual,
            prepare_preconditioner(U, lambdas, cfl),
            restart=config.krylov_subspace,
            maxiter=config.krylov_restarts,
            tol=config.krylov_tol,
            return_action=True,
            action_from_arnoldi=True,
        )

        # Bound how far an accepted step may go (ImplicitConfig.max_relative_update).
        if per_cell:
            # Each cell its own factor. The linear solve is judged unscaled (how
            # well GMRES solved the system); the CFL may still grow while only a
            # few cells are bounded (CELL_SHARE).
            dU, omega, bounded = relax_cells(dU, U, gamma, config.max_relative_update,
                                             operator.atlas.interior, operator.components)
            linear_reduction = jnp.linalg.norm(action + residual) / jnp.maximum(
                jnp.linalg.norm(residual), 1e-300
            )
            may_grow = bounded <= CELL_SHARE
        else:
            dU, omega = relax(dU, U, gamma, config.max_relative_update, operator.components)
            # The ramp keys off how well the linear system was solved, not the
            # residual history: a stagnated GMRES returns a null update that leaves
            # the residual unchanged, which looks like success. The relaxation only
            # scales the direction and the operator is linear, so the action of
            # omega dU is omega times GMRES's own action: no further product.
            linear_reduction = jnp.linalg.norm(omega * action + residual) / jnp.maximum(
                jnp.linalg.norm(residual), 1e-300
            )
            may_grow = omega >= 1.0

        # Reject a step that leaves the physical domain or that GMRES failed to
        # solve, and resume at a lower CFL: one wasted step, not a lost run.
        candidate = U + dU
        physical = jnp.all(is_physical(candidate, gamma, operator.components)) & jnp.all(jnp.isfinite(dU))
        accept = physical & (linear_reduction < 1.0)

        # Switched evolution relaxation: grow the CFL by the residual reduction
        # achieved, capped, and only when the Krylov solve earned it. Mulder and
        # van Leer, J. Comput. Phys. 59 (1985).
        reduction = state.residual_norm / jnp.maximum(norm, 1e-300)
        cfl_next = jnp.where(
            accept & (linear_reduction < config.krylov_success) & may_grow,
            cfl * jnp.clip(reduction, 1.0, config.cfl_growth),
            jnp.where(accept, cfl, cfl / config.cfl_cutback),
        )

        new_state = ImplicitState(
            U=jnp.where(accept, candidate, U),
            cfl=jnp.clip(cfl_next, config.cfl_min, config.cfl_max),
            residual_norm=jnp.where(accept, norm, state.residual_norm),
        )
        if not monitors:
            return new_state, norm
        return new_state, report(operator, residual, norm, cfl, linear_reduction, omega)

    return step

