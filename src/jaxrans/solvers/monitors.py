"""What a step reports besides its state: the residual that the driver's
convergence test reads, and the quantities a user follows (residual of every
equation, largest residual and where, CFL, linear solve, relaxation, forces)."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array

from ..core.state import RHO


class Monitors(NamedTuple):
    """What a step reports when asked for more than its residual: the
    convergence residual (``residual``, density L2), the L2 of every
    equation ``(nvar,)``, the largest density residual over the cells and its
    flat canvas index, the CFL the step used, the linear solve's residual
    reduction and the update's relaxation factor (NaN where the scheme has
    none), and the force coefficients after the step (NaN until filled by
    ``simulation.make_stepper``). Every field gains the batch axis of a batch."""

    residual: Array
    equations: Array
    max_residual: Array
    max_cell: Array
    cfl: Array
    linear: Array
    relaxation: Array
    cl: Array
    cd: Array
    cm: Array


def residual_of(out: Any) -> Any:
    """The convergence residual of a step's output: itself, or ``Monitors.residual``."""
    return out.residual if isinstance(out, Monitors) else out


def report(operator, residual: Array, norm: Array, cfl: Array, linear: Array,
           relaxation: Array) -> Monitors:
    """``Monitors`` of one step from its residual (forces left NaN); the
    largest density residual is the largest rate ``|R / V|`` (the norm's
    measure, ``ResidualOperator.norm``), and where it is."""
    nan = jnp.full((), jnp.nan, residual.dtype)
    density = operator.rate(residual, RHO).ravel()
    cell = jnp.argmax(density)
    return Monitors(
        residual=norm,
        equations=jnp.stack([operator.norm(residual, k) for k in range(residual.shape[0])]),
        max_residual=density[cell], max_cell=cell.astype(jnp.int32),
        cfl=jnp.asarray(cfl, residual.dtype), linear=jnp.asarray(linear, residual.dtype),
        relaxation=jnp.asarray(relaxation, residual.dtype), cl=nan, cd=nan, cm=nan)
