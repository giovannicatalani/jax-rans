"""The fields a result file holds: flow variables per cell, the residual left
in every equation, and the wall quantities (pressure, friction, y+).

Everything is nondimensional, by the freestream density, speed of sound and
temperature and by the grid's length unit: ``p`` over ``rho_inf a_inf^2``
(``1/gamma`` in the freestream), velocities over ``a_inf`` (``|V| = M`` in the
freestream), ``T`` over ``T_inf``. Coefficients (``Cp``, ``Cf``) are over the
freestream dynamic pressure.
"""

from __future__ import annotations

import dataclasses
from collections import OrderedDict

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..case import Case
from ..core.state import Rows, conservative_to_primitive, freestream_primitive
from ..mesh.atlas import Atlas
from ..mesh.overset import status
from ..numerics.residual import make_residual, swept_atlas
from ..physics.navier_stokes import Viscosity
from .forces import dynamic_pressure, surface, wall_loads

SA_CV1 = 7.1
"""Spalart-Allmaras ``c_v1`` of ``f_v1 = chi^3 / (chi^3 + c_v1^3)``."""

_KERNELS: OrderedDict = OrderedDict()


def _residual_kernel(case: Case, grid: Atlas):
    """``(U, q_inf, mu_inf) -> R`` jitted for ``grid`` and ``case``'s scheme,
    the incidence and Mach number traced (a sweep's points share it), and the
    wall distance it uses. Kept for the last few grids."""
    flow = dataclasses.replace(case.flow, alpha_deg=0.0)
    key = (id(grid), flow, case.numerics)
    if key not in _KERNELS:
        distance = make_residual(grid, flow, case.numerics).distance
        viscous = not flow.inviscid

        def residual(U, q, mu):
            operator = make_residual(grid, flow, case.numerics, freestream=q, distance=distance,
                                     mu_inf=mu if viscous else None)
            return operator.residual(U)

        _KERNELS[key] = (jax.jit(residual), distance, grid)
        while len(_KERNELS) > 4:
            _KERNELS.popitem(last=False)
    _KERNELS.move_to_end(key)
    return _KERNELS[key][:2]


def residual_and_distance(case: Case, grid: Atlas, U: Array) -> tuple[Array, Array | None]:
    """The residual ``R(U)`` on the canvas (each cell's net flux, the
    quantity whose L2 norm the run drove down) and the wall distance (None
    when inviscid)."""
    kernel, distance = _residual_kernel(case, grid)
    components = swept_atlas(grid, case.flow).components
    q = jnp.asarray(freestream_primitive(case.flow, components), U.dtype)
    mu = jnp.asarray(case.flow.mu_inf if not case.flow.inviscid else 0.0, U.dtype)
    return kernel(U, q, mu), distance


def equation_labels(nvar: int, components: int) -> tuple[str, ...]:
    labels = ["Density"] + [f"Momentum{c}" for c in "XYZ"[:components]] + ["Energy"]
    return tuple(labels + ["NuTilde"] * (nvar - len(labels)))


def volume_fields(case: Case, grid: Atlas, U: Array, residual: Array | None = None,
                  distance: Array | None = None) -> list[dict[str, np.ndarray]]:
    """Per block, cell fields by name (``Density``, ``VelocityX/Y[/Z]``,
    ``Pressure``, ``Temperature``, ``Mach``, ``CoefPressure``; with SA
    ``NuTildeRatio`` (nu~ / nu_inf) and ``ViscosityEddyRatio`` (mu_t / mu);
    viscous ``WallDistance``; ``Res_<equation>`` when ``residual`` is given;
    on overset grids ``Status``, 1 solved, -1 interpolated, 0 hole, where the
    state is the freestream)."""
    flow = case.flow
    gamma = flow.gamma
    components = swept_atlas(grid, flow).components
    rows = Rows(components)
    U = jnp.asarray(U)
    rho, velocity, p = conservative_to_primitive(U[:rows.n_flow], gamma, components)
    T = gamma * p / rho
    speed = jnp.sqrt(sum(velocity[k] ** 2 for k in range(components)))
    named = {"Density": rho}
    named.update({f"Velocity{c}": velocity[k] for k, c in enumerate("XYZ"[:components])})
    named.update({"Pressure": p, "Temperature": T, "Mach": speed / jnp.sqrt(T),
                  "CoefPressure": (p - 1.0 / gamma) / dynamic_pressure(flow)})
    if U.shape[0] > rows.n_flow:
        nu_ratio = U[rows.nu] / rho
        mu = Viscosity.of(flow)(T)
        chi = nu_ratio * flow.mu_inf * rho / mu
        fv1 = chi ** 3 / (chi ** 3 + SA_CV1 ** 3)
        named["NuTildeRatio"] = nu_ratio
        named["ViscosityEddyRatio"] = jnp.where(chi > 0, chi * fv1, 0.0)
    if distance is not None:
        named["WallDistance"] = jnp.broadcast_to(jnp.asarray(distance).reshape(rho.shape), rho.shape)
    if residual is not None:
        for name, k in zip(equation_labels(U.shape[0], components), range(U.shape[0])):
            named[f"Res_{name}"] = jnp.where(grid.interior, residual[k], 0.0)
    if grid.fringe is not None:
        named["Status"] = status(grid)
    stacked = jnp.stack([jnp.asarray(v, U.dtype) for v in named.values()])
    return [dict(zip(named, np.asarray(block))) for block in grid.unpack(stacked)]


def wall_fields(case: Case, grid: Atlas, U: Array, distance: Array | None = None) -> dict[str, np.ndarray]:
    """Per wall face, body by body in loop order from each trailing edge
    (``post.forces.surface``), with the static ``p`` and, viscous, the wall
    shear magnitude ``tau_w`` and ``y_plus`` of the first cell centre
    (``sqrt(tau_w rho_w) y / mu_w``, wall distance ``y`` of that centre)."""
    flow = case.flow
    out = dict(surface(U, grid, flow))
    p, S, shear = (np.asarray(a) for a in wall_loads(U, grid, flow))
    out["p"] = p + 1.0 / flow.gamma
    if flow.inviscid:
        return out
    atlas = swept_atlas(grid, flow)
    rows = Rows(atlas.components)
    cells = atlas.walls.cell
    area = np.linalg.norm(S, axis=0)
    tau = np.linalg.norm(shear, axis=0) / area
    rho, _, pw = (np.asarray(a) for a in conservative_to_primitive(jnp.asarray(U)[:rows.n_flow], flow.gamma,
                                                                    atlas.components))
    rho_w, p_w = rho.ravel()[cells], pw.ravel()[cells]
    mu_w = np.asarray(Viscosity.of(flow)(jnp.asarray(flow.gamma * p_w / rho_w)))
    out["tau_w"] = tau
    if distance is not None:
        y = np.asarray(distance).ravel()[cells]
        out["y_plus"] = np.sqrt(tau * rho_w) * y / mu_w
    return out
