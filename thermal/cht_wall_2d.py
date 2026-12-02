"""Milestone 07: 2D axisymmetric steady solid-wall heat conduction solver (CHT)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class SolidWall2DResult:
    """2D (x, r) solid wall temperature field and boundary heat balance."""

    x_m: np.ndarray
    r_m: np.ndarray
    t_field_k: np.ndarray
    q_gas_w: float
    q_coolant_w: float
    energy_imbalance_pct: float


def solve_solid_wall_2d(
    length_m: float,
    r_inner_m: float,
    r_outer_m: float,
    k_w_mk: float,
    h_gas_w_m2k: float,
    t_gas_k: float,
    h_coolant_w_m2k: float,
    t_coolant_k: float,
    nx: int = 40,
    nr: int = 20,
) -> SolidWall2DResult:
    """Solve div(k grad T) = 0 on a 2D axisymmetric annular cylinder wall.

    Uses cell-centered finite-volume discretization with Robin convective BCs
    at r = r_inner and r = r_outer, and insulated axial ends (dT/dx = 0).
    """
    if min(length_m, r_inner_m, k_w_mk, h_gas_w_m2k, h_coolant_w_m2k) <= 0.0 or r_outer_m <= r_inner_m:
        raise ValueError("Invalid cylinder geometry or thermal parameters.")

    dx = length_m / nx
    dr = (r_outer_m - r_inner_m) / nr
    x = np.linspace(0.5 * dx, length_m - 0.5 * dx, nx)
    r = np.linspace(r_inner_m + 0.5 * dr, r_outer_m - 0.5 * dr, nr)

    n = nx * nr
    a_mat = lil_matrix((n, n), dtype=float)
    b_vec = np.zeros(n, dtype=float)

    def idx(ix: int, ir: int) -> int:
        return ix * nr + ir

    for ix in range(nx):
        for ir in range(nr):
            p = idx(ix, ir)
            rc = r[ir]
            diag = 0.0

            # Axial conduction (insulated at x=0 and x=L)
            if ix > 0:
                aw = k_w_mk * rc * dr / dx
                a_mat[p, idx(ix - 1, ir)] = -aw
                diag += aw
            if ix < nx - 1:
                ae = k_w_mk * rc * dr / dx
                a_mat[p, idx(ix + 1, ir)] = -ae
                diag += ae

            # Inner radial face (gas Robin BC at r_inner or interior conduction)
            r_minus = rc - 0.5 * dr
            if ir > 0:
                as_ = k_w_mk * r_minus * dx / dr
                a_mat[p, idx(ix, ir - 1)] = -as_
                diag += as_
            else:
                u_in = 1.0 / (1.0 / h_gas_w_m2k + 0.5 * dr / k_w_mk)
                a_in = u_in * r_inner_m * dx
                diag += a_in
                b_vec[p] += a_in * t_gas_k

            # Outer radial face (coolant Robin BC at r_outer or interior conduction)
            r_plus = rc + 0.5 * dr
            if ir < nr - 1:
                an = k_w_mk * r_plus * dx / dr
                a_mat[p, idx(ix, ir + 1)] = -an
                diag += an
            else:
                u_out = 1.0 / (1.0 / h_coolant_w_m2k + 0.5 * dr / k_w_mk)
                a_out = u_out * r_outer_m * dx
                diag += a_out
                b_vec[p] += a_out * t_coolant_k

            a_mat[p, p] = diag

    t_flat = spsolve(a_mat.tocsr(), b_vec)
    t_field = t_flat.reshape((nx, nr))

    # Integrate full 2*pi azimuthal energy flux at inner and outer surfaces
    u_in = 1.0 / (1.0 / h_gas_w_m2k + 0.5 * dr / k_w_mk)
    u_out = 1.0 / (1.0 / h_coolant_w_m2k + 0.5 * dr / k_w_mk)
    q_gas = float(2.0 * np.pi * r_inner_m * dx * np.sum(u_in * (t_gas_k - t_field[:, 0])))
    q_cool = float(2.0 * np.pi * r_outer_m * dx * np.sum(u_out * (t_field[:, -1] - t_coolant_k)))
    imbalance = 100.0 * abs(q_gas - q_cool) / max(abs(q_gas), 1e-12)

    return SolidWall2DResult(
        x_m=x,
        r_m=r,
        t_field_k=t_field,
        q_gas_w=q_gas,
        q_coolant_w=q_cool,
        energy_imbalance_pct=imbalance,
    )
