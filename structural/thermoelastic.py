"""Milestone 08: Axisymmetric thick-walled thermo-elastic structural solver (SI)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reduced_order_models.integrated import Engine1DResult
from thermal.heat_transfer import ThermalWallProfile


@dataclass(frozen=True)
class CylinderStressResult:
    """Radial stress distributions across a cylindrical wall thickness."""

    r_m: np.ndarray
    sigma_r_pa: np.ndarray
    sigma_theta_pa: np.ndarray
    sigma_z_pa: np.ndarray
    sigma_vm_pa: np.ndarray
    max_vm_mpa: float


@dataclass(frozen=True)
class NozzleStructuralProfile:
    """Axial structural load transfer from gas pressure + thermal wall gradient."""

    x_m: np.ndarray
    delta_t_wall_k: np.ndarray
    hoop_pressure_mpa: np.ndarray
    max_von_mises_mpa: np.ndarray
    yield_strength_mpa: np.ndarray
    elastic_safety_factor: np.ndarray
    peak_vm_mpa: float
    min_safety_factor: float


def grcop84_yield_strength_mpa(temp_k: np.ndarray | float) -> np.ndarray | float:
    """Approximate GRCop-84 0.2% yield strength [MPa] vs T (NASA/TM-2005-213566)."""
    # ~360 MPa at 300 K dropping cleanly to ~210 MPa at 950 K
    sy = 360.0 - 0.23 * np.maximum(0.0, np.asarray(temp_k) - 300.0)
    sy_clamped = np.clip(sy, 120.0, 400.0)
    return float(sy_clamped) if np.isscalar(temp_k) else sy_clamped


def solve_thick_cylinder_thermoelastic(
    r_inner_m: float,
    r_outer_m: float,
    p_inner_pa: float,
    p_outer_pa: float,
    t_inner_k: float,
    t_outer_k: float,
    e_modulus_pa: float = 125.0e9,
    nu: float = 0.34,
    alpha_k: float = 1.66e-5,
    n_radial: int = 41,
) -> CylinderStressResult:
    """Solve exact Lame pressure + Timoshenko-Goodier axisymmetric thermal stresses."""
    if r_inner_m <= 0.0 or r_outer_m <= r_inner_m:
        raise ValueError("Need 0 < r_inner_m < r_outer_m.")
    if not (0.0 < nu < 0.5) or e_modulus_pa <= 0.0:
        raise ValueError("Invalid elastic constants.")

    a, b = r_inner_m, r_outer_m
    r = np.linspace(a, b, n_radial)
    denom = b * b - a * a

    # 1. Lame mechanical pressure stresses (open-end axial equilibrium ignored or thin-liner axial p=0)
    term_const = (a * a * p_inner_pa - b * b * p_outer_pa) / denom
    term_r2 = (a * a * b * b * (p_inner_pa - p_outer_pa)) / (r * r * denom)
    sr_p = term_const - term_r2
    st_p = term_const + term_r2
    sz_p = np.zeros_like(r)

    # 2. Logarithmic steady-state radial temperature field
    temp_r = t_inner_k - (t_inner_k - t_outer_k) * (np.log(r / a) / np.log(b / a))
    dt_r = temp_r - t_outer_k

    # Cumulative integral int_a^r dT(rho)*rho drho via trapezoidal rule
    integrand = dt_r * r
    cum_int = np.zeros_like(r)
    cum_int[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(r))
    total_int = cum_int[-1]

    coef = (alpha_k * e_modulus_pa) / (1.0 - nu)
    sr_t = coef / (r * r) * (((r * r - a * a) / denom) * total_int - cum_int)
    st_t = coef / (r * r) * (((r * r + a * a) / denom) * total_int + cum_int - dt_r * r * r)
    sz_t = coef * ((2.0 / denom) * total_int - dt_r)

    sr = sr_p + sr_t
    st = st_p + st_t
    sz = sz_p + sz_t
    vm = np.sqrt(0.5 * ((sr - st) ** 2 + (st - sz) ** 2 + (sz - sr) ** 2))

    return CylinderStressResult(
        r_m=r,
        sigma_r_pa=sr,
        sigma_theta_pa=st,
        sigma_z_pa=sz,
        sigma_vm_pa=vm,
        max_vm_mpa=float(np.max(vm) / 1.0e6),
    )


def analyze_nozzle_structure(
    engine: Engine1DResult,
    thermal: ThermalWallProfile,
    p_coolant_pa: float = 9.0e6,
) -> NozzleStructuralProfile:
    """Evaluate coupled pressure + thermal stresses along the entire nozzle liner."""
    n = len(thermal.x_m)
    hoop_p = np.empty(n)
    max_vm = np.empty(n)

    for i in range(n):
        res = solve_thick_cylinder_thermoelastic(
            r_inner_m=float(thermal.r_inner_m[i]),
            r_outer_m=float(thermal.r_outer_m[i]),
            p_inner_pa=float(engine.flow.p_pa[i]),
            p_outer_pa=p_coolant_pa,
            t_inner_k=float(thermal.t_wall_hot_k[i]),
            t_outer_k=float(thermal.t_wall_cold_k[i]),
        )
        # Mechanical hoop stress at inner surface (for comparison against total thermal+pressure)
        a, b = float(thermal.r_inner_m[i]), float(thermal.r_outer_m[i])
        pi, po = float(engine.flow.p_pa[i]), p_coolant_pa
        hoop_p[i] = ((a * a * pi - b * b * po + b * b * (pi - po)) / (b * b - a * a)) / 1.0e6
        max_vm[i] = res.max_vm_mpa

    sy = grcop84_yield_strength_mpa(thermal.t_wall_hot_k)
    sf = sy / np.maximum(max_vm, 1.0e-6)

    return NozzleStructuralProfile(
        x_m=thermal.x_m.copy(),
        delta_t_wall_k=thermal.t_wall_hot_k - thermal.t_wall_cold_k,
        hoop_pressure_mpa=hoop_p,
        max_von_mises_mpa=max_vm,
        yield_strength_mpa=sy,
        elastic_safety_factor=sf,
        peak_vm_mpa=float(np.max(max_vm)),
        min_safety_factor=float(np.min(sf)),
    )
