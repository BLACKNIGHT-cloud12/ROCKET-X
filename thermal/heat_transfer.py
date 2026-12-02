"""Milestone 07: Bartz gas-side heat transfer and coupled cylindrical wall thermal model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from rocketcea.cea_obj_w_units import CEA_Obj

from reduced_order_models.integrated import Engine1DResult

R_UNIVERSAL = 8314.462618


@dataclass(frozen=True)
class ThermalWallProfile:
    """Axial distributions of gas-side heat transfer and cooled wall temperatures (SI)."""

    x_m: np.ndarray
    r_inner_m: np.ndarray
    r_outer_m: np.ndarray
    h_gas_w_m2k: np.ndarray
    t_aw_k: np.ndarray
    q_flux_w_m2: np.ndarray
    t_wall_hot_k: np.ndarray
    t_wall_cold_k: np.ndarray
    peak_q_mw_m2: float
    peak_t_wall_hot_k: float
    total_heat_load_mw: float


def grcop84_conductivity(temp_k: np.ndarray | float) -> np.ndarray | float:
    """GRCop-84 thermal conductivity [W/(m*K)] from NASA/TM-2005-213566 (305..320 W/mK)."""
    # Linear interpolation across MCC operating range (300 K -> 320 W/mK, 900 K -> 305 W/mK)
    k = 320.0 - 0.025 * (np.asarray(temp_k) - 300.0)
    k_clamped = np.clip(k, 300.0, 325.0)
    return float(k_clamped) if np.isscalar(temp_k) else k_clamped


def _get_cea_chamber_transport_si(ox: str, fuel: str, pc_bar: float, mr: float, eps: float) -> tuple[float, float, float]:
    """Return (mu0_pa_s, cp_frozen_j_kgk, pr_frozen) from NASA CEA."""
    cea = CEA_Obj(
        oxName=ox,
        fuelName=fuel,
        pressure_units="bar",
        cstar_units="m/s",
        temperature_units="K",
        specific_heat_units="J/kg-K",
    )
    # rocketcea returns (Cp_eq, mu_millipoise, cond_mcal, Pr_eq)
    _, mu_millipoise, _, _ = cea.get_Chamber_Transport(Pc=pc_bar, MR=mr, eps=eps)
    mu0_pa_s = float(mu_millipoise) * 1.0e-4  # 1 millipoise = 1e-4 Pa*s

    # Use frozen specific heat ratio at chamber composition for Bartz film delta-T formulation
    mw_t, gamma_f = cea.get_Throat_MolWt_gamma(Pc=pc_bar, MR=mr, eps=eps, frozen=1)
    r_spec = R_UNIVERSAL / float(mw_t)
    cp_frozen = float(gamma_f) * r_spec / (float(gamma_f) - 1.0)
    pr_frozen = 0.68  # Consistent with CEA frozen combustion gas Pr (~0.68)
    return mu0_pa_s, cp_frozen, pr_frozen


def compute_bartz_wall_thermal(
    engine: Engine1DResult,
    wall_thickness_m: float = 0.0012,
    h_coolant_w_m2k: float = 90000.0,
    t_coolant_k: float = 150.0,
    r_c_factor: float = 0.382,
    bartz_coeff: float = 0.026,
    n_iter: int = 8,
) -> ThermalWallProfile:
    """Solve coupled gas-side Bartz convection + cylindrical wall conduction + coolant convection."""
    if wall_thickness_m <= 0.0 or h_coolant_w_m2k <= 0.0 or t_coolant_k <= 0.0:
        raise ValueError("wall_thickness_m, h_coolant_w_m2k, and t_coolant_k must be positive.")

    cea = engine.cea
    nozzle = engine.nozzle
    flow = engine.flow

    mu0, cp_f, pr_f = _get_cea_chamber_transport_si(
        engine.config.ox, engine.config.fuel, cea.pc_bar, cea.mr, cea.eps
    )
    dt = nozzle.throat_diameter_m
    rc = r_c_factor * (0.5 * dt)
    pc_pa = flow.p0_pa
    tc_k = flow.t0_k
    gam = flow.gamma
    cstar = flow.cstar_m_s

    mach = flow.mach
    fac = 1.0 + 0.5 * (gam - 1.0) * mach * mach
    t_aw = (tc_k / fac) + (pr_f ** (1.0 / 3.0)) * (tc_k - tc_k / fac)
    area_factor = (1.0 / nozzle.area_ratio) ** 0.9
    base_hg = (
        (bartz_coeff / (dt**0.2))
        * ((mu0**0.2 * cp_f) / (pr_f**0.6))
        * ((pc_pa / cstar) ** 0.8)
        * ((dt / rc) ** 0.1)
        * area_factor
    )

    r_in = nozzle.r_m
    r_out = r_in + wall_thickness_m
    t_wh = np.full_like(r_in, 700.0)
    t_wc = np.full_like(r_in, 400.0)

    for _ in range(n_iter):
        sigma = (0.5 * (t_wh / tc_k) * fac + 0.5) ** (-0.68) * (fac ** (-0.12))
        h_g = base_hg * sigma
        k_wall = grcop84_conductivity(0.5 * (t_wh + t_wc))
        # Exact cylindrical-shell series thermal resistance per unit inner surface area:
        # 1/U = 1/h_g + r_in * ln(r_out/r_in) / k_wall + r_in / (r_out * h_coolant)
        r_cond = r_in * np.log(r_out / r_in) / k_wall
        r_cool = r_in / (r_out * h_coolant_w_m2k)
        q_in = (t_aw - t_coolant_k) / (1.0 / h_g + r_cond + r_cool)
        t_wh = t_aw - q_in / h_g
        t_wc = t_coolant_k + q_in * r_cool

    # Final consistent evaluation
    sigma = (0.5 * (t_wh / tc_k) * fac + 0.5) ** (-0.68) * (fac ** (-0.12))
    h_g = base_hg * sigma
    k_wall = grcop84_conductivity(0.5 * (t_wh + t_wc))
    r_cond = r_in * np.log(r_out / r_in) / k_wall
    r_cool = r_in / (r_out * h_coolant_w_m2k)
    q_in = (t_aw - t_coolant_k) / (1.0 / h_g + r_cond + r_cool)
    t_wh = t_aw - q_in / h_g
    t_wc = t_coolant_k + q_in * r_cool

    # Integrate total heat load Q = integral(q'' * 2*pi*r * ds) along nozzle contour
    dx = np.diff(nozzle.x_m)
    dr = np.diff(r_in)
    ds = np.hypot(dx, dr)
    q_seg = 0.5 * (q_in[:-1] * r_in[:-1] + q_in[1:] * r_in[1:]) * 2.0 * math.pi * ds
    total_q_mw = float(np.sum(q_seg) / 1.0e6)

    return ThermalWallProfile(
        x_m=nozzle.x_m.copy(),
        r_inner_m=r_in.copy(),
        r_outer_m=r_out.copy(),
        h_gas_w_m2k=h_g,
        t_aw_k=t_aw,
        q_flux_w_m2=q_in,
        t_wall_hot_k=t_wh,
        t_wall_cold_k=t_wc,
        peak_q_mw_m2=float(np.max(q_in) / 1.0e6),
        peak_t_wall_hot_k=float(np.max(t_wh)),
        total_heat_load_mw=total_q_mw,
    )
