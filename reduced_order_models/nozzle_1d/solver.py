"""Independent quasi-1D compressible nozzle solver with normal-shock capturing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from reduced_order_models.nozzle_1d.geometry import RaoBellNozzle

R_UNIVERSAL = 8314.462618  # J / (kmol * K)
G0 = 9.80665  # m / s^2


@dataclass(frozen=True)
class Nozzle1DSolution:
    """Quasi-1D flow profiles and integrated performance metrics (SI)."""

    regime: str
    p0_pa: float
    t0_k: float
    p_ambient_pa: float
    gamma: float
    mw_g_mol: float
    mdot_kg_s: float
    thrust_n: float
    isp_s: float
    cf: float
    cstar_m_s: float
    mach_exit: float
    p_exit_pa: float
    t_exit_k: float
    v_exit_m_s: float
    shock_present: bool
    shock_x_m: float | None
    shock_area_ratio: float | None
    shock_mach_upstream: float | None
    p0_ratio_across_shock: float
    separation_likely: bool
    x_m: np.ndarray
    mach: np.ndarray
    p_pa: np.ndarray
    t_k: np.ndarray
    rho_kg_m3: np.ndarray
    v_m_s: np.ndarray


def area_mach_ratio(mach: float, gamma: float) -> float:
    """Isentropic area ratio A/A* as a function of Mach number and gamma."""
    term = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * mach * mach)
    return (1.0 / mach) * (term ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))


def solve_mach_from_area_ratio(area_ratio: float, gamma: float, supersonic: bool) -> float:
    """Solve subsonic or supersonic root of A/A* = area_ratio."""
    if area_ratio < 1.0 - 1.0e-12:
        raise ValueError(f"area_ratio must be >= 1.0, got {area_ratio}")
    if area_ratio <= 1.0 + 1.0e-12:
        return 1.0

    def residual(mach: float) -> float:
        return area_mach_ratio(mach, gamma) - area_ratio

    if not supersonic:
        m_low = min(1.0e-7, 0.05 / area_ratio)
        return float(brentq(residual, m_low, 1.0 - 1.0e-10))

    m_high = 20.0
    while area_mach_ratio(m_high, gamma) <= area_ratio:
        m_high *= 2.0
    return float(brentq(residual, 1.0 + 1.0e-10, m_high))


def normal_shock_ratios(m1: float, gamma: float) -> tuple[float, float, float]:
    """Return (M2, p2/p1, p02/p01) across a normal shock at upstream Mach m1 >= 1."""
    m1_sq = m1 * m1
    m2_sq = ((gamma - 1.0) * m1_sq + 2.0) / (2.0 * gamma * m1_sq - (gamma - 1.0))
    p2_p1 = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (m1_sq - 1.0)
    p02_p01 = (
        (((gamma + 1.0) * m1_sq) / ((gamma - 1.0) * m1_sq + 2.0)) ** (gamma / (gamma - 1.0))
        * ((gamma + 1.0) / (2.0 * gamma * m1_sq - (gamma - 1.0))) ** (1.0 / (gamma - 1.0))
    )
    return math.sqrt(m2_sq), p2_p1, p02_p01


def _exit_pressure_for_shock_at(eps_shock: float, eps_exit: float, p0_pa: float, gamma: float) -> float:
    """Subsonic exit static pressure given a normal shock at area ratio eps_shock."""
    m1 = solve_mach_from_area_ratio(eps_shock, gamma, supersonic=True)
    _, _, p02_p01 = normal_shock_ratios(m1, gamma)
    p02_pa = p0_pa * p02_p01
    # Conservation of mass at constant T0 gives A2* = At * (p01 / p02)
    a_exit_over_a2_star = eps_exit * p02_p01
    m_exit = solve_mach_from_area_ratio(a_exit_over_a2_star, gamma, supersonic=False)
    return p02_pa * (1.0 + 0.5 * (gamma - 1.0) * m_exit * m_exit) ** (-gamma / (gamma - 1.0))


def solve_nozzle_1d(
    nozzle: RaoBellNozzle,
    p0_pa: float,
    t0_k: float,
    gamma: float,
    mw_g_mol: float,
    p_ambient_pa: float = 0.0,
) -> Nozzle1DSolution:
    """Solve quasi-1D calorically perfect compressible flow through nozzle contour."""
    if p0_pa <= 0.0 or t0_k <= 0.0 or mw_g_mol <= 0.0:
        raise ValueError("p0_pa, t0_k, and mw_g_mol must be positive.")
    if gamma <= 1.0:
        raise ValueError(f"gamma must be > 1.0, got {gamma}")
    if p_ambient_pa < 0.0 or p_ambient_pa > p0_pa:
        raise ValueError(f"p_ambient_pa must lie in [0, p0_pa], got {p_ambient_pa}")

    r_spec = R_UNIVERSAL / mw_g_mol
    vandenkerckhove = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    cstar = math.sqrt(r_spec * t0_k) / vandenkerckhove

    n_pts = len(nozzle.x_m)
    i_th = nozzle.throat_index
    eps_exit = float(nozzle.area_ratio[-1])

    # Zero-flow trivial limit
    if p_ambient_pa == p0_pa:
        zeros = np.zeros(n_pts, dtype=float)
        rho0 = p0_pa / (r_spec * t0_k)
        return Nozzle1DSolution(
            regime="no_flow",
            p0_pa=p0_pa,
            t0_k=t0_k,
            p_ambient_pa=p_ambient_pa,
            gamma=gamma,
            mw_g_mol=mw_g_mol,
            mdot_kg_s=0.0,
            thrust_n=0.0,
            isp_s=0.0,
            cf=0.0,
            cstar_m_s=cstar,
            mach_exit=0.0,
            p_exit_pa=p0_pa,
            t_exit_k=t0_k,
            v_exit_m_s=0.0,
            shock_present=False,
            shock_x_m=None,
            shock_area_ratio=None,
            shock_mach_upstream=None,
            p0_ratio_across_shock=1.0,
            separation_likely=False,
            x_m=nozzle.x_m.copy(),
            mach=zeros,
            p_pa=np.full(n_pts, p0_pa),
            t_k=np.full(n_pts, t0_k),
            rho_kg_m3=np.full(n_pts, rho0),
            v_m_s=zeros,
        )

    # Critical exit pressures separating compressible nozzle regimes
    m_e_sub = solve_mach_from_area_ratio(eps_exit, gamma, supersonic=False)
    p_e1 = p0_pa * (1.0 + 0.5 * (gamma - 1.0) * m_e_sub * m_e_sub) ** (-gamma / (gamma - 1.0))

    m_e_sup = solve_mach_from_area_ratio(eps_exit, gamma, supersonic=True)
    p_e_design = p0_pa * (1.0 + 0.5 * (gamma - 1.0) * m_e_sup * m_e_sup) ** (-gamma / (gamma - 1.0))
    _, p2_p1_exit, _ = normal_shock_ratios(m_e_sup, gamma)
    p_e2 = p_e_design * p2_p1_exit

    mach_arr = np.empty(n_pts, dtype=float)
    p0_local = np.full(n_pts, p0_pa, dtype=float)

    shock_present = False
    shock_x: float | None = None
    shock_eps: float | None = None
    shock_m1: float | None = None
    p0_ratio = 1.0

    if p_ambient_pa >= p_e1:
        regime = "unchoked_subsonic"
        m_exit_actual = math.sqrt((2.0 / (gamma - 1.0)) * ((p0_pa / p_ambient_pa) ** ((gamma - 1.0) / gamma) - 1.0))
        a_eff_star = nozzle.exit_area_m2 / area_mach_ratio(m_exit_actual, gamma)
        for i, area in enumerate(nozzle.area_m2):
            mach_arr[i] = solve_mach_from_area_ratio(area / a_eff_star, gamma, supersonic=False)
    elif p_ambient_pa >= p_e2:
        regime = "overexpanded_internal_shock"
        shock_present = True
        shock_eps = float(
            brentq(
                lambda eps_s: _exit_pressure_for_shock_at(eps_s, eps_exit, p0_pa, gamma) - p_ambient_pa,
                1.0,
                eps_exit,
            )
        )
        shock_x = float(np.interp(shock_eps, nozzle.area_ratio[i_th:], nozzle.x_m[i_th:]))
        shock_m1 = solve_mach_from_area_ratio(shock_eps, gamma, supersonic=True)
        _, _, p0_ratio = normal_shock_ratios(shock_m1, gamma)

        for i, ar in enumerate(nozzle.area_ratio):
            if i < i_th:
                mach_arr[i] = solve_mach_from_area_ratio(ar, gamma, supersonic=False)
            elif nozzle.x_m[i] < shock_x:
                mach_arr[i] = solve_mach_from_area_ratio(ar, gamma, supersonic=True)
            else:
                p0_local[i] = p0_pa * p0_ratio
                mach_arr[i] = solve_mach_from_area_ratio(ar * p0_ratio, gamma, supersonic=False)
    else:
        if p_ambient_pa > p_e_design * (1.0 + 1.0e-3):
            regime = "overexpanded_external"
        elif p_ambient_pa >= p_e_design * (1.0 - 1.0e-3):
            regime = "design"
        else:
            regime = "underexpanded"
        for i, ar in enumerate(nozzle.area_ratio):
            mach_arr[i] = solve_mach_from_area_ratio(ar, gamma, supersonic=(i > i_th))

    t_arr = t0_k / (1.0 + 0.5 * (gamma - 1.0) * mach_arr * mach_arr)
    p_arr = p0_local * (t_arr / t0_k) ** (gamma / (gamma - 1.0))
    rho_arr = p_arr / (r_spec * t_arr)
    v_arr = mach_arr * np.sqrt(gamma * r_spec * t_arr)

    p_exit = float(p_arr[-1])
    v_exit = float(v_arr[-1])
    mdot = float(rho_arr[-1] * nozzle.exit_area_m2 * v_exit)
    thrust = mdot * v_exit + (p_exit - p_ambient_pa) * nozzle.exit_area_m2
    isp = thrust / (mdot * G0)
    cf = thrust / (p0_pa * nozzle.throat_area_m2)
    sep_likely = bool(p_ambient_pa > 0.0 and (p_exit / p_ambient_pa) < 0.40)

    return Nozzle1DSolution(
        regime=regime,
        p0_pa=p0_pa,
        t0_k=t0_k,
        p_ambient_pa=p_ambient_pa,
        gamma=gamma,
        mw_g_mol=mw_g_mol,
        mdot_kg_s=mdot,
        thrust_n=thrust,
        isp_s=isp,
        cf=cf,
        cstar_m_s=cstar,
        mach_exit=float(mach_arr[-1]),
        p_exit_pa=p_exit,
        t_exit_k=float(t_arr[-1]),
        v_exit_m_s=v_exit,
        shock_present=shock_present,
        shock_x_m=shock_x,
        shock_area_ratio=shock_eps,
        shock_mach_upstream=shock_m1,
        p0_ratio_across_shock=p0_ratio,
        separation_likely=sep_likely,
        x_m=nozzle.x_m.copy(),
        mach=mach_arr,
        p_pa=p_arr,
        t_k=t_arr,
        rho_kg_m3=rho_arr,
        v_m_s=v_arr,
    )
