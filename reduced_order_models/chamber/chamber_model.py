"""0D / quasi-1D combustion chamber thermodynamic and sizing model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cantera as ct
from scipy.optimize import brentq

from thermochemistry.cea_runner import CEAResult

R_UNIVERSAL = 8314.462618  # J / (kmol * K)
BAR_TO_PA = 1.0e5


@dataclass(frozen=True)
class ChamberState:
    """Combustion chamber sizing, mass balance, and thermodynamic state (SI)."""

    throat_diameter_m: float
    throat_area_m2: float
    contraction_ratio: float
    chamber_area_m2: float
    chamber_diameter_m: float
    l_star_m: float
    chamber_volume_m3: float
    eta_cstar: float
    cstar_actual_m_s: float
    mdot_total_kg_s: float
    mdot_ox_kg_s: float
    mdot_fuel_kg_s: float
    p0_chamber_bar: float
    p_static_chamber_bar: float
    p_injector_bar: float
    t0_chamber_k: float
    t_static_chamber_k: float
    rho_chamber_kg_m3: float
    velocity_chamber_m_s: float
    mach_chamber: float
    residence_time_s: float


def _solve_subsonic_mach(area_ratio: float, gamma: float) -> float:
    """Solve subsonic root M in (0, 1) of isentropic A/A* = f(M, gamma)."""
    if area_ratio == 1.0:
        return 1.0

    def residual(mach: float) -> float:
        term = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * mach * mach)
        return (1.0 / mach) * (term ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))) - area_ratio

    return float(brentq(residual, 1.0e-7, 1.0 - 1.0e-9))


def solve_chamber(
    cea_res: CEAResult,
    throat_diameter_m: float = 0.150,
    contraction_ratio: float = 3.5,
    l_star_m: float = 1.0,
    eta_cstar: float = 1.0,
) -> ChamberState:
    """Size a cylindrical combustion chamber and compute mass/momentum balance.

    Assumptions:
    - CEA pc_bar represents nozzle-inlet stagnation pressure P0,c.
    - Choked throat mass flow follows mdot = P0,c * At / (eta_c* * c*).
    - Chamber Mach number at nozzle inlet comes from 1D isentropic A_c/A_t.
    - Injector face pressure follows frictionless constant-area momentum
      balance with negligible axial injection momentum: P_inj = P2 * (1 + gamma * M_c^2).
    """
    if throat_diameter_m <= 0.0:
        raise ValueError(f"throat_diameter_m must be > 0, got {throat_diameter_m}")
    if contraction_ratio < 1.0:
        raise ValueError(f"contraction_ratio must be >= 1.0, got {contraction_ratio}")
    if l_star_m <= 0.0:
        raise ValueError(f"l_star_m must be > 0, got {l_star_m}")
    if not (0.0 < eta_cstar <= 1.0):
        raise ValueError(f"eta_cstar must be in (0, 1], got {eta_cstar}")

    throat_area = 0.25 * math.pi * throat_diameter_m**2
    chamber_area = contraction_ratio * throat_area
    chamber_diameter = math.sqrt(4.0 * chamber_area / math.pi)
    chamber_volume = l_star_m * throat_area

    cstar_actual = eta_cstar * cea_res.cstar_m_s
    p0_pa = cea_res.pc_bar * BAR_TO_PA
    mdot_total = (p0_pa * throat_area) / cstar_actual
    mdot_ox = mdot_total * (cea_res.mr / (1.0 + cea_res.mr))
    mdot_fuel = mdot_total / (1.0 + cea_res.mr)

    gam = cea_res.gamma_chamber
    mach_c = _solve_subsonic_mach(contraction_ratio, gam)
    isentropic_t_ratio = 1.0 + 0.5 * (gam - 1.0) * mach_c * mach_c
    t_static_k = cea_res.tc_k / isentropic_t_ratio
    p_static_pa = p0_pa / (isentropic_t_ratio ** (gam / (gam - 1.0)))
    p_inj_pa = p_static_pa * (1.0 + gam * mach_c * mach_c)

    r_specific = R_UNIVERSAL / cea_res.mw_chamber_g_mol
    rho_c = p_static_pa / (r_specific * t_static_k)
    velocity_c = mach_c * math.sqrt(gam * r_specific * t_static_k)
    residence_time = (rho_c * chamber_volume) / mdot_total

    return ChamberState(
        throat_diameter_m=float(throat_diameter_m),
        throat_area_m2=throat_area,
        contraction_ratio=float(contraction_ratio),
        chamber_area_m2=chamber_area,
        chamber_diameter_m=chamber_diameter,
        l_star_m=float(l_star_m),
        chamber_volume_m3=chamber_volume,
        eta_cstar=float(eta_cstar),
        cstar_actual_m_s=cstar_actual,
        mdot_total_kg_s=mdot_total,
        mdot_ox_kg_s=mdot_ox,
        mdot_fuel_kg_s=mdot_fuel,
        p0_chamber_bar=cea_res.pc_bar,
        p_static_chamber_bar=p_static_pa / BAR_TO_PA,
        p_injector_bar=p_inj_pa / BAR_TO_PA,
        t0_chamber_k=cea_res.tc_k,
        t_static_chamber_k=t_static_k,
        rho_chamber_kg_m3=rho_c,
        velocity_chamber_m_s=velocity_c,
        mach_chamber=mach_c,
        residence_time_s=residence_time,
    )


def cross_check_cantera_gas(
    pc_bar: float = 70.0,
    mr: float = 3.5,
    t_reactants_k: float = 298.15,
    mechanism: str = "gri30.yaml",
) -> dict[str, float]:
    """Independent adiabatic HP-equilibrium check for gaseous O2/CH4 using Cantera."""
    if pc_bar <= 0.0 or mr <= 0.0 or t_reactants_k <= 0.0:
        raise ValueError("pc_bar, mr, and t_reactants_k must all be positive.")

    gas = ct.Solution(mechanism)
    gas.TPY = t_reactants_k, pc_bar * BAR_TO_PA, {"O2": mr, "CH4": 1.0}
    gas.equilibrate("HP")
    return {
        "tc_k": float(gas.T),
        "mw_g_mol": float(gas.mean_molecular_weight),
        "gamma_frozen": float(gas.cp_mass / gas.cv_mass),
        "rho_kg_m3": float(gas.density),
    }
