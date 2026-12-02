"""Milestone 06 integrated reduced-order engine pipeline (CEA -> Chamber -> 1D Nozzle)."""

from __future__ import annotations

from dataclasses import dataclass

from reduced_order_models.chamber import ChamberState, solve_chamber
from reduced_order_models.nozzle_1d import Nozzle1DSolution, RaoBellNozzle, build_rao_bell, solve_nozzle_1d
from thermochemistry.cea_runner import CEAResult, FrozenMode, run_cea

BAR_TO_PA = 1.0e5


@dataclass(frozen=True)
class EngineConfig:
    """Complete input specification for an integrated 0D/1D rocket engine run."""

    ox: str = "LOX"
    fuel: str = "CH4"
    pc_bar: float = 70.0
    mr: float = 3.5
    eps: float = 40.0
    frozen_mode: FrozenMode = "shifting"
    throat_diameter_m: float = 0.150
    contraction_ratio: float = 3.5
    l_star_m: float = 1.0
    eta_cstar: float = 1.0
    bell_fraction: float = 0.80
    theta_n_deg: float = 33.0
    theta_e_deg: float = 7.5
    p_ambient_pa: float = 0.0


@dataclass(frozen=True)
class Engine1DResult:
    """Coupled thermochemical, chamber, and quasi-1D nozzle solution."""

    config: EngineConfig
    cea: CEAResult
    chamber: ChamberState
    nozzle: RaoBellNozzle
    flow: Nozzle1DSolution


def run_engine_1d(config: EngineConfig | None = None) -> Engine1DResult:
    """Execute Milestone 01 -> 02 -> 03 end-to-end with unit-consistent data transfer."""
    cfg = config or EngineConfig()
    cea = run_cea(
        ox=cfg.ox,
        fuel=cfg.fuel,
        pc_bar=cfg.pc_bar,
        mr=cfg.mr,
        eps=cfg.eps,
        frozen_mode=cfg.frozen_mode,
    )
    chamber = solve_chamber(
        cea,
        throat_diameter_m=cfg.throat_diameter_m,
        contraction_ratio=cfg.contraction_ratio,
        l_star_m=cfg.l_star_m,
        eta_cstar=cfg.eta_cstar,
    )
    nozzle = build_rao_bell(
        throat_diameter_m=cfg.throat_diameter_m,
        contraction_ratio=cfg.contraction_ratio,
        expansion_ratio=cfg.eps,
        bell_fraction=cfg.bell_fraction,
        theta_n_deg=cfg.theta_n_deg,
        theta_e_deg=cfg.theta_e_deg,
    )
    # Use frozen throat gamma when chamber-frozen mode is requested; otherwise equilibrium gamma_c
    gamma_1d = cea.gamma_throat if cfg.frozen_mode == "chamber" else cea.gamma_chamber
    mw_1d = cea.mw_throat_g_mol if cfg.frozen_mode == "chamber" else cea.mw_chamber_g_mol

    flow = solve_nozzle_1d(
        nozzle,
        p0_pa=cfg.pc_bar * BAR_TO_PA,
        t0_k=cea.tc_k,
        gamma=gamma_1d,
        mw_g_mol=mw_1d,
        p_ambient_pa=cfg.p_ambient_pa,
    )
    return Engine1DResult(config=cfg, cea=cea, chamber=chamber, nozzle=nozzle, flow=flow)
