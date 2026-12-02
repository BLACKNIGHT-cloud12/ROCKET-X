"""Minimal SI-unit wrapper around NASA CEA (via rocketcea) for ROCKET-X."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Literal

from rocketcea.cea_obj_w_units import CEA_Obj

FrozenMode = Literal["shifting", "throat", "chamber"]

_FROZEN_FLAGS: dict[FrozenMode, tuple[int, int]] = {
    "shifting": (0, 0),
    "throat": (1, 1),
    "chamber": (1, 0),
}


@dataclass(frozen=True)
class CEAResult:
    """Equilibrium or frozen rocket performance state in explicit SI units."""

    ox: str
    fuel: str
    pc_bar: float
    mr: float
    eps: float
    frozen_mode: FrozenMode
    tc_k: float
    t_throat_k: float
    t_exit_k: float
    cstar_m_s: float
    isp_vac_s: float
    mach_exit: float
    pc_over_pe: float
    pe_bar: float
    mw_chamber_g_mol: float
    gamma_chamber: float
    mw_throat_g_mol: float
    gamma_throat: float
    mw_exit_g_mol: float
    gamma_exit: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@lru_cache(maxsize=16)
def _get_cea_obj(ox: str, fuel: str) -> CEA_Obj:
    """Cache CEA_Obj instances configured strictly in SI units."""
    return CEA_Obj(
        oxName=ox,
        fuelName=fuel,
        pressure_units="bar",
        cstar_units="m/s",
        temperature_units="K",
        sonic_velocity_units="m/s",
        enthalpy_units="J/kg",
        density_units="kg/m^3",
        specific_heat_units="J/kg-K",
    )


def run_cea(
    ox: str = "LOX",
    fuel: str = "CH4",
    pc_bar: float = 70.0,
    mr: float = 3.5,
    eps: float = 40.0,
    frozen_mode: FrozenMode = "shifting",
) -> CEAResult:
    """Run NASA CEA for a single operating point and return SI properties."""
    if pc_bar <= 0.0:
        raise ValueError(f"pc_bar must be > 0, got {pc_bar}")
    if mr <= 0.0:
        raise ValueError(f"mr (O/F ratio) must be > 0, got {mr}")
    if eps < 1.0:
        raise ValueError(f"eps (expansion ratio) must be >= 1.0, got {eps}")
    if frozen_mode not in _FROZEN_FLAGS:
        raise ValueError(f"frozen_mode must be one of {tuple(_FROZEN_FLAGS)}, got {frozen_mode!r}")

    cea = _get_cea_obj(ox, fuel)
    frozen, frozen_at_throat = _FROZEN_FLAGS[frozen_mode]
    throat_frozen = 1 if frozen_mode == "chamber" else 0

    isp_vac, cstar, tc = cea.get_IvacCstrTc(
        Pc=pc_bar, MR=mr, eps=eps, frozen=frozen, frozenAtThroat=frozen_at_throat
    )
    _, t_throat, t_exit = cea.get_Temperatures(
        Pc=pc_bar, MR=mr, eps=eps, frozen=frozen, frozenAtThroat=frozen_at_throat
    )
    pc_over_pe = float(
        cea.get_PcOvPe(Pc=pc_bar, MR=mr, eps=eps, frozen=frozen, frozenAtThroat=frozen_at_throat)
    )
    mach_exit = float(
        cea.get_MachNumber(Pc=pc_bar, MR=mr, eps=eps, frozen=frozen, frozenAtThroat=frozen_at_throat)
    )
    mw_c, gam_c = cea.get_Chamber_MolWt_gamma(Pc=pc_bar, MR=mr, eps=eps)
    mw_t, gam_t = cea.get_Throat_MolWt_gamma(Pc=pc_bar, MR=mr, eps=eps, frozen=throat_frozen)
    mw_e, gam_e = cea.get_exit_MolWt_gamma(
        Pc=pc_bar, MR=mr, eps=eps, frozen=frozen, frozenAtThroat=frozen_at_throat
    )

    return CEAResult(
        ox=ox,
        fuel=fuel,
        pc_bar=float(pc_bar),
        mr=float(mr),
        eps=float(eps),
        frozen_mode=frozen_mode,
        tc_k=float(tc),
        t_throat_k=float(t_throat),
        t_exit_k=float(t_exit),
        cstar_m_s=float(cstar),
        isp_vac_s=float(isp_vac),
        mach_exit=mach_exit,
        pc_over_pe=pc_over_pe,
        pe_bar=float(pc_bar) / pc_over_pe,
        mw_chamber_g_mol=float(mw_c),
        gamma_chamber=float(gam_c),
        mw_throat_g_mol=float(mw_t),
        gamma_throat=float(gam_t),
        mw_exit_g_mol=float(mw_e),
        gamma_exit=float(gam_e),
    )


def sweep_mixture_ratio(
    mr_values: Iterable[float],
    ox: str = "LOX",
    fuel: str = "CH4",
    pc_bar: float = 70.0,
    eps: float = 40.0,
    frozen_mode: FrozenMode = "shifting",
) -> list[CEAResult]:
    """Evaluate CEA across a sequence of O/F mixture ratios."""
    return [
        run_cea(ox=ox, fuel=fuel, pc_bar=pc_bar, mr=mr, eps=eps, frozen_mode=frozen_mode)
        for mr in mr_values
    ]


def save_results(results: list[CEAResult], path: str | Path) -> Path:
    """Write CEA results to .json or .csv."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.to_dict() for r in results]

    if out.suffix == ".json":
        out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    elif out.suffix == ".csv":
        if not rows:
            raise ValueError("Cannot write empty results list to CSV.")
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        raise ValueError(f"Unsupported extension {out.suffix!r}; use .json or .csv")
    return out
