"""Milestone 11: End-to-end ROCKET-X multiphysics CLI runner."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

# Suppress rocketcea's import-time USER_HOME_DIR stdout banner so CLI output stays pure JSON
with contextlib.redirect_stdout(io.StringIO()):
    from reduced_order_models.integrated import EngineConfig, run_engine_1d
    from structural import analyze_nozzle_structure
    from thermal import compute_bartz_wall_thermal


def run_pipeline(config: EngineConfig) -> dict[str, object]:
    """Execute coupled CEA -> Chamber -> 1D Nozzle -> Bartz Thermal -> Structural pipeline."""
    eng = run_engine_1d(config)
    th = compute_bartz_wall_thermal(eng)
    st = analyze_nozzle_structure(eng, th)

    return {
        "inputs": {
            "ox": config.ox,
            "fuel": config.fuel,
            "pc_bar": config.pc_bar,
            "mr": config.mr,
            "eps": config.eps,
            "throat_diameter_m": config.throat_diameter_m,
            "p_ambient_bar": config.p_ambient_pa / 1.0e5,
        },
        "thermochemistry": {
            "tc_k": eng.cea.tc_k,
            "cstar_m_s": eng.cea.cstar_m_s,
            "mw_chamber_g_mol": eng.cea.mw_chamber_g_mol,
            "gamma_chamber": eng.cea.gamma_chamber,
        },
        "chamber": {
            "mdot_total_kg_s": eng.chamber.mdot_total_kg_s,
            "mdot_ox_kg_s": eng.chamber.mdot_ox_kg_s,
            "mdot_fuel_kg_s": eng.chamber.mdot_fuel_kg_s,
            "mach_chamber": eng.chamber.mach_chamber,
            "p_injector_bar": eng.chamber.p_injector_bar,
            "residence_time_s": eng.chamber.residence_time_s,
        },
        "nozzle_1d": {
            "regime": eng.flow.regime,
            "thrust_kn": eng.flow.thrust_n / 1000.0,
            "isp_s": eng.flow.isp_s,
            "mach_exit": eng.flow.mach_exit,
            "p_exit_bar": eng.flow.p_exit_pa / 1.0e5,
            "separation_likely": eng.flow.separation_likely,
        },
        "thermal": {
            "peak_q_mw_m2": th.peak_q_mw_m2,
            "peak_t_wall_hot_k": th.peak_t_wall_hot_k,
            "total_heat_load_mw": th.total_heat_load_mw,
        },
        "structural": {
            "peak_liner_thermal_vm_mpa": st.peak_liner_thermal_vm_mpa,
            "peak_jacket_pressure_vm_mpa": st.peak_jacket_pressure_vm_mpa,
            "min_jacket_safety_factor": st.min_jacket_safety_factor,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ROCKET-X coupled engine analysis.")
    parser.add_argument("--ox", default="LOX")
    parser.add_argument("--fuel", default="CH4")
    parser.add_argument("--pc-bar", type=float, default=70.0)
    parser.add_argument("--mr", type=float, default=3.5)
    parser.add_argument("--eps", type=float, default=40.0)
    parser.add_argument("--throat-diameter-m", type=float, default=0.150)
    parser.add_argument("--p-ambient-bar", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    cfg = EngineConfig(
        ox=args.ox,
        fuel=args.fuel,
        pc_bar=args.pc_bar,
        mr=args.mr,
        eps=args.eps,
        throat_diameter_m=args.throat_diameter_m,
        p_ambient_pa=args.p_ambient_bar * 1.0e5,
    )
    summary = run_pipeline(cfg)
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
