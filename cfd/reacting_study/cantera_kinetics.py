"""Milestone 05: Finite-rate vs. equilibrium CH4/O2 kinetics study using Cantera."""

from __future__ import annotations

import json
from pathlib import Path

import cantera as ct
import matplotlib.pyplot as plt
import numpy as np

BAR_TO_PA = 1.0e5


def run_reactor_ignition(
    pc_bar: float = 70.0,
    mr: float = 3.5,
    t_init_k: float = 1300.0,
    t_end_s: float = 2.0e-3,
    n_steps: int = 200,
) -> dict[str, object]:
    """Integrate an adiabatic constant-pressure CH4/O2 reactor using GRI-Mech 3.0."""
    gas = ct.Solution("gri30.yaml")
    gas.TPY = t_init_k, pc_bar * BAR_TO_PA, {"O2": mr, "CH4": 1.0}

    # Reference equilibrium state at same initial enthalpy and pressure
    gas_eq = ct.Solution("gri30.yaml")
    gas_eq.TPY = t_init_k, pc_bar * BAR_TO_PA, {"O2": mr, "CH4": 1.0}
    gas_eq.equilibrate("HP")

    reactor = ct.IdealGasConstPressureReactor(gas, clone=False)
    sim = ct.ReactorNet([reactor])

    times = np.linspace(0.0, t_end_s, n_steps)
    temps = np.empty(n_steps)
    y_ch4 = np.empty(n_steps)
    y_co = np.empty(n_steps)
    y_co2 = np.empty(n_steps)
    y_h2o = np.empty(n_steps)
    y_oh = np.empty(n_steps)

    idx_ch4 = gas.species_index("CH4")
    idx_co = gas.species_index("CO")
    idx_co2 = gas.species_index("CO2")
    idx_h2o = gas.species_index("H2O")
    idx_oh = gas.species_index("OH")

    for i, t in enumerate(times):
        if i > 0:
            sim.advance(t)
        temps[i] = reactor.T
        y_ch4[i] = reactor.Y[idx_ch4]
        y_co[i] = reactor.Y[idx_co]
        y_co2[i] = reactor.Y[idx_co2]
        y_h2o[i] = reactor.Y[idx_h2o]
        y_oh[i] = reactor.Y[idx_oh]

    # Ignition delay defined as time to reach 50% of total temperature rise
    t_mid = 0.5 * (t_init_k + gas_eq.T)
    tau_ign_s = float(np.interp(t_mid, temps, times)) if temps[-1] > t_mid else float("nan")

    return {
        "t_init_k": t_init_k,
        "t_eq_k": float(gas_eq.T),
        "t_final_k": float(temps[-1]),
        "tau_ign_ms": tau_ign_s * 1.0e3,
        "times_ms": times * 1.0e3,
        "temps_k": temps,
        "y_ch4": y_ch4,
        "y_co": y_co,
        "y_co2": y_co2,
        "y_h2o": y_h2o,
        "y_oh": y_oh,
        "eq_y_co": float(gas_eq.Y[idx_co]),
        "eq_y_co2": float(gas_eq.Y[idx_co2]),
        "eq_y_oh": float(gas_eq.Y[idx_oh]),
    }


def complete_1step_adiabatic_temp(pc_bar: float = 70.0, mr: float = 3.5, t_init_k: float = 1200.0) -> float:
    """Compute adiabatic flame T if CH4 + 2 O2 -> CO2 + 2 H2O proceeds irreversibly (no dissociation)."""
    gas_r = ct.Solution("gri30.yaml")
    gas_r.TPY = t_init_k, pc_bar * BAR_TO_PA, {"O2": mr, "CH4": 1.0}
    h_react = gas_r.enthalpy_mass

    # Stoichiometric O/F = 4.0 -> for fuel-rich MR=3.5, all O2 is consumed, excess CH4 remains
    # 1 kg fuel + 3.5 kg O2: moles O2 = 3500/31.9988 = 109.379, moles CH4 = 1000/16.043 = 62.332
    # Consumed CH4 = 0.5 * n_O2 = 54.6895 mol -> remaining CH4 = 7.643 mol, CO2 = 54.6895 mol, H2O = 109.379 mol
    n_o2 = (mr * 1000.0) / 31.9988
    n_ch4 = 1000.0 / 16.043
    n_ch4_consumed = min(n_ch4, 0.5 * n_o2)
    comp = {
        "CH4": max(0.0, n_ch4 - n_ch4_consumed),
        "O2": max(0.0, n_o2 - 2.0 * n_ch4_consumed),
        "CO2": n_ch4_consumed,
        "H2O": 2.0 * n_ch4_consumed,
    }
    gas_p = ct.Solution("gri30.yaml")
    gas_p.TPX = 3500.0, pc_bar * BAR_TO_PA, comp
    gas_p.HP = h_react, pc_bar * BAR_TO_PA
    return float(gas_p.T)


def main() -> None:
    cases = [run_reactor_ignition(t_init_k=t0) for t0 in (1100.0, 1300.0, 1500.0)]
    t_1step = complete_1step_adiabatic_temp(pc_bar=70.0, mr=3.5, t_init_k=1200.0)
    gri_1200 = run_reactor_ignition(t_init_k=1200.0, t_end_s=2.0e-3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)
    for c in cases:
        ax1.plot(c["times_ms"], c["temps_k"], lw=1.8, label=f"T_init={c['t_init_k']:.0f} K (τ_ign={c['tau_ign_ms']:.3f} ms)")
    ax1.axvline(1.338, color="crimson", ls="--", lw=1.2, label="Chamber τ_res (1.338 ms, M02)")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Gas Temperature (K)")
    ax1.set_title("GRI-Mech 3.0 Constant-Pressure Ignition (70 bar, O/F=3.5)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    c_mid = cases[1]  # 1300 K
    ax2.plot(c_mid["times_ms"], c_mid["y_ch4"], lw=1.8, label="Y_CH4 (fuel)")
    ax2.plot(c_mid["times_ms"], c_mid["y_co"], lw=1.8, label="Y_CO (intermediate/dissoc)")
    ax2.plot(c_mid["times_ms"], c_mid["y_co2"], lw=1.8, label="Y_CO2")
    ax2.plot(c_mid["times_ms"], c_mid["y_h2o"], lw=1.8, label="Y_H2O")
    ax2.plot(c_mid["times_ms"], c_mid["y_oh"], lw=1.6, ls="--", label="Y_OH (radical)")
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Mass Fraction (Y_i)")
    ax2.set_title("Species Evolution & Dissociation at 70 bar (T_init=1300 K)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_dir = Path(__file__).resolve().parents[2] / "reports" / "milestone-05"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "cantera_kinetics_study.png")

    summary = {
        "pc_bar": 70.0,
        "mr": 3.5,
        "chamber_residence_time_ms": 1.338,
        "ignition_cases": [
            {
                "t_init_k": c["t_init_k"],
                "tau_ign_ms": c["tau_ign_ms"],
                "t_final_k": c["t_final_k"],
                "t_eq_k": c["t_eq_k"],
                "eq_y_co": c["eq_y_co"],
                "eq_y_co2": c["eq_y_co2"],
                "eq_y_oh": c["eq_y_oh"],
            }
            for c in cases
        ],
        "model_comparison_at_1200K": {
            "gri30_equilibrium_T_k": gri_1200["t_eq_k"],
            "single_step_irreversible_T_k": t_1step,
            "overshoot_from_missing_dissociation_k": t_1step - gri_1200["t_eq_k"],
        },
    }
    (out_dir / "cantera_kinetics_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
