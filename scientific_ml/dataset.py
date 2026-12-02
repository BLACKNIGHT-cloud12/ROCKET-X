"""Milestone 09: Generate verified multiphysics LHS datasets for surrogate training."""

from __future__ import annotations

import pandas as pd
from scipy.stats import qmc

from reduced_order_models.integrated import EngineConfig, run_engine_1d
from structural import analyze_nozzle_structure
from thermal import compute_bartz_wall_thermal

FEATURE_COLS = ["pc_bar", "mr", "eps", "throat_diameter_m"]
TARGET_COLS = [
    "isp_vac_s",
    "thrust_vac_kn",
    "peak_q_mw_m2",
    "peak_t_wall_hot_k",
    "peak_liner_thermal_vm_mpa",
]


def evaluate_point(pc_bar: float, mr: float, eps: float, throat_diameter_m: float) -> dict[str, float]:
    """Run coupled CEA -> Chamber -> 1D Nozzle -> Bartz Thermal -> Structural pipeline."""
    eng = run_engine_1d(
        EngineConfig(
            ox="LOX",
            fuel="CH4",
            pc_bar=pc_bar,
            mr=mr,
            eps=eps,
            throat_diameter_m=throat_diameter_m,
        )
    )
    th = compute_bartz_wall_thermal(eng)
    st = analyze_nozzle_structure(eng, th)
    return {
        "pc_bar": pc_bar,
        "mr": mr,
        "eps": eps,
        "throat_diameter_m": throat_diameter_m,
        "isp_vac_s": eng.flow.isp_s,
        "thrust_vac_kn": eng.flow.thrust_n / 1000.0,
        "peak_q_mw_m2": th.peak_q_mw_m2,
        "peak_t_wall_hot_k": th.peak_t_wall_hot_k,
        "peak_liner_thermal_vm_mpa": st.peak_liner_thermal_vm_mpa,
    }


def generate_lhs_dataset(
    n_samples: int,
    bounds_low: list[float],
    bounds_high: list[float],
    seed: int,
) -> pd.DataFrame:
    """Sample engine parameter space via Latin Hypercube Sampling and evaluate physics."""
    sampler = qmc.LatinHypercube(d=4, seed=seed)
    unit_samples = sampler.random(n=n_samples)
    scaled = qmc.scale(unit_samples, bounds_low, bounds_high)

    rows = [
        evaluate_point(float(p), float(mr), float(e), float(dt))
        for p, mr, e, dt in scaled
    ]
    df = pd.DataFrame(rows)
    df.insert(0, "case_id", [f"case_{seed}_{i:04d}" for i in range(len(df))])
    return df
