"""Milestone 10: Surrogate-accelerated constrained design optimization & Pareto study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from scientific_ml.dataset import evaluate_point
from scientific_ml.train_surrogate import NumpyMLP


def load_surrogate(model_path: Path | None = None) -> tuple[NumpyMLP, dict[str, np.ndarray]]:
    p = model_path or (Path(__file__).resolve().parents[1] / "scientific_ml" / "models" / "surrogate_mlp.npz")
    data = np.load(p)
    mlp = NumpyMLP(in_dim=4, hidden=40, out_dim=5)
    mlp.params = data["params"]
    stats = {k: data[k] for k in ("x_mean", "x_std", "y_mean", "y_std")}
    return mlp, stats


def run_constrained_design_study(
    t_wall_limit_k: float = 950.0,
    thrust_min_kn: float = 235.0,
    thrust_max_kn: float = 250.0,
    save_artifacts: bool = True,
) -> dict[str, object]:
    """Explore 10,000 designs on surrogate, refine optimum on physics, and verify."""
    baseline = evaluate_point(70.0, 3.5, 40.0, 0.150)
    mlp, stats = load_surrogate()

    # 1. Screen 10,000 candidates instantaneously on Milestone 09 MLP surrogate
    rng = np.random.default_rng(123)
    low = np.array([40.0, 2.6, 15.0, 0.10])
    high = np.array([120.0, 4.0, 75.0, 0.22])
    x_cand = rng.uniform(low, high, size=(10000, 4))
    y_cand = mlp.forward((x_cand - stats["x_mean"]) / stats["x_std"]) * stats["y_std"] + stats["y_mean"]

    feasible = (
        (y_cand[:, 3] <= t_wall_limit_k)
        & (y_cand[:, 1] >= thrust_min_kn)
        & (y_cand[:, 1] <= thrust_max_kn)
    )
    if not np.any(feasible):
        raise RuntimeError("No feasible candidates found in design space.")

    x_feas = x_cand[feasible]
    y_feas = y_cand[feasible]
    best_surr_idx = int(np.argmax(y_feas[:, 0]))
    x0 = x_feas[best_surr_idx]
    surr_best = {
        "pc_bar": float(x0[0]),
        "mr": float(x0[1]),
        "eps": float(x0[2]),
        "throat_diameter_m": float(x0[3]),
        "isp_vac_s": float(y_feas[best_surr_idx, 0]),
        "thrust_vac_kn": float(y_feas[best_surr_idx, 1]),
        "peak_q_mw_m2": float(y_feas[best_surr_idx, 2]),
        "peak_t_wall_hot_k": float(y_feas[best_surr_idx, 3]),
        "peak_liner_thermal_vm_mpa": float(y_feas[best_surr_idx, 4]),
    }

    # 2. Direct physics-based SLSQP refinement around surrogate candidate
    cache: dict[tuple[float, ...], dict[str, float]] = {}

    def eval_cached(x: np.ndarray) -> dict[str, float]:
        key = tuple(np.round(x, 8))
        if key not in cache:
            cache[key] = evaluate_point(float(x[0]), float(x[1]), float(x[2]), float(x[3]))
        return cache[key]

    bounds = [(40.0, 120.0), (2.6, 4.0), (15.0, 75.0), (0.10, 0.22)]
    cons = [
        {"type": "ineq", "fun": lambda x: t_wall_limit_k - eval_cached(x)["peak_t_wall_hot_k"]},
        {"type": "ineq", "fun": lambda x: eval_cached(x)["thrust_vac_kn"] - thrust_min_kn},
        {"type": "ineq", "fun": lambda x: thrust_max_kn - eval_cached(x)["thrust_vac_kn"]},
    ]
    opt_res = minimize(
        lambda x: -eval_cached(x)["isp_vac_s"],
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-4, "maxiter": 35, "eps": 1e-3},
    )
    opt_phys = evaluate_point(float(opt_res.x[0]), float(opt_res.x[1]), float(opt_res.x[2]), float(opt_res.x[3]))

    # Also verify surrogate optimum directly on true physics
    surr_verified = evaluate_point(surr_best["pc_bar"], surr_best["mr"], surr_best["eps"], surr_best["throat_diameter_m"])

    summary = {
        "constraints": {
            "t_wall_limit_k": t_wall_limit_k,
            "thrust_range_kn": [thrust_min_kn, thrust_max_kn],
        },
        "baseline": baseline,
        "surrogate_best_pred": surr_best,
        "surrogate_best_verified_physics": surr_verified,
        "slsqp_optimum_physics": opt_phys,
        "isp_gain_over_baseline_s": opt_phys["isp_vac_s"] - baseline["isp_vac_s"],
        "n_feasible_of_10000": int(np.sum(feasible)),
    }

    if save_artifacts:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)
        ax1.scatter(y_cand[~feasible, 3], y_cand[~feasible, 0], s=6, alpha=0.2, color="gray", label="Infeasible samples")
        ax1.scatter(y_feas[:, 3], y_feas[:, 0], s=10, alpha=0.5, color="steelblue", label="Feasible 240 kN-class")
        ax1.scatter([baseline["peak_t_wall_hot_k"]], [baseline["isp_vac_s"]], s=90, color="darkorange", marker="s", zorder=5, label=f"Baseline ({baseline['isp_vac_s']:.2f} s)")
        ax1.scatter([opt_phys["peak_t_wall_hot_k"]], [opt_phys["isp_vac_s"]], s=110, color="crimson", marker="*", zorder=6, label=f"Optimum ({opt_phys['isp_vac_s']:.2f} s)")
        ax1.axvline(t_wall_limit_k, color="k", ls="--", lw=1.1, label=f"Wall T Limit ({t_wall_limit_k:.0f} K)")
        ax1.set_xlabel("Peak Hot-Wall Temperature (K)")
        ax1.set_ylabel("Vacuum Isp (s)")
        ax1.set_title("Constrained Trade-Off: Isp vs. Thermal Wall Limit")
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=8)

        sc = ax2.scatter(x_feas[:, 0], x_feas[:, 2], c=y_feas[:, 0], s=12, cmap="viridis", alpha=0.75)
        fig.colorbar(sc, ax=ax2, label="Vacuum Isp (s)")
        ax2.scatter([baseline["pc_bar"]], [baseline["eps"]], s=90, color="darkorange", marker="s", edgecolor="k", label="Baseline")
        ax2.scatter([opt_phys["pc_bar"]], [opt_phys["eps"]], s=110, color="crimson", marker="*", edgecolor="k", label="SLSQP Optimum")
        ax2.set_xlabel("Chamber Pressure Pc (bar)")
        ax2.set_ylabel("Expansion Ratio ε")
        ax2.set_title("Feasible Design Space (235–250 kN, T_wh ≤ 950 K)")
        ax2.grid(alpha=0.25)
        ax2.legend(fontsize=8)

        fig.tight_layout()
        out_dir = Path(__file__).resolve().parents[1] / "reports" / "milestone-10"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "design_pareto.png")
        (out_dir / "design_study_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        plt.close(fig)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_constrained_design_study(), indent=2))
