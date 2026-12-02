from optimization.design_study import run_constrained_design_study


def test_constrained_optimization_improves_isp_within_limits():
    summary = run_constrained_design_study(save_artifacts=False)
    base = summary["baseline"]
    opt = summary["slsqp_optimum_physics"]

    # Must satisfy thermal and thrust constraints with small numerical slack
    assert opt["peak_t_wall_hot_k"] <= 950.5
    assert 234.5 <= opt["thrust_vac_kn"] <= 250.5

    # Must achieve genuine Isp improvement over baseline (70 bar, eps=40)
    assert opt["isp_vac_s"] > base["isp_vac_s"] + 3.0

    # Surrogate prediction at its selected candidate must closely match verified physics
    sp = summary["surrogate_best_pred"]
    sv = summary["surrogate_best_verified_physics"]
    assert abs(sp["isp_vac_s"] - sv["isp_vac_s"]) < 1.5
