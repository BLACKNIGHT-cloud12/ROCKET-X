import numpy as np
from scipy.optimize import check_grad

from scientific_ml.train_surrogate import NumpyMLP, train_and_evaluate


def test_mlp_analytical_backprop_gradient():
    rng = np.random.default_rng(0)
    mlp = NumpyMLP(in_dim=4, hidden=12, out_dim=5, seed=0)
    x = rng.normal(size=(10, 4))
    y = rng.normal(size=(10, 5))
    err = check_grad(
        lambda th: mlp.loss_and_grad(th, x, y, l2=1e-4)[0],
        lambda th: mlp.loss_and_grad(th, x, y, l2=1e-4)[1],
        mlp.params,
    )
    assert err < 1.0e-5


def test_surrogate_beats_baseline_and_generalizes():
    metrics = train_and_evaluate(n_in_dist=200, n_ood=20, maxiter=300, seed=7, save_artifacts=False)
    assert metrics["speedup_x"] > 20.0

    for col in ("isp_vac_s", "thrust_vac_kn", "peak_q_mw_m2", "peak_t_wall_hot_k", "peak_liner_thermal_vm_mpa"):
        assert metrics["test_metrics"][col]["mlp_r2"] > 0.99
        assert metrics["test_metrics"][col]["ridge_r2"] > 0.96

    assert metrics["ood_metrics"]["isp_vac_s"]["mlp_mae"] < 3.0
