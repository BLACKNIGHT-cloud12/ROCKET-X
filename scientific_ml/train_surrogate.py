"""Milestone 09: Pure NumPy/SciPy Polynomial Ridge baseline and MLP surrogate."""

from __future__ import annotations

import json
import time
from itertools import combinations_with_replacement
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from scientific_ml.dataset import FEATURE_COLS, TARGET_COLS, evaluate_point, generate_lhs_dataset


def _poly_features(x: np.ndarray, degree: int = 3) -> np.ndarray:
    """Build bias + polynomial interaction matrix up to `degree`."""
    n_samples, n_feat = x.shape
    cols = [np.ones((n_samples, 1), dtype=float)]
    for deg in range(1, degree + 1):
        for comb in combinations_with_replacement(range(n_feat), deg):
            cols.append(np.prod(x[:, comb], axis=1, keepdims=True))
    return np.hstack(cols)


def _fit_ridge(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 1.0, degree: int = 3) -> np.ndarray:
    phi = _poly_features(x_tr, degree=degree)
    reg = alpha * np.eye(phi.shape[1])
    reg[0, 0] = 0.0  # Do not penalize intercept
    return np.linalg.solve(phi.T @ phi + reg, phi.T @ y_tr)


class NumpyMLP:
    """2-hidden-layer tanh MLP with analytical backpropagation and L-BFGS-B training."""

    def __init__(self, in_dim: int = 4, hidden: int = 40, out_dim: int = 5, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.shapes = [
            (in_dim, hidden), (hidden,),
            (hidden, hidden), (hidden,),
            (hidden, out_dim), (out_dim,),
        ]
        # Xavier/Glorot initialization for tanh
        self.params = np.concatenate([
            rng.normal(0.0, np.sqrt(2.0 / (in_dim + hidden)), in_dim * hidden),
            np.zeros(hidden),
            rng.normal(0.0, np.sqrt(2.0 / (hidden + hidden)), hidden * hidden),
            np.zeros(hidden),
            rng.normal(0.0, np.sqrt(2.0 / (hidden + out_dim)), hidden * out_dim),
            np.zeros(out_dim),
        ])

    def _unpack(self, theta: np.ndarray) -> tuple[np.ndarray, ...]:
        parts, idx = [], 0
        for s in self.shapes:
            sz = int(np.prod(s))
            parts.append(theta[idx : idx + sz].reshape(s))
            idx += sz
        return tuple(parts)

    def forward(self, x: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        w1, b1, w2, b2, w3, b3 = self._unpack(self.params if theta is None else theta)
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        return h2 @ w3 + b3

    def loss_and_grad(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float = 1.0e-4) -> tuple[float, np.ndarray]:
        w1, b1, w2, b2, w3, b3 = self._unpack(theta)
        n = x.shape[0]
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        pred = h2 @ w3 + b3
        err = pred - y
        loss = float(0.5 * np.mean(np.sum(err * err, axis=1)) + 0.5 * l2 * (np.sum(w1 * w1) + np.sum(w2 * w2) + np.sum(w3 * w3)))

        d_pred = err / n
        dw3 = h2.T @ d_pred + l2 * w3
        db3 = np.sum(d_pred, axis=0)
        dh2 = (d_pred @ w3.T) * (1.0 - h2 * h2)
        dw2 = h1.T @ dh2 + l2 * w2
        db2 = np.sum(dh2, axis=0)
        dh1 = (dh2 @ w2.T) * (1.0 - h1 * h1)
        dw1 = x.T @ dh1 + l2 * w1
        db1 = np.sum(dh1, axis=0)

        grad = np.concatenate([dw1.ravel(), db1, dw2.ravel(), db2, dw3.ravel(), db3])
        return loss, grad

    def fit(self, x: np.ndarray, y: np.ndarray, maxiter: int = 450, l2: float = 1.0e-4) -> None:
        res = minimize(
            lambda th: self.loss_and_grad(th, x, y, l2=l2),
            self.params,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "ftol": 1e-11},
        )
        self.params = res.x


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def train_and_evaluate(
    n_in_dist: int = 500,
    n_ood: int = 60,
    maxiter: int = 450,
    seed: int = 42,
    save_artifacts: bool = True,
) -> dict[str, object]:
    """Generate LHS datasets, train baseline + pure-NumPy MLP surrogate, and audit metrics."""
    rng = np.random.default_rng(seed)

    df_id = generate_lhs_dataset(
        n_samples=n_in_dist,
        bounds_low=[25.0, 2.4, 8.0, 0.05],
        bounds_high=[120.0, 4.2, 80.0, 0.25],
        seed=seed,
    )
    df_ood = generate_lhs_dataset(
        n_samples=n_ood,
        bounds_low=[125.0, 2.5, 15.0, 0.06],
        bounds_high=[160.0, 4.0, 70.0, 0.22],
        seed=seed + 1000,
    )

    if save_artifacts:
        data_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        data_dir.mkdir(parents=True, exist_ok=True)
        df_id.to_csv(data_dir / "lox_ch4_surrogate_in_dist.csv", index=False)
        df_ood.to_csv(data_dir / "lox_ch4_surrogate_ood.csv", index=False)

    x_all = df_id[FEATURE_COLS].to_numpy(dtype=float)
    y_all = df_id[TARGET_COLS].to_numpy(dtype=float)
    perm = rng.permutation(len(df_id))
    n_tr = int(0.70 * len(df_id))
    n_val = int(0.15 * len(df_id))
    idx_train, idx_val, idx_test = perm[:n_tr], perm[n_tr : n_tr + n_val], perm[n_tr + n_val :]

    assert len(set(idx_train) & set(idx_test)) == 0

    x_train, y_train = x_all[idx_train], y_all[idx_train]
    x_val, y_val = x_all[idx_val], y_all[idx_val]
    x_test, y_test = x_all[idx_test], y_all[idx_test]
    x_ood = df_ood[FEATURE_COLS].to_numpy(dtype=float)
    y_ood = df_ood[TARGET_COLS].to_numpy(dtype=float)

    x_mean, x_std = x_train.mean(axis=0), x_train.std(axis=0)
    y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)

    x_tr_s = (x_train - x_mean) / x_std
    y_tr_s = (y_train - y_mean) / y_std
    x_te_s = (x_test - x_mean) / x_std
    x_ood_s = (x_ood - x_mean) / x_std

    # 1. Baseline: degree-3 Polynomial Ridge Regression
    w_ridge = _fit_ridge(x_tr_s, y_tr_s, alpha=1.0, degree=3)
    y_pred_base = (_poly_features(x_te_s, degree=3) @ w_ridge) * y_std + y_mean
    y_ood_base = (_poly_features(x_ood_s, degree=3) @ w_ridge) * y_std + y_mean

    # 2. Pure-NumPy MLP Surrogate trained with L-BFGS-B
    mlp = NumpyMLP(in_dim=4, hidden=40, out_dim=5, seed=seed)
    mlp.fit(x_tr_s, y_tr_s, maxiter=maxiter, l2=1.0e-4)

    def predict_mlp(x_raw: np.ndarray) -> np.ndarray:
        xs = (x_raw - x_mean) / x_std
        return mlp.forward(xs) * y_std + y_mean

    y_pred_val = predict_mlp(x_val)
    y_pred_mlp = predict_mlp(x_test)
    y_ood_mlp = predict_mlp(x_ood)

    if save_artifacts:
        ckpt_dir = Path(__file__).resolve().parent / "models"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            ckpt_dir / "surrogate_mlp.npz",
            params=mlp.params,
            x_mean=x_mean,
            x_std=x_std,
            y_mean=y_mean,
            y_std=y_std,
        )

    # Speed benchmark: direct physics vs surrogate
    t0 = time.perf_counter()
    for row in x_test[:20]:
        evaluate_point(float(row[0]), float(row[1]), float(row[2]), float(row[3]))
    physics_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    t1 = time.perf_counter()
    _ = predict_mlp(x_test)
    mlp_ms = (time.perf_counter() - t1) * 1000.0 / len(x_test)

    metrics = {
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "n_test": int(len(x_test)),
        "n_ood": int(len(x_ood)),
        "physics_ms_per_case": physics_ms,
        "mlp_ms_per_case": mlp_ms,
        "speedup_x": physics_ms / max(mlp_ms, 1e-6),
        "val_isp_r2": _r2(y_val[:, 0], y_pred_val[:, 0]),
        "test_metrics": {},
        "ood_metrics": {},
    }
    for j, col in enumerate(TARGET_COLS):
        metrics["test_metrics"][col] = {
            "ridge_mae": _mae(y_test[:, j], y_pred_base[:, j]),
            "ridge_r2": _r2(y_test[:, j], y_pred_base[:, j]),
            "mlp_mae": _mae(y_test[:, j], y_pred_mlp[:, j]),
            "mlp_r2": _r2(y_test[:, j], y_pred_mlp[:, j]),
        }
        metrics["ood_metrics"][col] = {
            "ridge_mae": _mae(y_ood[:, j], y_ood_base[:, j]),
            "mlp_mae": _mae(y_ood[:, j], y_ood_mlp[:, j]),
        }

    if save_artifacts:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=160)
        for ax, idx_t, title in [
            (axes[0], 0, "Vacuum Isp (s)"),
            (axes[1], 2, "Peak Throat Heat Flux (MW/m²)"),
            (axes[2], 4, "Peak Liner Thermal Stress (MPa)"),
        ]:
            yt, yp = y_test[:, idx_t], y_pred_mlp[:, idx_t]
            yo, ypo = y_ood[:, idx_t], y_ood_mlp[:, idx_t]
            lo, hi = min(yt.min(), yo.min()), max(yt.max(), yo.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, label="Exact y = x")
            ax.scatter(yt, yp, s=22, alpha=0.8, label=f"Test (R²={metrics['test_metrics'][TARGET_COLS[idx_t]]['mlp_r2']:.4f})")
            ax.scatter(yo, ypo, s=22, marker="^", alpha=0.75, color="crimson", label="OOD (Pc=125–160 bar)")
            ax.set_xlabel(f"Physics Truth: {title}")
            ax.set_ylabel("MLP Surrogate Prediction")
            ax.set_title(title)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)

        fig.tight_layout()
        out_dir = Path(__file__).resolve().parents[1] / "reports" / "milestone-09"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "surrogate_validation.png")
        (out_dir / "surrogate_summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        plt.close(fig)

    return metrics


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate(), indent=2))
