"""Noise, sensor-count and scalar-coefficient experiments on Benchmark B."""

import numpy as np

from benchmarks import SEEDS, ReferenceB, grid_points
from losses import error_metrics
from models import ALPHA0, NOMINAL_A1, FieldDiffusivity, ScalarDiffusivity
from train_forward import (
    INVERSE_METHODS, arguments, configure, fit, predict, residual_rms,
    result_path, store_run, tensor,
)


NOISES = (0, 1, 2, 5)
SIDES = (3, 4, 6, 8)
FIELD_CASES = tuple(sorted({(6, noise) for noise in NOISES} | {(side, 2) for side in SIDES}))


def alpha_errors(pred, truth):
    error = error_metrics(pred, truth)
    interior = np.zeros(truth.shape, dtype=bool)
    interior[1:-1, 1:-1] = True
    return {
        "alpha_rel_l2": error["u_rel_l2"], "alpha_mae": error["u_mae"], "alpha_linf": error["u_linf"],
        "alpha_interior_rel_l2": error_metrics(pred[interior], truth[interior])["u_rel_l2"],
        "alpha_boundary_rel_l2": error_metrics(pred[~interior], truth[~interior])["u_rel_l2"],
        "alpha_min": float(pred.min()), "alpha_max": float(pred.max()),
    }


def run_case(ref, budget, method, seed, side, noise, alpha_class):
    scalar = alpha_class is ScalarDiffusivity
    experiment = "scalar" if scalar else "inverse"
    path = result_path(experiment, "B", method, seed, f"_s{side**2}_n{noise}")
    if path.exists():
        return
    points, obs, truth = ref.inverse_sensors(side, noise / 100, seed)
    model, alpha, (training, history) = fit(
        "B", method, seed, budget, observations=(tensor(points), tensor(obs[:, None])),
        alpha_class=alpha_class,
    )
    pred = predict(model, ref.points, ref.u.shape)
    grid = predict(model, ref.plot_points, ref.plot_u.shape)
    sensor_pred = predict(model, points, obs.shape)
    alpha_map = predict(alpha, grid_points(ref.plot_axes[:2]), ref.alpha_plot.shape)
    metrics = {
        **error_metrics(pred, ref.u), **alpha_errors(alpha_map, ref.alpha_plot),
        "pde_rms": residual_rms(model, alpha),
        "sensor_rmse_observed": float(np.sqrt(np.mean((sensor_pred - obs)**2))),
        "sensor_rmse_clean": float(np.sqrt(np.mean((sensor_pred - truth)**2))),
        **training, "benchmark": "B", "method": method, "seed": seed,
        "sensors": side**2, "noise_percent": noise,
    }
    if scalar:
        estimates = alpha.coefficients().detach().cpu().tolist()
        for name, value, true in zip(("alpha0", "alpha1"), estimates, (ALPHA0, NOMINAL_A1)):
            metrics[name] = value
            metrics[name + "_signed_error"] = value - true
            metrics[name + "_relative_error_percent"] = abs(value - true) / true * 100
    store_run(path, metrics, history, u_pred=grid, alpha_pred=alpha_map,
              sensor_points=points, sensor_obs=obs, sensor_truth=truth, sensor_pred=sensor_pred)


def run_inverse(budget):
    ref = ReferenceB()
    for seed in SEEDS:
        for side, noise in FIELD_CASES:
            for method in INVERSE_METHODS:
                run_case(ref, budget, method, seed, side, noise, FieldDiffusivity)
        for noise in NOISES:
            run_case(ref, budget, "FMC-PINN-Inv", seed, 6, noise, ScalarDiffusivity)


if __name__ == "__main__":
    _, budget = arguments()
    configure(budget)
    run_inverse(budget)
