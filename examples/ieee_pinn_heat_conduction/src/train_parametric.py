"""Train and time the Benchmark B parametric surrogates."""

import copy
from time import perf_counter

import numpy as np
import torch

from benchmarks import SEEDS, ReferenceB, add_condition, grid_points
from losses import error_metrics
from models import NOMINAL_A1, NOMINAL_Q
from train_forward import (
    CUDA, PARAMETRIC_METHODS, arguments, configure, fit, predict,
    residual_rms, result_path, store_run, tensor,
)


def inference_latencies(model, ref):
    # Each query returns a full final-time spatial field to host memory.
    final_grid = grid_points((ref.axes[0], ref.axes[1], [1.0])).astype(np.float32)
    one = add_condition(final_grid, np.array([NOMINAL_A1, NOMINAL_Q], dtype=np.float32))
    sixteen = np.concatenate([add_condition(final_grid, point.astype(np.float32))
                              for point in ref.parameters])
    matlab_one = 1000 * ref.timing["grid_check"]["solve_seconds"][1]
    matlab_sixteen = 1000 * ref.timing["serial_16_query_seconds"]
    results = {"matlab_nominal_ms": matlab_one, "matlab_serial_16_ms": matlab_sixteen}
    for device in (torch.device("cpu"), CUDA):
        local_model = copy.deepcopy(model).to(device) if device.type == "cpu" else model
        for count, points, baseline in ((1, one, matlab_one), (16, sixteen, matlab_sixteen)):
            # GPU timing includes input transfer, dense evaluation, output transfer and synchronization.
            for _ in range(2):
                predict(local_model, points, (len(points),), device)
            samples = []
            for _ in range(3):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = perf_counter()
                predict(local_model, points, (len(points),), device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                samples.append(1000 * (perf_counter() - start))
            key = f"{device.type}_{count}"
            elapsed = float(np.median(samples))
            results[f"{key}_ms"] = elapsed
            results[f"{key}_speedup"] = baseline / elapsed
            for i, sample in enumerate(samples, 1):
                results[f"{key}_repeat{i}_ms"] = sample
    return results


def evaluate(model, ref):
    per_condition = {}
    predicted, ground_truth, maps, rms = [], [], [], []
    for i in ref.test_indices:
        u = ref.fields[::2, ::2, ::5, i]
        condition = ref.parameters[i]
        pred = predict(model, add_condition(ref.points, condition), u.shape)
        predicted.append(pred)
        ground_truth.append(u)
        maps.append(predict(model, add_condition(ref.plot_points, condition), ref.plot_u_shape))
        rms.append(residual_rms(model, condition=condition))
        for key, value in {**error_metrics(pred, u), "pde_rms": rms[-1]}.items():
            per_condition[f"condition_{i+1:02d}_{key}"] = value
    metrics = error_metrics(np.stack(predicted), np.stack(ground_truth))
    metrics["pde_rms"] = float(np.sqrt(np.mean(np.square(rms))))
    return {**metrics, **per_condition}, np.stack(maps)


def run_parametric(budget):
    ref = ReferenceB(parametric=True)
    ref.plot_u_shape = tuple(map(len, ref.plot_axes))
    x, u = ref.parametric_sensors()
    sensors = tensor(x), tensor(u[:, None])
    for seed in SEEDS:
        for method in PARAMETRIC_METHODS:
            path = result_path("parametric", "B", method, seed)
            if path.exists():
                continue
            observations = sensors if method == "Data-MLP" else None
            model, _, (training, history) = fit("B", method, seed, budget, parametric=True,
                                               observations=observations)
            metrics, maps = evaluate(model, ref)
            latency = inference_latencies(model, ref)
            store_run(path, {**metrics, **latency, **training, "benchmark": "B",
                             "method": method, "seed": seed}, history, u_pred=maps)
            del model


if __name__ == "__main__":
    _, budget = arguments()
    configure(budget)
    run_parametric(budget)
