"""FP32 CUDA training, forward comparisons and Benchmark A/B ablations."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch
from torch import nn

from benchmarks import DATA, RESULTS, SEEDS, ReferenceA, ReferenceB, sha256, write_json
from losses import causal_weights, error_metrics, residual
from models import ALPHA_X, ALPHA_Y, METHODS, FieldDiffusivity, Temperature, initial


CUDA = torch.device("cuda")
FOURIER_METHODS = ("Vanilla-PINN", "RFF-PINN", "Causal-PINN", "SA-PINN", "FMC-PINN")
ABLATIONS = ("w/o AMF", "w/o Hard-BC/IC", "w/o Causal-RAD", "w/o L-BFGS")
PARAMETRIC_METHODS = ("FMC-PINN", "Data-MLP", "Vanilla-PINN")
INVERSE_METHODS = ("FMC-PINN-Inv", "Vanilla-PINN-Inv")
RUNS = RESULTS / "phase1_runs"
SLICES = 4
PDE_PROBE_POINTS = 1024


@dataclass(frozen=True)
class Budget:
    adam_steps: int = 156
    inverse_steps: int = 164
    lbfgs_steps: int = 12
    batch: int = 512
    width: int = 152
    adam_lr: float = 0.001
    rad_period: int = 24


class Collocation:
    def __init__(self, seed, horizon, dim, batch):
        self.engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
        self.horizon = horizon
        self.batch = batch
        self.dim = dim
        self.offset = torch.arange(SLICES, device=CUDA).repeat_interleave(batch // SLICES)
        self.scale = torch.tensor([1, 1, horizon / SLICES, 0.06, 0.8][:dim], device=CUDA)
        self.shift = torch.tensor([0, 0, 0, 0.02, 0.8][:dim], device=CUDA)

    def draw(self, multiplier=1):
        points = self.engine.draw(self.batch * multiplier).to(CUDA) * self.scale + self.shift
        offsets = self.offset.repeat_interleave(multiplier) * (self.horizon / SLICES)
        points[:, 2] += offsets
        return points


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32, device=CUDA)


def verify_residual():
    class ExactMode(nn.Module):
        benchmark = "A"
        parametric = False

        def forward(self, x):
            return initial(x, "A") * torch.exp(
                -(ALPHA_X * (20 * math.pi)**2 + ALPHA_Y * math.pi**2) * x[:, 2:3]
            )

    class Polynomial(nn.Module):
        benchmark = "B"
        parametric = False

        def forward(self, x):
            return x[:, :1]**2 + 2*x[:, 1:2]**2 + 3*x[:, 2:3]

    class Coefficient(nn.Module):
        def forward(self, x):
            return 1 + x[:, :1] + 2*x[:, 1:2]

    points = Collocation(906, 5, 3, 256).draw()
    absolute_a = float(residual(ExactMode(), points, training=False)[0].abs().max())
    points = Collocation(906, 1, 3, 256).draw()
    x, y, t = points.split(1, dim=1)
    expected = 3 - 6 * (1 + x + 2*y) - 2*x - 8*y - (
        1.2 * torch.exp(-30*((x-0.5)**2 + (y-0.5)**2)) * (1-0.3*torch.cos(2*math.pi*t))
    )
    absolute_b = float((residual(Polynomial(), points, Coefficient(), training=False)[0] - expected)
                       .abs().max())
    assert absolute_a < 2e-6 and absolute_b < 6e-6
    return {"A_exact_mode_max_abs_residual": absolute_a,
            "B_polynomial_manufactured_max_abs_error": absolute_b}


def configure(budget):
    assert budget.batch >= 32 and budget.batch % SLICES == 0
    assert min(budget.adam_steps, budget.inverse_steps, budget.lbfgs_steps) >= 1
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 1 requires CUDA-enabled PyTorch and an available GPU.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    assert float(torch.ones(2, device=CUDA).sum()) == 2
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    env = {
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "platform": platform.platform(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__, "gpu": torch.cuda.get_device_name(),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "nvidia_driver": driver, "cpu_torch_threads": torch.get_num_threads(),
        "cuda_available": True, "training_precision": "FP32; TF32 disabled",
        "pde_implementation_checks": verify_residual(),
    }
    write_json(RESULTS / "env_info.json", env)
    RUNS.mkdir(exist_ok=True)
    manifest = {
        "budget": asdict(budget), "seeds": list(SEEDS),
        "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                          if p.stem not in {"evaluate_stats", "plot_figures"}},
        "implementation": {
            "collocation": "four equal temporal strata of scrambled Sobol points; physical coordinates",
            "adam": "AdamW, weight decay 1e-5, two endpoint batches of n=batch/4 on soft methods",
            "lbfgs": "fixed samples and frozen weights, lr=.25, history=10, no line search",
            "ablation_without_lbfgs": "same AdamW checkpoint; optimization stops before polish",
            "soft_ic_bc_coefficients": {"A": [20, 10], "B": [10, 10]},
            "observations": "36 sensors x 41 times per training condition for Data-MLP; inverse relative Gaussian",
            "observation_loss_weight_inverse": 50,
            "field_h1_gradient_weight": 0.02,
            "rad": "residual-squared proportional sampling with mean-based floor within each time stratum",
            "inference": "CPU-output final 129x129 field; warmups and median of 3 samples; all parameters cached",
        },
    }
    target = RUNS / "manifest.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != manifest:
        if any(RUNS.glob("*.npz")):
            raise RuntimeError(f"Existing run logs have a different code or budget: {target}")
    write_json(target, manifest)
    for benchmark, names in (("A", ("benchmark_A_multiscale.npz",)),
                             ("B", ("benchmark_B_matlab.mat", "matlab_timing_and_grid_check.json"))):
        if all((DATA / name).exists() for name in names):
            hashes = {name: sha256(DATA / name) for name in names}
            record = RUNS / f"reference_{benchmark}.json"
            if record.exists() and json.loads(record.read_text(encoding="utf-8")) != hashes:
                raise RuntimeError(f"Reference {benchmark} differs from the completed runs.")
            write_json(record, hashes)


def sample_boundaries(sampler, method):
    if method.hard or method.data_only:
        return None
    n = sampler.batch // SLICES
    assert n >= 4 and n % 4 == 0
    bc = sampler.draw()[:n].clone()
    ic = sampler.draw()[:n].clone()
    # The draw above takes the first stratum; rescale its time to the full horizon.
    bc[:, 2] *= SLICES
    ic[:, 2] = 0
    quarter = n // 4
    bc[:quarter, 0] = 0.0
    bc[quarter:2 * quarter, 0] = 1.0
    bc[2 * quarter:3 * quarter, 1] = 0.0
    bc[3 * quarter:, 1] = 1.0
    return ic, bc


def fit(benchmark, name, seed, budget, parametric=False, observations=None, alpha_class=None,
        adam_only_callback=None):
    method = METHODS[name]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = torch.Generator(device=CUDA).manual_seed(seed + 6061)
    model = Temperature(benchmark, parametric, method, budget.width).to(CUDA)
    alpha = alpha_class().to(CUDA) if alpha_class else None
    parameters = list(model.parameters()) + (list(alpha.parameters()) if alpha is not None else [])
    parameter_groups = [{"params": model.parameters()}]
    if alpha is not None:
        parameter_groups.append({"params": alpha.parameters(), "lr": 5 * budget.adam_lr,
                                 "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(parameter_groups, lr=budget.adam_lr, weight_decay=1e-5, fused=True)
    sampler = Collocation(seed + 31, model.horizon, 5 if parametric else 3, budget.batch)
    endpoints = Collocation(seed + 32, model.horizon, sampler.dim, budget.batch)
    candidates_sampler = Collocation(seed + 33, model.horizon, sampler.dim, budget.batch)
    boundary = sample_boundaries(endpoints, method)
    n_sensor_batch = budget.batch
    adam_count = budget.inverse_steps if alpha is not None else budget.adam_steps
    history = []
    pde_bank = None
    if method.adaptive:
        pde_bank = torch.stack([sampler.draw() for _ in range(8)])
        adaptive_pde = nn.Parameter(torch.zeros(8, budget.batch, 1, device=CUDA))
        adaptive_bc = nn.Parameter(torch.zeros(budget.batch // SLICES, 1, device=CUDA))
        adversary = torch.optim.Adam([adaptive_pde, adaptive_bc], lr=0.03, maximize=True, fused=True)
    previous_rad = None

    def data_batch():
        if observations is None:
            return None
        x, u = observations
        selected = torch.randint(len(x), (n_sensor_batch,), generator=rng, device=CUDA)
        return x[selected], u[selected]

    def loss_at(x, sensor, ab, frozen_weights=None, adaptive_weights=None):
        zero = next(model.parameters()).new_zeros(())
        pde, ic_loss, bc_loss, data_loss, smoothness = (zero,) * 5
        causal = frozen_weights
        if not method.data_only:
            pde_error, alpha_grad = residual(model, x, alpha)
            squares = pde_error.square()
            if method.causal:
                if causal is None:
                    causal = causal_weights(squares)
                squares = causal[:, None] * squares
            if adaptive_weights is not None:
                squares = adaptive_weights[0] * squares
            pde = squares.mean()
            if isinstance(alpha, FieldDiffusivity):
                smoothness = 0.02 * alpha_grad.square().sum(dim=1).mean()
        if ab is not None:
            ic, bc = ab
            ic_loss = (model(ic) - initial(ic, benchmark)).square().mean() * (20 if benchmark == "A" else 10)
            bc_error = model(bc).square()
            if adaptive_weights is not None:
                bc_error = adaptive_weights[1] * bc_error
            bc_loss = 10 * bc_error.mean()
        if sensor is not None:
            x_data, y_data = sensor
            data_loss = (1 if method.data_only else 50) * (model(x_data) - y_data).square().mean()
        total = pde + ic_loss + bc_loss + data_loss + smoothness
        return total, torch.stack((total, pde, ic_loss, bc_loss, data_loss, smoothness)).detach()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = perf_counter()
    for step in range(adam_count):
        optimizer.zero_grad(set_to_none=True)
        uniform = sampler.draw()
        adaptive_weights = None
        if method.adaptive:
            bank = step % len(pde_bank)
            x = pde_bank[bank]
            adversary.zero_grad(set_to_none=True)
            adaptive_weights = (2 * adaptive_pde[bank].sigmoid(), 2 * adaptive_bc.sigmoid())
        elif method.rad and step > 0 and step % budget.rad_period == 0:
            candidates = candidates_sampler.draw(multiplier=4)
            values = residual(model, candidates, alpha, training=False)[0].detach()
            scores = values.square().reshape(SLICES, -1)
            probability = scores + scores.mean(dim=1, keepdim=True) + 1e-8
            positions = torch.multinomial(probability, budget.batch // SLICES,
                                          replacement=False, generator=rng)
            previous_rad = candidates.reshape(SLICES, -1, sampler.dim).gather(
                1, positions[:, :, None].expand(-1, -1, sampler.dim)
            ).reshape(-1, sampler.dim)
            x = previous_rad
        else:
            # Uniform updates keep full support alongside residual-adapted updates.
            x = previous_rad if previous_rad is not None and step % 2 else uniform
        if not method.adaptive and step % 8 == 0:
            boundary = sample_boundaries(endpoints, method)
        loss, parts = loss_at(x, data_batch(), boundary, adaptive_weights=adaptive_weights)
        loss.backward()
        optimizer.step()
        if method.adaptive:
            adversary.step()
        history.append(parts)
    torch.cuda.synchronize()

    initial_peak = (0, 0)

    def snapshot():
        allocated = max(initial_peak[0], torch.cuda.max_memory_allocated() / 2**20)
        reserved = max(initial_peak[1], torch.cuda.max_memory_reserved() / 2**20)
        metrics = {
            "parameters": sum(p.numel() for p in parameters),
            "temperature_parameters": sum(p.numel() for p in model.parameters()),
            "auxiliary_trainable_parameters": (adaptive_pde.numel() + adaptive_bc.numel())
            if method.adaptive else (0 if alpha is None else sum(p.numel() for p in alpha.parameters())),
            "training_s": perf_counter() - started,
            "peak_allocated_mib": allocated,
            "peak_reserved_mib": reserved,
            "adam_updates": adam_count, "lbfgs_objective_evaluations": len(history) - adam_count,
            "collocation_batch": 0 if method.data_only else budget.batch,
            "sensor_batch": 0 if observations is None else budget.batch,
        }
        array = torch.stack(history).cpu().numpy()
        if not np.isfinite(array).all():
            raise FloatingPointError(f"Non-finite loss for {benchmark}/{name}/{seed}")
        if metrics["peak_reserved_mib"] >= 2500:
            raise MemoryError(f"CUDA peak reserved exceeds 2500 MiB: {metrics}")
        return metrics, array

    if adam_only_callback is not None:
        current_metrics, current_history = snapshot()
        initial_peak = (current_metrics["peak_allocated_mib"], current_metrics["peak_reserved_mib"])
        adam_only_callback(model, current_metrics, current_history)
        torch.cuda.reset_peak_memory_stats()
    if method.polish:
        # Preserve the training-time measurement when the caller evaluated the Adam-only checkpoint.
        if adam_only_callback is not None:
            started += adam_only_callback.elapsed
        x = pde_bank[-1] if method.adaptive else sampler.draw()
        ab = boundary if method.adaptive else sample_boundaries(endpoints, method)
        sensor = data_batch()
        frozen = None
        if method.causal:
            frozen = causal_weights(residual(model, x, alpha, training=False)[0].detach().square())
        adaptive_weights = None
        if method.adaptive:
            adaptive_weights = (2 * adaptive_pde[-1].sigmoid().detach(), 2 * adaptive_bc.sigmoid().detach())
        polish = torch.optim.LBFGS(parameters, lr=0.25, max_iter=1, history_size=10,
                                  tolerance_grad=0.0, tolerance_change=0.0)

        def closure():
            polish.zero_grad(set_to_none=True)
            loss, parts = loss_at(x, sensor, ab, frozen, adaptive_weights)
            loss.backward()
            history.append(parts)
            return loss

        for _ in range(budget.lbfgs_steps):
            polish.step(closure)
    torch.cuda.synchronize()
    return model.eval(), None if alpha is None else alpha.eval(), snapshot()


def predict(model, points, shape, device=CUDA):
    output = np.empty(len(points), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(points), 4096):
            batch = torch.as_tensor(points[i:i+4096], dtype=torch.float32, device=device)
            output[i:i+len(batch)] = model(batch).flatten().cpu().numpy()
    return output.reshape(shape)


def residual_rms(model, alpha=None, condition=None):
    points = Collocation(339, model.horizon, 3, PDE_PROBE_POINTS).draw()
    if condition is not None:
        points = torch.cat((points, tensor(condition).expand(len(points), 2)), dim=1)
    error = residual(model, points, alpha, training=False)[0].detach()
    return float(error.square().mean().sqrt())


def result_path(experiment, benchmark, method, seed, suffix=""):
    tag = method.replace("/", "").replace(" ", "_").replace("(", "").replace(")", "")
    return RUNS / f"{experiment}_{benchmark}_{tag}_{seed}{suffix}.npz"


def store_run(path, metrics, history, **arrays):
    assert np.isfinite(history).all()
    assert all(np.isfinite(item).all() for item in arrays.values()), path
    metadata = json.dumps(metrics, allow_nan=False)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, metrics=metadata, loss_history=history, **arrays)
    temporary.replace(path)
    print(f"{path.stem} | Rel-L2(u)={metrics['u_rel_l2']:.6g} | "
          f"train={metrics['training_s']:.3f}s | CUDA reserved={metrics['peak_reserved_mib']:.1f}MiB",
          flush=True)


def score_forward(ref, model, train_metrics):
    pred = predict(model, ref.points, ref.u.shape)
    metrics = {**error_metrics(pred, ref.u), "pde_rms": residual_rms(model), **train_metrics}
    grid = predict(model, ref.plot_points, ref.plot_u.shape)
    return metrics, grid


class AdamCheckpoint:
    def __init__(self, reference, benchmark, seed):
        self.reference = reference
        self.benchmark = benchmark
        self.seed = seed
        self.elapsed = 0.0

    def __call__(self, model, metrics, history):
        start = perf_counter()
        path = result_path("ablation", self.benchmark, "w/o L-BFGS", self.seed)
        if not path.exists():
            result, grid = score_forward(self.reference, model, metrics)
            store_run(path, {**result, "benchmark": self.benchmark,
                             "method": "w/o L-BFGS", "seed": self.seed}, history, u_pred=grid)
        self.elapsed = perf_counter() - start
        # Exclude buffers from evaluation before resuming training.
        torch.cuda.empty_cache()


def run_forward(benchmark, budget):
    ref = ReferenceA() if benchmark == "A" else ReferenceB()
    names = (*FOURIER_METHODS, *ABLATIONS[:-1]) if benchmark == "A" else ("FMC-PINN", *ABLATIONS[:-1])
    for seed in SEEDS:
        for name in names:
            experiment = "comparison" if benchmark == "A" and name in FOURIER_METHODS else "ablation"
            path = result_path(experiment, benchmark, name, seed)
            if path.exists():
                continue
            checkpoint = AdamCheckpoint(ref, benchmark, seed) if name == "FMC-PINN" else None
            model, _, (training, history) = fit(benchmark, name, seed, budget, adam_only_callback=checkpoint)
            metrics, grid = score_forward(ref, model, training)
            store_run(path, {**metrics, "benchmark": benchmark, "method": name, "seed": seed},
                      history, u_pred=grid)
            del model


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("A", "B", "all"), default="all")
    for field, value in asdict(Budget()).items():
        parser.add_argument("--" + field.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    return args.part, Budget(**{field: getattr(args, field) for field in asdict(Budget())})


def main():
    part, budget = arguments()
    configure(budget)
    if part in {"A", "all"}:
        run_forward("A", budget)
    if part in {"B", "all"}:
        from train_inverse import run_inverse
        from train_parametric import run_parametric
        run_forward("B", budget)
        run_parametric(budget)
        run_inverse(budget)


if __name__ == "__main__":
    main()
