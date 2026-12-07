"""Reference data validation, physical coordinates and sensor sampling."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.io import loadmat

from models import ALPHA_X, ALPHA_Y


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEEDS = (42, 1024, 2025, 3407, 7777)
PLOT_TIMES_B = np.linspace(0, 1, 6)


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def process_a():
    raw = DATA / "pinnacle_heat_multiscale.dat"
    code = DATA / "pinnacle_heat_pde_ref.py"
    relevant = code.read_text(encoding="utf-8").split("class Heat2D_Multiscale", 1)[1].split(
        "class Heat2D_ComplexGeometry", 1
    )[0]
    for item in (
        "bbox=[0, 1, 0, 1, 0, 5]",
        "pde_coef=(1 / np.square(500 * np.pi), 1 / np.square(np.pi))",
        "init_coef=(20 * np.pi, np.pi)",
        "'type': 'ic'",
        "'function': (lambda _: 0)",
        "'type': 'dirichlet'",
    ):
        assert item in relevant, item
    with raw.open(encoding="utf-8") as handle:
        header = [next(handle).strip() for _ in range(9)]
        array = np.loadtxt(handle, comments="%")
    times = np.array(re.findall(r"@ t=(\d+(?:\.\d+)?)", header[-1]), dtype="float64")
    assert array.shape == (12657, 53) and np.isfinite(array).all()
    assert times.shape == (51,) and np.allclose(times, np.linspace(0, 5, 51))
    xy, u = array[:, :2], array[:, 2:]
    assert np.unique(xy, axis=0).shape == xy.shape
    assert np.allclose(xy.min(axis=0), 0) and np.allclose(xy.max(axis=0), 1)
    # COMSOL may print tiny coordinate roundoff at an exact boundary.
    xy = xy.clip(0, 1)
    bnd = np.isclose(xy, 0).any(axis=1) | np.isclose(xy, 1).any(axis=1)
    u0 = np.sin(20 * np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])
    rate = ALPHA_X * (20 * np.pi)**2 + ALPHA_Y * np.pi**2
    exact = u0[:, None] * np.exp(-rate * times)
    x = np.linspace(0, 1, 129)
    plot_indices = np.arange(0, 51, 10)
    grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1)
    raster = LinearNDInterpolator(xy, u[:, plot_indices])(grid)
    assert np.isfinite(raster).all()
    np.savez_compressed(DATA / "benchmark_A_multiscale.npz", xy=xy, t=times, u=u,
                        plot_x=x, plot_y=x, plot_t=times[plot_indices], plot_u=raster)
    base = "https://raw.githubusercontent.com/i207M/PINNacle/main/"
    write_json(DATA / "benchmark_A_meta.json", {
        "case": "Heat2D_Multiscale", "paper_doi": "10.52202/079017-2442",
        "reference_url": base + "ref/heat_multiscale.dat",
        "pde_code_url": base + "src/pde/heat.py",
        "source_sha256": {raw.name: sha256(raw), code.name: sha256(code)},
        "reference": "COMSOL 6.0.0.354, heat_case2.mph; irregular spatial nodes",
        "shape_raw": list(array.shape), "axis_order_u": ["spatial_node", "time"],
        "column_order": ["x", "y", *[f"u(K)@t={t:g}" for t in times]],
        "spatial_domain": [[0, 1], [0, 1]], "time_coordinates": times.tolist(),
        "pde": "u_t - alpha_x*u_xx - alpha_y*u_yy = 0",
        "alpha_x": ALPHA_X, "alpha_y": ALPHA_Y, "diffusivity_ratio": ALPHA_Y / ALPHA_X,
        "ic": "sin(20*pi*x)*sin(pi*y)", "bc": "u=0 on all four boundaries",
        "analytical_decay_rate": rate, "analytical_role": "PDE implementation verification only",
        "comsol_ic_max_abs_difference": float(np.max(np.abs(u[:, 0] - u0))),
        "comsol_boundary_max_abs": float(np.max(np.abs(u[bnd]))),
        "comsol_vs_analytical_rel_l2": float(np.linalg.norm(u - exact) / np.linalg.norm(exact)),
        "plot_reference": "linear interpolation of COMSOL nodes to x/y 129x129, evaluated at 6 source times",
    })
    print(f"Benchmark A validated: {len(xy)} nodes x {len(times)} times.", flush=True)


def grid_points(axes):
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))


def add_condition(points, condition):
    return np.concatenate((points, np.broadcast_to(condition, (len(points), 2))), axis=1)


def sensor_points(n_side, times):
    locations = np.linspace(0, 1, n_side + 2)[1:-1]
    return grid_points((locations, locations, times))


def sensor_values(axes, u, points):
    return RegularGridInterpolator(axes, u, method="linear")(points)


class ReferenceA:
    def __init__(self):
        with np.load(DATA / "benchmark_A_multiscale.npz") as archive:
            self.u = archive["u"]
            xy, t = archive["xy"], archive["t"]
            self.plot_u = archive["plot_u"]
            self.plot_axes = tuple(archive[f"plot_{key}"] for key in ("x", "y", "t"))
        self.points = np.column_stack((np.repeat(xy, len(t), axis=0), np.tile(t, len(xy))))
        self.plot_points = grid_points(self.plot_axes)


class ReferenceB:
    def __init__(self, parametric=False):
        path = DATA / "benchmark_B_matlab.mat"
        columns = ["x", "y", "t", "parameters", "train_indices", "test_indices"]
        columns += ["u_conditions"] if parametric else ["x_ref", "y_ref", "t_ref", "u_ref", "alpha_ref"]
        self.raw = loadmat(path, variable_names=columns, squeeze_me=True)
        self.timing = json.loads((DATA / "matlab_timing_and_grid_check.json").read_text(encoding="utf-8"))
        self.parameters = self.raw["parameters"]
        self.train_indices = self.raw["train_indices"] - 1
        self.test_indices = self.raw["test_indices"] - 1
        self.axes = tuple(self.raw[k] for k in ("x", "y", "t"))
        assert self.timing["matlab_release"] == "2025b" and self.parameters.shape == (16, 2)
        assert np.array_equal(self.parameters, self.timing["condition_parameters"])
        assert np.array_equal(np.sort(np.r_[self.train_indices, self.test_indices]), np.arange(16))
        assert tuple(map(len, self.axes)) == (129, 129, 201)
        self.plot_axes = (*self.axes[:2], PLOT_TIMES_B)
        self.plot_points = grid_points(self.plot_axes)
        if parametric:
            self.fields = self.raw["u_conditions"]
            assert self.fields.shape == (129, 129, 201, 16) and np.isfinite(self.fields).all()
            self.eval_axes = (self.axes[0][::2], self.axes[1][::2], self.axes[2][::5])
        else:
            self.axes_ref = tuple(self.raw[f"{k}_ref"] for k in ("x", "y", "t"))
            self.u_ref = self.raw["u_ref"]
            assert self.u_ref.shape == (257, 257, 401) and np.isfinite(self.u_ref).all()
            self.eval_axes = (self.axes_ref[0][::4], self.axes_ref[1][::4], self.axes_ref[2][::10])
            self.u = self.u_ref[::4, ::4, ::10]
            self.plot_u = self.u_ref[::2, ::2, ::80]
            self.alpha_plot = self.raw["alpha_ref"][::2, ::2]
        self.points = grid_points(self.eval_axes)

    def parametric_sensors(self):
        points = sensor_points(6, np.linspace(0, 1, 41))
        inputs = np.concatenate([add_condition(points, self.parameters[i]) for i in self.train_indices])
        values = np.concatenate([sensor_values(self.axes, self.fields[:, :, :, i], points)
                                 for i in self.train_indices])
        return inputs, values

    def inverse_sensors(self, side, noise, seed):
        points = sensor_points(side, np.linspace(0, 1, 41))
        truth = sensor_values(self.axes_ref, self.u_ref, points)
        rng = np.random.default_rng(np.random.SeedSequence([seed, side, 1709]))
        obs = truth * (1 + noise * rng.standard_normal(len(truth)))
        return points, obs, truth


if __name__ == "__main__":
    process_a()
