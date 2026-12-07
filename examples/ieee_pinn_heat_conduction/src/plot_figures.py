"""Export the Phase 2 IEEE figures from the verified Phase 1 archive."""

import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, LogLocator, PercentFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SOURCE = FIGURES / "source_data"
SKILL = Path(os.environ.get(
    "NATURE_FIGURE_SCRIPTS", Path.home() / ".codex/skills/nature-figure/scripts"
))
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

WIDTH = 7.16
FMC = "FMC-PINN"
VANILLA = "Vanilla-PINN"
FULL = "FMC-PINN (Full)"
INV = "FMC-PINN-Inv"
VINV = "Vanilla-PINN-Inv"
COMSOL = "COMSOL FEM"
MATLAB = "MATLAB R2025b"
METHODS = (VANILLA, "RFF-PINN", "Causal-PINN", "SA-PINN", FMC)
ABLATIONS = (FULL, "w/o AMF", "w/o Hard-BC/IC", "w/o Causal-RAD", "w/o L-BFGS")
COLORS = {
    FMC: "#1F4E79", FULL: "#1F4E79", INV: "#0072B2",
    VANILLA: "#7F7F7F", VINV: "#7F7F7F", "RFF-PINN": "#E69F00",
    "Causal-PINN": "#009E73", "SA-PINN": "#CC79A7", "Data-MLP": "#D55E00",
    COMSOL: "#111111", MATLAB: "#111111", "Reference": "#111111",
    "w/o AMF": "#E69F00", "w/o Causal-RAD": "#5D4389",
}
STYLES = {
    VANILLA: "--", VINV: "--", "RFF-PINN": "-.", "Causal-PINN": ":",
    "SA-PINN": (0, (4, 2, 1, 2)), "Data-MLP": "--",
    "w/o AMF": "-.", "w/o Causal-RAD": "-.",
}
MUTED = "#415263"
INK = "#1b2733"
REL_U = "Rel-L₂(u)"
REL_A = "Rel-L₂(α)"

mpl.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.labelpad": 3,
    "xtick.major.size": 2.3, "ytick.major.size": 2.3,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
    "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "image.interpolation": "nearest",
})


class Archive:
    """Access arrays by the Phase 1 catalog and validate paired seed order."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.seeds = arrays["seeds"]
        assert len(self.seeds) == len(set(self.seeds)) == 5
        self.catalog = {
            (row["table"], row["benchmark"], row["method"], row["sensors"],
             row["noise_percent"]): row["prefix"]
            for row in json.loads(arrays["catalog_json"].item())
        }

    def grid(self, case):
        return tuple(self.arrays[f"{case}_{axis}"] for axis in "xyt")

    def series(self, table, case, method, field="u_pred", sensors=0, noise=0):
        key = self.catalog[table, case, method, sensors, noise]
        values = self.arrays[f"{key}_{field}"]
        assert len(values) == len(self.seeds) and np.isfinite(values).all()
        return values

    def table(self, name):
        frame = pd.read_csv(RESULTS / f"{name}_per_seed.csv", float_precision="round_trip")
        assert frame.notna().all().all() and set(frame.seed) == set(self.seeds)
        return frame


def write_data(name, table):
    table.to_csv(SOURCE / f"{name}.csv", index=False, encoding="utf-8")


def series_frame(method, x, values, x_name, value_name, seeds):
    if values.ndim == 1:
        return pd.DataFrame({"method": method, x_name: x, value_name: values})
    index = pd.MultiIndex.from_product([seeds, x], names=["seed", x_name])
    frame = index.to_frame(index=False)
    return frame.assign(method=method, **{value_name: values.reshape(-1)})


def field_frame(x, y, **values):
    grid = pd.MultiIndex.from_product([x, y], names=["x", "y"]).to_frame(index=False)
    return grid.assign(**{name: z.reshape(-1) for name, z in values.items()})


def positioned(fig, x, y, w, h):
    return fig.add_axes((x / WIDTH, y / fig.get_figheight(), w / WIDTH, h / fig.get_figheight()))


def tag(ax, letter, title):
    delta = ScaledTranslation(0, 5 / 72, ax.figure.dpi_scale_trans)
    ax.set_gid(letter)
    ax.text(0, 1, letter, transform=ax.transAxes + delta, fontsize=8,
            fontweight="bold", va="bottom")
    title_delta = ScaledTranslation(12 / 72, 5 / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, title, transform=ax.transAxes + title_delta, fontsize=7,
            fontweight="bold", va="bottom")


def export(fig, name, panels, rows=(), columns=()):
    stem = FIGURES / name
    require_matplotlib_panel_alignment(
        fig, axes=panels, row_groups=list(rows), column_groups=list(columns),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True,
        strict=True, json_out=stem.with_suffix(".alignment.json"),
    )
    for extension in (".pdf", ".svg"):
        fig.savefig(stem.with_suffix(extension), dpi=600)
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def maps(container, x, y, specs, columns, rows, bars):
    """Render consistently sized maps in a labeled panel's coordinate space."""
    container.set_axis_off()
    map_axes = []
    for i, (title, values, norm, cmap, sensors) in enumerate(specs):
        left, width = columns[i % len(columns)]
        bottom, height = rows[i // len(columns)]
        ax = container.inset_axes((left, bottom, width, height))
        map_axes.append(ax)
        ax.pcolormesh(x, y, values.T, norm=norm, cmap=cmap, shading="nearest", rasterized=True)
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), xticks=[], yticks=[])
        ax.set_title(title, pad=3, fontsize=6.5)
        if sensors is not None:
            ax.scatter(sensors[:, 0], sensors[:, 1], marker="o", s=7,
                       facecolors="white", edgecolors=INK, linewidths=0.45)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for bounds, norm, cmap, label, ticks in bars:
        cax = container.inset_axes(bounds, label="<colorbar")
        bar = container.figure.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
            orientation="horizontal", ticks=ticks,
        )
        bar.outline.set_visible(False)
        bar.set_label(label, labelpad=2, fontsize=6.5)
    return map_axes


def line(ax, x, values, method, *, band=False):
    styles = dict(color=COLORS[method], linestyle=STYLES.get(method, "-"),
                  linewidth=1.2 if method in (FMC, FULL, INV) else 0.85)
    if band:
        center = values.mean(axis=0)
        sd = values.std(axis=0, ddof=1)
        if ax.get_yscale() == "log":
            # A non-positive lower limit cannot be displayed on a log axis.
            low = np.maximum(center - sd, ax.get_ylim()[0])
        else:
            low = np.maximum(center - sd, 0)
        ax.fill_between(x, low, center + sd, color=styles["color"], alpha=0.13, linewidth=0)
    else:
        center = values
    ax.plot(x, center, label=method, **styles)


def legend(ax, cols, offset=1.20, **kwargs):
    ax.legend(loc="lower left", bbox_to_anchor=(-0.012, offset), ncol=cols,
              borderaxespad=0, handlelength=1.65, columnspacing=0.8,
              handletextpad=0.35, **kwargs)


def log_labels(axis):
    superscripts = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

    def decade(value, _):
        return "10" + str(round(np.log10(value))).translate(superscripts)

    axis.set_major_formatter(FuncFormatter(decade))


def percent(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=None))


def multiscale(data):
    name = "fig2_multiscale_benchmark"
    table = "exp1_multiscale"
    x, y, t = data.grid("A")
    ref = data.arrays["A_u_true"]
    # Earliest archived post-initial slice retains the strongest measured mode.
    it = 1
    iy = int(np.flatnonzero(np.isclose(y, 0.5)).item())
    pred = {method: data.series(table, "A", method) for method in METHODS}
    raw = {m: pred[m][..., it] for m in (VANILLA, FMC)}
    target = ref[..., it]
    errors = {m: np.abs(z - target) for m, z in raw.items()}
    mean = {m: z.mean(axis=0) for m, z in raw.items()}
    err = {m: np.abs(z - target) for m, z in mean.items()}
    amplitude = max(abs(z).max() for z in [target, *mean.values()])
    scale_u = mpl.colors.Normalize(-amplitude, amplitude)
    scale_e = mpl.colors.Normalize(0, max(z.max() for z in err.values()))
    fig = plt.figure(figsize=(WIDTH, 4.48))
    a = positioned(fig, 0.23, 2.22, 6.69, 2.03)
    b = positioned(fig, 0.53, 0.46, 2.92, 1.29)
    c = positioned(fig, 4.00, 0.46, 2.92, 1.29)
    tag(a, "a", f"Temperature and absolute error at t = {t[it]:g}")
    tag(b, "b", "Midline temperature")
    tag(c, "c", "Recorded training objective")
    specs = [
        (COMSOL, target, scale_u, "RdBu_r", None),
        (VANILLA, mean[VANILLA], scale_u, "RdBu_r", None),
        (FMC, mean[FMC], scale_u, "RdBu_r", None),
        ("Vanilla-PINN error", err[VANILLA], scale_e, "PuBu", None),
        ("FMC-PINN error", err[FMC], scale_e, "PuBu", None),
    ]
    maps(a, x, y, specs, [(0.204 * i, 0.184) for i in range(5)], [(0.32, 0.606)], [
        ((0.02, 0.19, 0.55, 0.05), scale_u, "RdBu_r", "Temperature u (K)", [-0.5, 0, 0.5]),
        ((0.64, 0.19, 0.33, 0.05), scale_e, "PuBu", "Absolute error (K)", [0, 0.15, 0.30]),
    ])
    a.text(-0.008, 0.59, "y", ha="right", fontsize=6.5)
    a.text(0.092, 0.262, "x", ha="center", fontsize=6.5)
    frames = []
    for method, values in raw.items():
        for seed, z, e in zip(data.seeds, values, errors[method]):
            frames.append(field_frame(x, y, reference_u=target, predicted_u=z,
                                      absolute_error=e).assign(method=method, seed=seed, t=t[it]))
        frames.append(field_frame(x, y, reference_u=target, predicted_u=mean[method],
                                  absolute_error=err[method]).assign(method=method, seed="mean", t=t[it]))
    write_data("fig2a_maps", pd.concat(frames, ignore_index=True))

    profiles = {COMSOL: ref[:, iy, it], **{m: v[:, :, iy, it] for m, v in pred.items()}}
    for method, v in profiles.items():
        line(b, x, v if v.ndim == 1 else v.mean(axis=0), method)
    b.set(xlim=(x[0], x[-1]), xlabel="x at y = 0.5", ylabel="Temperature u (K)")
    write_data("fig2b_midline", pd.concat(
        [series_frame(m, x, v, "x", "u", data.seeds) for m, v in profiles.items()],
        ignore_index=True).assign(y=y[iy], t=t[it]))

    histories = {m: data.series(table, "A", m, "loss_history")[:, :, 0] for m in METHODS}
    metrics = data.table(table)
    adam = int(metrics.adam_updates.unique().item())
    low = min(v.min() for v in histories.values())
    high = max(v.max() for v in histories.values())
    if low <= 0:
        raise ValueError("Logged objectives must be positive for log display")
    c.set(yscale="log", ylim=(low, high * 1.11), xlabel="Optimizer evaluation", ylabel="Training objective")
    log_labels(c.yaxis)
    logs = []
    for method, values in histories.items():
        evaluation = np.arange(1, values.shape[1] + 1)
        line(c, evaluation, values, method, band=True)
        log = series_frame(method, evaluation, values, "evaluation", "objective", data.seeds)
        logs.append(log.assign(phase=np.where(log.evaluation <= adam, "AdamW", "L-BFGS")))
    c.axvline(adam + 0.5, color="#9da9b0", linewidth=0.6, linestyle=":")
    legend(b, 3, offset=1.20)
    c.text(0.01, 1.23, "Mean ± SD, 5 seeds     ··· L-BFGS start",
           transform=c.transAxes, fontsize=6, color=MUTED)
    write_data("fig2c_training_objective", pd.concat(logs, ignore_index=True))
    write_data("fig2_final_relative_errors", metrics[["method", "seed", "u_rel_l2"]])
    export(fig, name, [a, b, c], rows=[["b", "c"]])


def ablation(data):
    fig = plt.figure(figsize=(WIDTH, 2.78))
    a, b, c = [positioned(fig, x0, 0.53, 1.82, 1.62) for x0 in (0.54, 2.91, 5.28)]
    tag(a, "a", "Ablation")
    tag(b, "b", "Temporal error")
    tag(c, "c", "Midline spectrum")
    table = data.table("exp2_ablation").query("benchmark == 'A'")
    codes = ("Full", "–AMF", "–BC/IC", "–Causal", "–L-BFGS")
    positions = np.arange(len(ABLATIONS))
    jitter = np.linspace(-0.13, 0.13, len(data.seeds))
    for i, method in enumerate(ABLATIONS):
        values = table.loc[table.method == method].set_index("seed").loc[data.seeds, "u_rel_l2"].to_numpy()
        color = COLORS[FMC] if i == 0 else "#687681"
        a.scatter(i + jitter, values, color=color, s=8, alpha=0.72, linewidths=0, zorder=3)
        a.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt="D",
                   color=color, markersize=3.1, capsize=2, linewidth=0.9, zorder=4)
    grouped = table.groupby("method").u_rel_l2
    ceiling = max(table.u_rel_l2.max(), (grouped.mean() + grouped.std()).max())
    a.set(xlim=(-0.45, 4.45), xticks=positions, xticklabels=codes, ylabel=REL_U,
          ylim=(0, ceiling * 1.08))
    a.tick_params(axis="x", length=0)
    percent(a)
    a.set_yticks([0, .25, .5, .75, 1, 1.25])
    a.text(0, 1.20, "Mean ± SD and seeds", transform=a.transAxes, color=MUTED, fontsize=6)
    a.text(0, -0.24, "–BC/IC  w/o Hard-BC/IC    –Causal  w/o Causal-RAD",
           transform=a.transAxes, fontsize=6, color=MUTED)
    write_data("fig3a_ablation", table[["method", "seed", "u_rel_l2"]])

    x, y, t = data.grid("A")
    ref = data.arrays["A_u_true"].astype(np.float64)
    comparator = data.series("exp1_multiscale", "A", VANILLA)
    full = data.series("exp2_ablation", "A", FULL)
    causal = data.series("exp2_ablation", "A", "w/o Causal-RAD")
    temporal = []
    for method, values in ((FULL, full), ("w/o Causal-RAD", causal), (VANILLA, comparator)):
        e = np.linalg.norm(values - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(0, 1))
        line(b, t / t[-1], e, method, band=True)
        temporal.append(series_frame(method, t / t[-1], e, "t_over_T", "relative_l2", data.seeds))
    b.set(xlim=(0, 1), xlabel="Time t/T", ylabel="Instantaneous error")
    percent(b)
    legend(b, 2, offset=1.15)
    write_data("fig3b_temporal_error", pd.concat(temporal, ignore_index=True))

    it = 1
    iy = int(np.flatnonzero(np.isclose(y, 0.5)).item())
    dx = np.diff(x)
    assert np.allclose(dx, dx[0]) and dx[0] > 0
    n = len(x) - 1
    assert n % 2 == 0
    frequency = np.fft.rfftfreq(n, dx[0])
    scale = np.full(len(frequency), 2 / n)
    scale[[0, -1]] = 1 / n
    spectra = []
    for method, values in ((COMSOL, ref), (FULL, full),
                           ("w/o AMF", data.series("exp2_ablation", "A", "w/o AMF"))):
        amplitude = abs(np.fft.rfft(values[..., :-1, iy, it], axis=-1)) * scale
        line(c, frequency, amplitude, method, band=amplitude.ndim > 1)
        spectra.append(series_frame(method, frequency, amplitude, "cycles_per_unit_x",
                                    "one_sided_amplitude", data.seeds))
    c.set(xlim=(0, frequency[-1]), xlabel="Spatial frequency (cycles per unit x)",
          ylabel="Fourier amplitude (K)")
    c.set_xticks([0, 10, 20, 40, 60])
    legend(c, 2, offset=1.15)
    write_data("fig3c_midline_spectra", pd.concat(spectra, ignore_index=True).assign(t=t[it], y=y[iy]))
    export(fig, "fig3_ablation_mechanisms", [a, b, c], rows=[["a", "b", "c"]])



def parametric(data):
    x, y, t = data.grid("B")
    reference = data.arrays["B_parametric_u_true"]
    conditions = data.arrays["B_parametric_test_points"]
    # Use the first held-out condition in archive order, at the last saved time.
    i = 0
    target = reference[i, ..., -1]
    methods = {m: data.series("exp3_parametric_speedup", "B", m)[:, i, ..., -1]
               for m in (FMC, "Data-MLP")}
    means = {m: v.mean(axis=0) for m, v in methods.items()}
    errors = {m: np.abs(v - target) for m, v in means.items()}
    norm_u = mpl.colors.Normalize(0, max(target.max(), means[FMC].max()))
    norm_e = mpl.colors.Normalize(0, max(v.max() for v in errors.values()))
    a1, q = conditions[i]

    fig = plt.figure(figsize=(WIDTH, 3.70))
    a = positioned(fig, 0.25, 0.85, 3.08, 2.48)
    b = positioned(fig, 3.96, 0.85, 2.96, 2.48)
    tag(a, "a", f"Held-out case  α₁ = {a1:g}, μq = {q:g}, t = {t[-1]:g}")
    tag(b, "b", "Accuracy and single-query latency")
    specs = [
        (MATLAB, target, norm_u, "cividis", None),
        (FMC, means[FMC], norm_u, "cividis", None),
        ("FMC-PINN error", errors[FMC], norm_e, "PuBu", None),
        ("Data-MLP error", errors["Data-MLP"], norm_e, "PuBu", None),
    ]
    # Place equal physical squares, with one compact shared scale per row.
    maps(a, x, y, specs, [(0.02, 0.33), (0.43, 0.33)], [(0.529, 0.410), (0.021, 0.410)], [
        ((0.81, 0.71, 0.17, 0.027), norm_u, "cividis", "u", [0, 0.2]),
        ((0.81, 0.21, 0.17, 0.027), norm_e, "PuBu", "|error|", [0, 0.05]),
    ])
    frames = []
    for method, values in methods.items():
        for seed, z in [*zip(data.seeds, values), ("mean", means[method])]:
            frames.append(field_frame(x, y, reference_u=target, predicted_u=z,
                                      absolute_error=np.abs(z - target)).assign(
                method=method, seed=seed, alpha1=a1, mu_q=q, t=t[-1]))
    write_data("fig4a_heldout_fields", pd.concat(frames, ignore_index=True))

    timing = json.loads((ROOT / "data/matlab_timing_and_grid_check.json").read_text(encoding="utf-8"))
    check = timing["grid_check"]
    seed_data = data.table("exp3_parametric_speedup")
    scatter = []
    b.set(xscale="log", yscale="log", xlabel="Nominal single-query latency (ms)", ylabel=REL_U)
    for method in (FMC, VANILLA, "Data-MLP"):
        group = seed_data[seed_data.method == method]
        for device, col, marker in (("CPU", "cpu_1_ms", "o"), ("GPU", "cuda_1_ms", "^")):
            points = group[["seed", col, "u_rel_l2"]].rename(
                columns={col: "latency_ms", "u_rel_l2": "relative_l2"})
            assert (points[["latency_ms", "relative_l2"]] > 0).all().all()
            m = points[["latency_ms", "relative_l2"]].mean()
            sd = points[["latency_ms", "relative_l2"]].std(ddof=1)
            assert (m > sd).all()
            b.errorbar(m.latency_ms, m.relative_l2, xerr=sd.latency_ms, yerr=sd.relative_l2,
                       color=COLORS[method], marker=marker, linestyle="none", linewidth=0.85,
                       capsize=2, markersize=4)
            scatter.append(points.assign(method=method, device=device, role="surrogate",
                                         error_scope="four held-out temperature trajectories",
                                         latency_scope="nominal final grid to host"))
    grid_errors = [
        check["coarse_vs_fine_common65"]["rel_l2"],
        check["medium_vs_fine_common65"]["rel_l2"], 0.0,
    ]
    grid_latency = np.asarray(check["solve_seconds"]) * 1000
    grid_size = np.asarray(check["grids"])[:, 0]
    numerical = pd.DataFrame({"latency_ms": grid_latency, "relative_l2": grid_errors,
                              "grid_size": grid_size, "method": MATLAB, "device": "CPU",
                              "role": ["grid check", "grid check", "reference"],
                              "error_scope": "nominal 65-grid common space-time nodes",
                              "latency_scope": "nominal complete trajectory"})
    for ms, error, size in zip(grid_latency[:2], grid_errors[:2], grid_size[:2]):
        b.plot(ms, error, "s", color=COLORS[MATLAB], markersize=3.6)
        b.annotate(f"{size}²", (ms, error), xytext=(7, 0), textcoords="offset points",
                   fontsize=6.5, va="center")
    b.set_ylim(2e-5, 1.4)
    b.set_xlim(7, grid_latency[-1] * 1.4)
    b.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    log_labels(b.yaxis)
    log_labels(b.xaxis)
    b.text(0.03, 0.955, "Neural errors on four held-out cases",
           transform=b.transAxes, va="top", fontsize=6, color=MUTED)
    b.text(0.03, 0.883, "MATLAB grid errors at the nominal case",
           transform=b.transAxes, va="top", fontsize=6, color=MUTED)
    b.text(0.98, 0.30, f"{grid_size[-1]}² reference: {grid_latency[-1]:,.0f} ms",
           transform=b.transAxes, ha="right", fontsize=6, color=MUTED)
    b.text(0.98, 0.25, "Zero self-error", transform=b.transAxes, ha="right", fontsize=6, color=MUTED)
    handles = [Line2D([], [], lw=1.6, color=COLORS[m], label=m) for m in (FMC, VANILLA, "Data-MLP")]
    handles.extend([Line2D([], [], lw=0, marker=s, color=INK, markersize=3.5, label=m)
                    for s, m in (("o", "CPU"), ("^", "GPU"), ("s", MATLAB))])
    a.text(0.01, -0.24, "Surrogates: mean ± SD across 5 seeds", transform=a.transAxes,
           fontsize=6.5, color=MUTED)
    b.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.19),
             ncol=3, handlelength=1.25, handletextpad=0.45, columnspacing=0.8,
             borderaxespad=0)
    write_data("fig4b_latency_accuracy_seeds", pd.concat(scatter, ignore_index=True))
    write_data("fig4b_matlab_grids", numerical)
    export(fig, "fig4_parametric_surrogate", [a, b], rows=[["a", "b"]])


def inverse_fields(data):
    table = "exp4_inverse_noise"
    x, y, _ = data.grid("B")
    truth = data.arrays["B_alpha_true"]
    pairs = {(method, noise): data.series(table, "B", method, "alpha_pred", 36, noise)
             for method in (INV, VINV) for noise in (2, 5)}
    means = {key: v.mean(axis=0) for key, v in pairs.items()}
    error = {key: np.abs(v - truth) / truth for key, v in means.items()}
    pooled = [truth, means[INV, 2], means[VINV, 2]]
    norm_a = mpl.colors.Normalize(min(v.min() for v in pooled), max(v.max() for v in pooled))
    norm_e = mpl.colors.Normalize(0, max(v.max() for v in error.values()))
    points = data.series(table, "B", INV, "sensor_points", 36, 2)
    assert np.array_equal(points, np.broadcast_to(points[0], points.shape))
    sensors = np.unique(points[0, :, :2], axis=0)
    assert sensors.shape == (36, 2)
    iy = int(np.argmin(abs(y - 0.65)))

    fig = plt.figure(figsize=(WIDTH, 4.66))
    a = positioned(fig, 0.25, 2.71, 1.76, 1.60)
    b = positioned(fig, 2.31, 2.71, 4.62, 1.60)
    c = positioned(fig, 0.25, 0.49, 3.65, 1.52)
    d = positioned(fig, 4.47, 0.49, 2.45, 1.52)
    tag(a, "a", "Reference and sensors")
    tag(b, "b", "Reconstructed diffusivity at 2% noise")
    tag(c, "c", "Pointwise relative error")
    tag(d, "d", "Cross-inclusion profile")
    span = 1.31 / 1.60
    ref_axes = maps(a, x, y, [("36 thermocouples", truth, norm_a, "viridis", sensors)],
         [(0.04, 1.31 / 1.76)], [(0.01, span)], [])
    ref_axes[0].plot([x[0], x[-1]], [y[iy]] * 2,
           color="#ffffff", linestyle="--", lw=0.60, zorder=2)
    maps(b, x, y, [(m, means[m, 2], norm_a, "viridis", None) for m in (INV, VINV)],
         [(0.04, 1.31 / 4.62), (0.37, 1.31 / 4.62)], [(0.01, span)], [
             ((0.72, 0.47, 0.25, 0.05), norm_a, "viridis", "Diffusivity α", [0.05, 0.08, 0.11]),
         ])

    keys = [(m, n) for m in (INV, VINV) for n in (2, 5)]
    titles = (("FMC  2%", 0), ("FMC  5%", 1), ("Vanilla  2%", 2), ("Vanilla  5%", 3))
    maps(c, x, y, [(label, error[keys[i]], norm_e, "PuBu", None) for label, i in titles],
         [(0.253 * i, 0.228) for i in range(4)], [(0.28, 0.228 * 3.65 / 1.52)], [
             ((0.13, 0.13, 0.73, 0.048), norm_e, "PuBu", "Fraction of reference α", [0, 0.1, 0.2, 0.3]),
         ])
    profiles = {"Reference": truth[:, iy], **{m: pairs[m, 2][:, :, iy] for m in (INV, VINV)}}
    for method, values in profiles.items():
        line(d, x, values, method, band=values.ndim == 2)
    d.set(xlim=(x[0], x[-1]), xlabel=f"x at y = {y[iy]:.3f}", ylabel="Diffusivity α")
    legend(d, 2, offset=1.21)
    d.text(0.0, 1.43, "2% noise · Mean ± SD, 5 seeds",
           transform=d.transAxes, va="top", fontsize=6, color=MUTED)
    frames = []
    for (method, noise), values in pairs.items():
        for seed, z in [*zip(data.seeds, values), ("mean", means[method, noise])]:
            frames.append(field_frame(x, y, reference_alpha=truth, predicted_alpha=z,
                                      pointwise_relative_error=np.abs(z - truth) / truth).assign(
                method=method, seed=seed, noise_percent=noise, sensors=len(sensors)))
    write_data("fig5abc_field_maps", pd.concat(frames, ignore_index=True))
    write_data("fig5a_thermocouples", pd.DataFrame(sensors, columns=["x", "y"]))
    write_data("fig5d_inclusion_profile", pd.concat(
        [series_frame(m, x, v, "x", "alpha", data.seeds) for m, v in profiles.items()],
        ignore_index=True).assign(y=y[iy], noise_percent=2, sensors=len(sensors)))
    export(fig, "fig5_inverse_field", [a, b, c, d], rows=[["a", "b"], ["c", "d"]])


def inverse_intervals(ax, table, category, positions, metrics, seeds):
    categories = sorted(table[category].unique())
    offsets = np.linspace(-0.16, 0.16, len(metrics))
    jitter = np.linspace(-0.045, 0.045, len(seeds))
    for base, label in enumerate(categories):
        subset = table[table[category] == label]
        for offset, (method, metric, marker) in zip(offsets, metrics):
            values = subset.loc[subset.method == method].set_index("seed").loc[seeds, metric].to_numpy()
            center = positions[base] + offset
            color = COLORS[method]
            ax.scatter(center + jitter, values, color=color, s=7, alpha=0.65, linewidths=0,
                       marker=marker, zorder=3)
            ax.errorbar(center, values.mean(), yerr=values.std(ddof=1), fmt=marker, color=color,
                        markersize=3.3, capsize=1.8, linewidth=0.9, zorder=4)


def robustness(data):
    fig = plt.figure(figsize=(WIDTH, 3.26))
    a, b, c = [positioned(fig, left, 0.51, 1.80, 2.08) for left in (0.53, 2.90, 5.26)]
    tag(a, "a", "Measurement noise")
    tag(b, "b", "Sensor count")
    tag(c, "c", "Scalar inversion")
    noise = data.table("exp4_inverse_noise")
    sensors = data.table("exp4_inverse_sensors")
    scalar = data.table("exp4_scalar_inversion")
    levels = np.sort(noise.noise_percent.unique())
    counts = np.sort(sensors.sensors.unique())
    noise_axis, sensor_axis = np.arange(len(levels)), np.arange(len(counts))
    alpha_metrics = [(m, "alpha_rel_l2", "o") for m in (INV, VINV)]
    inverse_intervals(a, noise, "noise_percent", noise_axis, alpha_metrics, data.seeds)
    inverse_intervals(b, sensors, "sensors", sensor_axis,
                      alpha_metrics + [(m, "u_rel_l2", "^") for m in (INV, VINV)], data.seeds)
    a.set(xlabel="Relative noise (%)", ylabel=REL_A, xticks=noise_axis, xticklabels=levels,
          xlim=(-0.42, len(levels) - 0.58))
    b.set(xlabel="Sensor count Nₛ", ylabel="Relative L₂ error", xticks=sensor_axis, xticklabels=counts,
          xlim=(-0.43, len(counts) - 0.57))
    a.set_ylim(bottom=0)
    b.set_ylim(bottom=0)
    percent(a)
    percent(b)
    handles = [Line2D([], [], color=COLORS[m], lw=1.5, label=m) for m in (INV, VINV)]
    a.legend(handles=handles, loc="lower left", ncol=1, bbox_to_anchor=(0, 1.123),
             borderaxespad=0, fontsize=6, handlelength=1.7)
    b.text(0, 1.173, "● Diffusivity     ▲ Temperature",
           transform=b.transAxes, fontsize=6, color=MUTED)
    b.text(0, 1.123, "2% noise · Mean ± SD and seeds", transform=b.transAxes, fontsize=6, color=MUTED)
    write_data("fig6a_field_noise", noise[["method", "seed", "sensors", "noise_percent", "alpha_rel_l2"]])
    write_data("fig6b_sensor_count", sensors[["method", "seed", "sensors", "noise_percent",
                                             "alpha_rel_l2", "u_rel_l2"]])

    c.set_axis_off()
    upper = c.inset_axes((0, 0.51, 1, 0.41))
    lower = c.inset_axes((0, 0, 1, 0.32), sharex=upper)
    # Recover known targets from the saved signed errors.
    targets = {k: (scalar[k] - scalar[f"{k}_signed_error"]).to_numpy() for k in ("alpha0", "alpha1")}
    for arr in targets.values():
        assert np.allclose(arr, arr[0], rtol=0, atol=1e-12)
    scalar = scalar.assign(alpha0_target=targets["alpha0"], alpha1_target=targets["alpha1"])
    bound = list(targets.values())[0][0]
    assert np.allclose(targets["alpha1"], bound)
    upper.axhline(bound, color=INK, linestyle=":", linewidth=0.8)
    upper.text(0.98, 1.735, f"Targets = {bound:g}", transform=upper.transAxes,
               fontsize=6, color=MUTED, ha="right")
    for key, label, color, marker in (("alpha0", "α̂₀", COLORS[INV], "o"),
                                      ("alpha1", "α̂₁", "#8D5090", "s"),
                                      ("alpha_rel_l2", "Field error", COLORS[INV], "D")):
        ax = lower if key == "alpha_rel_l2" else upper
        stats = scalar.groupby("noise_percent")[key].agg(["mean", "std"]).reindex(levels)
        ax.errorbar(noise_axis, stats["mean"], yerr=stats["std"], label=label, color=color,
                    fmt=f"{marker}-", markersize=3.1, linewidth=0.95, capsize=1.6)
    upper.set(ylabel="Estimated diffusivity", ylim=(0.018, 0.069), yticks=[0.02, .04, .06])
    upper.yaxis.set_major_formatter(FormatStrFormatter("%.02f"))
    upper.tick_params(axis="x", labelbottom=False, length=0)
    upper.legend(loc="lower left", bbox_to_anchor=(0, 1.65), ncol=2, borderaxespad=0,
                 fontsize=6, handlelength=1.5, columnspacing=1.0)
    lower.set(xlabel="Relative noise (%)", ylabel=REL_A, xticks=noise_axis, xticklabels=levels,
              xlim=(-0.27, len(levels) - 0.73))
    percent(lower)
    write_data("fig6c_scalar_inversion", scalar[["method", "seed", "sensors", "noise_percent",
               "alpha0", "alpha1", "alpha0_target", "alpha1_target", "alpha_rel_l2"]])
    export(fig, "fig6_inverse_robustness", [a, b, c], rows=[["a", "b", "c"]])



def framework(_data):
    extra_height = 0.66
    fig = plt.figure(figsize=(WIDTH, 3.42 + extra_height))
    a = positioned(fig, 0.24, 0.21, 3.12, 2.91 + extra_height)
    b = positioned(fig, 3.57, 0.21, 3.36, 2.91 + extra_height)
    tag(a, "a", "Composite heat-spreader concept")
    tag(b, "b", "FMC-PINN and FMC-PINN-Inv")
    for ax in (a, b):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()

    # Extend the panel frame below the artwork without rescaling its contents.
    a.set_ylim(-extra_height / 2.91, 1)
    image = plt.imread(FIGURES / "fig1_ai_spreader_concept.png")
    a.imshow(image, extent=(0.012, 0.988, 0.14, 0.837), aspect="auto", zorder=0)
    callouts = (
        ("Localized heat source q(x,y,t)", (0.50, 0.531), (0.04, 0.916), "left"),
        ("Heterogeneous α*(x,y)", (0.79, 0.509), (0.97, 0.86), "right"),
        ("Isothermal boundary u = 0", (0.241, 0.339), (0.04, 0.079), "left"),
        ("Sparse noisy sensors Nₛ", (0.703, 0.420), (0.97, 0.12), "right"),
    )
    for label, point, anchor, align in callouts:
        a.annotate(label, point, xytext=anchor, ha=align, va="center", fontsize=7,
                   arrowprops={"arrowstyle": "-", "linewidth": 0.65, "color": MUTED,
                               "shrinkA": 4, "shrinkB": 1, "connectionstyle": "angle3"},
                   zorder=3)
    a.text(0.51, 0.011, "AI-generated concept illustration", fontsize=6.5, color=MUTED, ha="center")

    # Panel b uses physical points so the icon zones and connector lanes have fixed clearances.
    b.set(xlim=(0, 3.36 * 72), ylim=(0, (2.91 + extra_height) * 72))
    indigo = ("#EEF2FF", "#4F46E5")
    violet = ("#F5F3FF", "#7C3AED")
    blue = ("#EFF6FF", "#1D4ED8")
    rose = ("#FFF1F2", "#E11D48")
    cyan = ("#ECFEFF", "#0891B2")
    emerald = ("#ECFDF5", "#059669")
    amber = ("#FEFCE8", "#D97706")
    orange = ("#FFF7ED", "#EA580C")
    teal = ("#F0FDFA", "#0F766E")
    parametric_ink = "#6366F1"
    sensor_ink = "#A21CAF"

    def box(left, bottom, width, height, palette, *, style="-", radius=4, layer=3):
        fill, stroke = palette
        b.add_patch(FancyBboxPatch(
            (left, bottom), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill, edgecolor=stroke, linestyle=style, linewidth=0.8, zorder=layer,
        ))

    def label(x, y, value, *, size=6.2, color=INK, weight="normal", align="center", rotation=0):
        b.text(x, y, value, ha=align, va="center", fontsize=size, color=color,
               fontweight=weight, rotation=rotation, rotation_mode="anchor", zorder=6)

    def card(left, bottom, width, height, title, detail, palette, *, icon_space=0):
        box(left, bottom, width, height, palette)
        center = left + (width + icon_space) / 2
        label(center, bottom + height / 2 + 4.5, title, size=7, weight="bold")
        label(center, bottom + height / 2 - 5, detail, color=MUTED)

    def arrow(points, color=MUTED, style="-"):
        b.add_patch(FancyArrowPatch(
            path=mpl.path.Path(points), arrowstyle="-|>", mutation_scale=7,
            linewidth=0.9, color=color, linestyle=style, joinstyle="round", zorder=4,
        ))

    def network(left, center, color):
        columns = [
            [(left, center - 3), (left, center + 3)],
            [(left + 8, center - 5), (left + 8, center), (left + 8, center + 5)],
            [(left + 16, center - 3), (left + 16, center + 3)],
        ]
        for source, target in zip(columns, columns[1:]):
            for x1, y1 in source:
                for x2, y2 in target:
                    b.plot((x1, x2), (y1, y2), color=color, lw=0.5, alpha=0.55, zorder=4)
        xs, ys = zip(*(node for column in columns for node in column))
        b.scatter(xs, ys, s=6, facecolors="white", edgecolors=color, linewidths=0.55, zorder=5)

    # Both branch frames sit below the line key. The open lane at left carries RAD feedback.
    box(20, 84, 116, 160, ("#FAFAFF", "#A5B4FC"), style="--", radius=6, layer=1)
    box(142, 84, 98, 160, ("#F7FCFB", "#5FB8B0"), style="--", radius=6, layer=1)
    label(26, 234, "FMC-PINN", size=7.4, color=indigo[1], weight="bold", align="left")
    label(148, 234, "FMC-PINN-Inv", size=7.4, color=teal[1], weight="bold", align="left")
    label(234, 234, "Inverse only", size=6, color=teal[1], align="right")
    for x, style, color, caption in (
        (23, "-", MUTED, "Core flow"),
        (79, "--", parametric_ink, "Parametric / inverse / RAD feedback"),
    ):
        b.plot((x, x + 13), (252, 252), color=color, lw=0.9, ls=style, zorder=4)
        label(x + 17, 252, caption, size=6, color=MUTED, align="left")

    box(24, 205, 102, 19, indigo)
    label(75, 214.5, r"Collocation $(x, y, t)$", size=7, weight="bold")
    box(63, 185, 63, 15, (indigo[0], parametric_ink), style="--", radius=6)
    label(94.5, 192.5, r"$\mu = (\alpha_1,\,\mu_q)$", size=8.6, color=indigo[1])
    card(24, 156, 102, 26, "AMF embedding", "Axis-wise sine/cosine", violet, icon_space=26)
    card(24, 122, 102, 26, "Temperature MLP", "4 × 152 · Tanh", blue, icon_space=26)
    card(24, 88, 102, 26, "Hard-BC/IC ansatz", r"Lifting + gated correction → $\hat{u}$", rose)
    card(146, 205, 90, 19, r"Spatial $(x, y)$", "No prescribed shape", cyan)
    card(146, 147, 90, 26, "Diffusivity MLP", "3 × 32 · Tanh", emerald, icon_space=24)
    card(146, 88, 90, 26, "Positive diffusivity", r"$\hat{\alpha}$ = 0.005 + Softplus", amber, icon_space=24)

    phase = np.linspace(0, 2 * np.pi, 96)
    for frequency, color, width in ((1, violet[1], 0.8), (3, "#A78BFA", 0.6)):
        b.plot(29 + 19 * phase / phase[-1], 169 + 4.3 * np.sin(frequency * phase),
               color=color, lw=width, zorder=4)
    network(31, 135, blue[1])
    network(151, 160, emerald[1])
    activation = np.linspace(-3, 3, 48)
    b.plot((151, 166), (96, 96), color="#B45309", lw=0.5, ls=":", zorder=4)
    b.plot(151 + 15 * (activation + 3) / 6, 96 + 3.1 * np.logaddexp(0, activation),
           color=amber[1], lw=0.9, zorder=4)

    arrow([(46, 205), (46, 182)])
    arrow([(75, 156), (75, 148)])
    arrow([(75, 122), (75, 114)])
    arrow([(126, 192.5), (131, 192.5), (131, 135), (126, 135)], parametric_ink, "--")
    arrow([(191, 205), (191, 173)], teal[1], "--")
    arrow([(191, 147), (191, 114)], teal[1], "--")

    # Feed both fields to the PDE, and route the inverse terms to their own ports.
    box(20, 36, 220, 40, orange, layer=2)
    box(26, 50, 69, 18, ("#FDF4FF", sensor_ink), style="--", radius=6)
    box(102, 50, 55, 18, ("#FFEDD5", orange[1]), radius=6)
    box(164, 50, 70, 18, teal, style="--", radius=6)
    label(60.5, 59, "Sensor mismatch", color="#86198F")
    label(129.5, 59, "Causal PDE", color="#9A3412", weight="bold")
    label(199, 59, "H¹ grad prior", color=teal[1])
    label(130, 43, "PDE / inverse loss coupling", size=7, color="#9A3412", weight="bold")
    arrow([(60.5, 88), (60.5, 68)], sensor_ink, "--")
    arrow([(80, 88), (80, 79), (116, 79), (116, 68)])
    arrow([(183, 88), (183, 79), (143, 79), (143, 68)], teal[1], "--")
    arrow([(199, 88), (199, 68)], teal[1], "--")

    card(20, 5, 109, 24, "AdamW with Causal-RAD", "Stratified Sobol sampling", orange)
    card(145, 5, 95, 24, "L-BFGS polish", "Fixed points and weights", teal)
    arrow([(75, 36), (75, 29)])
    arrow([(129, 17), (145, 17)])
    arrow([(20, 17), (5, 17), (5, 214.5), (24, 214.5)], amber[1], "--")
    label(12, 122, "RAD resample", size=6.5, color="#92400E", rotation=90)
    export(fig, "fig1_framework", [a, b], rows=[["a", "b"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", nargs="*", metavar="FIGURE", help="Figure numbers 1–6 (default: all)")
    args = parser.parse_args()
    SOURCE.mkdir(parents=True, exist_ok=True)
    builders = {"1": framework, "2": multiscale, "3": ablation, "4": parametric,
                "5": inverse_fields, "6": robustness}
    invalid = sorted(set(args.figure) - builders.keys())
    if invalid:
        parser.error(f"Figure numbers must be 1–6: {', '.join(invalid)}")
    with np.load(RESULTS / "plot_fields_cache.npz", allow_pickle=False) as arrays:
        data = Archive(arrays)
        for number in args.figure or builders:
            print(f"Exporting figure {number}", flush=True)
            builders[number](data)


if __name__ == "__main__":
    main()

