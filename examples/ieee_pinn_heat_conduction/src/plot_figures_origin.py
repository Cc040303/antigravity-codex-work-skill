"""Build Figures 2–6 with the Origin 2025b desktop automation server.

Run with Windows Python and numpy, pandas, originpro, and pywin32 installed:
    python src/plot_figures_origin.py
To rebuild the master and single-figure projects in an open Origin window:
    python src/plot_figures_origin.py --attach
To export the existing project from a running Origin window:
    python src/plot_figures_origin.py --attach --export-only

The project and native exports go to origin/. Copy the PNG/PDF pairs to
figures/ only after inspecting the Origin exports at their final size.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import originpro as op
import win32api
import win32con
import win32event
import win32gui
import win32process


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures" / "source_data"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "origin"
PROJECT = "IEEE_PINN_Figures_Origin2025b.opju"
WIDTH = 7.16
DPI = 600
SEEDS = (42, 1024, 2025, 3407, 7777)

FMC, VANILLA = "FMC-PINN", "Vanilla-PINN"
FULL, CAUSAL, AMF = "FMC-PINN (Full)", "w/o Causal-RAD", "w/o AMF"
INV, VINV = "FMC-PINN-Inv", "Vanilla-PINN-Inv"
COMSOL, MATLAB = "COMSOL FEM", "MATLAB R2025b"
METHODS = (COMSOL, FMC, VANILLA, "RFF-PINN", "Causal-PINN", "SA-PINN")
INK, GRAY, TEAL = "#202B35", "#76828E", "#077C79"
COLORS = {
    COMSOL: INK, "Reference": INK, MATLAB: INK,
    FMC: TEAL, FULL: TEAL, INV: TEAL,
    VANILLA: GRAY, VINV: GRAY,
    "RFF-PINN": "#9766A3", "Causal-PINN": "#C27B22", "SA-PINN": "#587CB2",
    CAUSAL: "#C27B22", AMF: "#9766A3", "Data-MLP": "#9766A3",
}
DASHES = {COMSOL: 1, VANILLA: 2, VINV: 1, "RFF-PINN": 3,
           "Causal-PINN": 4, "SA-PINN": 5, CAUSAL: 1, AMF: 3, "Reference": 1}
PALETTE_ENDPOINTS = {
    "BlueOrange.PAL": ((1, 117, 109), (156, 73, 0)),
    "GreyBlue.PAL": ((236, 231, 223), (44, 76, 103)),
    "Viridis.PAL": ((253, 231, 36), (68, 1, 84)),
}
REL_U = r"Rel-L\-(2)(u)"
REL_A = r"Rel-L\-(2)(α)"

PAGES = (
    ("Fig2_Multiscale", "fig2_multiscale_benchmark"),
    ("Fig3_Ablation", "fig3_ablation_mechanisms"),
    ("Fig4_Parametric", "fig4_parametric_surrogate"),
    ("Fig5_InverseField", "fig5_inverse_field"),
    ("Fig6_Robustness", "fig6_inverse_robustness"),
)
EXPECTED_LAYERS = (7, 3, 5, 8, 4)
MAP_FIGURES = (0, 2, 3)
ALL_FIGURES = tuple(range(len(PAGES)))


def source(name):
    return pd.read_csv(SOURCE / f"{name}.csv", low_memory=False)


class Book:
    """Keep each figure's native sheets in a project-wide data book."""

    def __init__(self, name, matrix=False):
        self.page = op.new_book("m" if matrix else "w", lname=name)
        self.page.name = name.replace("_", "")
        self.count = 0
        self.prefix = ""

    def sheet(self, name):
        short_name = f"{self.prefix}_{self.count + 1:02d}"
        sheet = self.page[0] if self.count == 0 else self.page.add_sheet(short_name)
        sheet.name = short_name
        sheet.lname = f"{self.prefix}_{name}"
        self.count += 1
        return sheet

    def data(self, name, frame):
        sheet = self.sheet(name)
        sheet.from_df(frame)
        return sheet

    def matrix(self, name, label, table, field):
        grid = table.pivot(index="y", columns="x", values=field).sort_index().sort_index(axis=1)
        values = grid.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Incomplete field grid for {label}")
        x, y = grid.columns.to_numpy(), grid.index.to_numpy()
        if not np.allclose(np.diff(x), np.diff(x)[0]) or not np.allclose(np.diff(y), np.diff(y)[0]):
            raise ValueError(f"Matrix coordinates for {label} must be uniformly spaced")
        sheet = self.sheet(name)
        sheet.from_np(values)
        sheet.xymap = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        sheet.set_label(0, label)
        return sheet


class Figure:
    """Origin graph page with a layout specified in physical inches."""

    def __init__(self, name, height):
        self.height = height
        self.page = op.new_graph(name, template="Origin")
        self.page.name = name
        self.page.activate()
        self.page.lt_exec(
            f"page.kar=0; page.width=round({WIDTH}*page.resx);"
            f"page.height=round({height}*page.resy); page.unit=1; page.revcolor=0;"
        )
        self.count = 0
        self.labels = 0

    def panel(self, name, rect):
        layer = self.page[0] if self.count == 0 else self.page.add_layer()
        self.count += 1
        layer.lt_exec(f'layer.rename("{name}"); layer.fixed=1; layer.factor=1;')
        self.place(layer, rect)
        return layer

    def place(self, layer, rect):
        # Origin's documented layer.unit=1 is percent of page. Unit 2 is inch.
        x, y, w, h = rect
        layer.lt_exec(
            f"layer.unit=1; layer.left={100*x/WIDTH:.7f}; layer.top={100*y/self.height:.7f};"
            f"layer.width={100*w/WIDTH:.7f}; layer.height={100*h/self.height:.7f};"
        )

    def label(self, layer, text, x, y, *, size=7, bold=False, color=INK):
        self.labels += 1
        name = f"Note{self.labels}"
        content = rf"\b({text})" if bold else text
        layer.lt_exec(
            f'label -s -n {name} {content}; {name}.attach=1; {name}.background=0;'
            f'{name}.font=font(Arial); {name}.fsize={size}; {name}.color={op.ocolor(color)};'
            f'{name}.left=page.width*{x/WIDTH:.8f}; {name}.top=page.height*{y/self.height:.8f};'
        )

    def key(self, layer, items, y, *, size=6.6):
        for x, plot_index, label in items:
            self.label(layer, rf"\l({plot_index}) {label}", x, y, size=size)

    def map(self, layer, matrix, levels, palette, rect, title, *, show_y=False):
        plot = layer.add_mplot(matrix, 0, type=105)
        plot.zlevels = {"levels": levels, "minors": 11}
        plot.colormap = palette
        lo, hi = map(op.ocolor, PALETTE_ENDPOINTS[palette])
        layer.lt_exec(f"layer.cmap.colorBelow={lo}; layer.cmap.colorAbove={hi};")
        self.place(layer, rect)
        axes(layer, (0, 1, .5), (0, 1, .5), show_y=show_y, heatmap=True)
        x, y, _, _ = rect
        self.label(layer, title, x, y - .17, size=6.8)
        return plot

    def scale(self, layer, x, y, height, title, levels, decimals):
        layer.activate()
        layer.lt_exec("spectrum -s;")
        if layer.label("Spectrum1") is None:
            raise RuntimeError("Origin did not create the native color scale")
        for setting in (
            "labels.fsize=6.4", "labels.font=font(Arial)",
            "labels.autodisp=0", "labels.numdisp=1", f"labels.decplaces={decimals}",
            "levels.major=1", "barthick=76", "attach=1",
        ):
            try:
                layer.lt_exec(f"Spectrum1.{setting};")
            except SystemError as exc:
                raise RuntimeError(f"Could not set color scale property {setting}") from exc
        rx, ry = op.lt_float("page.resx"), op.lt_float("page.resy")
        rect = (round(x*rx), round(y*ry), round((x+.085)*rx), round((y+height)*ry))
        layer.lt_exec(f'Spectrum1.pageRect$="{" ".join(map(str, rect))}";')
        self.label(layer, title, x - .015, y - .17, size=6.6)
        # Read the actual plot association after creating the scale.
        actual = layer.plot_list()[0].zlevels["levels"]
        np.testing.assert_allclose(np.asarray(actual)[[0, -1]], np.asarray(levels)[[0, -1]])


def export_graph(graph, directory, stem):
    graph.activate()
    for ext, settings in (
        ("png", f'tr1.Unit:=2 tr1.Rescaling:=0 tr1.Width:={round(WIDTH*DPI)} '
                f'tr2.PNG.DotsPerInch:={DPI} tr2.PNG.bitsperpixel:="24-bit Color"'),
        ("pdf", f"tr.Advanced.Resolution:=1 tr1.Unit:=0 tr1.Rescaling:=0 tr1.Width:={WIDTH} "
                "tr2.PDF.Fonts.Embed:=1 tr2.PDF.Fonts.TrueType:=1"),
    ):
        target = directory / f"{stem}.{ext}"
        exported = op.lt_exec(
            f'expGraph -sw type:={ext} export:=page path:="{directory}" filename:="{stem}" '
            f"overwrite:=replace sysopts:=0 tr.Margin:=2 tr.SpeedMode:=2 {settings};"
        )
        if not exported or not target.is_file() or not target.stat().st_size:
            raise RuntimeError(f"Origin export failed for {target}")
        print(f"  {target.name}: {target.stat().st_size:,} bytes", flush=True)


def axes(layer, xr, yr, x_title="", y_title="", *, xlog=False, ylog=False,
         show_x=True, show_y=True, heatmap=False):
    layer.activate()
    commands = [
        "label -r legend", "label -r xt", "label -r yr",
        "layer.fixed=1", "layer.factor=1", "layer.border=0", f"layer -b f {int(heatmap)}",
    ]
    for axis, limits, is_log, show in (("x", xr, xlog, show_x), ("y", yr, ylog, show_y)):
        node = f"layer.{axis}"
        lo, hi, step = limits
        commands.extend([
            f"{node}.type={2 if is_log else 1}", f"{node}.from={lo:g}", f"{node}.to={hi:g}",
            f"{node}.inc={step:g}", f"{node}.rescale=1",
            f"{node}.showAxes=1", f"{node}.showLabels={int(show)}",
            f"{node}.showopposite={int(heatmap)}",
            f"{node}2.ticks=0", f"{node}.showGrids=0",
            f"{node}.ticks={2 if show else 0}", f"{node}.minorTicks=0",
            f"{node}.thickness=0.80", f"{node}.tickthickness=0.65",
            f"{node}.ticklength=2.1", f"{node}.label.rotate=0",
            f"{node}.label.font=font(Arial)", f"{node}.label.pt=6.6",
        ])
        if not heatmap:
            commands.append(f"axis -ps {axis.upper()} A 1")
    for position, title in (("xb", x_title), ("yl", y_title)):
        commands.append(f"label -r {position}")
        if title:
            commands.extend([
                f"label -{position} ({title})", f'{position}.text$="{title}"',
                f"{position}.link=0", f"{position}.font=font(Arial)",
                f"{position}.rotate={90 if position == 'yl' else 0}",
                f"{position}.fsize=7.6", f"{position}.color={op.ocolor(INK)}",
            ])
    layer.lt_exec(";".join(commands) + ";")


def line(layer, sheet, column, color, dash=0, width=1.12):
    plot = layer.add_plot(sheet, coly=column, colx=0, type="l")
    if plot is None:
        raise RuntimeError(f"Could not plot {sheet.name} column {column}")
    plot.color = color
    plot.set_cmd(f"-d {dash}", f"-wp {width:g}")
    return len(layer.plot_list())


def pale(color, weight=0.21):
    channels = bytes.fromhex(color.removeprefix("#"))
    return tuple(round(255 * (1 - weight) + value * weight) for value in channels)


def stats(group, by, metric):
    samples = group.groupby(by, sort=True)[metric]
    if not (samples.count() == len(SEEDS)).all():
        raise ValueError(f"Expected five recorded seeds per {by} for {metric}")
    return samples.agg(mean="mean", sd="std")


def curves(book, layer, frame, methods, xcol, ycol, *, band=False, factor=1):
    sheets = {}
    for method in methods:
        subset = frame[frame.method.eq(method)]
        if subset.seed.isna().all():
            values = subset.set_index(xcol)[ycol].sort_index()
            if values.empty or not values.index.is_unique or not np.isfinite(values).all():
                raise ValueError(f"Missing or repeated reference coordinates for {method}")
            data = pd.DataFrame({xcol: values.index, method: values.to_numpy() * factor})
        else:
            summary = stats(subset, xcol, ycol) * factor
            data = pd.DataFrame({xcol: summary.index, method: summary["mean"].to_numpy()})
            if band:
                data["Sample SD"] = summary.sd.to_numpy()
                data["Upper SD"] = data[method] + data["Sample SD"]
                data["Lower SD"] = data[method] - data["Sample SD"]
                if ycol == "objective" and data["Lower SD"].min() <= 0:
                    raise ValueError("An objective SD band crosses zero on a log axis")
        method_sheet = method.replace("w/o ", "No ")
        sheets[method] = book.data(f"{layer.name} - {method_sheet}", data)

    # Put all bounds beneath the mean curves. The fill is native Origin data.
    if band:
        for method, sheet in sheets.items():
            if sheet.cols < 5:
                continue
            tint = pale(COLORS[method])
            upper = line(layer, sheet, 3, tint, width=.24)
            line(layer, sheet, 4, tint, width=.24)
            layer.activate()
            layer.plot_list()[upper - 1].set_fill_area(op.ocolor(tint), type=8)
    return {
        method: line(layer, sheets[method], 1, COLORS[method], DASHES.get(method, 0),
                     width=1.45 if method in (FMC, FULL, INV) else .95)
        for method in methods
    }


def scatter(layer, sheet, color, *, marker=2, size=4, yerr=-1, xerr=-1,
            connected=False, filled=True):
    start = len(layer.plot_list())
    plot = layer.add_plot(sheet, coly=1, colx=0, type="y" if connected else "s",
                          colyerr=yerr, colxerr=xerr)
    if plot is None:
        raise RuntimeError(f"Could not add scatter data from {sheet.name}")
    plot.color = color
    plot.symbol_kind = marker
    plot.symbol_size = size
    plot.symbol_interior = 0 if filled else 1
    plot.set_cmd("-wp 0.95")
    if not filled:
        plot.set_cmd(f"-cse {op.ocolor(color)}", f"-csf {op.ocolor('#FFFFFF')}")
    for error_plot in layer.plot_list()[start + 1:]:
        error_plot.color = color
        error_plot.set_cmd("-wp 0.67")
    return start + 1


def intervals(book, layer, frame, category, order, specs, *, factor=100, seeds=True,
              connected=False, first_position=1):
    plots = []
    offsets = [0.0] if len(specs) == 1 else np.linspace(-.18, .18, len(specs))
    for offset, (name, method, metric, color, shape) in zip(offsets, specs):
        group = frame[frame.method.eq(method)]
        table = stats(group, category, metric).loc[list(order)] * factor
        x = np.arange(len(order), dtype=float) + first_position + offset
        if seeds:
            per_seed = group.pivot(index=category, columns="seed", values=metric).loc[list(order), list(SEEDS)]
            seed_x = (x[:, None] + np.linspace(-.07, .07, len(SEEDS))).ravel()
            seed_values = per_seed.to_numpy().ravel() * factor
            raw = book.data(f"{name} seeds", pd.DataFrame({"Category position": seed_x, name: seed_values}))
            scatter(layer, raw, pale(color, .46), marker=shape, size=2.35)
        sheet = book.data(name, pd.DataFrame({"Category position": x, name: table["mean"].to_numpy(),
                                             "Sample SD": table.sd.to_numpy()}))
        plots.append(scatter(layer, sheet, color, marker=shape, size=4.25, yerr=2, connected=connected))
    return plots


def category_labels(book, layer, labels):
    sheet = book.data(f"{layer.name} tick labels", pd.DataFrame({"X-axis labels": list(map(str, labels))}))
    # Text from Dataset uses the row indexed by the integer tick value.
    dataset = sheet.obj.Columns(0).DatasetName
    layer.lt_exec(f'layer.x.TicksByData$="{" ".join(str(i) for i in range(1, len(labels)+1))}";'
                  f'layer.x.labelType=2; layer.x.labelText$="{dataset}";')


def reference_line(book, layer, name, x, y, color=GRAY, dash=2):
    sheet = book.data(name, pd.DataFrame({"X": x, name: y}))
    return line(layer, sheet, 1, color, dash, .8)


def compare_rows(csv, archived, keys, metrics):
    plotted = csv.set_index(keys)[metrics].sort_index()
    expected = archived.set_index(keys)[metrics].loc[plotted.index].sort_index()
    np.testing.assert_allclose(plotted, expected, rtol=1e-9, atol=1e-12)


def figure2(book, matrices, cache):
    fig = Figure(PAGES[0][0], 4.16)
    maps = source("fig2a_maps")
    midline = source("fig2b_midline")
    history = source("fig2c_training_objective")
    run = pd.read_csv(RESULTS / "exp1_multiscale_per_seed.csv")
    book.data("Midline source", midline)
    book.data("Objective source", history)
    book.data("Optimizer metadata", run)
    if set(history.evaluation) != set(range(1, 169)) or not midline.t.eq(1).all():
        raise ValueError("Figure 2 requires the archived t=1 slice and 168 optimizer evaluations")
    transition = int(run.adam_updates.unique().item())
    snapshot = maps[maps.seed.eq("mean") & maps.t.eq(1)]
    vanilla, fmc = (snapshot[snapshot.method.eq(method)] for method in (VANILLA, FMC))
    it = int(np.flatnonzero(np.isclose(cache["A_t"], 1)).item())
    np.testing.assert_allclose(vanilla.pivot(index="y", columns="x", values="reference_u"),
                               cache["A_u_true"][:, :, it].T, atol=1e-7)
    temperature, error = [-.6, -.3, 0, .3, .6], [0, .1, .2, .3, .4]
    specifications = [
        ("COMSOL", COMSOL, vanilla, "reference_u", temperature, "BlueOrange.PAL", .38),
        ("Vanilla", VANILLA, vanilla, "predicted_u", temperature, "BlueOrange.PAL", 1.59),
        ("FMC", FMC, fmc, "predicted_u", temperature, "BlueOrange.PAL", 2.80),
        ("Vanilla error", "Vanilla-PINN error", vanilla, "absolute_error", error, "GreyBlue.PAL", 4.39),
        ("FMC error", "FMC-PINN error", fmc, "absolute_error", error, "GreyBlue.PAL", 5.60),
    ]
    map_layers = []
    for i, (name, title, table, field, levels, palette, x) in enumerate(specifications):
        layer = fig.panel(name, (x, .55, 1.02, 1.02))
        matrix = matrices.matrix(name, title, table, field)
        fig.map(layer, matrix, levels, palette, (x, .55, 1.02, 1.02), title, show_y=i == 0)
        map_layers.append(layer)
    fig.label(map_layers[0], "a  Temperature and absolute error at t = 1", .20, .12, bold=True, size=8)
    fig.label(map_layers[0], "y", .13, 1.01, size=7)
    fig.label(map_layers[0], "x", .87, 1.70, size=7)
    fig.scale(map_layers[2], 3.92, .55, 1.02, "u (K)", temperature, 1)
    fig.scale(map_layers[4], 6.74, .55, 1.02, "Error (K)", error, 1)

    b = fig.panel("Midline", (.61, 2.39, 2.77, 1.30))
    key = curves(book, b, midline, METHODS, "x", "u")
    axes(b, (0, 1, .25), (-.7, .7, .35), "x at y = 0.5", "Temperature u (K)")
    fig.label(b, "b  Midline temperature", .26, 1.83, bold=True, size=8)
    for row, group in enumerate((METHODS[:3], METHODS[3:])):
        fig.key(b, [(x, key[m], m) for x, m in zip((.56, 1.53, 2.48), group)], 2.04 + .137*row)

    c = fig.panel("Training objective", (4.12, 2.39, 2.77, 1.30))
    curves(book, c, history, METHODS[1:], "evaluation", "objective", band=True)
    ref = reference_line(book, c, "L-BFGS boundary", [transition]*2, [.001, 10])
    axes(c, (0, 168, 40), (.001, 10, 1), "Optimizer evaluation", "Training objective", ylog=True)
    fig.label(c, "c  Recorded training objective", 3.79, 1.83, bold=True, size=8)
    fig.label(c, "Mean ± SD across five seeds", 4.10, 2.04, size=6.6)
    fig.key(c, [(4.10, ref, f"L-BFGS boundary ({transition})")], 2.18)
    return fig


def figure3(book, _matrices, _cache):
    fig = Figure(PAGES[1][0], 3.02)
    ablations = source("fig3a_ablation")
    temporal = source("fig3b_temporal_error")
    spectral = source("fig3c_midline_spectra")
    archive = pd.read_csv(RESULTS / "exp2_ablation_per_seed.csv").query("benchmark == 'A'")
    compare_rows(ablations, archive, ["method", "seed"], ["u_rel_l2"])
    book.data("Ablation source", ablations)
    book.data("Temporal source", temporal)
    book.data("Spectrum source", spectral)
    a, b, c = [fig.panel(name, (x, .73, 1.85, 1.76)) for name, x in
               zip(("Ablations", "Temporal error", "Spectrum"), (.50, 2.835, 5.17))]
    methods = (FULL, AMF, "w/o Hard-BC/IC", CAUSAL, "w/o L-BFGS")
    labels = ("Full", "−AMF", "−BC/IC", "−Causal", "−L-BFGS")
    for i, (method, label) in enumerate(zip(methods, labels), 1):
        part = ablations[ablations.method.eq(method)].assign(position=i)
        intervals(book, a, part, "position", [i],
                  [(label, method, "u_rel_l2", TEAL if i == 1 else GRAY, 5)], first_position=i)
    axes(a, (.50, 5.50, 1), (0, 125, 25), y_title=f"{REL_U} (%)")
    category_labels(book, a, labels)
    a.lt_exec("layer.x.label.pt=6.0;")
    fig.label(a, "a  Ablation", .25, .16, bold=True, size=8)
    fig.label(a, "Individual seeds and mean ± SD", .52, .39, size=6.6)
    fig.label(a, "−BC/IC  w/o Hard-BC/IC", .51, 2.83, size=6.4)

    key = curves(book, b, temporal, (FULL, CAUSAL, VANILLA), "t_over_T", "relative_l2",
                 band=True, factor=100)
    axes(b, (0, 1, .25), (0, 1600, 400), "Normalized time t/T", "Instantaneous error (%)")
    fig.label(b, "b  Temporal error", 2.60, .16, bold=True, size=8)
    fig.key(b, [(2.86, key[FULL], FULL), (3.85, key[VANILLA], VANILLA)], .37)
    fig.key(b, [(2.86, key[CAUSAL], CAUSAL)], .51)

    key = curves(book, c, spectral, (COMSOL, FULL, AMF), "cycles_per_unit_x",
                 "one_sided_amplitude", band=True)
    axes(c, (0, 64, 16), (0, .65, .20), "Spatial frequency (cycles per unit x)", "Fourier amplitude (K)")
    c.lt_exec('layer.x.TicksByData$="0 10 20 40 60";')
    fig.label(c, "c  Midline spectrum", 4.95, .16, bold=True, size=8)
    fig.key(c, [(5.19, key[COMSOL], COMSOL), (6.18, key[AMF], AMF)], .37)
    fig.key(c, [(5.19, key[FULL], FULL)], .51)
    return fig


def figure4(book, matrices, cache):
    fig = Figure(PAGES[2][0], 3.78)
    fields = source("fig4a_heldout_fields")
    seeds = source("fig4b_latency_accuracy_seeds")
    grids = source("fig4b_matlab_grids").sort_values("grid_size")
    archive = pd.read_csv(RESULTS / "exp3_parametric_speedup_per_seed.csv")
    for device, colname in (("CPU", "cpu_1_ms"), ("GPU", "cuda_1_ms")):
        compare_rows(seeds.query("device == @device"), archive.rename(
            columns={colname: "latency_ms", "u_rel_l2": "relative_l2"}),
            ["method", "seed"], ["latency_ms", "relative_l2"])
    book.data("Surrogate source", seeds)
    book.data("MATLAB grid source", grids)
    snapshot = fields[fields.seed.eq("mean")]
    fmc, mlp = (snapshot[snapshot.method.eq(method)] for method in (FMC, "Data-MLP"))
    condition = np.flatnonzero(np.all(np.isclose(cache["B_parametric_test_points"], (.03, 1)), axis=1)).item()
    np.testing.assert_allclose(fmc.pivot(index="y", columns="x", values="reference_u"),
                               cache["B_parametric_u_true"][condition, :, :, -1].T, atol=1e-7)
    temperature, error = [0, .16, .32], [0, .05, .10]
    specifications = [
        ("MATLAB", MATLAB, fmc, "reference_u", temperature, "Viridis.PAL", .37, .58),
        ("FMC", FMC, fmc, "predicted_u", temperature, "Viridis.PAL", 1.64, .58),
        ("FMC error", "FMC-PINN error", fmc, "absolute_error", error, "GreyBlue.PAL", .37, 2.01),
        ("MLP error", "Data-MLP error", mlp, "absolute_error", error, "GreyBlue.PAL", 1.64, 2.01),
    ]
    map_layers = []
    for i, (name, title, table, field, levels, palette, x, y) in enumerate(specifications):
        rect = (x, y, 1.07, 1.07)
        layer = fig.panel(name, rect)
        fig.map(layer, matrices.matrix(name, title, table, field), levels, palette, rect, title, show_y=i % 2 == 0)
        map_layers.append(layer)
    fig.label(map_layers[0], r"a  Held-out case   α\-(1) = 0.03, μ\-(q) = 1.0, t = 1",
              .21, .14, size=8, bold=True)
    fig.scale(map_layers[1], 2.83, .58, 1.07, "u (K)", temperature, 2)
    fig.scale(map_layers[3], 2.83, 2.01, 1.07, "Error (K)", error, 2)
    fig.label(map_layers[0], "y", .12, 1.07)
    fig.label(map_layers[3], "x", 2.16, 3.27)

    b = fig.panel("Accuracy and latency", (3.75, .91, 3.20, 2.16))
    indices = []
    for method in (FMC, VANILLA, "Data-MLP"):
        pair = []
        for device, shape in (("CPU", 2), ("GPU", 3)):
            rows = seeds[seeds.method.eq(method) & seeds.device.eq(device)]
            values = rows[["latency_ms", "relative_l2"]]
            mean, sd = values.mean(), values.std(ddof=1)
            if len(rows) != len(SEEDS) or not (mean > sd).all():
                raise ValueError(f"Invalid log-space intervals for {method}, {device}")
            sheet = book.data(f"{method} {device}", pd.DataFrame(
                [[*mean, sd.relative_l2, sd.latency_ms]],
                columns=["Latency (ms)", "Rel-L2(u)", "Rel-L2 SD", "Latency SD"]))
            pair.append(scatter(b, sheet, COLORS[method], marker=shape, size=5.1, yerr=2, xerr=3))
        indices.append(pair)
    check = grids[grids.role.eq("grid check")]
    grid = book.data("MATLAB plotted grids", check[["latency_ms", "relative_l2", "grid_size"]])
    matlab = scatter(b, grid, INK, marker=1, size=4.4)
    x_min, x_max, y_min, y_max = 1.2, 6400, 2e-5, .5
    axes(b, (x_min, x_max, 1), (y_min, y_max, 1),
         "Nominal single-query latency (ms)", REL_U, xlog=True, ylog=True)
    fig.label(b, "b  Accuracy and single-query latency", 3.53, .14, size=8, bold=True)
    fig.label(b, "Surrogates   Mean ± SD on four held-out cases", 3.75, .36, size=6.5)
    fig.label(b, "MATLAB grid check   Nominal case", 3.75, .51, size=6.5)
    fig.label(b, "Circle: CPU     Triangle: GPU", 3.75, .66, size=6.5)
    for row in check.itertuples():
        x = 3.75 + 3.2 * math.log(row.latency_ms / x_min) / math.log(x_max / x_min)
        y = .91 + 2.16 * math.log(y_max / row.relative_l2) / math.log(y_max / y_min)
        fig.label(b, f"{row.grid_size}²", x + .075, y - .06, size=6.5)
    reference = grids[grids.role.eq("reference")].iloc[0]
    fig.label(b, f"257² reference   {reference.latency_ms:,.0f} ms", 5.11, 2.03, size=6.5)
    fig.key(b, [(x, pair[0], method) for x, pair, method in
                zip((3.73, 4.73, 5.78), indices, (FMC, VANILLA, "Data-MLP"))], 3.44)
    fig.key(b, [(3.73, matlab, MATLAB)], 3.59)
    return fig


def figure5(book, matrices, cache):
    fig = Figure(PAGES[3][0], 4.68)
    data = source("fig5abc_field_maps")
    points = source("fig5a_thermocouples")
    profile = source("fig5d_inclusion_profile")
    book.data("Profile source", profile)
    sensors = book.data("Thermocouples", points)
    y0 = profile.y.unique().item()
    if len(points) != 36 or not math.isclose(y0, .6484375):
        raise ValueError("Unexpected sensor geometry or transect")
    maps = data[data.seed.eq("mean") & data.sensors.eq(36)]
    fmc2 = maps[maps.method.eq(INV) & maps.noise_percent.eq(2)]
    np.testing.assert_allclose(fmc2.pivot(index="y", columns="x", values="reference_alpha"),
                               cache["B_alpha_true"].T, atol=1e-10)
    diffusion, error = [.05, .07, .09, .11], [0, .08, .16, .24, .32]
    top_row = [
        ("Reference field", "36 thermocouples", fmc2, "reference_alpha", .40),
        ("FMC 2 percent", INV, fmc2, "predicted_alpha", 2.64),
        ("Vanilla 2 percent", VINV, maps[maps.method.eq(VINV) & maps.noise_percent.eq(2)], "predicted_alpha", 4.34),
    ]
    top_layers = []
    for i, (name, label, table, field, x) in enumerate(top_row):
        rect = (x, .56, 1.39, 1.39)
        layer = fig.panel(name, rect)
        fig.map(layer, matrices.matrix(name, label, table, field),
                diffusion, "Viridis.PAL", rect, label, show_y=i == 0)
        top_layers.append(layer)
    a, b, scale = top_layers
    reference_line(book, a, "Transect y 0.6484375", [0, 1], [y0]*2, "#FFFFFF", 1)
    scatter(a, sensors, INK, marker=2, size=3.1, filled=False)
    a.lt_exec("label -r legend;")
    fig.label(a, "a  Reference and sensors", .20, .14, size=8, bold=True)
    fig.label(b, "b  Reconstructed diffusivity at 2% noise", 2.46, .14, size=8, bold=True)
    fig.scale(scale, 5.93, .56, 1.39, "Diffusivity α", diffusion, 2)
    fig.label(a, "y", .14, 1.21)
    fig.label(a, "x", 1.09, 2.10)

    for i, (method, noise, label) in enumerate([
        (INV, 2, "FMC 2%"), (INV, 5, "FMC 5%"),
        (VINV, 2, "Vanilla 2%"), (VINV, 5, "Vanilla 5%"),
    ]):
        x, y = .40 + 1.03*(i % 2), 2.82 + .91*(i//2)
        rect = (x, y, .72, .72)
        name = label.replace("%", " percent error")
        layer = fig.panel(name, rect)
        subset = maps[maps.method.eq(method) & maps.noise_percent.eq(noise)]
        fig.map(layer, matrices.matrix(name, label, subset, "pointwise_relative_error"),
                error, "GreyBlue.PAL", rect, label, show_y=i % 2 == 0)
        if i < 2:
            layer.lt_exec("layer.x.showLabels=0; layer.x.ticks=0;")
        if i == 0:
            fig.label(layer, "c  Pointwise relative error", .20, 2.28, size=8, bold=True)
        if i == 1:
            fig.scale(layer, 2.33, 2.82, 1.63, "Fraction", error, 2)

    d = fig.panel("Inclusion transect", (3.58, 2.99, 3.36, 1.12))
    key = curves(book, d, profile, ("Reference", INV, VINV), "x", "alpha", band=True)
    axes(d, (0, 1, .25), (.04, .12, .02), "x at y = 0.648", "Diffusivity α")
    fig.label(d, "d  Cross-inclusion profile", 3.31, 2.28, size=8, bold=True)
    fig.label(d, "2% noise   Mean ± SD across five seeds", 3.57, 2.48, size=6.6)
    fig.key(d, [(3.55, key["Reference"], "Reference"), (4.46, key[INV], INV),
                (5.63, key[VINV], VINV)], 2.67)
    return fig


def figure6(book, _matrices, _cache):
    fig = Figure(PAGES[4][0], 3.18)
    noise_levels = (0, 1, 2, 5)
    counts = (9, 16, 36, 64)
    noise = source("fig6a_field_noise")
    sensors = source("fig6b_sensor_count")
    scalar = source("fig6c_scalar_inversion")
    for csv, file, key, metrics in [
        (noise, "exp4_inverse_noise", "noise_percent", ["alpha_rel_l2"]),
        (sensors, "exp4_inverse_sensors", "sensors", ["alpha_rel_l2", "u_rel_l2"]),
        (scalar, "exp4_scalar_inversion", "noise_percent", ["alpha0", "alpha1", "alpha_rel_l2"]),
    ]:
        archived = pd.read_csv(RESULTS / f"{file}_per_seed.csv")
        compare_rows(csv, archived, ["method", "seed", key], metrics)
    book.data("Noise source", noise)
    book.data("Sensor count source", sensors)
    book.data("Scalar source", scalar)

    a = fig.panel("Field noise", (.56, .97, 1.76, 1.65))
    specs = [(m + " diffusivity", m, "alpha_rel_l2", COLORS[m], 2) for m in (INV, VINV)]
    ia = intervals(book, a, noise, "noise_percent", noise_levels, specs)
    axes(a, (.56, 4.44, 1), (0, 30, 10), "Relative noise (%)", f"{REL_A} (%)")
    category_labels(book, a, noise_levels)
    fig.label(a, "a  Measurement noise", .24, .14, size=8, bold=True)
    fig.key(a, [(.54, ia[0], INV)], .37)
    fig.key(a, [(.54, ia[1], VINV)], .51)
    fig.label(a, "36 sensors   Mean ± SD and seeds", .54, .68, size=6.5)

    b = fig.panel("Field sensor count", (2.88, .97, 1.76, 1.65))
    specs += [(m + " temperature", m, "u_rel_l2", COLORS[m], 3) for m in (INV, VINV)]
    ib = intervals(book, b, sensors, "sensors", counts, specs)
    axes(b, (.56, 4.44, 1), (0, 30, 10), r"Sensor count N\-(s)", r"Relative L\-(2) error (%)")
    category_labels(book, b, counts)
    fig.label(b, "b  Sensor count", 2.66, .14, size=8, bold=True)
    fig.key(b, [(2.86, ib[0], "Diffusivity"), (3.67, ib[2], "Temperature")], .37)
    fig.label(b, "2% noise   Mean ± SD and seeds", 2.86, .58, size=6.5)

    top = fig.panel("Scalar estimates", (5.20, .97, 1.76, .73))
    bottom = fig.panel("Scalar field error", (5.20, 1.94, 1.76, .68))
    targets = scalar[["alpha0_target", "alpha1_target"]].to_numpy()
    np.testing.assert_allclose(targets, .05)
    ref = reference_line(book, top, "Target 0.05", [.7, 4.3], [.05]*2)
    ic = intervals(book, top, scalar, "noise_percent", noise_levels, [
        ("Estimated alpha0", INV, "alpha0", TEAL, 2),
        ("Estimated alpha1", INV, "alpha1", "#9766A3", 1),
    ], factor=1, seeds=False, connected=True)
    axes(top, (.56, 4.44, 1), (.02, .065, .02), y_title="Estimated α", show_x=False)
    intervals(book, bottom, scalar, "noise_percent", noise_levels,
              [("Scalar field Rel-L2", INV, "alpha_rel_l2", TEAL, 5)], seeds=False, connected=True)
    axes(bottom, (.56, 4.44, 1), (8, 12, 2), "Relative noise (%)", f"{REL_A} (%)")
    category_labels(book, bottom, noise_levels)
    fig.label(top, "c  Scalar inversion", 4.98, .14, size=8, bold=True)
    fig.key(top, [(5.20, ic[0], "α̂₀"), (5.73, ic[1], "α̂₁")], .37)
    fig.key(top, [(5.20, ref, "Target 0.05")], .51)
    return fig


def build(directory):
    version = op.lt_float("@V")
    print(f"Origin @V={version:.7f}, @VB={op.lt_int('@VB')}, @VIS={op.lt_int('@VIS')}, {op.path('e')}",
          flush=True)
    with np.load(RESULTS / "plot_fields_cache.npz", allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["seeds"], SEEDS)
        for index, (name, _) in enumerate(PAGES):
            build_project(directory / f"{name}.opju", (index,), cache)
        build_project(directory / PROJECT, ALL_FIGURES, cache)


def build_project(path, indices, cache):
    op.new()
    for empty_book in list(op.pages("w")):
        empty_book.destroy()
    book = Book("PINN_Data")
    map_indices = set(indices).intersection(MAP_FIGURES)
    matrices = Book("PINN_Maps", matrix=True) if map_indices else None
    builders = (figure2, figure3, figure4, figure5, figure6)
    for index in indices:
        name, _ = PAGES[index]
        print(f"Building {name} in {path.name}", flush=True)
        book.prefix = f"F{index + 2}"
        if index in map_indices:
            matrices.prefix = book.prefix
        builders[index](book, matrices, cache)
    if len(indices) > 1:
        group_graphs(indices)
    verify_project(path.name, indices)
    if not op.save(str(path)):
        raise OSError(f"Origin did not save {path.name}")


def group_graphs(indices):
    # Render one graph at a time in the master, keeping both books in the parent.
    parent = op.pe.search(PAGES[indices[0]][0])
    for index in indices:
        name, _ = PAGES[index]
        op.pe.cd(parent)
        folder = op.pe.mkdir(name, chk=True)
        op.pe.move(name, folder)
        if not folder or op.pe.search(name) != folder:
            raise RuntimeError(f"Origin could not move {name} into its project folder")


def activate_graph(name):
    graph = op.find_graph(name)
    if graph is None:
        raise RuntimeError(f"Origin project has no graph named {name}")
    folder = op.pe.search(name)
    if folder and folder != op.pe.cd():
        op.pe.cd(folder)
    graph.activate()
    if op.get_lt_str("%H") != name:
        raise RuntimeError(f"Origin could not activate {name}")
    return graph


def verify_project(label, indices):
    """Check native pages and plots, and leave the first graph active."""
    workbooks, matrixbooks, graphs = (list(op.pages(kind)) for kind in ("w", "m", "g"))
    map_indices = set(indices).intersection(MAP_FIGURES)
    counts = (len(workbooks), len(matrixbooks), len(graphs))
    expected = (1, int(bool(map_indices)), len(indices))
    if counts != expected:
        raise RuntimeError(f"{label}: workbook, matrixbook, graph counts {counts}, expected {expected}")
    graph_names = {PAGES[index][0] for index in indices}
    if {graph.name for graph in graphs} != graph_names:
        raise RuntimeError(f"{label}: expected graph pages {sorted(graph_names)}")
    for books, book_name, members in (
        (workbooks, "PINN_Data", indices),
        (matrixbooks, "PINN_Maps", map_indices),
    ):
        for page in books:
            sheets = list(page)
            prefixes = {f"F{index + 2}" for index in members}
            short = [sheet.name for sheet in sheets]
            long = [sheet.lname for sheet in sheets]
            if (page.lname != book_name or page.name != book_name.replace("_", "")
                    or len(set(short)) != len(short)
                    or any(len(name) > 24 for name in short)
                    or {name.split("_", 1)[0] for name in short} != prefixes
                    or any(not desc.startswith(name.split("_", 1)[0] + "_")
                           for name, desc in zip(short, long))):
                raise RuntimeError(f"{label}: unexpected names in {book_name}")
            print(f"  {page.name}: {len(sheets)} sheets ({', '.join(sorted(prefixes))})", flush=True)
    for index in indices:
        name, _ = PAGES[index]
        graph = activate_graph(name)
        layers = list(graph)
        plot_counts = [len(layer.plot_list()) for layer in layers]
        if len(layers) != EXPECTED_LAYERS[index] or not all(plot_counts):
            raise RuntimeError(f"{label}: missing graph layers or linked plots in {name}")
        print(f"  {name}: plots per layer {plot_counts}", flush=True)
    activate_graph(PAGES[indices[0]][0])
    print(f"{label}: {sum(counts)} windows (W/M/G = {counts})", flush=True)


def open_project(path, indices):
    if not op.open(str(path)):
        raise OSError(f"Origin could not reopen {path.name}")
    print(f"Reopened {path}", flush=True)
    verify_project(path.name, indices)


def export_project(directory):
    for name, stem in PAGES:
        print(f"Exporting {name}", flush=True)
        export_graph(activate_graph(name), directory, stem)
    activate_graph(PAGES[0][0])


def export_single_projects(project_directory, export_directory):
    # Keep the other four graphs out of Origin while rendering each figure.
    for index, (name, stem) in enumerate(PAGES):
        print(f"Exporting {name} from its single-figure project", flush=True)
        open_project(project_directory / f"{name}.opju", (index,))
        export_graph(op.find_graph(name), export_directory, stem)


def arrange_projects(directory, hwnd, placement):
    # Origin can position child windows off-screen while its main frame is minimized.
    projects = [(f"{name}.opju", name) for name, _ in PAGES]
    projects.append((PROJECT, PAGES[0][0]))
    with TemporaryDirectory(prefix=".origin-layout-", dir=directory) as staging:
        stage = Path(staging)
        for filename, graph_name in projects:
            if not op.open(str(directory / filename)):
                raise OSError(f"Origin could not reopen {filename}")
            restore_window(hwnd, placement)
            if not op.lt_exec("win -s C;"):
                raise RuntimeError(f"Origin could not arrange windows in {filename}")
            activate_graph(graph_name)
            op.lt_exec("win -z0;")
            if not op.save(str(stage / filename)):
                raise RuntimeError(f"Origin could not save {filename} with {graph_name} active")
        op.new()
        for filename, _ in projects:
            (stage / filename).replace(directory / filename)
    open_project(directory / PROJECT, ALL_FIGURES)


def origin_pids():
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "Get-Process Origin64 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id; exit 0"],
        capture_output=True, text=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return {int(line.strip()) for line in result.stdout.splitlines() if line.strip()}


def restore_window(hwnd, placement):
    flags, show, minimum, maximum, bounds = placement
    if show == win32con.SW_SHOWMINIMIZED:
        show = win32con.SW_SHOWNORMAL
    win32gui.SetWindowPlacement(hwnd, (flags, show, minimum, maximum, bounds))


@contextmanager
def attached_origin():
    existing = origin_pids()
    windows = {}

    def find_origin_window(hwnd, _):
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        title = win32gui.GetWindowText(hwnd)
        origin_title = any(
            part.startswith(("Origin ", "OriginPro ")) for part in title.split(" - ")
        )
        if pid in existing and win32gui.IsWindowVisible(hwnd) and origin_title:
            windows[pid] = hwnd

    win32gui.EnumWindows(find_origin_window, None)
    if len(windows) != 1:
        raise RuntimeError("Run from the Windows desktop with exactly one visible Origin window")
    pid, hwnd = next(iter(windows.items()))
    print(f"Attaching to Origin PID {pid}: {win32gui.GetWindowText(hwnd)}", flush=True)

    placement = win32gui.GetWindowPlacement(hwnd)
    op.attach()
    try:
        if origin_pids() != existing or not win32gui.IsWindow(hwnd):
            raise RuntimeError("Could not confirm attachment to the existing Origin window")
        # Reduce redraws of the other open graph windows during native export.
        win32gui.ShowWindow(hwnd, win32con.SW_SHOWMINNOACTIVE)
        yield hwnd, placement
    finally:
        try:
            op.detach()
        finally:
            if win32gui.IsWindow(hwnd):
                restore_window(hwnd, placement)

    print(f"Origin PID {pid} remains open: {win32gui.GetWindowText(hwnd)}", flush=True)


def publish_exports(stage):
    for _, stem in PAGES:
        for extension in ("png", "pdf"):
            filename = f"{stem}.{extension}"
            (stage / filename).replace(OUTPUT / filename)


def use_open_origin(export_only):
    OUTPUT.mkdir(exist_ok=True)
    project = OUTPUT / PROJECT
    with attached_origin() as (hwnd, placement):
        name = op.get_lt_str("%G")
        current_project = Path(op.path("p")) / f"{name}.opju"
        already_open = current_project.resolve() == project.resolve()
        if not export_only or not already_open:
            if not op.lt_exec("doc -mg __pinn_modified;") or op.lt_int("__pinn_modified") != 0:
                raise RuntimeError("Save the current Origin project before switching projects")
        with TemporaryDirectory(prefix=".origin-build-", dir=OUTPUT) as staging:
            stage = Path(staging)
            if export_only:
                if not already_open:
                    open_project(project, ALL_FIGURES)
                export_project(stage)
            else:
                try:
                    build(stage)
                    op.new()  # Release Origin's lock on the staged master before moving it.
                except Exception:
                    if current_project.is_file() and win32gui.IsWindow(hwnd):
                        try:
                            op.open(str(current_project))
                        except Exception as exc:
                            print(f"Could not restore {current_project}: {exc}", flush=True)
                    raise
                for name, _ in PAGES:
                    filename = f"{name}.opju"
                    (stage / filename).replace(OUTPUT / filename)
                (stage / PROJECT).replace(project)
                try:
                    export_single_projects(OUTPUT, stage)
                except Exception:
                    if win32gui.IsWindow(hwnd):
                        restore_window(hwnd, placement)
                        open_project(project, ALL_FIGURES)
                    raise
                arrange_projects(OUTPUT, hwnd, placement)
            if project.stem not in win32gui.GetWindowText(hwnd):
                raise RuntimeError("The existing Origin window did not show the requested project")
            publish_exports(stage)


def build_in_separate_origin():
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".origin-build-", dir=OUTPUT) as staging:
        stage = Path(staging)
        existing = origin_pids()
        handle = None
        try:
            # originpro starts a dedicated multi-instance COM session by default.
            op.set_show(False)
            started = origin_pids() - existing
            if len(started) == 1:
                pid = started.pop()
                handle = win32api.OpenProcess(win32con.SYNCHRONIZE | win32con.PROCESS_TERMINATE, False, pid)
            build(stage)
            export_single_projects(stage, stage)
            open_project(stage / PROJECT, ALL_FIGURES)
        finally:
            gc.collect()
            try:
                op.lt_exec("doc -s;")
                op.new()  # Release the saved project file before closing the server.
            finally:
                op.exit()
                if handle is not None:
                    try:
                        if win32event.WaitForSingleObject(handle, 2000) == win32event.WAIT_TIMEOUT:
                            # This handle belongs to the dedicated process created above.
                            win32api.TerminateProcess(handle, 0)
                            win32event.WaitForSingleObject(handle, 5000)
                            print(f"Cleaned up the dedicated Origin automation process {pid} after Exit.", flush=True)
                    finally:
                        handle.Close()
                print(f"Origin processes after Exit: {sorted(origin_pids())}", flush=True)
        for artifact in stage.iterdir():
            if artifact.suffix.lower() in {".opju", ".png", ".pdf"}:
                artifact.replace(OUTPUT / artifact.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attach", action="store_true", help="Use the open interactive Origin window")
    parser.add_argument("--export-only", action="store_true", help="Export graphs from the existing OPJU")
    args = parser.parse_args()
    if args.export_only and not args.attach:
        parser.error("--export-only requires --attach")
    if not op.oext:
        raise RuntimeError("Run this script from standalone Windows Python")
    if args.attach:
        use_open_origin(args.export_only)
    else:
        build_in_separate_origin()


if __name__ == "__main__":
    main()
