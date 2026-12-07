"""Validate five-seed coverage and produce the Phase 1 CSV/JSON/NPZ artifacts."""

import argparse
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy import stats

from benchmarks import DATA, RESULTS, SEEDS, ReferenceA, ReferenceB, sha256, write_json
from train_forward import (
    ABLATIONS, FOURIER_METHODS, INVERSE_METHODS, PARAMETRIC_METHODS, RUNS, result_path,
)
from train_inverse import NOISES, SIDES


FULL = "FMC-PINN (Full)"
FILES = (
    "exp1_multiscale", "exp2_ablation", "exp3_parametric_speedup",
    "exp4_inverse_noise", "exp4_inverse_sensors", "exp4_scalar_inversion",
)
METRICS = ("u_rel_l2", "u_mae", "u_linf", "pde_rms", "alpha_rel_l2",
           "alpha_interior_rel_l2", "alpha_boundary_rel_l2")


def cases(partial):
    groups = {name: [] for name in FILES}

    def assign(table, stage, label, method, benchmark, sensors=0, noise=0):
        suffix = f"_s{sensors}_n{noise}" if sensors else ""
        paths = [result_path(stage, benchmark, method, seed, suffix) for seed in SEEDS]
        key = (benchmark, label, sensors, noise)
        groups[table].append((key, paths))

    for method in FOURIER_METHODS:
        assign(FILES[0], "comparison", method, method, "A")
    for benchmark in ("A", "B"):
        if partial and benchmark == "B":
            continue
        stage = "comparison" if benchmark == "A" else "ablation"
        assign(FILES[1], stage, FULL, "FMC-PINN", benchmark)
        for method in ABLATIONS:
            assign(FILES[1], "ablation", method, method, benchmark)
    if not partial:
        for method in PARAMETRIC_METHODS:
            assign(FILES[2], "parametric", method, method, "B")
        for method in INVERSE_METHODS:
            for noise in NOISES:
                assign(FILES[3], "inverse", method, method, "B", 36, noise)
            for side in SIDES:
                assign(FILES[4], "inverse", method, method, "B", side**2, 2)
        for noise in NOISES:
            assign(FILES[5], "scalar", "FMC-PINN-Inv", "FMC-PINN-Inv", "B", 36, noise)
    return groups


def read_groups(groups):
    missing = sorted({path.name for bucket in groups.values()
                      for _, paths in bucket for path in paths if not path.is_file()})
    if missing:
        raise FileNotFoundError(f"{len(missing)} per-run logs missing: {', '.join(missing[:12])}")
    tables = {}
    keys = {}
    for name, bucket in groups.items():
        if not bucket:
            continue
        rows = []
        for (benchmark, label, sensors, noise), paths in bucket:
            for expected_seed, path in zip(SEEDS, paths):
                with np.load(path, allow_pickle=False) as archive:
                    row = json.loads(archive["metrics"].item())
                    history = archive["loss_history"]
                assert row["seed"] == expected_seed and row["benchmark"] == benchmark
                assert row["method"] == ("FMC-PINN" if label == FULL else label)
                assert history.shape == (row["adam_updates"] + row["lbfgs_objective_evaluations"], 6)
                assert row["peak_reserved_mib"] < 2500 and np.isfinite(history).all()
                assert all(np.isfinite(v) for v in row.values() if isinstance(v, (float, int)))
                if sensors:
                    assert row["sensors"] == sensors and row["noise_percent"] == noise
                row["method"] = label
                rows.append(row)
        tables[name] = pd.DataFrame(rows)
        assert not tables[name].isna().any().any(), name
        keys[name] = ["benchmark", "method"] + (["sensors", "noise_percent"] if "sensors" in rows[0] else [])
    return tables, keys


def group_fields(fields, values):
    return {name: value.item() if isinstance(value, np.generic) else value
            for name, value in zip(fields, values)}


def summary_table(table, fields):
    rows = []
    stats_data = []
    metrics = [x for x in table if x not in (*fields, "seed")]
    for group, frame in table.groupby(fields, sort=False):
        assert len(frame) == 5 and set(frame.seed) == set(SEEDS)
        row = group_fields(fields, group)
        row["n"] = len(frame)
        group_stats = {**row, "metrics": {}}
        for metric in metrics:
            x = frame[metric].to_numpy(dtype=np.float64)
            q1, median, q3 = np.percentile(x, [25, 50, 75])
            values = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                      "median": float(median), "q1": float(q1), "q3": float(q3),
                      "iqr": float(q3 - q1)}
            group_stats["metrics"][metric] = values
            row.update({f"{metric}_{k}": v for k, v in values.items()})
        rows.append(row)
        stats_data.append(group_stats)
    return pd.DataFrame(rows), stats_data


def signed_rank_exact(difference):
    # Exact conditional sign enumeration works for tied absolute differences
    # and zeros with Wilcox's zero convention. Scaling ranks by 2 makes them integers.
    nonzero = difference[difference != 0]
    ranks = (2 * stats.rankdata(abs(nonzero))).astype(int)
    count = len(ranks)
    total = int(ranks.sum())
    observed = int(ranks[nonzero > 0].sum())
    threshold = abs(2 * observed - total)
    permutations = np.array(list(product((0, 1), repeat=count)), dtype=int).reshape(2**count, count)
    p = float(np.mean(abs(2 * (permutations @ ranks) - total) >= threshold))
    return {"w": min(observed, total - observed) / 2, "p_two_sided": p, "nonzero_pairs": count}


def paired(x, y):
    x = x.loc[list(SEEDS)].to_numpy(dtype=np.float64)
    y = y.loc[list(SEEDS)].to_numpy(dtype=np.float64)
    d = x - y
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    if sd == 0:
        t_result = {"t": None, "df": 4, "p_two_sided": None,
                    "status": "undefined for zero sample variance of paired differences"}
        interval = [mean, mean]
    else:
        test = stats.ttest_rel(x, y, alternative="two-sided")
        t_result = {"t": float(test.statistic), "df": 4, "p_two_sided": float(test.pvalue)}
        interval = list(map(float, test.confidence_interval(confidence_level=0.95)))
    return {
        "n": 5, "mean_difference": mean, "difference_sd": sd,
        "mean_difference_t_ci95": interval, "paired_t": t_result, "wilcoxon_exact": signed_rank_exact(d),
    }


def comparisons(tables):
    output = []
    for name, table in tables.items():
        if name == FILES[5]:
            continue
        matched = [x for x in ("benchmark", "sensors", "noise_percent") if x in table]
        for identity, frame in table.groupby(matched, sort=False):
            identity = identity if isinstance(identity, tuple) else (identity,)
            proposed = FULL if name == FILES[1] else ("FMC-PINN-Inv" if name in FILES[3:5] else "FMC-PINN")
            groups = {method: group.set_index("seed") for method, group in frame.groupby("method")}
            for other, alternative in groups.items():
                if other == proposed:
                    continue
                for metric in METRICS:
                    if metric in frame:
                        output.append({"experiment": name, **group_fields(matched, identity),
                                       "metric": metric, "method": proposed, "compared_with": other,
                                       **paired(groups[proposed][metric], alternative[metric])})
    for family in sorted({(x["experiment"], x["metric"]) for x in output}):
        members = [x for x in output if (x["experiment"], x["metric"]) == family]
        for name in ("paired_t", "wilcoxon_exact"):
            sorted_family = sorted((x[name] for x in members if x[name]["p_two_sided"] is not None),
                                   key=lambda d: d["p_two_sided"])
            cumulative = 0.0
            for i, row in enumerate(sorted_family):
                cumulative = min(1.0, max(cumulative, (len(sorted_family) - i) * row["p_two_sided"]))
                row["p_holm"] = cumulative
    return output


def build_cache(groups, partial):
    if partial:
        ref_b = ref_p = None
    else:
        ref_b, ref_p = ReferenceB(), ReferenceB(parametric=True)
    ref_a = ReferenceA()
    axes = {"A": ref_a.plot_axes}
    cache = {"seeds": np.asarray(SEEDS), "A_u_true": ref_a.plot_u.astype(np.float32)}
    if ref_b is not None:
        axes["B"] = ref_b.plot_axes
        cache.update(B_u_true=ref_b.plot_u, B_alpha_true=ref_b.alpha_plot,
                     B_parametric_test_points=ref_p.parameters[ref_p.test_indices],
                     B_parametric_u_true=np.stack([ref_p.fields[:, :, ::40, i]
                                                   for i in ref_p.test_indices]))
    for kind, dims in axes.items():
        for axis, grid in zip(("x", "y", "t"), dims):
            cache[f"{kind}_{axis}"] = grid
    catalog = []
    stored = {}
    for table, bucket in groups.items():
        for (bench, method, sensors, noise), paths in bucket:
            path_key = paths[0].name
            group_key = stored.get(path_key)
            if group_key is None:
                group_key = table.split("_")[0] + "_" + path_key.removesuffix(".npz").replace("_42", "", 1)
                stored[path_key] = group_key
                grouped = {}
                for path in paths:
                    with np.load(path, allow_pickle=False) as record:
                        for key in record.files:
                            if key != "metrics":
                                values = record[key]
                                assert np.isfinite(values).all(), path
                                grouped.setdefault(key, []).append(values)
                for key, values in grouped.items():
                    cache[f"{group_key}_{key}"] = np.stack(values)
                u = cache[f"{group_key}_u_pred"]
                truth = cache["B_parametric_u_true" if table == FILES[2] else f"{bench}_u_true"]
                cache[f"{group_key}_u_abs_error"] = abs(u - truth)
                cache[f"{group_key}_u_mid_y_profile"] = u[..., u.shape[-2] // 2, :]
                if "alpha_pred" in grouped:
                    alpha = cache[f"{group_key}_alpha_pred"]
                    cache[f"{group_key}_alpha_abs_error"] = abs(alpha - cache["B_alpha_true"])
                    cache[f"{group_key}_alpha_seed_sd"] = alpha.std(axis=0, ddof=1)
            catalog.append({"table": table, "benchmark": bench, "method": method,
                            "sensors": sensors, "noise_percent": noise, "prefix": group_key})
    cache["catalog_json"] = np.array(json.dumps(catalog))
    cache["schema_json"] = np.array(json.dumps({
        "temperature_order": "seed, [condition for parametric], x, y, t",
        "reference_order": "[condition for parametric], x, y, t",
        "alpha_order": "seed, x, y; reference x, y",
        "loss_order": "seed, optimizer evaluation, component",
        "loss_components": ["total", "pde", "ic", "bc", "sensor_data", "diffusivity_smoothness"],
        "sensor_order": "seed, observation; points include last axis x, y, t",
    }))
    temporary = RESULTS / "plot_fields_cache.partial.npz"
    np.savez_compressed(temporary, **cache)
    temporary.replace(RESULTS / "plot_fields_cache.npz")
    return len(cache)


def verify_recorded_references(partial):
    checks = [("A", ("benchmark_A_multiscale.npz",))]
    if not partial:
        checks.append(("B", ("benchmark_B_matlab.mat", "matlab_timing_and_grid_check.json")))
    for bench, names in checks:
        record = RUNS / f"reference_{bench}.json"
        if not record.is_file():
            raise RuntimeError(f"Missing recorded reference hash manifest: {record}")
        expected = json.loads(record.read_text(encoding="utf-8"))
        actual = {name: sha256(DATA / name) for name in names}
        if actual != expected:
            raise RuntimeError(f"Reference {bench} in data/ does not match recorded run hashes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-a-only", action="store_true", help="Publish only complete five-seed A results.")
    args = parser.parse_args()
    if args.part_a_only and (RESULTS / "exp3_parametric_speedup_summary.csv").exists():
        raise RuntimeError("Refusing to overwrite completed A+B suite outputs with --part-a-only.")
    verify_recorded_references(args.part_a_only)
    groups = cases(args.part_a_only)
    tables, keys = read_groups(groups)
    data = {
        "suite_status": "Benchmark A complete; Benchmark B pending" if args.part_a_only else "complete",
        "experimental_unit": "independent random seed; paired across methods within each case",
        "seeds": list(SEEDS), "n": len(SEEDS), "summary": {},
        "paired_difference_direction": "proposed or full method minus comparator",
        "signed_rank": "two-sided exact conditional enumeration; zeros discarded and average ranks for ties",
        "multiplicity": "Holm adjustment within each experiment and metric, separately for each test",
        "comparisons": comparisons(tables),
        "independence_notes": "Shared runs: Exp 1/FMC-PINN = Exp 2/full on A; inverse 36 sensors, 2% "
                              "is the same run in both grids. No sensor samples or grid nodes count as seeds.",
        "identifiability": "Boundary/interior errors, sensor fit and seedwise diffusivity variability describe "
                           "this simulated inverse problem; the H1 prior and sparse observations do not "
                           "establish uniqueness of the continuous field.",
    }
    expected_files = {"env_info.json", "plot_fields_cache.npz", "statistical_summary.json"}
    for name, frame in tables.items():
        summary, data["summary"][name] = summary_table(frame, keys[name])
        for kind, table in (("per_seed", frame), ("summary", summary)):
            filename = f"{name}_{kind}.csv"
            temporary = RESULTS / (filename + ".tmp")
            table.to_csv(temporary, index=False)
            temporary.replace(RESULTS / filename)
            expected_files.add(filename)
        report = [*keys[name], "n", "u_rel_l2_mean", "u_rel_l2_sd"]
        report += [key for key in ("alpha_rel_l2_mean", "cuda_1_speedup_mean", "cuda_16_speedup_mean",
                                    "alpha0_mean", "alpha1_mean") if key in summary]
        print(f"\n{name}\n{summary[report].to_string(index=False)}", flush=True)
    data["plot_cache_arrays"] = build_cache(groups, args.part_a_only)
    write_json(RESULTS / "statistical_summary.json", data)
    for filename in expected_files:
        path = RESULTS / filename
        assert path.is_file() and path.stat().st_size > 0, filename
    data_path = DATA / "benchmark_A_multiscale.npz"
    assert data_path.is_file() and data_path.stat().st_size > 0
    rows = sum(len(frame) for frame in tables.values())
    unique = len({path for group in groups.values() for _, paths in group for path in paths})
    print(f"\nVerified {len(expected_files)} requested result files, {rows} table rows, {unique} distinct "
          f"seed runs, {data['plot_cache_arrays']} cache arrays, zero non-finite numeric outputs. "
          f"Suite status: {data['suite_status']}.", flush=True)


if __name__ == "__main__":
    main()
