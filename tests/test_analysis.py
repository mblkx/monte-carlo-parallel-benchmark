"""Testy analizy wyników: agregacja, przyspieszenie, rozkład kosztów, parsowanie, wykresy."""

import numpy as np
import pandas as pd
import pytest

import analysis as an
import plots


def timing_rows(method="cpu", func="square", n=1000, p=1, times=(1.0, 1.0, 1.0, 1.0, 1.0)):
    return pd.DataFrame([dict(method=method, func=func, n=n, p=p, t_total=t, t_core=t,
                              seed=1, batch_size=100, scope="local", repeat=i, estimate=0.5)
                         for i, t in enumerate(times)])


# Agregacja

def test_summarize_median_quartiles_and_iqr():
    s = an.summarize(timing_rows(times=(1, 2, 3, 4, 100)), ("method",), "t_total")
    row = s.iloc[0]
    assert row["median"] == 3 and row["min"] == 1 and row["max"] == 100
    assert row["count"] == 5 and row["iqr"] == pytest.approx(2.0)


def test_summarize_empty_raises():
    with pytest.raises(ValueError):
        an.summarize(timing_rows().iloc[0:0], ("method",))


def test_load_csv_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        an.load_csv(tmp_path / "none.csv")


# Przyspieszenie i efektywność

def test_speedup_and_efficiency_definitions():
    df = pd.concat([timing_rows(p=1, times=[8.0] * 5), timing_rows(p=2, times=[4.0] * 5),
                    timing_rows(p=4, times=[4.0] * 5)])
    t = an.speedup_table(df).set_index("p")
    assert t.loc[2, "speedup"] == pytest.approx(2.0)
    assert t.loc[2, "efficiency"] == pytest.approx(1.0)
    assert t.loc[4, "speedup"] == pytest.approx(2.0)
    assert t.loc[4, "efficiency"] == pytest.approx(0.5)
    assert t.loc[1, "speedup"] == pytest.approx(1.0)


def test_speedup_is_computed_per_method_and_problem():
    df = pd.concat([timing_rows("cpu", p=1, times=[2.0] * 5), timing_rows("cpu", p=2, times=[1.0] * 5),
                    timing_rows("mpi", p=1, times=[3.0] * 5), timing_rows("mpi", p=2, times=[3.0] * 5),
                    timing_rows("cpu", n=2000, p=1, times=[10.0] * 5),
                    timing_rows("cpu", n=2000, p=2, times=[10.0] * 5)])
    t = an.speedup_table(df).set_index(["method", "n", "p"])
    assert t.loc[("cpu", 1000, 2), "speedup"] == pytest.approx(2.0)
    assert t.loc[("mpi", 1000, 2), "speedup"] == pytest.approx(1.0)
    assert t.loc[("cpu", 2000, 2), "speedup"] == pytest.approx(1.0)


def test_speedup_without_single_process_is_nan():
    t = an.speedup_table(timing_rows(p=4))
    assert np.isnan(t["speedup"].iloc[0])


# Porównanie z referencją

def test_relative_to_reference():
    ref = timing_rows("reference", times=[10.0] * 5)
    gpu = timing_rows("gpu", times=[0.1] * 5)
    r = an.relative_to_reference(ref, gpu).iloc[0]
    assert r["speedup_vs_reference"] == pytest.approx(100.0)
    assert r["samples_per_s"] == pytest.approx(10_000.0)


def test_main_summary_selects_requested_n():
    ref = pd.concat([timing_rows("reference", n=1000, times=[2.0] * 5),
                     timing_rows("reference", n=2000, times=[4.0] * 5)])
    cpu = timing_rows("cpu", n=2000, p=2, times=[1.0] * 5)
    mpi = timing_rows("mpi", n=2000, p=2, times=[2.0] * 5)
    gpu = timing_rows("gpu", n=2000, times=[0.04] * 5)
    t = an.main_summary(ref, cpu, mpi, gpu, 2000)
    assert set(t["n"]) == {2000}
    assert set(t["method"]) == {"reference", "cpu", "mpi", "gpu"}
    assert t.set_index("method").loc["gpu", "speedup_vs_reference"] == pytest.approx(100.0)


# GPU

def sweep_rows():
    rows = []
    for tpb, mb, t in [(64, 16, 3.0), (64, 64, 1.0), (128, 16, 2.0), (128, 64, 4.0)]:
        for i in range(5):
            rows.append(dict(func="sine", n=1000, seed=1, threads_per_block=tpb,
                             max_blocks=mb, repeat=i, t_total=t, t_core=t))
    return pd.DataFrame(rows)


def test_best_sweep_config_and_matrix():
    best = an.best_sweep_config(sweep_rows()).iloc[0]
    assert (best["threads_per_block"], best["max_blocks"], best["median"]) == (64, 64, 1.0)
    m = an.sweep_matrix(sweep_rows(), "sine", 1000)
    assert m.loc[128, 16] == 2.0 and m.shape == (2, 2)
    with pytest.raises(ValueError):
        an.sweep_matrix(sweep_rows(), "square", 1000)


def test_breakdown_shares_sum_to_one():
    row = dict(func="sine", n=1000, threads_per_block=64, blocks=4, t_alloc=0.1, t_states=0.2,
               t_stage1=0.4, t_stage2=0.1, t_transfer=0.1, t_host_merge=0.1, t_total=1.0)
    t = an.gpu_breakdown_table(pd.DataFrame([row] * 5))
    shares = [c for c in t.columns if c.startswith("share_")]
    assert len(shares) == 6
    assert t[shares].iloc[0].sum() == pytest.approx(1.0)


def test_cost_decomposition_closes_to_full_time():
    row = dict(func="sine", n=1000, threads_per_block=64, blocks=4,
               t_full=10.0, t_no_func=6.0, t_no_rng=7.0, t_baseline=3.0)
    d = an.cost_decomposition(pd.DataFrame([row] * 5)).iloc[0]
    assert d["cost_base"] == 3.0 and d["cost_func"] == 4.0 and d["cost_rng"] == 3.0
    assert d["cost_base"] + d["cost_func"] + d["cost_rng"] == pytest.approx(d["t_full"])
    assert d["interaction"] == pytest.approx(0.0)


# Parsowanie wyniku porównania redukcji MPI

REDUCTIONS_TEXT = """gather p=6 batches=10000: estimate 0.3331162564855741, |diff vs reference| 0.000e+00, median t_gather 0.013472 s, median t_total 0.1933 s
reduce p=6 batches=10000: estimate 0.3331162564855734, |diff vs reference| 6.661e-16, median t_gather 0.010735 s, median t_total 0.1657 s
gather p=6 batches=100: estimate 2.0000763974453464, |diff vs reference| 0.000e+00, median t_gather 0.019354 s, median t_total 1.1843 s
"""


def test_parse_mpi_reductions():
    t = an.parse_mpi_reductions(REDUCTIONS_TEXT)
    assert list(t["func"]) == ["square", "square", "sine"]
    assert list(t["reduction"]) == ["gather", "reduce", "gather"]
    assert t["t_gather"].iloc[1] == pytest.approx(0.010735)
    assert t["batches"].iloc[2] == 100


def test_parse_mpi_reductions_ignores_other_lines():
    assert an.parse_mpi_reductions("nothing useful here\n").empty


# Czas do dokładności

def accuracy_rows(method, p, t, n, func="sine", eps=1e-4, repeats=5, reached="True"):
    return pd.DataFrame([dict(method=method, func=func, eps=eps, seed=i, batch_size=1000, p=p,
                              scope="local", repeat=i, n=n, chunks=3, estimate=2.0, se=eps,
                              abs_err=eps / 2, contains_exact=True, reached=reached, t_total=t)
                         for i in range(repeats)])


def test_accuracy_summary_and_speedup():
    df = pd.concat([accuracy_rows("reference", 1, 8.0, 10**8), accuracy_rows("gpu", 1, 0.08, 10**8)])
    t = an.accuracy_speedup(an.accuracy_summary(df)).set_index("method")
    assert t.loc["gpu", "speedup_vs_reference"] == pytest.approx(100.0)
    assert t.loc["reference", "speedup_vs_reference"] == pytest.approx(1.0)
    assert t.loc["gpu", "reached_share"] == 1.0
    assert t.loc["gpu", "samples_per_s"] == pytest.approx(10**8 / 0.08)


def test_accuracy_summary_counts_unreached():
    t = an.accuracy_summary(accuracy_rows("cpu", 2, 1.0, 10**6, reached="False"))
    assert t["reached_share"].iloc[0] == 0.0


# Komplet wykresów na danych syntetycznych

def write_all(raw):
    def save(name, df):
        df.to_csv(raw / name, index=False)

    ref = pd.concat([timing_rows("reference", n=n, times=[n / 1e7] * 5) for n in (1000, 2000)])
    cpu = pd.concat([timing_rows("cpu", n=n, p=p, times=[n / 1e7 / p] * 5)
                     for n in (1000, 2000) for p in (1, 2, 6)])
    mpi = pd.concat([timing_rows(m, n=n, p=p, times=[n / 1e7 / p] * 5)
                     for m in ("mpi", "mpi-reduce") for n in (1000, 2000) for p in (1, 2, 6)])
    gpu = pd.concat([timing_rows("gpu", n=n, times=[n / 1e9] * 5) for n in (1000, 2000)])
    save("reference.csv", ref)
    save("cpu.csv", cpu)
    save("mpi.csv", mpi)
    save("gpu.csv", gpu)
    sweep = sweep_rows()
    sweep = pd.concat([sweep, sweep.assign(n=2000)])
    save("gpu_sweep.csv", sweep)
    bd = dict(func="sine", n=1000, threads_per_block=64, blocks=4, t_alloc=0.1, t_states=0.2,
              t_stage1=0.4, t_stage2=0.1, t_transfer=0.1, t_host_merge=0.1, t_total=1.0)
    save("gpu_breakdown.csv", pd.DataFrame([bd] * 5))
    cost = dict(func="sine", n=1000, threads_per_block=64, blocks=4, t_full=10.0,
                t_no_func=6.0, t_no_rng=7.0, t_baseline=3.0)
    save("gpu_costs.csv", pd.DataFrame([cost] * 5))
    sched = pd.concat([timing_rows(m, n=1000, p=2, times=[b / 1e4] * 5).assign(batch_size=b)
                       for m in ("cpu-static", "cpu-dynamic") for b in (100, 1000)])
    save("scheduling.csv", sched)
    (raw / "mpi_reductions.txt").write_text(REDUCTIONS_TEXT, encoding="utf-8")
    acc = pd.concat([accuracy_rows("reference", 1, 8.0, 10**8), accuracy_rows("cpu", 6, 2.0, 10**8),
                     accuracy_rows("mpi", 6, 2.5, 10**8), accuracy_rows("gpu", 1, 0.08, 10**8)])
    save("accuracy.csv", acc)


def test_make_all_creates_tables_and_figures(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "results"
    raw.mkdir()
    write_all(raw)
    created, skipped = plots.make_all(raw, out, physical_cores=6, main_n=2000)
    assert skipped == []
    names = {p.name for p in created}
    for expected in ("speedup_efficiency.csv", "summary_main.csv", "accuracy_summary.csv",
                     "speedup_efficiency_square.png", "time_vs_n_square.png", "gpu_sweep_sine.png",
                     "gpu_breakdown.png", "gpu_costs.png", "scheduling.png",
                     "mpi_reductions.png", "accuracy.png", "gpu_throughput.png"):
        assert expected in names, expected
    assert all(p.exists() and p.stat().st_size > 0 for p in created)


def test_make_all_skips_missing_inputs(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "results"
    raw.mkdir()
    created, skipped = plots.make_all(raw, out)
    assert created == []
    assert "reference.csv" in skipped and "accuracy.csv" in skipped
    assert "mpi_reductions.txt" in skipped