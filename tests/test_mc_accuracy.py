"""Testy czasu do dokładności: pętla, rozmiar porcji, zgodność wersji, GPU, CSV."""

import csv
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pytest

from conftest import MPIEXEC_ARGS, ROOT, needs_mpiexec
from functions import INTEGRANDS, SINE, SQUARE, Integrand
from gpu_kernels import cuda_available
from mc_accuracy import (
    ACCURACY_COLUMNS, CHUNK_SEED_BITS, AccuracyResult, allocate_batches, gpu_chunk_seed,
    next_chunk_size, run_accuracy_cpu, run_accuracy_gpu, run_accuracy_mpi,
    run_accuracy_reference, write_accuracy_rows,
)
from mc_cpu import warm_up_pool
from stats import Stats

ALL = list(INTEGRANDS.values())
needs_gpu = pytest.mark.skipif(not cuda_available(), reason="CUDA device not available")

EPS = 1e-3
BATCH = 50_000


def needed_samples(integrand, eps):
    """Analityczna liczba próbek potrzebna do SE <= eps."""
    var = {"square": 4 / 45, "sine": 0.5 - 4 / math.pi ** 2}[integrand.name]
    return (integrand.b - integrand.a) ** 2 * var / eps ** 2


def same_path(a, b):
    return (a.n, a.chunks, a.estimate, a.se) == (b.n, b.chunks, b.estimate, b.se)


# Rozmiar kolejnej porcji

def test_next_chunk_size_without_variance_returns_pilot():
    assert next_chunk_size(Stats(), 0.01, 1.0, pilot=123) == 123


def test_next_chunk_size_matches_formula():
    # width^2 * var / eps^2 = 4 * 4 / 1e-4 = 160000, minus 1000 już zebranych próbek
    s = Stats(n=1000, mean=0.0, m2=999 * 4.0)
    assert next_chunk_size(s, 0.01, 2.0, min_chunk=100, max_chunk=10**9, safety=1.0) == 159_000


def test_next_chunk_size_is_clamped():
    s = Stats(n=1000, mean=0.0, m2=999 * 4.0)
    assert next_chunk_size(s, 0.01, 2.0, min_chunk=100, max_chunk=5_000, safety=1.0) == 5_000
    done = Stats(n=10**6, mean=0.0, m2=10**6 * 4.0)
    assert next_chunk_size(done, 0.01, 2.0, min_chunk=777, max_chunk=10**9, safety=1.0) == 777


def test_safety_enlarges_the_chunk():
    s = Stats(n=1000, mean=0.0, m2=999 * 4.0)
    base = next_chunk_size(s, 0.01, 2.0, min_chunk=1, max_chunk=10**9, safety=1.0)
    safe = next_chunk_size(s, 0.01, 2.0, min_chunk=1, max_chunk=10**9, safety=1.1)
    assert safe > base


# Podział porcji na partie

def test_allocate_batches_with_remainder():
    batches, nxt = allocate_batches(3, 25, 10)
    assert batches == [(3, 10), (4, 10), (5, 5)]
    assert nxt == 6


def test_allocate_batches_exact_multiple_and_empty():
    assert allocate_batches(0, 20, 10) == ([(0, 10), (1, 10)], 2)
    assert allocate_batches(7, 0, 10) == ([], 7)


def test_allocate_batches_invalid_arguments():
    with pytest.raises(ValueError):
        allocate_batches(0, -1, 10)
    with pytest.raises(ValueError):
        allocate_batches(0, 10, 0)


# Walidacja parametrów

@pytest.mark.parametrize("kwargs", [
    dict(eps=0.0), dict(eps=-1e-3), dict(eps=float("nan")), dict(eps=float("inf")),
    dict(pilot=1), dict(min_chunk=0), dict(min_chunk=10, max_chunk=5),
    dict(safety=0.9), dict(max_samples=1),
])
def test_invalid_parameters_raise(kwargs):
    params = dict(eps=EPS)
    params.update(kwargs)
    eps = params.pop("eps")
    with pytest.raises(ValueError):
        run_accuracy_reference(SQUARE, eps, 1, BATCH, **params)


# Referencja

@pytest.mark.parametrize("integrand", ALL, ids=lambda f: f.name)
def test_reference_reaches_accuracy(integrand):
    r = run_accuracy_reference(integrand, EPS, 3, BATCH)
    assert r.reached
    assert r.se <= EPS
    assert r.abs_err < 5 * r.se
    assert r.t_total > 0 and r.chunks >= 1
    assert r.samples_per_second > 0


@pytest.mark.parametrize("integrand", ALL, ids=lambda f: f.name)
def test_overshoot_is_small(integrand):
    r = run_accuracy_reference(integrand, EPS, 5, BATCH)
    needed = needed_samples(integrand, EPS)
    # Przy pilocie większym niż potrzeba kończy po jednej porcji; inaczej blisko potrzebnej liczby
    assert r.n <= max(1.3 * needed, 200_000 + 1)
    assert r.n >= 0.9 * needed or r.n == 200_000


def test_reference_is_repeatable_and_seed_dependent():
    a = run_accuracy_reference(SINE, EPS, 7, BATCH)
    b = run_accuracy_reference(SINE, EPS, 7, BATCH)
    c = run_accuracy_reference(SINE, EPS, 8, BATCH)
    assert same_path(a, b)
    assert a.estimate != c.estimate


def test_smaller_eps_needs_more_samples():
    loose = run_accuracy_reference(SINE, 1e-3, 1, BATCH)
    tight = run_accuracy_reference(SINE, 3e-4, 1, BATCH)
    assert tight.n > loose.n
    assert tight.se <= 3e-4


def test_sample_limit_stops_the_loop():
    r = run_accuracy_reference(SINE, 1e-7, 1, BATCH, max_samples=500_000)
    assert not r.reached
    assert r.n == 500_000
    assert r.se > 1e-7


def test_constant_function_stops_after_first_chunk():
    const = Integrand("const", lambda x: x * 0.0 + 2.0, 0.0, 3.0, 6.0)
    r = run_accuracy_reference(const, 1e-9, 1, BATCH)
    assert r.reached and r.chunks == 1
    assert r.se == 0.0


# CPU kontra referencja (bitowo, ta sama droga i ten sam punkt stopu)

@pytest.mark.parametrize("integrand", ALL, ids=lambda f: f.name)
@pytest.mark.parametrize("workers", [1, 3])
def test_cpu_follows_reference_path(integrand, workers):
    ref = run_accuracy_reference(integrand, EPS, 7, BATCH)
    cpu = run_accuracy_cpu(integrand, EPS, 7, BATCH, workers=workers)
    assert cpu.p == workers
    assert same_path(cpu, ref)


def test_cpu_with_reused_executor_matches_reference():
    ref = run_accuracy_reference(SQUARE, EPS, 9, BATCH)
    with ProcessPoolExecutor(max_workers=2) as pool:
        warm_up_pool(pool, 2)
        a = run_accuracy_cpu(SQUARE, EPS, 9, BATCH, workers=2, executor=pool)
        b = run_accuracy_cpu(SQUARE, EPS, 9, BATCH, workers=2, executor=pool)
    assert same_path(a, ref) and same_path(b, ref)


def test_cpu_unregistered_integrand_raises():
    custom = Integrand("custom", lambda x: x, 0.0, 1.0, 0.5)
    with pytest.raises(ValueError):
        run_accuracy_cpu(custom, EPS, 1, BATCH, workers=1)


# MPI kontra referencja

def test_mpi_single_rank_follows_reference_path():
    from mpi4py import MPI
    ref = run_accuracy_reference(SINE, EPS, 7, BATCH)
    r = run_accuracy_mpi(SINE, EPS, 7, BATCH, comm=MPI.COMM_SELF)
    assert r.p == 1 and r.method == "mpi"
    assert same_path(r, ref)


def run_mpi_worker(ranks, func, eps, seed, batch, partition):
    cmd = ["mpiexec", *MPIEXEC_ARGS, "-n", str(ranks), sys.executable,
           str(ROOT / "tests" / "mpi_accuracy_worker.py"), func, str(eps), str(seed),
           str(batch), partition]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@needs_mpiexec
@pytest.mark.parametrize("partition", ["block", "cyclic"])
@pytest.mark.parametrize("ranks", [2, 3])
def test_mpi_follows_reference_path(ranks, partition):
    ref = run_accuracy_reference(SINE, EPS, 7, BATCH)
    out = run_mpi_worker(ranks, "sine", EPS, 7, BATCH, partition)
    assert out["p"] == ranks and out["reached"]
    assert (out["n"], out["chunks"], out["estimate"], out["se"]) == (
        ref.n, ref.chunks, ref.estimate, ref.se)


# GPU

def test_gpu_chunk_seed_is_injective_and_validated():
    seeds = {gpu_chunk_seed(s, c) for s in range(50) for c in range(200)}
    assert len(seeds) == 50 * 200
    assert gpu_chunk_seed(0, 0) == 0
    with pytest.raises(ValueError):
        gpu_chunk_seed(-1, 0)
    with pytest.raises(ValueError):
        gpu_chunk_seed(1, 1 << CHUNK_SEED_BITS)


@needs_gpu
@pytest.mark.parametrize("integrand", ALL, ids=lambda f: f.name)
def test_gpu_reaches_accuracy(integrand):
    r = run_accuracy_gpu(integrand, EPS, 3)
    assert r.reached and r.se <= EPS
    assert r.abs_err < 5 * r.se
    assert r.method == "gpu" and r.p == 1


@needs_gpu
def test_gpu_is_repeatable_and_seed_dependent():
    a = run_accuracy_gpu(SINE, EPS, 5)
    b = run_accuracy_gpu(SINE, EPS, 5)
    c = run_accuracy_gpu(SINE, EPS, 6)
    assert same_path(a, b)
    assert a.estimate != c.estimate


@needs_gpu
def test_gpu_tighter_accuracy_than_cpu_budget():
    r = run_accuracy_gpu(SQUARE, 1e-5, 1)
    assert r.reached and r.se <= 1e-5
    assert r.n > 5e8


# Zapis CSV

def fake_result(seed=1, **kw):
    values = dict(method="cpu", func="square", eps=1e-3, seed=seed, batch_size=1000, p=2,
                  n=100_000, chunks=2, estimate=0.33, se=9e-4, ci_low=0.32, ci_high=0.34,
                  exact=1 / 3, abs_err=0.003, reached=True, t_total=0.5)
    values.update(kw)
    return AccuracyResult(**values)


def test_csv_header_once_and_rows_appended(tmp_path):
    path = tmp_path / "raw" / "accuracy.csv"
    write_accuracy_rows(path, [(i, fake_result(i)) for i in range(5)])
    write_accuracy_rows(path, [(i, fake_result(i, method="gpu")) for i in range(5)], scope="local")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == ACCURACY_COLUMNS
    assert sum(1 for line in lines if line.startswith("method,")) == 1
    assert len(lines) == 11


def test_csv_roundtrip_is_exact(tmp_path):
    path = tmp_path / "a.csv"
    r = fake_result(estimate=0.3333333333333337, se=1.2345678901234567e-4)
    write_accuracy_rows(path, [(3, r)])
    with path.open(newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert float(row["estimate"]) == r.estimate
    assert float(row["se"]) == r.se
    assert row["repeat"] == "3" and row["scope"] == "local" and row["reached"] == "True"


def test_result_properties():
    r = fake_result(n=1_000_000, t_total=0.5, ci_low=0.3, ci_high=0.4)
    assert r.samples_per_second == pytest.approx(2e6)
    assert r.contains_exact
    assert not fake_result(ci_low=0.4, ci_high=0.5).contains_exact