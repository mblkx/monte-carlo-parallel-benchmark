"""Pomiar czasu do zadanej dokładności: jedna wersja na uruchomienie.

Każda konfiguracja (wersja, funkcja, eps, p) jest mierzona dla kilku ziaren;
numer powtórzenia w CSV to numer ziarna na liście. Rozrzut obejmuje losowość liczby
próbek potrzebnych do osiągnięcia eps. Przed pomiarem wykonywana jest rozgrzewka
(kompilacja jąder GPU, start puli procesów, pamięci podręczne).

Przykłady:
    python scripts/run_accuracy_benchmark.py --method reference --funcs sine --eps 1e-3 1e-4
    python scripts/run_accuracy_benchmark.py --method cpu --workers 1 2 4 6 --eps 1e-4
    mpiexec -n 4 python scripts/run_accuracy_benchmark.py --method mpi --eps 1e-4
    python scripts/run_accuracy_benchmark.py --method gpu --eps 1e-4 1e-5
"""

import argparse
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from benchmark import MIN_REPEATS  # noqa: E402
from functions import INTEGRANDS, get_integrand  # noqa: E402
from gpu_kernels import DEFAULT_MAX_BLOCKS, cuda_available  # noqa: E402
from mc_accuracy import (  # noqa: E402
    DEFAULT_MAX_SAMPLES, run_accuracy_cpu, run_accuracy_gpu, run_accuracy_mpi,
    run_accuracy_reference, write_accuracy_rows,
)
from mc_cpu import _parse_schedule, warm_up_pool # noqa: E402
from mc_gpu import warm_up_gpu  # noqa: E402
from rng import DEFAULT_BATCH_SIZE  # noqa: E402

METHODS = ("reference", "cpu", "mpi", "gpu")
# Tania rozgrzewka: duże eps, ale uruchamia całą ścieżkę (jądra, pula, komunikacja)
WARMUP_EPS = 1e-2


def measure(run, integrand, eps_list, seeds, out, scope, is_root, label):
    """Mierzy każde eps dla wszystkich ziaren; zapisuje i drukuje tylko proces główny."""
    for eps in eps_list:
        run(integrand, WARMUP_EPS, seeds[0])
        results = [run(integrand, eps, s) for s in seeds]
        if not is_root:
            continue
        write_accuracy_rows(out, list(enumerate(results)), scope)
        times = [r.t_total for r in results]
        ns = [r.n for r in results]
        reached = sum(r.reached for r in results)
        print(f"{label} {integrand.name} eps={eps:g}: median {statistics.median(times):.4f} s "
              f"(min {min(times):.4f}, max {max(times):.4f}), median n={int(statistics.median(ns))}, "
              f"chunks={results[0].chunks}, reached {reached}/{len(results)}")
        if reached != len(results):
            print("  WARNING: some runs hit the sample limit before reaching eps")


def main() -> int:
    parser = argparse.ArgumentParser(description="Time to accuracy benchmark.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--funcs", nargs="+", choices=sorted(INTEGRANDS),
                        default=sorted(INTEGRANDS))
    parser.add_argument("--eps", type=float, nargs="+", default=[1e-3, 1e-4])
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[12345, 12346, 12347, 12348, 12349])
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--schedule", default="static")
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--partition", choices=["block", "cyclic"], default="block")
    parser.add_argument("--tpb", type=int, default=64)
    parser.add_argument("--max-blocks", type=int, default=DEFAULT_MAX_BLOCKS)
    parser.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES)
    parser.add_argument("--scope", choices=["local", "cluster"], default="local")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "accuracy.csv")
    args = parser.parse_args()

    if len(set(args.seeds)) < MIN_REPEATS:
        parser.error(f"at least {MIN_REPEATS} distinct seeds are required")
    limits = dict(max_samples=args.max_samples)

    if args.method == "mpi":
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        is_root = comm.Get_rank() == 0
    else:
        comm, is_root = None, True
        from mpi4py import MPI
        if MPI.COMM_WORLD.Get_size() > 1:
            parser.error("only --method mpi may be started under mpiexec with more than one process")

    if args.method == "gpu" and not cuda_available():
        print("CUDA device is not available")
        return 1

    for name in args.funcs:
        integrand = get_integrand(name)
        if args.method == "reference":
            measure(lambda g, e, s: run_accuracy_reference(g, e, s, args.batch, **limits),
                    integrand, args.eps, args.seeds, args.out, args.scope, is_root, "reference")
        elif args.method == "cpu":
            for p in sorted(set(args.workers)):
                with ProcessPoolExecutor(max_workers=p) as pool:
                    warm_up_pool(pool, p)
                    measure(lambda g, e, s: run_accuracy_cpu(
                        g, e, s, args.batch, workers=p, executor=pool,
                        schedule=_parse_schedule(args.schedule), **limits),
                            integrand, args.eps, args.seeds, args.out, args.scope,
                            is_root, f"cpu p={p}")
        elif args.method == "mpi":
            measure(lambda g, e, s: run_accuracy_mpi(
                        g, e, s, args.batch, comm=comm, partition=args.partition, **limits),
                    integrand, args.eps, args.seeds, args.out, args.scope, is_root,
                    f"mpi p={comm.Get_size()}")
        else:
            warm_up_gpu(integrand, args.tpb, args.max_blocks)
            measure(lambda g, e, s: run_accuracy_gpu(
                        g, e, s, args.tpb, args.max_blocks, **limits),
                    integrand, args.eps, args.seeds, args.out, args.scope, is_root, "gpu")
    if is_root:
        print(f"Raw results appended to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())