"""Czas do zadanej dokładności: pętla porcjami z kryterium SE <= eps.

Wspólna pętla run_adaptive działa dla wszystkich wersji. Wersje różnią się
tylko funkcją, która liczy jedną porcję próbek i zwraca statystyki częściowe.

Kryterium zatrzymania: błąd standardowy estymaty (b - a) * sqrt(var / n) <= eps.
Rozmiar kolejnej porcji wynika z wariancji dotychczasowych próbek:
    N_potrzebne = (b - a)^2 * var / eps^2
Referencja, CPU i MPI scalają statystyki partii w tej samej kolejności, więc
przechodzą identyczną drogę i zatrzymują się w tym samym punkcie. GPU używa innego
generatora, więc liczba próbek w punkcie stopu jest tylko statystycznie zbliżona.

Przykład uruchomienia (referencja):
    python scripts/run_accuracy_benchmark.py --method reference --funcs sine --eps 1e-4
"""

import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable, List, Tuple

from functions import Integrand
from mc_ref import compute_batch
from rng import DEFAULT_BATCH_SIZE
from stats import Stats, abs_error, integral_from_stats
from mc_cpu import _batch_task, _check_registered, resolve_chunksize, warm_up_pool

# Parametry pętli
DEFAULT_PILOT = 200_000           # pierwsza porcja: szacuje wariancję
DEFAULT_MIN_CHUNK = 100_000       # najmniejsza kolejna porcja
DEFAULT_MAX_CHUNK = 100_000_000   # największa porcja
DEFAULT_SAFETY = 1.05             # zapas na niepewność oszacowania wariancji
DEFAULT_MAX_SAMPLES = 10_000_000_000

# Liczba bitów zarezerwowana na numer porcji w ziarnie GPU
CHUNK_SEED_BITS = 20


@dataclass(frozen=True)
class AccuracyResult:
    """Wynik jednego uruchomienia do zadanej dokładności."""

    method: str        # reference, cpu, mpi, mpi-cyclic, gpu
    func: str          # nazwa funkcji podcałkowej
    eps: float         # zadany błąd standardowy
    seed: int          # ziarno
    batch_size: int    # rozmiar partii (0 dla GPU)
    p: int             # liczba procesów (1 dla referencji i GPU)
    n: int             # liczba próbek w momencie zatrzymania
    chunks: int        # liczba porcji
    estimate: float    # estymata całki
    se: float          # błąd standardowy w momencie zatrzymania
    ci_low: float      # dolna granica przedziału ufności 95%
    ci_high: float     # górna granica przedziału ufności 95%
    exact: float       # wartość dokładna
    abs_err: float     # rzeczywisty błąd bezwzględny
    reached: bool      # czy osiągnięto SE <= eps przed limitem próbek
    t_total: float     # czas zegarowy pętli [s]
    

    @property
    def contains_exact(self) -> bool:
        """Czy przedział ufności zawiera wartość dokładną."""
        return self.ci_low <= self.exact <= self.ci_high

    @property
    def samples_per_second(self) -> float:
        """Przepustowość: próbki na sekundę czasu do dokładności."""
        return self.n / self.t_total if self.t_total > 0 else float("nan")


def _validate_accuracy(eps, pilot, min_chunk, max_chunk, safety, max_samples) -> None:
    """Walidacja parametrów pętli (bez dostępu do karty i MPI)."""
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError("eps must be finite and positive")
    if pilot < 2:
        raise ValueError("pilot must be at least 2")
    if min_chunk < 1:
        raise ValueError("min_chunk must be at least 1")
    if min_chunk > max_chunk:
        raise ValueError("min_chunk must not exceed max_chunk")
    if safety < 1.0:
        raise ValueError("safety must be at least 1")
    if max_samples < 2:
        raise ValueError("max_samples must be at least 2")


def next_chunk_size(
    stats: Stats,
    eps: float,
    width: float,
    pilot: int = DEFAULT_PILOT,
    min_chunk: int = DEFAULT_MIN_CHUNK,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    safety: float = DEFAULT_SAFETY,
) -> int:
    """Rozmiar kolejnej porcji: brakująca liczba próbek z zapasem, w granicach [min, max]."""
    if stats.n < 2:
        return pilot
    needed = width * width * stats.variance() / (eps * eps)
    remaining = math.ceil(needed * safety - stats.n)
    return max(min_chunk, min(max_chunk, remaining))


def allocate_batches(first_index: int, n_samples: int, batch_size: int):
    """Dzieli porcję na partie o kolejnych indeksach (ostatnia może być krótsza).

    Zwraca (lista par (indeks partii, rozmiar), indeks następnej partii).
    """
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    full, rest = divmod(n_samples, batch_size)
    batches = [(first_index + i, batch_size) for i in range(full)]
    if rest:
        batches.append((first_index + full, rest))
    return batches, first_index + len(batches)


def run_adaptive(
    integrand: Integrand,
    eps: float,
    compute_chunk: Callable[[int, int], List[Stats]],
    *,
    method: str,
    seed: int,
    batch_size: int = 0,
    p: int = 1,
    pilot: int = DEFAULT_PILOT,
    min_chunk: int = DEFAULT_MIN_CHUNK,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    safety: float = DEFAULT_SAFETY,
    max_samples: int = DEFAULT_MAX_SAMPLES,
) -> AccuracyResult:
    """Liczy porcjami, aż błąd standardowy spadnie poniżej eps.

    compute_chunk(numer porcji, liczba próbek) zwraca listę statystyk częściowych
    w kolejności scalania. Czas obejmuje całą pętlę (obliczenia i scalanie).
    """
    _validate_accuracy(eps, pilot, min_chunk, max_chunk, safety, max_samples)
    width = integrand.b - integrand.a

    total = Stats()
    chunks = 0
    reached = False
    size = pilot
    t_start = perf_counter()
    while True:
        size = min(size, max_samples - total.n)
        for part in compute_chunk(chunks, size):
            total = total.merge(part)
        chunks += 1
        if total.n >= 2 and width * math.sqrt(total.variance() / total.n) <= eps:
            reached = True
            break
        if total.n >= max_samples:
            break
        size = next_chunk_size(total, eps, width, pilot, min_chunk, max_chunk, safety)
    t_total = perf_counter() - t_start

    res = integral_from_stats(total, integrand.a, integrand.b)
    return AccuracyResult(
        method=method, func=integrand.name, eps=eps, seed=seed,
        batch_size=batch_size, p=p, n=total.n, chunks=chunks,
        estimate=res.estimate, se=res.se, ci_low=res.ci_low, ci_high=res.ci_high,
        exact=integrand.exact, abs_err=abs_error(res.estimate, integrand.exact),
        reached=reached, t_total=t_total,
    )


# Wersje

def run_accuracy_reference(
    integrand: Integrand, eps: float, seed: int,
    batch_size: int = DEFAULT_BATCH_SIZE, **kwargs,
) -> AccuracyResult:
    """Referencja sekwencyjna."""
    state = {"next": 0}

    def compute(chunk: int, n: int) -> List[Stats]:
        batches, state["next"] = allocate_batches(state["next"], n, batch_size)
        return [compute_batch(integrand, seed, k, size)[0] for k, size in batches]

    return run_adaptive(integrand, eps, compute, method="reference", seed=seed,
                        batch_size=batch_size, p=1, **kwargs)


def run_accuracy_cpu(
    integrand: Integrand, eps: float, seed: int,
    batch_size: int = DEFAULT_BATCH_SIZE, workers: int = 1,
    executor: ProcessPoolExecutor = None, schedule="static", **kwargs,
) -> AccuracyResult:
    """Wersja wielordzeniowa. Własna pula jest tworzona i rozgrzewana przed pomiarem."""
    _check_registered(integrand)
    own = executor is None
    pool = ProcessPoolExecutor(max_workers=workers) if own else executor
    try:
        if own:
            warm_up_pool(pool, workers)
        state = {"next": 0}

        def compute(chunk: int, n: int) -> List[Stats]:
            batches, state["next"] = allocate_batches(state["next"], n, batch_size)
            chunksize = resolve_chunksize(schedule, len(batches), workers)
            results = pool.map(_batch_task, repeat(integrand.name), repeat(seed),
                               [k for k, _ in batches], [s for _, s in batches],
                               chunksize=chunksize)
            return [r[0] for r in results]

        return run_adaptive(integrand, eps, compute, method="cpu", seed=seed,
                            batch_size=batch_size, p=workers, **kwargs)
    finally:
        if own:
            pool.shutdown()


def run_accuracy_mpi(
    integrand: Integrand, eps: float, seed: int,
    batch_size: int = DEFAULT_BATCH_SIZE, comm=None, partition: str = "block", **kwargs,
) -> AccuracyResult:
    """Wersja MPI. Wszystkie procesy wykonują tę samą pętlę i zwracają ten sam wynik.

    Każdy proces liczy swoje partie porcji, a allgather daje wszystkim statystyki
    wszystkich partii. Dzięki temu decyzja o zatrzymaniu jest identyczna na każdym
    procesie bez dodatkowej komunikacji.
    """
    from mpi4py import MPI

    from mc_mpi import assign_batches

    comm = comm if comm is not None else MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    state = {"next": 0}

    def compute(chunk: int, n: int) -> List[Stats]:
        batches, state["next"] = allocate_batches(state["next"], n, batch_size)
        mine = assign_batches(len(batches), size, rank, partition)
        local = [(i, compute_batch(integrand, seed, batches[i][0], batches[i][1])[0])
                 for i in mine]
        gathered = comm.allgather(local)
        items = sorted((it for part in gathered for it in part), key=lambda kv: kv[0])
        return [s for _, s in items]

    method = "mpi" if partition == "block" else f"mpi-{partition}"
    comm.Barrier()
    return run_adaptive(integrand, eps, compute, method=method, seed=seed,
                        batch_size=batch_size, p=size, **kwargs)


def gpu_chunk_seed(seed: int, chunk: int) -> int:
    """Ziarno porcji GPU: różne (ziarno, porcja) dają różne ziarna, więc niezależne strumienie."""
    if seed < 0 or chunk < 0:
        raise ValueError("seed and chunk must be non-negative")
    if chunk >= (1 << CHUNK_SEED_BITS):
        raise ValueError("too many chunks for the seed encoding")
    return (seed << CHUNK_SEED_BITS) + chunk


def run_accuracy_gpu(
    integrand: Integrand, eps: float, seed: int,
    threads_per_block: int = 64, max_blocks: int = 256, **kwargs,
) -> AccuracyResult:
    """Wersja GPU: jedno wywołanie redukcji na porcję. Kompilację jąder trzeba wykonać wcześniej."""
    from gpu_kernels import gpu_stats

    def compute(chunk: int, n: int) -> List[Stats]:
        return [gpu_stats(integrand, n, gpu_chunk_seed(seed, chunk),
                          threads_per_block, max_blocks)]

    return run_adaptive(integrand, eps, compute, method="gpu", seed=seed,
                        batch_size=0, p=1, **kwargs)


# Zapis wyników

ACCURACY_COLUMNS: List[str] = [
    "method", "func", "eps", "seed", "batch_size", "p", "scope", "repeat",
    "n", "chunks", "estimate", "se", "abs_err", "contains_exact", "reached", "t_total",
]


def write_accuracy_rows(
    path: Path, rows: Iterable[Tuple[int, AccuracyResult]], scope: str = "local",
) -> None:
    """Dopisuje wyniki do CSV; rows to pary (numer powtórzenia, wynik). Nagłówek raz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ACCURACY_COLUMNS)
        if write_header:
            writer.writeheader()
        for repeat_index, r in rows:
            writer.writerow({
                "method": r.method, "func": r.func, "eps": r.eps, "seed": r.seed,
                "batch_size": r.batch_size, "p": r.p, "scope": scope,
                "repeat": repeat_index, "n": r.n, "chunks": r.chunks,
                "estimate": r.estimate, "se": r.se, "abs_err": r.abs_err,
                "contains_exact": r.contains_exact, "reached": r.reached,
                "t_total": r.t_total,
            })