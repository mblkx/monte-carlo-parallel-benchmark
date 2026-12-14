"""Kontrola kompletności i spójności surowych wyników z data/raw/.

Sprawdza, że:
- istnieją wszystkie oczekiwane pliki,
- każda konfiguracja ma co najmniej MIN_REPEATS powtórzeń i nie ma powtórzeń zdublowanych
  (zdublowane powtórzenia oznaczają, że seria została dopisana dwa razy),
- czasy są skończone i dodatnie,
- wersje CPU i MPI zgadzają się z referencją: bitowo (CPU, MPI z gather) lub do
  zaokrągleń (MPI z reduce). GPU nie jest porównywane bitowo (inny generator).

Przykład uruchomienia:
    python src/results_check.py --dir data/raw
"""

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from benchmark import MIN_REPEATS

Rows = List[Dict[str, str]]

# Pola identyfikujące konfigurację we wspólnym formacie (benchmark.py)
COMMON_KEY = ("method", "func", "n", "batch_size", "p", "scope", "seed")
COMMON_POSITIVE = ("t_core", "t_total")

# Plik -> (pola identyfikujące konfigurację, pola czasu, które muszą być skończone i dodatnie)
EXPECTED_FILES: Dict[str, Tuple[Sequence[str], Sequence[str]]] = {
    "reference.csv": (COMMON_KEY, COMMON_POSITIVE),
    "cpu.csv": (COMMON_KEY, COMMON_POSITIVE),
    "scheduling.csv": (COMMON_KEY, COMMON_POSITIVE),
    "mpi.csv": (COMMON_KEY, COMMON_POSITIVE),
    "gpu.csv": (COMMON_KEY, COMMON_POSITIVE),
    "gpu_breakdown.csv": (
        ("func", "n", "seed", "threads_per_block", "blocks", "final"),
        ("t_core", "t_total"),
    ),
    "gpu_costs.csv": (
        ("func", "n", "seed", "threads_per_block", "blocks"),
        ("t_full", "t_no_func", "t_no_rng", "t_baseline"),
    ),
    "gpu_sweep.csv": (
        ("func", "n", "seed", "threads_per_block", "max_blocks"),
        ("t_core", "t_total"),
    ),
     "accuracy.csv": (
        ("method", "func", "eps", "p", "scope"),
        ("t_total",),
    ),
}
ENVIRONMENT_FILE = "environment.txt"

# Pliki, których estymaty porównujemy z referencją
AGREEMENT_FILES = ("cpu.csv", "scheduling.csv", "mpi.csv")

# Dopuszczalna różnica względna estymaty MPI z reduce względem referencji
REDUCE_REL_TOL = 1e-12


def load_rows(path: Path) -> Rows:
    """Wczytuje wiersze CSV (wartości jako tekst)."""
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def check_min_repeats(
    rows: Rows, key_fields: Sequence[str], min_repeats: int = MIN_REPEATS, name: str = "",
) -> List[str]:
    """Każda konfiguracja musi mieć co najmniej min_repeats różnych powtórzeń, bez dubli."""
    groups: Dict[Tuple[str, ...], List[str]] = {}
    for r in rows:
        groups.setdefault(tuple(r[f] for f in key_fields), []).append(r["repeat"])
    problems: List[str] = []
    for key, reps in sorted(groups.items()):
        config = dict(zip(key_fields, key))
        if len(set(reps)) < min_repeats:
            problems.append(f"{name}: {config} has {len(set(reps))} repeats, need {min_repeats}")
        if len(reps) != len(set(reps)):
            problems.append(f"{name}: {config} has duplicated repeats (results appended twice?)")
    return problems


def check_positive_finite(rows: Rows, fields: Sequence[str], name: str = "") -> List[str]:
    """Wskazuje wartości brakujące, nieliczbowe, nieskończone lub niedodatnie."""
    problems: List[str] = []
    for line, r in enumerate(rows, start=2):  # wiersz 1 to nagłówek
        for f in fields:
            try:
                value = float(r[f])
            except (KeyError, ValueError, TypeError):
                problems.append(f"{name}:{line}: field '{f}' is missing or not a number")
                continue
            if not math.isfinite(value) or value <= 0:
                problems.append(f"{name}:{line}: field '{f}' = {r[f]} is not finite and positive")
    return problems


def agreement_mode(method: str) -> Optional[str]:
    """Rodzaj zgodności z referencją: exact, close albo None (bez porównania, np. GPU)."""
    if method.startswith("cpu"):
        return "exact"
    if method.startswith("mpi"):
        return "close" if method.endswith("-reduce") else "exact"
    return None


def check_agreement(reference_rows: Rows, other_rows: Rows, name: str = "") -> List[str]:
    """Porównuje estymaty z referencją dla tych samych (funkcja, n, ziarno, rozmiar partii)."""
    reference: Dict[Tuple[str, ...], set] = {}
    for r in reference_rows:
        key = (r["func"], r["n"], r["seed"], r["batch_size"])
        reference.setdefault(key, set()).add(float(r["estimate"]))

    problems: List[str] = []
    for key, values in sorted(reference.items()):
        if len(values) > 1:
            problems.append(f"reference: estimates for {key} differ between repeats")

    seen = set()
    for r in other_rows:
        mode = agreement_mode(r["method"])
        key = (r["func"], r["n"], r["seed"], r["batch_size"])
        if mode is None or key not in reference or len(reference[key]) != 1:
            continue
        expected = next(iter(reference[key]))
        got = float(r["estimate"])
        ok = got == expected if mode == "exact" else math.isclose(
            got, expected, rel_tol=REDUCE_REL_TOL)
        marker = (r["method"], r["p"], key)
        if not ok and marker not in seen:
            seen.add(marker)
            problems.append(
                f"{name}: {r['method']} p={r['p']} {key}: estimate {got!r} differs "
                f"from reference {expected!r} ({mode} agreement expected)")
    return problems

def check_accuracy(rows: Rows, name: str = "accuracy.csv") -> List[str]:
    """Kontrola czasu do dokładności: osiągnięte eps i ta sama droga referencji, CPU i MPI."""
    problems: List[str] = []
    for line, r in enumerate(rows, start=2):
        if r["reached"] != "True":
            problems.append(f"{name}:{line}: {r['method']} {r['func']} eps={r['eps']} "
                            f"seed={r['seed']} did not reach the accuracy")
    paths: Dict[Tuple[str, ...], set] = {}
    for r in rows:
        if r["method"] in ("reference", "cpu", "mpi", "mpi-cyclic"):
            key = (r["func"], r["eps"], r["seed"], r["batch_size"])
            paths.setdefault(key, set()).add((r["n"], r["chunks"], r["estimate"], r["se"]))
    for key, values in sorted(paths.items()):
        if len(values) > 1:
            problems.append(f"{name}: reference, cpu and mpi differ for {key}")
    return problems

def check_directory(directory: Path) -> List[str]:
    """Sprawdza komplet wyników w katalogu i zwraca listę problemów (pusta = wszystko dobrze)."""
    directory = Path(directory)
    problems: List[str] = []
    loaded: Dict[str, Rows] = {}

    for filename, (key_fields, positive) in EXPECTED_FILES.items():
        path = directory / filename
        if not path.exists():
            problems.append(f"{filename}: file is missing")
            continue
        rows = load_rows(path)
        if not rows:
            problems.append(f"{filename}: file has no rows")
            continue
        required = (*key_fields, *positive, "repeat")
        missing = [c for c in required if c not in rows[0]]
        if missing:
            problems.append(f"{filename}: missing columns {missing}")
            continue
        loaded[filename] = rows
        problems += check_min_repeats(rows, key_fields, name=filename)
        problems += check_positive_finite(rows, positive, name=filename)

    if "accuracy.csv" in loaded and "reached" in loaded["accuracy.csv"][0]:
        problems += check_accuracy(loaded["accuracy.csv"])
    
    if not (directory / ENVIRONMENT_FILE).exists():
        problems.append(f"{ENVIRONMENT_FILE}: file is missing")

    reference = loaded.get("reference.csv")
    if reference is not None and "estimate" in reference[0]:
        for filename in AGREEMENT_FILES:
            if filename in loaded and "estimate" in loaded[filename][0]:
                problems += check_agreement(reference, loaded[filename], name=filename)
    return problems


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check completeness of raw benchmark results.")
    parser.add_argument("--dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "data" / "raw")
    args = parser.parse_args(argv)

    problems = check_directory(args.dir)
    if problems:
        print(f"Found {len(problems)} problem(s):")
        for p in problems[:50]:
            print(f" - {p}")
        if len(problems) > 50:
            print(f" ... and {len(problems) - 50} more")
        return 1
    print("All checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())