"""Analiza surowych wyników: agregacja, przyspieszenie, efektywność, tabele.

Funkcje są czyste (DataFrame na wejściu i wyjściu), więc testuje się je bez wykresów.
Wszystkie czasy to mediany z wielu pomiarów (ziarna i powtórzenia); rozrzut opisują
kwartyle i IQR. Przyspieszenie S(p) = T(1) / T(p) jest liczone osobno dla każdej metody,
przy stałym problemie (funkcja, n) i tej samej metodzie, a efektywność E(p) = S(p) / p.
"""

import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# Składowe czasu GPU w kolejności wykonania
GPU_BREAKDOWN_PARTS = ["t_alloc", "t_states", "t_stage1", "t_stage2", "t_transfer", "t_host_merge"]


def load_csv(path: Path) -> pd.DataFrame:
    """Wczytuje CSV; brak pliku zgłasza czytelny błąd."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing results file: {path}")
    return pd.read_csv(path)


def summarize(df: pd.DataFrame, keys: Sequence[str], value: str = "t_total") -> pd.DataFrame:
    """Mediana, kwartyle, min, max, IQR i liczba pomiarów dla każdej grupy kluczy."""
    if df.empty:
        raise ValueError("df must not be empty")
    grouped = df.groupby(list(keys))[value]
    out = grouped.agg(median="median", min="min", max="max", count="count")
    out["q25"] = grouped.quantile(0.25)
    out["q75"] = grouped.quantile(0.75)
    out["iqr"] = out["q75"] - out["q25"]
    return out.reset_index()


def speedup_table(df: pd.DataFrame, value: str = "t_total") -> pd.DataFrame:
    """S(p) = T(1) / T(p) i E(p) = S(p) / p, osobno dla każdej metody, funkcji i n.

    T(1) to mediana tej samej metody dla p = 1. Gdy brak p = 1, wynik to NaN.
    """
    s = summarize(df, ("method", "func", "n", "p"), value)
    base = (s[s["p"] == 1].set_index(["method", "func", "n"])["median"].rename("t1"))
    s = s.join(base, on=["method", "func", "n"])
    s["speedup"] = s["t1"] / s["median"]
    s["efficiency"] = s["speedup"] / s["p"]
    s["samples_per_s"] = s["n"] / s["median"]
    return s


def relative_to_reference(
    reference: pd.DataFrame, others: pd.DataFrame, value: str = "t_total",
) -> pd.DataFrame:
    """Przyspieszenie każdej wersji względem referencji sekwencyjnej (ta sama funkcja i n)."""
    ref = summarize(reference, ("func", "n"), value)[["func", "n", "median"]]
    ref = ref.rename(columns={"median": "t_reference"})
    s = summarize(others, ("method", "func", "n", "p"), value)
    s = s.merge(ref, on=["func", "n"], how="left")
    s["speedup_vs_reference"] = s["t_reference"] / s["median"]
    s["samples_per_s"] = s["n"] / s["median"]
    return s


def best_sweep_config(df: pd.DataFrame, value: str = "t_total") -> pd.DataFrame:
    """Najlepsza konfiguracja siatki GPU dla każdej pary (funkcja, n) wraz z przepustowością."""
    s = summarize(df, ("func", "n", "threads_per_block", "max_blocks"), value)
    idx = s.groupby(["func", "n"])["median"].idxmin()
    best = s.loc[idx].reset_index(drop=True)
    best["samples_per_s"] = best["n"] / best["median"]
    return best


def sweep_matrix(df: pd.DataFrame, func: str, n: int, value: str = "t_total") -> pd.DataFrame:
    """Macierz mediany czasu: wiersze to wątki na blok, kolumny to maks. liczba bloków."""
    sub = df[(df["func"] == func) & (df["n"] == n)]
    if sub.empty:
        raise ValueError(f"No sweep rows for func={func}, n={n}")
    s = summarize(sub, ("threads_per_block", "max_blocks"), value)
    return s.pivot(index="threads_per_block", columns="max_blocks", values="median")


def gpu_breakdown_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mediany składowych czasu GPU i ich udziały w czasie pełnym."""
    keys = ["func", "n", "threads_per_block", "blocks"]
    cols = GPU_BREAKDOWN_PARTS + ["t_total"]
    out = df.groupby(keys)[cols].median().reset_index()
    for c in GPU_BREAKDOWN_PARTS:
        out[f"share_{c[2:]}"] = out[c] / out["t_total"]
    return out


def cost_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Rozkład czasu jądra GPU na generator, funkcję i resztę (mediany czterech wariantów).

    cost_base = baseline            (pętla, odwzorowanie, Welford, redukcja)
    cost_func = no_rng - baseline   (funkcja bez generatora)
    cost_rng  = full - no_rng       (generator w obecności funkcji)
    Suma trzech składników równa się czasowi pełnego jądra. Interakcja to
    full - no_func - no_rng + baseline (0 oznacza, że koszty się sumują).
    """
    keys = ["func", "n", "threads_per_block", "blocks"]
    m = df.groupby(keys)[["t_full", "t_no_func", "t_no_rng", "t_baseline"]].median().reset_index()
    m["cost_base"] = m["t_baseline"]
    m["cost_func"] = m["t_no_rng"] - m["t_baseline"]
    m["cost_rng"] = m["t_full"] - m["t_no_rng"]
    m["interaction"] = m["t_full"] - m["t_no_func"] - m["t_no_rng"] + m["t_baseline"]
    return m


def scheduling_summary(df: pd.DataFrame, value: str = "t_total") -> pd.DataFrame:
    """Mediany czasu dla strategii przydziału (metoda) i rozmiaru partii."""
    return summarize(df, ("method", "func", "n", "p", "batch_size"), value)


# Wynik compare_mpi_reductions.py: jedna linia na (tryb, p, liczba partii)
_REDUCTION_LINE = re.compile(
    r"^\s*(?P<reduction>gather|reduce)\s+p=(?P<p>\d+)\s+batches=(?P<batches>\d+):\s+"
    r"estimate\s+(?P<estimate>\S+),\s+\|diff vs reference\|\s+(?P<diff>\S+),\s+"
    r"median t_gather\s+(?P<t_gather>\S+)\s+s,\s+median t_total\s+(?P<t_total>\S+)\s+s",
    re.MULTILINE,
)

# Wartości dokładne całek służą do rozpoznania funkcji, bo linia jej nie zawiera
_EXACT_VALUES = {"square": 1.0 / 3.0, "sine": 2.0}


def parse_mpi_reductions(text: str) -> pd.DataFrame:
    """Parsuje wydruk compare_mpi_reductions.py. Funkcję rozpoznaje po wartości estymaty."""
    rows = []
    for m in _REDUCTION_LINE.finditer(text):
        estimate = float(m["estimate"])
        func = min(_EXACT_VALUES, key=lambda f: abs(estimate - _EXACT_VALUES[f]))
        rows.append(dict(
            func=func, reduction=m["reduction"], p=int(m["p"]), batches=int(m["batches"]),
            estimate=estimate, diff=float(m["diff"]), t_gather=float(m["t_gather"]),
            t_total=float(m["t_total"])))
    return pd.DataFrame(rows, columns=[
        "func", "reduction", "p", "batches", "estimate", "diff", "t_gather", "t_total"])


def accuracy_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Czas do zadanej dokładności: mediana czasu i liczby próbek, przepustowość, udział osiągnięć."""
    keys = ["method", "func", "eps", "p"]
    s = summarize(df, keys, "t_total")
    extra = df.groupby(keys).agg(
        n_median=("n", "median"), chunks_median=("chunks", "median"),
        abs_err_median=("abs_err", "median"),
        reached_share=("reached", lambda x: float(np.mean(x.astype(str) == "True"))),
    ).reset_index()
    s = s.merge(extra, on=keys)
    s["samples_per_s"] = s["n_median"] / s["median"]
    return s


def accuracy_speedup(table: pd.DataFrame) -> pd.DataFrame:
    """Przyspieszenie czasu do dokładności względem referencji (ta sama funkcja i eps)."""
    ref = table[table["method"] == "reference"][["func", "eps", "median"]]
    ref = ref.rename(columns={"median": "t_reference"})
    out = table.merge(ref, on=["func", "eps"], how="left")
    out["speedup_vs_reference"] = out["t_reference"] / out["median"]
    return out


def main_summary(
    reference: pd.DataFrame, cpu: pd.DataFrame, mpi: pd.DataFrame, gpu: pd.DataFrame, n: int,
) -> pd.DataFrame:
    """Tabela zbiorcza dla jednego n: czas, przepustowość i przyspieszenie względem referencji.

    Czas to czas pełny (t_total), więc porównanie zachowuje ten sam zakres mierzonych operacji.
    """
    others = pd.concat([cpu, mpi, gpu], ignore_index=True)
    rel = relative_to_reference(reference, others)
    ref = relative_to_reference(reference, reference)
    table = pd.concat([ref, rel], ignore_index=True)
    table = table[table["n"] == n].sort_values(["func", "method", "p"]).reset_index(drop=True)
    return table[["func", "method", "p", "n", "median", "q25", "q75", "samples_per_s",
                  "speedup_vs_reference"]]