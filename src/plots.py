"""Wykresy i tabele wyników: S(p), E(p), czas w funkcji n, GPU, przydział, MPI, dokładność.

Wykresy zapisywane są jako PNG w results/figures, a tabele jako CSV w results/tables.
Brakujące pliki wejściowe są pomijane z komunikatem (make_all zwraca listę pominiętych).
"""

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # bez okna: wykresy trafiają tylko do plików
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis as an  # noqa: E402

# Czytelne nazwy wersji na wykresach
METHOD_LABELS = {
    "reference": "Referencja (sekwencyjna)",
    "cpu": "CPU (multiprocessing)",
    "mpi": "MPI (gather)",
    "mpi-reduce": "MPI (Reduce)",
    "gpu": "GPU (CUDA)",
    "cpu-static": "CPU, przydział statyczny",
    "cpu-dynamic": "CPU, przydział dynamiczny",
}
MPI_NOTE = "MPI i CPU mierzone lokalnie na jednym komputerze (WSL2), nie jest to skalowalność klastra"
DPI = 150


def _label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _save(fig, path: Path, tight: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def plot_speedup_efficiency(table: pd.DataFrame, func: str, n: int, out: Path,
                            physical_cores: int = 6) -> Path:
    """S(p) i E(p) dla wersji CPU i MPI przy stałym problemie (funkcja, n)."""
    sub = table[(table["func"] == func) & (table["n"] == n)]
    if sub.empty:
        raise ValueError(f"No speedup rows for func={func}, n={n}")
    fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(11, 4.2))
    p_max = int(sub["p"].max())
    for method, grp in sub.groupby("method"):
        grp = grp.sort_values("p")
        ax_s.plot(grp["p"], grp["speedup"], marker="o", label=_label(method))
        ax_e.plot(grp["p"], grp["efficiency"], marker="o", label=_label(method))
    ps = np.arange(1, p_max + 1)
    ax_s.plot(ps, ps, "k--", linewidth=1, label="Idealne S(p) = p")
    ax_e.axhline(1.0, color="k", linestyle="--", linewidth=1, label="Idealne E(p) = 1")
    for ax in (ax_s, ax_e):
        if p_max > physical_cores:
            ax.axvline(physical_cores, color="gray", linestyle=":", linewidth=1)
            ax.text(physical_cores + 0.15, 0.98, "powyżej: wątki logiczne (HT)", fontsize=7,
                    color="gray", rotation=90, va="top", transform=ax.get_xaxis_transform())
        ax.set_xlabel("Liczba procesów p")
        ax.grid(alpha=0.3)
    ax_s.set_ylabel("Przyspieszenie S(p) = T(1) / T(p)")
    ax_e.set_ylabel("Efektywność E(p) = S(p) / p")
    ax_s.set_title(f"{func}, n = {n:.0e}")
    ax_e.set_title("Efektywność")
    ax_s.legend(fontsize=8)
    fig.text(0.5, 0.005, MPI_NOTE, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, out, tight=False)


def plot_time_vs_n(summary: pd.DataFrame, func: str, out: Path) -> Path:
    """Czas pełny (z rozrzutem IQR) i przepustowość w funkcji liczby próbek."""
    sub = summary[summary["func"] == func]
    if sub.empty:
        raise ValueError(f"No rows for func={func}")
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(11, 4.2))
    for (method, p), grp in sub.groupby(["method", "p"]):
        grp = grp.sort_values("n")
        label = _label(method) + ("" if method in ("reference", "gpu") else f", p = {p}")
        yerr = np.vstack([grp["median"] - grp["q25"], grp["q75"] - grp["median"]])
        ax_t.errorbar(grp["n"], grp["median"], yerr=yerr, marker="o", capsize=2, label=label)
        ax_s.plot(grp["n"], grp["samples_per_s"], marker="o", label=label)
    for ax in (ax_t, ax_s):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Liczba próbek n")
        ax.grid(alpha=0.3, which="both")
    ax_t.set_ylabel("Czas pełny [s] (mediana, IQR)")
    ax_s.set_ylabel("Przepustowość [próbki/s]")
    ax_t.set_title(f"{func}: czas w funkcji liczby próbek")
    ax_s.set_title("Przepustowość")
    ax_t.legend(fontsize=7)
    return _save(fig, out)


def plot_sweep_heatmap(matrix: pd.DataFrame, func: str, n: int, out: Path) -> Path:
    """Mapa cieplna czasu GPU względem (wątki na blok, maks. liczba bloków)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    values = matrix.to_numpy() * 1e3
    im = ax.imshow(values, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(matrix.columns)), [str(c) for c in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), [str(i) for i in matrix.index])
    ax.set_xlabel("Maks. liczba bloków")
    ax.set_ylabel("Wątki na blok")
    ax.set_title(f"GPU, {func}, n = {n:.0e}: czas pełny [ms]")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3g}", ha="center", va="center", fontsize=7,
                    color="white")
    fig.colorbar(im, ax=ax)
    return _save(fig, out)


def plot_gpu_throughput(best: pd.DataFrame, out: Path) -> Path:
    """Przepustowość GPU w najlepszej konfiguracji siatki w funkcji n."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for func, grp in best.groupby("func"):
        grp = grp.sort_values("n")
        ax.plot(grp["n"], grp["samples_per_s"], marker="o", label=func)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Liczba próbek n")
    ax.set_ylabel("Przepustowość [próbki/s]")
    ax.set_title("GPU: przepustowość w najlepszej konfiguracji siatki")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    return _save(fig, out)


def plot_gpu_breakdown(table: pd.DataFrame, out: Path) -> Path:
    """Udziały składowych czasu GPU (alokacja, stany generatora, jądra, transfer, scalanie)."""
    funcs = sorted(table["func"].unique())
    fig, axes = plt.subplots(1, len(funcs), figsize=(5.5 * len(funcs), 4.2), squeeze=False)
    parts = an.GPU_BREAKDOWN_PARTS
    names = ["alokacja", "stany generatora", "jądro 1", "jądro 2", "transfer", "scalanie CPU"]
    for ax, func in zip(axes[0], funcs):
        sub = table[table["func"] == func].sort_values("n")
        x = np.arange(len(sub))
        bottom = np.zeros(len(sub))
        for part, name in zip(parts, names):
            share = sub[f"share_{part[2:]}"].to_numpy()
            ax.bar(x, share, bottom=bottom, label=name)
            bottom += share
        ax.set_xticks(x, [f"{int(n):.0e}" for n in sub["n"]])
        ax.set_xlabel("Liczba próbek n")
        ax.set_ylabel("Udział w czasie pełnym")
        ax.set_title(f"GPU, {func}")
    axes[0][0].legend(fontsize=7, loc="lower left")
    return _save(fig, out)


def plot_gpu_costs(table: pd.DataFrame, out: Path) -> Path:
    """Rozkład czasu jądra GPU: reszta, funkcja i generator (ujemny koszt = w granicach szumu)."""
    labels = [f"{r.func}\nn={int(r.n):.0e}" for r in table.itertuples()]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    base = table["cost_base"].to_numpy() * 1e3
    func_cost = table["cost_func"].to_numpy() * 1e3
    rng = table["cost_rng"].to_numpy() * 1e3
    ax.bar(x, base, label="reszta (pętla, Welford, redukcja)")
    ax.bar(x, func_cost, bottom=base, label="funkcja podcałkowa")
    ax.bar(x, rng, bottom=base + func_cost, label="generator liczb losowych")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Czas jądra 1 [ms]")
    ax.set_title("GPU: koszt generatora i funkcji (różnice czterech wariantów jądra)")
    ax.legend(fontsize=7)
    return _save(fig, out)


def plot_scheduling(summary: pd.DataFrame, out: Path) -> Path:
    """Czas przydziału statycznego i dynamicznego w funkcji rozmiaru partii."""
    funcs = sorted(summary["func"].unique())
    fig, axes = plt.subplots(1, len(funcs), figsize=(5.5 * len(funcs), 4.2), squeeze=False)
    for ax, func in zip(axes[0], funcs):
        sub = summary[summary["func"] == func]
        for method, grp in sub.groupby("method"):
            grp = grp.sort_values("batch_size")
            yerr = np.vstack([grp["median"] - grp["q25"], grp["q75"] - grp["median"]])
            ax.errorbar(grp["batch_size"], grp["median"], yerr=yerr, marker="o", capsize=2,
                        label=_label(method))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Rozmiar partii")
        ax.set_ylabel("Czas pełny [s]")
        ax.set_title(f"{func}, p = {int(sub['p'].iloc[0])}, n = {int(sub['n'].iloc[0]):.0e}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    return _save(fig, out)


def plot_mpi_reductions(table: pd.DataFrame, out: Path) -> Path:
    """Czas komunikacji (gather i Reduce) w funkcji liczby partii."""
    funcs = sorted(table["func"].unique())
    fig, axes = plt.subplots(1, len(funcs), figsize=(5.5 * len(funcs), 4.2), squeeze=False)
    for ax, func in zip(axes[0], funcs):
        sub = table[table["func"] == func]
        for reduction, grp in sub.groupby("reduction"):
            grp = grp.sort_values("batches")
            ax.plot(grp["batches"], grp["t_gather"], marker="o", label=reduction)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Liczba partii")
        ax.set_ylabel("Czas komunikacji, mediana [s]")
        ax.set_title(f"MPI, {func}, p = {int(sub['p'].iloc[0])}")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    return _save(fig, out)


def plot_accuracy(table: pd.DataFrame, out: Path, cpu_p: int, mpi_p: int) -> Path:
    """Czas do zadanej dokładności dla referencji, CPU, MPI i GPU (oś logarytmiczna)."""
    wanted = [("reference", 1), ("cpu", cpu_p), ("mpi", mpi_p), ("gpu", 1)]
    funcs = sorted(table["func"].unique())
    fig, axes = plt.subplots(1, len(funcs), figsize=(5.5 * len(funcs), 4.2), squeeze=False)
    for ax, func in zip(axes[0], funcs):
        sub = table[table["func"] == func]
        epss = sorted(sub["eps"].unique(), reverse=True)
        width = 0.8 / len(wanted)
        for k, (method, p) in enumerate(wanted):
            heights = []
            for eps in epss:
                row = sub[(sub["method"] == method) & (sub["p"] == p) & (sub["eps"] == eps)]
                heights.append(float(row["median"].iloc[0]) if len(row) else np.nan)
            label = _label(method) + ("" if method in ("reference", "gpu") else f", p = {p}")
            ax.bar(np.arange(len(epss)) + k * width, heights, width, label=label)
        ax.set_xticks(np.arange(len(epss)) + 0.4 - width / 2, [f"{e:g}" for e in epss])
        ax.set_yscale("log")
        ax.set_xlabel("Zadany błąd standardowy ε")
        ax.set_ylabel("Czas do osiągnięcia ε [s] (mediana)")
        ax.set_title(f"{func}: czas do zadanej dokładności")
        ax.grid(alpha=0.3, axis="y", which="both")
        ax.legend(fontsize=7)
    return _save(fig, out)


def _read(raw: Path, name: str, skipped: List[str]) -> Optional[pd.DataFrame]:
    path = Path(raw) / name
    if not path.exists():
        skipped.append(name)
        return None
    return an.load_csv(path)


def make_all(raw_dir: Path, out_dir: Path, physical_cores: int = 6,
             main_n: Optional[int] = None) -> Tuple[List[Path], List[str]]:
    """Generuje wszystkie tabele i wykresy. Zwraca (utworzone pliki, pominięte pliki wejściowe)."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    figures, tables = out_dir / "figures", out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []
    skipped: List[str] = []

    def table(df: pd.DataFrame, name: str) -> None:
        path = tables / name
        df.to_csv(path, index=False)
        created.append(path)

    ref = _read(raw_dir, "reference.csv", skipped)
    cpu = _read(raw_dir, "cpu.csv", skipped)
    mpi = _read(raw_dir, "mpi.csv", skipped)
    gpu = _read(raw_dir, "gpu.csv", skipped)
    sweep = _read(raw_dir, "gpu_sweep.csv", skipped)
    breakdown = _read(raw_dir, "gpu_breakdown.csv", skipped)
    costs = _read(raw_dir, "gpu_costs.csv", skipped)
    sched = _read(raw_dir, "scheduling.csv", skipped)
    acc = _read(raw_dir, "accuracy.csv", skipped)
    red_path = raw_dir / "mpi_reductions.txt"

    if main_n is None:
        for source in (ref, cpu, mpi, gpu, sweep):
            if source is not None:
                main_n = int(source["n"].max())
                break

    # Skalowanie CPU i MPI
    if cpu is not None and mpi is not None:
        speed = an.speedup_table(pd.concat([cpu, mpi], ignore_index=True))
        table(speed, "speedup_efficiency.csv")
        for func in sorted(speed["func"].unique()):
            created.append(plot_speedup_efficiency(
                speed, func, main_n, figures / f"speedup_efficiency_{func}.png", physical_cores))

    # Czas w funkcji n i tabela zbiorcza
    if all(d is not None for d in (ref, cpu, mpi, gpu)):
        others = pd.concat([cpu, mpi, gpu], ignore_index=True)
        rel = pd.concat([an.relative_to_reference(ref, ref),
                         an.relative_to_reference(ref, others)], ignore_index=True)
        chosen = rel[(rel["method"].isin(["reference", "gpu"]))
                     | ((rel["method"].isin(["cpu", "mpi"])) & (rel["p"] == physical_cores))]
        table(rel, "vs_reference.csv")
        table(an.main_summary(ref, cpu, mpi, gpu, main_n), "summary_main.csv")
        for func in sorted(rel["func"].unique()):
            created.append(plot_time_vs_n(chosen, func, figures / f"time_vs_n_{func}.png"))

    # GPU
    if sweep is not None:
        best = an.best_sweep_config(sweep)
        table(best, "gpu_best_config.csv")
        created.append(plot_gpu_throughput(best, figures / "gpu_throughput.png"))
        for func in sorted(sweep["func"].unique()):
            created.append(plot_sweep_heatmap(
                an.sweep_matrix(sweep, func, main_n), func, main_n,
                figures / f"gpu_sweep_{func}.png"))
    if breakdown is not None:
        bd = an.gpu_breakdown_table(breakdown)
        table(bd, "gpu_breakdown.csv")
        created.append(plot_gpu_breakdown(bd, figures / "gpu_breakdown.png"))
    if costs is not None:
        cd = an.cost_decomposition(costs)
        table(cd, "gpu_cost_decomposition.csv")
        created.append(plot_gpu_costs(cd.sort_values(["func", "n"]), figures / "gpu_costs.png"))

    # Przydział i komunikacja
    if sched is not None:
        ss = an.scheduling_summary(sched)
        table(ss, "scheduling_summary.csv")
        created.append(plot_scheduling(ss, figures / "scheduling.png"))
    if red_path.exists():
        red = an.parse_mpi_reductions(red_path.read_text(encoding="utf-8"))
        if not red.empty:
            table(red, "mpi_reductions.csv")
            created.append(plot_mpi_reductions(red, figures / "mpi_reductions.png"))
    else:
        skipped.append("mpi_reductions.txt")

    # Czas do zadanej dokładności
    if acc is not None:
        at = an.accuracy_speedup(an.accuracy_summary(acc))
        table(at, "accuracy_summary.csv")
        cpu_p = int(at[at["method"] == "cpu"]["p"].max()) if (at["method"] == "cpu").any() else 1
        mpi_p = int(at[at["method"] == "mpi"]["p"].max()) if (at["method"] == "mpi").any() else 1
        created.append(plot_accuracy(at, figures / "accuracy.png", cpu_p, mpi_p))
    return created, skipped