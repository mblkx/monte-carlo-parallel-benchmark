#!/usr/bin/env bash
# Uruchamia wszystkie serie pomiarowe i sprawdza kompletność wyników.
#
# Użycie:
#   bash scripts/run_all_benchmarks.sh              # seria końcowa
#   QUICK=1 bash scripts/run_all_benchmarks.sh      # próba (małe rozmiary)
#   CLEAN=1 bash scripts/run_all_benchmarks.sh      # usuwa stare wyniki przed startem
#
# Skrypty pomiarowe dopisują do CSV, więc skrypt nie startuje, gdy w data/raw/
# są stare wyniki (po próbie trzeba je usunąć: CLEAN=1).

set -euo pipefail
cd "$(dirname "$0")/.."

# Parametry do dostosowania do sprzętu
P_LIST=(1 2 4 6 12)            # liczby procesów (6 = rdzenie fizyczne, 12 = hyperthreading)
P_PHYS=6                       # liczba rdzeni fizycznych
FUNCS=(square sine)
N_MAIN=100000000               # n dla porównania przydziału (1e8)
SIZES="1e5 1e6 1e7 1e8"
BATCH=10000                  # stały rozmiar partii w całym projekcie
SEEDS="12345 12346 12347 12348 12349"
REPEATS=5
MPIEXEC_ARGS="--oversubscribe"
EPS_LIST="1e-3 1e-4"
EPS_GPU="1e-3 1e-4 1e-5"

# Siatki GPU: pełny zakres do sweepu, jedna konfiguracja do serii końcowej
SWEEP_TPB="64 128 256 512"
SWEEP_MAX_BLOCKS="8 16 32 64 128 256 1024 2048"
GPU_TPB=64                     # ustaw na podstawie data/raw/gpu_sweep.csv
GPU_MAX_BLOCKS=256             # ustaw na podstawie data/raw/gpu_sweep.csv

if [[ "${QUICK:-0}" == "1" ]]; then
  P_LIST=(1 2)
  P_PHYS=2
  N_MAIN=10000000
  SIZES="1e5 1e6"
  SWEEP_TPB="64 256"
  SWEEP_MAX_BLOCKS="16 64"
  echo "Szybka wersja benchmarku"
fi

mkdir -p data/raw
shopt -s nullglob
old=(data/raw/*.csv)
if (( ${#old[@]} > 0 )); then
  if [[ "${CLEAN:-0}" == "1" ]]; then
    rm -f data/raw/*.csv data/raw/*.txt
    echo "Usunięto rekursywnie data/raw/*.csv && *.txt"
  else
    echo "Stare wyniki w data/raw/ (${#old[@]} plików CSV). Usuń je lub uruchom z CLEAN=1." >&2
    exit 1
  fi
fi
shopt -u nullglob

# Cały wynik terminala trafia też do logu
exec > >(tee data/raw/run_log.txt) 2>&1

START=$(date +%s)
section() { echo; echo "== $1 (upłynęło $(( $(date +%s) - START )) s) =="; }

# Metadane maszyny i commita zapisane razem z wynikami
{
  echo "date: $(date -Is)"
  echo "commit: $(git rev-parse HEAD)"
  echo "uncommitted_changes: $(git status --porcelain -- . ':(exclude)data' | wc -l)"
  echo "quick_mode: ${QUICK:-0}"
  echo "python: $(python --version 2>&1)"
  echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//')"
  echo "logical_cores: $(nproc)"
  echo "ram_kb: $(grep MemTotal /proc/meminfo | awk '{print $2}')"
  echo "kernel: $(uname -r)"
  echo "wsl: $(grep -qi microsoft /proc/version && echo yes || echo no)"
  echo "mpi_library: $(python -c 'from mpi4py import MPI; print(MPI.Get_library_version().splitlines()[0])' 2>/dev/null || echo unknown)"
  echo "mpiexec_args: ${MPIEXEC_ARGS}"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true)"
  echo "gpu_grid_main_series: tpb=${GPU_TPB}, max_blocks=${GPU_MAX_BLOCKS}"
  pip freeze | grep -i -E "^(numpy|numba|numba-cuda|mpi4py|scipy|pandas|matplotlib|pytest)==" || true
} > data/raw/environment.txt

section "GPU: siatka i rozmiar"
for f in "${FUNCS[@]}"; do
  python scripts/run_gpu_sweep.py --func "$f" --sizes $SIZES \
    --tpb $SWEEP_TPB --max-blocks $SWEEP_MAX_BLOCKS --repeats $REPEATS
done

section "GPU: czasy i rozbicie"
for f in "${FUNCS[@]}"; do
  python scripts/run_gpu_benchmark.py --func "$f" --sizes $SIZES \
    --tpb "$GPU_TPB" --max-blocks "$GPU_MAX_BLOCKS" \
    --seeds $SEEDS --repeats $REPEATS
done
python scripts/run_gpu_cost_benchmark.py --funcs "${FUNCS[@]}" --sizes 1e7 1e8 \
  --tpb "$GPU_TPB" --max-blocks "$GPU_MAX_BLOCKS" --repeats $REPEATS

section "CPU: przydział statyczny i dynamiczny"
for f in "${FUNCS[@]}"; do
  python scripts/run_scheduling_benchmark.py --func "$f" --n "$N_MAIN" \
    --workers "$P_PHYS" --batches 1e3 3e3 1e4 3e4 1e5 1e6 \
    --seeds 12345 --repeats $REPEATS
done

section "Referencja i CPU"
for f in "${FUNCS[@]}"; do
  python scripts/run_reference_benchmark.py --func "$f" --sizes $SIZES \
    --seeds $SEEDS --repeats $REPEATS --batch $BATCH
  python scripts/run_cpu_benchmark.py --func "$f" --sizes $SIZES \
    --workers "${P_LIST[@]}" --seeds $SEEDS --repeats $REPEATS --batch $BATCH
done

section "MPI"
for f in "${FUNCS[@]}"; do
  for p in "${P_LIST[@]}"; do
    for red in gather reduce; do
      mpiexec $MPIEXEC_ARGS -n "$p" python scripts/run_mpi_benchmark.py \
        --func "$f" --sizes $SIZES --seeds $SEEDS --repeats $REPEATS \
        --batch $BATCH --reduction "$red"
    done
  done
  for b in 1e3 1e4 1e5; do
    mpiexec $MPIEXEC_ARGS -n "$P_PHYS" python scripts/compare_mpi_reductions.py \
      --func "$f" --n 1e7 --batch "$b" | tee -a data/raw/mpi_reductions.txt
  done
done

section "Czas do zadanej dokładności"
for f in "${FUNCS[@]}"; do
  python scripts/run_accuracy_benchmark.py --method reference --funcs "$f" \
    --eps $EPS_LIST --seeds $SEEDS --batch $BATCH
  python scripts/run_accuracy_benchmark.py --method cpu --funcs "$f" \
    --eps $EPS_LIST --workers "${P_LIST[@]}" --seeds $SEEDS --batch $BATCH
  for p in "${P_LIST[@]}"; do
    mpiexec $MPIEXEC_ARGS -n "$p" python scripts/run_accuracy_benchmark.py \
      --method mpi --funcs "$f" --eps $EPS_LIST --seeds $SEEDS --batch $BATCH
  done
  python scripts/run_accuracy_benchmark.py --method gpu --funcs "$f" \
    --eps $EPS_GPU --seeds $SEEDS --tpb "$GPU_TPB" --max-blocks "$GPU_MAX_BLOCKS"
done

section "Poprawność statystyczna"
pytest -m slow -v -rs | tee data/raw/slow_tests.txt

section "Kontrola kompletności wyników"
python src/results_check.py --dir data/raw

section "Gotowe, wyniki w data/raw/"