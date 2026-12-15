## monte-carlo-parallel-benchmark
Równoległe całkowanie metodą Monte Carlo z kontrolą dokładności. 
Projekt z przedmiotu Programowanie równoległe i rozproszone. Porównanie czasu do zadanej dokładności, skalowania i kosztu generatorów liczb losowych.

# Wykorzystane paczki (pip)
NumPy, SciPy, Pandas, MatPlotLib, Pytest, mpi4Py, Numba

Sprawdzenie środowiska: python scripts/check_env.py

## Pomiary

Cała seria pomiarowa (referencja, CPU, MPI, GPU) wraz z kontrolą wyników:

```bash
bash scripts/run_all_benchmarks.sh               # seria końcowa
QUICK=1 bash scripts/run_all_benchmarks.sh       # krótka próba
CLEAN=1 bash scripts/run_all_benchmarks.sh       # usuwa stare wyniki przed startem
```

Surowe wyniki trafiają do `data/raw/` (CSV, `environment.txt` z opisem sprzętu, commitem
i wersjami bibliotek oraz `run_log.txt`). Sama kontrola wyników:

```bash
python src/results_check.py --dir data/raw
```

Tabele i wykresy z surowych wyników (do `results/tables` i `results/figures`):

```bash
python scripts/make_plots.py
```

Pomiary MPI na jednym komputerze mają `scope=local` i nie świadczą o skalowalności klastra.

# Moduły 
- `src/stats.py` : statystyki częściowe `Stats(n, mean, m2)`, scalanie wzorem Chana,estymata całki, błąd standardowy i przedział ufności 95%. Wspólna matematyka dla wszystkich wersji (referencja, CPU, MPI, GPU).

- `src/functions.py` : funkcje podcałkowe (`x^2` na [0, 1] oraz `sin(x)` na [0, pi]) z granicami i dokładnymi wartościami całek, rejestr `INTEGRANDS` do wyboru funkcji po nazwie.

- `src/rng.py`: generatory liczb losowych (Philox). Strumień każdej partii próbek zależy wyłącznie od pary (seed, indeks partii), więc wynik nie zależy od liczby wątków lub procesów. Zawiera też wspólny podział próbek na partie.

- `src/mc_ref.py`: sekwencyjna referencja całkowania Monte Carlo. Próbki są przetwarzane partiami, a wynik zawiera estymatę, błąd względem wartości dokładnej, przedział ufności 95% i osobne czasy generatora, funkcji podcałkowej i agregacji. Wzorzec poprawności dla pozostałych wersji.

- `src/benchmark.py`: szkielet pomiarowy. Rozgrzewka, co najmniej 5 powtórzeń dla każdego ziarna, zapis surowych pomiarów (jeden wiersz na pomiar) do CSV oraz podsumowanie (mediana, min, max, IQR). Wspólny format wyników dla wszystkich wersji programu.

- `src/mc_cpu.py`: wersja wielordzeniowa (pula procesów). Partie próbek są rozdzielane między procesy i liczone tą samą funkcją co w referencji, a wyniki scalane w kolejności indeksów, więc wynik jest identyczny z referencją i nie zależy od liczby procesów.

- `src/mc_mpi.py`: wersja MPI. Partie próbek są rozdzielane między procesy (podział ciągły lub cykliczny), każdy proces liczy swoje partie tą samą funkcją co referencja, a rank 0 zbiera statystyki partii i scala je w kolejności indeksów. Wynik jest identyczny z referencją i nie zależy od liczby procesów. Czasy obejmują osobno obliczenia lokalne i komunikację.

- `src/mpi_ops.py`: własna operacja MPI scalająca statystyki częściowe (n, mean, m2) wzorem Chana; niekomutatywna, więc wynik dla danej liczby procesów jest powtarzalny.

- `src/gpu_kernels.py`: jądra Numba CUDA. Każdy wątek GPU generuje próbki (generator xoroshiro128p z Numby), odwzorowuje je na przedział całkowania i liczy funkcję podcałkową; pętla grid-stride pozwala przetwarzać dowolną liczbę próbek na ograniczonej siatce. Generator różni się od używanego na CPU, więc wynik GPU jest zgodny z referencją statystycznie, a nie bitowo, i zależy od ziarna oraz liczby wątków. Wymaga karty NVIDIA; testy GPU pomijają się same, gdy karty brakuje. Statystyki próbek są redukowane na karcie w trzech poziomach (bieżący algorytm Welforda w wątku, drzewiasta redukcja w bloku w pamięci współdzielonej, scalenie bloków drugim jądrem) wzorem Chana, więc na CPU wraca tylko (n, mean, m2), a zużycie pamięci nie zależy od liczby próbek.

- `src/mc_gpu.py`: wersja GPU z pomiarami. Wynik zawiera estymatę, błędy, przedział ufności, przepustowość oraz czasy składowe (alokacja, stany generatora, oba jądra, transfer, scalenie na CPU). Każda granica pomiaru jest poprzedzona synchronizacją karty. Czas rdzenia obejmuje stany generatora i jądra, czas pełny także alokację, transfer i scalenie na CPU.

- `src/gpu_costs.py`: ocena kosztu generatora i funkcji podcałkowej na GPU. Cztery warianty jądra redukcji (pełne, bez funkcji, bez generatora, sama pętla z redukcją) mierzone na przemian z synchronizacją karty; różnice czasów rozdzielają koszt generatora, funkcji i reszty oraz pokazują, czy koszty się sumują. Warianty bez generatora służą tylko do pomiaru czasu, nie do estymacji.

- `src/gpu_sweep.py`: wpływ liczby próbek i konfiguracji siatki GPU (wątki na blok, maksymalna liczba bloków) na czas i przepustowość. Konfiguracje są mierzone przeplatane, z synchronizacją karty; narzędzia analizy wskazują najlepszą konfigurację dla każdego rozmiaru i rozmiar, od którego przepustowość przestaje rosnąć. Wynik zależy od siatki, więc estymaty różnych konfiguracji są zgodne tylko statystycznie.

- `src/results_check.py`: kontrola surowych wyników w `data/raw/`. Sprawdza obecność plików, co najmniej pięć powtórzeń każdej konfiguracji bez zdublowanych serii, poprawność czasów oraz zgodność wersji CPU i MPI z referencją (bitową lub do zaokrągleń).

- `src/mc_accuracy.py`: czas do zadanej dokładności. Wspólna pętla porcjami zatrzymuje się, gdy błąd standardowy spadnie poniżej zadanej wartości; rozmiar kolejnej porcji wynika z wariancji dotychczasowych próbek. Wersje: referencja, wielordzeniowa, MPI i GPU. Referencja, CPU i MPI przechodzą identyczną drogę i zatrzymują się w tym samym punkcie, GPU używa innego generatora, więc liczba próbek w punkcie stopu jest tylko zbliżona.

- `src/analysis.py`, `src/plots.py`: analiza surowych wyników i wykresy. Mediany, kwartylei IQR, przyspieszenie S(p) i efektywność E(p) przy stałym problemie i tej samej metodzie, przyspieszenie względem referencji (czas pełny do czasu pełnego), mapy siatki GPU, rozbicie czasu i koszt generatora na GPU, porównanie przydziału i redukcji MPI oraz czas do zadanej dokładności.

# Testy i użycie
```bash
pytest -m "not slow" -v   # szybkie testy
pytest -v                 # komplet, w tym testy statystyczne (zbieżność, pokrycie przedziałów)
```

Wersja wielordzeniowa i jej pomiar (wyniki dopisywane do `data/raw/cpu.csv`):
```bash
python src/mc_cpu.py --func sine --n 1e7 --seed 42 --workers 4
python scripts/run_cpu_benchmark.py --func sine --sizes 1e7 --workers 1 2 4
```

Porównanie przydziału statycznego i dynamicznego (wyniki do `data/raw/scheduling.csv`):
```bash
python scripts/run_scheduling_benchmark.py --func sine --n 1e7 --workers 4 --batches 1e4 1e5 1e6
```

Wersja MPI i jej pomiar (wyniki dopisywane do `data/raw/mpi.csv`):

```bash
mpiexec -n 4 python src/mc_mpi.py --func sine --n 1e7 --seed 42
mpiexec -n 4 python scripts/run_mpi_benchmark.py --func sine --sizes 1e7
```

Testy wieloprocesowe wymagają `mpiexec`; dodatkowe argumenty można przekazać zmienną `PRIR_MPIEXEC_ARGS` (np. `--oversubscribe` dla OpenMPI).

Porównanie sposobów łączenia wyników w MPI (dokładność i czas komunikacji):

```bash
mpiexec -n 4 python scripts/compare_mpi_reductions.py --func sine --n 1e7 --batch 1e4
```

Testy zgodności porównują wersję wielordzeniową i MPI z referencją: wyniki są bitowo identyczne (CPU, MPI z `gather`) lub zgodne do zaokrągleń (MPI z `Reduce`) i nie zależą od liczby procesów. Testy MPI wymagają `mpiexec` i same się pomijają, gdy go brakuje.

Szybkie sprawdzenie jądra GPU:

```bash
python scripts/try_gpu_kernel.py --func sine --n 1e7 --seed 42
```

Sprawdzenie redukcji statystyk na GPU:

```bash
python scripts/try_gpu_reduction.py --func sine --n 1e7 --seed 42
```

Wersja GPU i jej pomiar (wyniki do `data/raw/gpu.csv` oraz rozbicie czasu do
`data/raw/gpu_breakdown.csv`):

```bash
python src/mc_gpu.py --func sine --n 1e8 --seed 42
python scripts/run_gpu_benchmark.py --func sine --sizes 1e6 1e7 1e8 --tpb 256
```

Koszt generatora i funkcji podcałkowej na GPU (wyniki do `data/raw/gpu_costs.csv`):

```bash
python scripts/run_gpu_cost_benchmark.py --funcs square sine --sizes 1e7 1e8 --tpb 256
```

Wpływ rozmiaru problemu i konfiguracji siatki na GPU (wyniki do `data/raw/gpu_sweep.csv`):

```bash
python scripts/run_gpu_sweep.py --func sine --sizes 1e5 1e6 1e7 1e8
```

Czas do zadanej dokładności (wyniki do `data/raw/accuracy.csv`):

```bash
python scripts/run_accuracy_benchmark.py --method reference --funcs sine --eps 1e-3 1e-4
python scripts/run_accuracy_benchmark.py --method gpu --funcs sine --eps 1e-4 1e-5
mpiexec -n 4 python scripts/run_accuracy_benchmark.py --method mpi --funcs sine --eps 1e-4
```

