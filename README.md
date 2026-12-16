# Monte Carlo z kontrolą dokładności (O06)

## Odtworzenie eksperymentu

Wymagania: Linux lub WSL2, Python 3.14, systemowy OpenMPI (`sudo apt install openmpi-bin libopenmpi-dev`), karta NVIDIA ze sterownikiem obsługującym CUDA (do pomiarów GPU).

```bash
git clone https://github.com/mblkx/monte-carlo-parallel-benchmark.git
cd monte-carlo-parallel-benchmark
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# krótka próba (sprawdza środowisko i skrypt, kilka minut)
CLEAN=1 QUICK=1 bash scripts/run_all_benchmarks.sh

# pełna seria pomiarowa (rzędu godziny na i7-10750H + GTX 1660 Ti)
CLEAN=1 bash scripts/run_all_benchmarks.sh
```

Skrypt uruchamia wszystkie pomiary (referencja, CPU, MPI, GPU, czas do zadanej dokładności), sprawdza kompletność wyników, a na końcu generuje tabele i wykresy.

- surowe wyniki: `data/raw/` (CSV, `environment.txt` z opisem sprzętu, commitem i wersjami bibliotek, `run_log.txt`),
- tabele i wykresy: `results/tables/` i `results/figures/`.

`CLEAN=1` usuwa stare wyniki (skrypty dopisują do plików CSV), a parametry serii (liczby procesów, rozmiar partii, konfiguracja GPU, ziarna) są na początku `scripts/run_all_benchmarks.sh`. Uruchamiaj na nieobciążonej maszynie, najlepiej w tle:

```bash
CLEAN=1 nohup bash scripts/run_all_benchmarks.sh > /dev/null 2>&1 &
tail -f data/raw/run_log.txt
```

Testy:

```bash
pytest -m "not slow" -v   # szybkie testy (jednostkowe, zgodność CPU i MPI z referencją)
pytest -m slow -v         # testy statystyczne (zbieżność, pokrycie przedziałów ufności)
```

Testy MPI wymagają `mpiexec`, testy GPU karty NVIDIA (bez niej same się pomijają).

## O projekcie

Projekt zaliczeniowy z przedmiotu **Programowanie równoległe i rozproszone (PRiR)**, Politechnika Krakowska, Wydział Informatyki i Matematyki. Temat O06: *Monte Carlo z kontrolą dokładności*, realizacja indywidualna.

**Cel:** porównanie czasu potrzebnego do obliczenia całki oznaczonej metodą Monte Carlo z zadaną dokładnością w czterech wersjach: sekwencyjnej (referencja), wieloprocesorowej na CPU, MPI i GPU (CUDA). Całość napisana w Pythonie (`multiprocessing`, `mpi4py`, Numba CUDA jako odpowiedniki OpenMP, MPI i CUDA).

Funkcje testowe o znanych całkach: `x²` na [0, 1] (całka 1/3) oraz `sin(x)` na [0, π] (całka 2).

## Jak to działa

- **Partie i powtarzalność.** Próbki dzielone są na partie (domyślnie 10⁴). Strumień liczb losowych (Philox) zależy tylko od pary (ziarno, indeks partii), więc wynik nie zależy od liczby procesów ani kolejności zadań.
- **Agregacja.** Każdy wykonawca zwraca statystyki częściowe `(n, średnia, M2)`, scalane wzorem Chana. Z nich liczony jest estymator, błąd standardowy i przedział ufności 95%.
- **Wersje.** Referencja (`mc_ref.py`), pula procesów ze strategią statyczną lub dynamiczną (`mc_cpu.py`), MPI z podziałem blokowym lub cyklicznym oraz redukcją `Gather` lub własną operacją `Reduce` (`mc_mpi.py`, `mpi_ops.py`), GPU z redukcją na trzech poziomach: wątek, blok, wynik na CPU (`gpu_kernels.py`, `mc_gpu.py`).
- **Zgodność.** CPU i MPI (`Gather`) dają wynik bitowo identyczny z referencją, MPI (`Reduce`) zgodny do zaokrągleń. GPU używa innego generatora (xoroshiro128p z Numby), więc jest zgodne statystycznie.
- **Czas do dokładności** (`mc_accuracy.py`). Próbki przetwarzane są porcjami, aż błąd standardowy spadnie poniżej zadanego progu ε.
- **Pomiary.** Rozgrzewka, co najmniej 5 niezależnych pomiarów każdej konfiguracji, ziarna 12345–12349, raportowana mediana i IQR.

Struktura: `src/` (implementacje i analiza), `scripts/` (pomiary i wykresy), `tests/`, `data/raw/` (surowe wyniki), `results/` (tabele i wykresy).

## Wnioski

Sprzęt: Intel Core i7-10750H (6 rdzeni fizycznych, 12 logicznych), NVIDIA GTX 1660 Ti, WSL2. Wyniki dla 10⁸ próbek (mediana czasu pełnego):

| Wersja | `x²` | `sin(x)` | Przyspieszenie względem referencji |
|---|---|---|---|
| Referencja | 1,254 s | 2,318 s | 1× |
| CPU, 12 procesów | 0,206 s | 0,384 s | około 6× |
| MPI (Gather), 12 procesów | 0,292 s | 0,408 s | 4,3× do 5,7× |
| GPU | 0,025 s | 0,046 s | około 50× |

- **GPU** jest najszybsze dla dużych problemów (około 8× szybsze od CPU z 12 procesami), ale dla 10⁵ próbek oraz dla `x²` przy dokładności 10⁻³ jest wolniejsze od referencji, bo dominuje stały narzut (inicjalizacja stanów generatora).
- **CPU i MPI** skalują się do około 6× przy 12 procesach, a efektywność maleje do 0,34 do 0,51. Pomiary MPI są lokalne (jeden komputer) i nie świadczą o skalowalności klastra.
- **Rozmiar partii** ma duży wpływ: partia 10⁴ z przydziałem statycznym jest od 3,7 do 7,3 raza szybsza niż dynamiczny i kilkukrotnie szybsza niż partia 10⁶. Przy partii 3·10⁴ czas gwałtownie rośnie (przyczyna niewyjaśniona).
- **Koszty w jądrze GPU:** funkcja `sin` podwaja czas jądra, a koszt generatora nie jest mierzalny. Karta ma słabą arytmetykę podwójnej precyzji.
- **Czas do dokładności:** dla `sin(x)` przy ε = 10⁻⁴ referencja potrzebuje 2,32 s, CPU (12 procesów) 0,38 s, a GPU 0,06 s. Dla ε = 10⁻⁵ GPU potrzebuje około 9,4·10⁹ próbek i 4,3 s.

Wyniki dotyczą jednej konfiguracji sprzętowej i nie są uniwersalnym porównaniem technologii.