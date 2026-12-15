"""Skrypt pomocniczy testów: czas do dokładności na procesach MPI, JSON z rank 0."""

import json
import sys
from pathlib import Path

from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from functions import get_integrand  # noqa: E402
from mc_accuracy import run_accuracy_mpi  # noqa: E402


def main() -> None:
    func, eps, seed, batch, partition = sys.argv[1:6]
    r = run_accuracy_mpi(get_integrand(func), float(eps), int(seed), int(batch),
                         partition=partition)
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(json.dumps({"p": r.p, "n": r.n, "chunks": r.chunks, "estimate": r.estimate,
                          "se": r.se, "reached": r.reached}))


if __name__ == "__main__":
    main()