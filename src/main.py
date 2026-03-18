"""Punct de intrare pentru rezolvarea TSP prin backtracking."""

import argparse
import time

from utils.backtracking import rezolva_tsp_backtracking
from utils.io_utils import citeste_matrice, salveaza_rezultat


def _formateaza_traseu(traseu):
    """Construieste afisarea traseului in formatul `0 -> 1 -> ... -> 0`."""
    if not traseu:
        return "N/A"
    return " -> ".join(map(str, traseu)) + f" -> {traseu[0]}"


def main():
    """Ruleaza aplicatia: citire date, rezolvare TSP si afisare rezultat.

    Args:
        None.

    Returns:
        None.

    Raises:
        ValueError: Daca fisierul de intrare este invalid.
        FileNotFoundError: Daca fisierul de intrare nu exista.
    """
    parser = argparse.ArgumentParser(
        description="Rezolvarea TSP prin backtracking recursiv."
    )
    parser.add_argument("fisier_intrare", help="Calea catre fisierul cu matricea TSP")
    parser.add_argument(
        "--output",
        dest="fisier_output",
        help="Fisier optional unde se salveaza rezultatul",
    )
    args = parser.parse_args()

    n, matrice = citeste_matrice(args.fisier_intrare)

    print(f"Numar de orase: {n}")
    print("Matricea de distante:")
    for rand in matrice:
        print("  " + "  ".join(f"{val:4d}" for val in rand))
    print()

    start = time.perf_counter()
    traseu_optim, cost_minim = rezolva_tsp_backtracking(n, matrice)
    durata = time.perf_counter() - start

    if traseu_optim:
        print(f"Traseu optim:   {_formateaza_traseu(traseu_optim)}")
        print(f"Cost minim:     {cost_minim}")
    else:
        print("Nu a fost gasit niciun traseu valid.")

    print(f"Timp de executie: {durata:.6f} secunde")

    if args.fisier_output:
        salveaza_rezultat(args.fisier_output, traseu_optim, cost_minim, durata)
        print(f"Rezultatul a fost salvat in: {args.fisier_output}")


if __name__ == "__main__":
    main()