"""Punct de intrare pentru Sarcinile A, B si C din laboratorul TSP."""

import argparse
import sys
import time

from hill_climbing_tsp import rezolva_tsp_hc
from utils.backtracking import rezolva_tsp_backtracking
from utils.io_utils import citeste_matrice, salveaza_rezultat
from utils.performance import ruleaza_experiment


def _formateaza_traseu(traseu):
    """Construieste afisarea traseului in formatul `0 -> 1 -> ... -> 0`."""
    if not traseu:
        return "N/A"
    return " -> ".join(map(str, traseu)) + f" -> {traseu[0]}"


def _ruleaza_rezolvare(args):
    """Ruleaza rezolvarea TSP pe un fisier de intrare.

    Args:
        args: Namespace cu argumentele de linie de comanda.

    Returns:
        None.

    Raises:
        ValueError: Daca fisierul de intrare este invalid.
        FileNotFoundError: Daca fisierul de intrare nu exista.
    """
    n, matrice = citeste_matrice(args.fisier_intrare)

    print(f"Numar de orase: {n}")
    print("Matricea de distante:")
    for rand in matrice:
        print("  " + "  ".join(f"{val:4d}" for val in rand))
    print()

    start = time.perf_counter()
    if args.algoritm == "backtracking":
        traseu_optim, cost_minim = rezolva_tsp_backtracking(n, matrice)
    else:
        traseu_optim, cost_minim = rezolva_tsp_hc(
            n,
            matrice,
            reporniri=args.reporniri,
            iteratii_limita=args.iteratii,
            seed=args.seed,
        )
    durata = time.perf_counter() - start

    print(f"Algoritm folosit: {args.algoritm}")

    if traseu_optim:
        print(f"Traseu optim:   {_formateaza_traseu(traseu_optim)}")
        print(f"Cost minim:     {cost_minim}")
    else:
        print("Nu a fost gasit niciun traseu valid.")

    print(f"Timp de executie: {durata:.6f} secunde")

    if args.fisier_output:
        salveaza_rezultat(args.fisier_output, traseu_optim, cost_minim, durata)
        print(f"Rezultatul a fost salvat in: {args.fisier_output}")


def _ruleaza_experiment(args):
    """Ruleaza benchmark-ul comparativ si genereaza figura PNG.

    Args:
        args: Namespace cu argumentele de linie de comanda.

    Returns:
        None.
    """
    rezultat = ruleaza_experiment(
        cale_grafic=args.grafic,
        seed_baza=args.seed,
        prag_backtracking_sec=args.prag_bt,
        reporniri_hc=args.reporniri,
        iteratii_hc=args.iteratii,
    )

    print("Experiment finalizat.")
    print(f"Grafic salvat in: {rezultat['cale_grafic']}")
    print(
        "N maxim pentru backtracking sub prag "
        f"({rezultat['prag_backtracking_sec']}s): {rezultat['n_max_bt_sub_prag']}"
    )


def main():
    """Configureaza CLI-ul si ruleaza comanda selectata.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(
        description="Rezolvarea TSP: backtracking, hill climbing si benchmark."
    )
    subparsers = parser.add_subparsers(dest="comanda", required=True)

    parser_rezolva = subparsers.add_parser(
        "rezolva",
        help="Rezolva TSP pe un fisier de intrare",
    )
    parser_rezolva.add_argument(
        "fisier_intrare",
        help="Calea catre fisierul cu matricea TSP",
    )
    parser_rezolva.add_argument(
        "--algoritm",
        choices=["backtracking", "hc"],
        default="backtracking",
        help="Algoritmul folosit pentru rezolvare",
    )
    parser_rezolva.add_argument(
        "--reporniri",
        type=int,
        default=30,
        help="Numarul de reporniri pentru hill climbing",
    )
    parser_rezolva.add_argument(
        "--iteratii",
        type=int,
        default=1000,
        help="Limita de iteratii pentru hill climbing",
    )
    parser_rezolva.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed pentru reproductibilitate",
    )
    parser_rezolva.add_argument(
        "--output",
        dest="fisier_output",
        help="Fisier optional unde se salveaza rezultatul",
    )
    parser_rezolva.set_defaults(handler=_ruleaza_rezolvare)

    parser_experiment = subparsers.add_parser(
        "experiment",
        help="Ruleaza Sarcina C: comparatie performanta",
    )
    parser_experiment.add_argument(
        "--grafic",
        default="comparare_performanta.png",
        help="Calea PNG unde se salveaza graficul",
    )
    parser_experiment.add_argument(
        "--prag-bt",
        dest="prag_bt",
        type=float,
        default=30.0,
        help="Pragul acceptabil (secunde) pentru raportare backtracking",
    )
    parser_experiment.add_argument(
        "--reporniri",
        type=int,
        default=30,
        help="Numarul de reporniri pentru hill climbing",
    )
    parser_experiment.add_argument(
        "--iteratii",
        type=int,
        default=1000,
        help="Limita de iteratii pentru hill climbing",
    )
    parser_experiment.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed pentru reproductibilitate",
    )
    parser_experiment.set_defaults(handler=_ruleaza_experiment)

    argv = sys.argv[1:]
    if argv and argv[0] not in {"rezolva", "experiment", "-h", "--help"}:
        argv = ["rezolva"] + argv

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()