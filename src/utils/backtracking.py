"""Algoritm backtracking pentru problema comis-voiajorului (TSP)."""

import sys


def rezolva_tsp_backtracking(n, matrice):
    """Rezolva TSP optim cu backtracking recursiv si branch-and-bound.

    Orasul de start este fixat la 0 pentru a elimina tururile echivalente prin
    rotatie, ceea ce reduce spatiul de cautare pentru TSP simetric.

    Args:
        n: Numarul de orase.
        matrice: Matricea de distante NxN.

    Returns:
        Un tuplu (traseu_optim, cost_minim), unde traseu_optim este lista de
        orase vizitate in ordine (fara repetarea orasului de start la final),
        iar cost_minim este costul total al turului optim.

    Raises:
        ValueError: Daca dimensiunea matricei nu corespunde lui n.
    """
    if len(matrice) != n or any(len(rand) != n for rand in matrice):
        raise ValueError("Matricea trebuie sa aiba dimensiunea NxN.")

    cost_minim = [sys.maxsize]
    traseu_optim = [[]]

    vizitat = [False] * n
    vizitat[0] = True

    def _backtracking(oras_curent, traseu_curent, cost_curent):
        """Exploreaza recursiv tururile candidate si aplica prunere B&B."""
        if len(traseu_curent) == n:
            cost_total = cost_curent + matrice[oras_curent][traseu_curent[0]]
            if cost_total < cost_minim[0]:
                cost_minim[0] = cost_total
                traseu_optim[0] = traseu_curent[:]
            return

        for urmator in range(1, n):
            if vizitat[urmator]:
                continue

            cost_nou = cost_curent + matrice[oras_curent][urmator]
            if cost_nou >= cost_minim[0]:
                continue

            vizitat[urmator] = True
            traseu_curent.append(urmator)
            _backtracking(urmator, traseu_curent, cost_nou)
            traseu_curent.pop()
            vizitat[urmator] = False

    _backtracking(0, [0], 0)
    return traseu_optim[0], cost_minim[0]