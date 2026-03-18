"""Rezolvarea TSP cu hill climbing random restarts folosind simpleai."""

import random

from simpleai.search import SearchProblem
from simpleai.search.local import hill_climbing_random_restarts


class TSPHillClimbing(SearchProblem):
    """Modelare TSP pentru cautare locala in simpleai.

    Starea este un tuplu de orase, de exemplu (0, 3, 1, 2), care reprezinta
    ordinea de vizitare. Orasul 0 ramane fix pe pozitia initiala pentru a evita
    solutiile echivalente prin rotatie.
    """

    def __init__(self, n, matrice, seed=None):
        """Initializeaza problema TSP pentru hill climbing.

        Args:
            n: Numarul de orase.
            matrice: Matricea de distante NxN.
            seed: Seed optional pentru reproductibilitate.

        Raises:
            ValueError: Daca dimensiunea matricei nu corespunde lui n.
        """
        if len(matrice) != n or any(len(rand) != n for rand in matrice):
            raise ValueError("Matricea trebuie sa aiba dimensiunea NxN.")

        self.n = n
        self.matrice = matrice
        self._rng = random.Random(seed)
        super().__init__(initial_state=self._genereaza_stare_initiala())

    def _genereaza_stare_initiala(self):
        """Genereaza o stare initiala aleatoare cu orasul 0 fix la inceput.

        Returns:
            Un tuplu ce reprezinta un tur candidat.
        """
        orase = list(range(1, self.n))
        self._rng.shuffle(orase)
        return tuple([0] + orase)

    def generate_random_state(self):
        """Genereaza o stare aleatoare noua pentru random restarts.

        Returns:
            Un tuplu ce reprezinta un tur candidat, cu orasul 0 fix.
        """
        return self._genereaza_stare_initiala()

    def actions(self, state):
        """Genereaza toate mutarile locale 2-opt valide.

        Args:
            state: Starea curenta (tuplu de orase).

        Returns:
            Lista de perechi (i, j) ce indica segmentul ce va fi inversat.
        """
        mutari = []
        for i in range(1, self.n - 1):
            for j in range(i + 1, self.n):
                mutari.append((i, j))
        return mutari

    def result(self, state, action):
        """Aplica o mutare 2-opt asupra turului.

        Args:
            state: Starea curenta.
            action: Perechea (i, j) ce defineste segmentul inversat.

        Returns:
            O stare noua rezultata dupa inversarea segmentului [i, j].
        """
        i, j = action
        traseu = list(state)
        traseu[i : j + 1] = reversed(traseu[i : j + 1])
        return tuple(traseu)

    def value(self, state):
        """Evalueaza starea pentru maximizare in simpleai.

        Deoarece TSP este problema de minimizare, se returneaza costul total cu
        semn negativ, astfel incat maximizarea valorii echivaleaza cu minimizarea
        costului traseului.

        Args:
            state: Starea evaluata.

        Returns:
            Negativul costului total al turului.
        """
        return -self.cost_tur(state)

    def cost_tur(self, state):
        """Calculeaza costul total al unui tur.

        Args:
            state: Traseul reprezentat ca tuplu de orase.

        Returns:
            Costul total al turului, incluzand revenirea la orasul de start.
        """
        cost = 0
        for i in range(self.n - 1):
            cost += self.matrice[state[i]][state[i + 1]]
        cost += self.matrice[state[-1]][state[0]]
        return cost


def _ruleaza_hc(problem, reporniri, iteratii_limita):
    """Ruleaza hill_climbing_random_restarts cu fallback intre versiuni API.

    Args:
        problem: Instanta problemei TSP pentru simpleai.
        reporniri: Numarul de reporniri aleatorii.
        iteratii_limita: Limita optionala de iteratii.

    Returns:
        Nodul solutie returnat de simpleai.
    """
    try:
        return hill_climbing_random_restarts(
            problem,
            restarts_limit=reporniri,
            iterations_limit=iteratii_limita,
        )
    except TypeError:
        return hill_climbing_random_restarts(problem, restarts_limit=reporniri)


def rezolva_tsp_hc(n, matrice, reporniri=30, iteratii_limita=1000, seed=42):
    """Rezolva TSP aproximativ cu hill climbing random restarts.

    Args:
        n: Numarul de orase.
        matrice: Matricea de distante NxN.
        reporniri: Numarul de reporniri aleatorii.
        iteratii_limita: Limita optionala de iteratii pe rulare.
        seed: Seed pentru reproducerea starii initiale.

    Returns:
        Un tuplu (traseu, cost), in acelasi format ca backtracking:
        - traseu: lista de orase fara revenirea finala la start
        - cost: costul total al turului
    """
    problema = TSPHillClimbing(n, matrice, seed=seed)
    rezultat = _ruleaza_hc(problema, reporniri, iteratii_limita)
    traseu = list(rezultat.state)
    cost = problema.cost_tur(rezultat.state)
    return traseu, cost