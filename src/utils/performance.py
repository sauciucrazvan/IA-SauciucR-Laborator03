"""Utilitare pentru evaluarea performantei algoritmului de backtracking."""

import random
import time

from utils.backtracking import rezolva_tsp_backtracking


def genereaza_instanta_tsp(n, min_dist=1, max_dist=100, seed=None):
	"""Genereaza o matrice TSP simetrica aleatoare de dimensiune NxN.

	Args:
		n: Numarul de orase.
		min_dist: Distanta minima pentru muchii (implicit 1).
		max_dist: Distanta maxima pentru muchii (implicit 100).
		seed: Seed optional pentru reproductibilitate.

	Returns:
		O matrice NxN simetrica, cu diagonala zero.

	Raises:
		ValueError: Daca n este mai mic decat 2 sau intervalul de distante este invalid.
	"""
	if n < 2:
		raise ValueError("n trebuie sa fie cel putin 2.")
	if min_dist <= 0 or max_dist < min_dist:
		raise ValueError("Intervalul de distante este invalid.")

	rng = random.Random(seed)
	matrice = [[0 for _ in range(n)] for _ in range(n)]

	for i in range(n):
		for j in range(i + 1, n):
			dist = rng.randint(min_dist, max_dist)
			matrice[i][j] = dist
			matrice[j][i] = dist

	return matrice


def masoara_timp_backtracking(n, matrice):
	"""Ruleaza backtracking si returneaza traseul, costul si timpul de executie.

	Args:
		n: Numarul de orase.
		matrice: Matricea de distante NxN.

	Returns:
		Un tuplu (traseu_optim, cost_minim, durata_secunde).
	"""
	start = time.perf_counter()
	traseu_optim, cost_minim = rezolva_tsp_backtracking(n, matrice)
	durata = time.perf_counter() - start
	return traseu_optim, cost_minim, durata
