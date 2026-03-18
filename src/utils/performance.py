"""Utilitare pentru experimentul de performanta TSP (Sarcina C)."""

import random
import time

import matplotlib.pyplot as plt
import seaborn as sns

from hill_climbing_tsp import rezolva_tsp_hc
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
		ValueError: Daca n este mai mic decat 2 sau intervalul este invalid.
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
	"""Ruleaza backtracking si intoarce traseu, cost si timp.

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


def masoara_timp_hc(n, matrice, reporniri=30, iteratii_limita=1000, seed=42):
	"""Ruleaza hill climbing random restarts si intoarce traseu, cost si timp.

	Args:
		n: Numarul de orase.
		matrice: Matricea de distante NxN.
		reporniri: Numarul de reporniri aleatorii.
		iteratii_limita: Limita optionala de iteratii.
		seed: Seed pentru reproductibilitate.

	Returns:
		Un tuplu (traseu, cost, durata_secunde).
	"""
	start = time.perf_counter()
	traseu, cost = rezolva_tsp_hc(
		n,
		matrice,
		reporniri=reporniri,
		iteratii_limita=iteratii_limita,
		seed=seed,
	)
	durata = time.perf_counter() - start
	return traseu, cost, durata


def ruleaza_experiment(
	cale_grafic="comparare_performanta.png",
	seed_baza=42,
	prag_backtracking_sec=30.0,
	reporniri_hc=30,
	iteratii_hc=1000,
):
	"""Ruleaza experimentul comparativ BT vs HC si salveaza graficul rezultat.

	Protocolul respecta cerintele laboratorului:
	- BT pe N = [5, 7, 8, 10, 12]
	- HC pe N = [5, 7, 8, 10, 12, 15, 20, 30, 50]
	- distante intregi in [1, 100], matrice simetrica, seed fix
	- doua subploturi: liniar si semilogaritmic

	Args:
		cale_grafic: Calea fisierului PNG salvat.
		seed_baza: Seed folosit pentru reproductibilitate.
		prag_backtracking_sec: Prag pentru raportarea limitei practice BT.
		reporniri_hc: Numar de reporniri pentru HC.
		iteratii_hc: Limita de iteratii pentru HC.

	Returns:
		Dictionar cu datele experimentului (N-uri, timpi si limita BT).
	"""
	valori_n_bt = [5, 7, 8, 10, 12]
	valori_n_hc = [5, 7, 8, 10, 12, 15, 20, 30, 50]

	timp_bt = []
	timp_hc = []

	for n in valori_n_bt:
		matrice = genereaza_instanta_tsp(n, seed=seed_baza + n)
		_, _, durata = masoara_timp_backtracking(n, matrice)
		timp_bt.append(durata)

	for n in valori_n_hc:
		matrice = genereaza_instanta_tsp(n, seed=seed_baza + n)
		_, _, durata = masoara_timp_hc(
			n,
			matrice,
			reporniri=reporniri_hc,
			iteratii_limita=iteratii_hc,
			seed=seed_baza + n,
		)
		timp_hc.append(durata)

	n_bt_sub_prag = [
		n for n, durata in zip(valori_n_bt, timp_bt) if durata <= prag_backtracking_sec
	]
	n_max_bt_sub_prag = max(n_bt_sub_prag) if n_bt_sub_prag else None

	sns.set_theme(style="whitegrid")
	figura, (ax_liniar, ax_log) = plt.subplots(1, 2, figsize=(14, 5))

	ax_liniar.plot(valori_n_bt, timp_bt, marker="o", label="Backtracking")
	ax_liniar.plot(valori_n_hc, timp_hc, marker="s", label="Hill Climbing RR")
	ax_liniar.set_title("Comparatie timpi (scara liniara)")
	ax_liniar.set_xlabel("Numar de orase (N)")
	ax_liniar.set_ylabel("Timp (secunde)")
	ax_liniar.legend()

	ax_log.semilogy(valori_n_bt, timp_bt, marker="o", label="Backtracking")
	ax_log.semilogy(valori_n_hc, timp_hc, marker="s", label="Hill Climbing RR")
	ax_log.set_title("Comparatie timpi (scara logaritmica)")
	ax_log.set_xlabel("Numar de orase (N)")
	ax_log.set_ylabel("Timp (secunde, log)")
	ax_log.legend()

	figura.suptitle("TSP: Backtracking vs Hill Climbing Random Restarts")
	figura.tight_layout()
	figura.savefig(cale_grafic, dpi=160)
	plt.close(figura)

	return {
		"valori_n_bt": valori_n_bt,
		"valori_n_hc": valori_n_hc,
		"timp_bt": timp_bt,
		"timp_hc": timp_hc,
		"n_max_bt_sub_prag": n_max_bt_sub_prag,
		"prag_backtracking_sec": prag_backtracking_sec,
		"cale_grafic": cale_grafic,
	}
