import random
import math
from typing import List, Tuple, Callable
import numpy as np


def calculeaza_distanta_traseu(traseu: List[int], matrice: List[List[int]]) -> int:
    distanta = 0
    for i in range(len(traseu)):
        distanta += matrice[traseu[i]][traseu[(i + 1) % len(traseu)]]
    return distanta


def genereaza_vecin_swap(traseu: List[int]) -> List[int]:
    vecin = traseu.copy()
    i, j = random.sample(range(len(traseu)), 2)
    vecin[i], vecin[j] = vecin[j], vecin[i]
    return vecin


def nearest_neighbor(matrice: List[List[int]], start: int = 0) -> List[int]:
    n = len(matrice)
    vizitat = [False] * n
    traseu = [start]
    vizitat[start] = True
    
    for _ in range(n - 1):
        ultim = traseu[-1]
        cel_mai_apropiat = None
        distanta_minima = float('inf')
        
        for j in range(n):
            if not vizitat[j] and matrice[ultim][j] < distanta_minima:
                distanta_minima = matrice[ultim][j]
                cel_mai_apropiat = j
        
        if cel_mai_apropiat is not None:
            traseu.append(cel_mai_apropiat)
            vizitat[cel_mai_apropiat] = True
    
    return traseu


def genereaza_start_aleator(n: int, seed: int = None) -> List[int]:
    if seed is not None:
        random.seed(seed)
    traseu = list(range(n))
    random.shuffle(traseu)
    return traseu


class RacireGeometrica:
    def __init__(self, T0: float, alpha: float):
        self.T0 = T0
        self.alpha = alpha
        self.T = T0
        self.iteratii = 0
    
    def actualizeaza(self):
        self.T = self.T0 * (self.alpha ** self.iteratii)
        self.iteratii += 1
    
    def get_temperatura(self) -> float:
        return self.T


class RacireLineara:
    def __init__(self, T0: float, Tf: float, iteratii_max: int):
        self.T0 = T0
        self.Tf = Tf
        self.iteratii_max = iteratii_max
        self.delta = (T0 - Tf) / iteratii_max
        self.T = T0
        self.iteratii = 0
    
    def actualizeaza(self):
        self.T = max(self.Tf, self.T0 - self.delta * self.iteratii)
        self.iteratii += 1
    
    def get_temperatura(self) -> float:
        return self.T


class RacireLogaritmica:
    def __init__(self, c: float = 1.0):
        self.c = c
        self.iteratii = 0
    
    def actualizeaza(self):
        self.iteratii += 1
    
    def get_temperatura(self) -> float:
        return self.c / math.log(1 + self.iteratii)


def simulated_annealing(
    matrice: List[List[int]],
    T0: float = 1000.0,
    T_min: float = 1e-3,
    alpha: float = 0.95,
    iteratii_max: int = 10000,
    start_type: str = "aleator",
    cooling_schedule: str = "geometric",
    seed: int = None
) -> Tuple[List[int], int, List[float], List[int]]:
    
    if seed is not None:
        random.seed(seed)
    
    n = len(matrice)
    
    if start_type == "aleator":
        traseu_curent = genereaza_start_aleator(n, seed)
    elif start_type == "nearest_neighbor":
        traseu_curent = nearest_neighbor(matrice, start=0)
    else:
        raise ValueError(f"start_type necunoscut: {start_type}")
    
    if cooling_schedule == "geometric":
        racire = RacireGeometrica(T0, alpha)
    elif cooling_schedule == "linear":
        racire = RacireLineara(T0, T_min, iteratii_max)
    elif cooling_schedule == "logarithmic":
        racire = RacireLogaritmica(c=T0)
    else:
        raise ValueError(f"cooling_schedule necunoscut: {cooling_schedule}")
    
    cost_curent = calculeaza_distanta_traseu(traseu_curent, matrice)
    traseu_best = traseu_curent.copy()
    cost_best = cost_curent
    
    istoricul_costurilor = [cost_best]
    istoricul_temperaturilor = [racire.get_temperatura()]
    
    iteratie = 0
    acceptate = 0
    
    while iteratie < iteratii_max:
        if racire.get_temperatura() < T_min:
            break
        
        traseu_nou = genereaza_vecin_swap(traseu_curent)
        cost_nou = calculeaza_distanta_traseu(traseu_nou, matrice)
        
        delta_E = cost_nou - cost_curent
        
        if delta_E <= 0:
            traseu_curent = traseu_nou
            cost_curent = cost_nou
            acceptate += 1
        else:
            probabilitate = math.exp(-delta_E / racire.get_temperatura())
            if random.random() < probabilitate:
                traseu_curent = traseu_nou
                cost_curent = cost_nou
                acceptate += 1
        
        if cost_curent < cost_best:
            traseu_best = traseu_curent.copy()
            cost_best = cost_curent
        
        racire.actualizeaza()
        
        iteratie += 1
        
        if iteratie % 100 == 0:
            istoricul_costurilor.append(cost_best)
            istoricul_temperaturilor.append(racire.get_temperatura())
    
    return traseu_best, cost_best, istoricul_costurilor, istoricul_temperaturilor


def rezolva_tsp_sa_aleator(
    n: int,
    matrice: List[List[int]],
    T0: float = 1000.0,
    alpha: float = 0.95,
    iteratii_max: int = 10000,
    seed: int = None
) -> Tuple[List[int], int]:
    traseu, cost, _, _ = simulated_annealing(
        matrice,
        T0=T0,
        alpha=alpha,
        iteratii_max=iteratii_max,
        start_type="aleator",
        cooling_schedule="geometric",
        seed=seed
    )
    return traseu, cost


def rezolva_tsp_sa_nn(
    n: int,
    matrice: List[List[int]],
    T0: float = 1000.0,
    alpha: float = 0.95,
    iteratii_max: int = 10000,
    seed: int = None
) -> Tuple[List[int], int]:
    traseu, cost, _, _ = simulated_annealing(
        matrice,
        T0=T0,
        alpha=alpha,
        iteratii_max=iteratii_max,
        start_type="nearest_neighbor",
        cooling_schedule="geometric",
        seed=seed
    )
    return traseu, cost
