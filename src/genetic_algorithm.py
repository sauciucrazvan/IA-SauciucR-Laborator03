import random
import numpy as np
from typing import List, Tuple, Callable
import pygad


def calculeaza_distanta_traseu(traseu: List[int], matrice: List[List[int]]) -> int:
    distanta = 0
    for i in range(len(traseu)):
        distanta += matrice[traseu[i]][traseu[(i + 1) % len(traseu)]]
    return distanta


class TSPGeneticAlgorithm:
    def __init__(self, matrice: List[List[int]], seed: int = None):
        self.matrice = np.array(matrice)
        self.n = len(matrice)
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def fitness_function(self, ga_instance, solution, solution_idx):
        traseu = solution.astype(int).tolist()
        distanta = calculeaza_distanta_traseu(traseu, self.matrice.tolist())
        return -distanta
    
    def on_start(self, ga_instance):
        pass
    
    def on_parents_selection(self, ga_instance, parents_indices):
        pass
    
    def on_generation_complete(self, ga_instance):
        pass
    
    def custom_crossover(self, parents, offspring_size, ga_instance):
        offspring = []
        for k in range(offspring_size[0]):
            parent1_idx = k % len(parents)
            parent2_idx = (k + 1) % len(parents)
            
            p1 = parents[parent1_idx].copy()
            p2 = parents[parent2_idx].copy()
            
            cx1 = random.randint(0, self.n - 2)
            cx2 = random.randint(cx1 + 1, self.n - 1)
            
            child = [-1] * self.n
            child[cx1:cx2+1] = p1[cx1:cx2+1]
            
            genes_from_p2 = [x for x in p2 if x not in child]
            j = 0
            for i in range(self.n):
                if child[i] == -1:
                    if j < len(genes_from_p2):
                        child[i] = genes_from_p2[j]
                        j += 1
            
            offspring.append(np.array(child, dtype=float))
        
        return np.array(offspring)
    
    def rezolva(
        self,
        num_generations: int = 50,
        sol_per_pop: int = 30,
        mutation_percent_genes: float = 10.0,
        parent_selection_type: str = "tournament",
        K_tournament: int = 3,
        keep_elitism: int = 2
    ) -> Tuple[List[int], int, List[float]]:
        
        initial_population = np.array([np.random.permutation(self.n).astype(float) for _ in range(sol_per_pop)])
        
        ga_instance = pygad.GA(
            num_generations=num_generations,
            num_parents_mating=2,
            fitness_func=self.fitness_function,
            sol_per_pop=sol_per_pop,
            num_genes=self.n,
            parent_selection_type=parent_selection_type,
            K_tournament=K_tournament,
            crossover_type="single_point",
            mutation_type="swap",
            keep_elitism=keep_elitism,
            initial_population=initial_population,
            random_seed=self.seed,
            save_best_solutions=True,
            suppress_warnings=True
        )
        
        ga_instance.run()
        
        best_solution_idx = ga_instance.best_solution_generation
        best_solution = ga_instance.population[best_solution_idx].astype(int).tolist()
        best_fitness = self.fitness_function(ga_instance, ga_instance.population[best_solution_idx], 0)
        best_cost = -best_fitness
        
        convergence_curve = ga_instance.best_solutions_fitness
        convergence_curve = [-f for f in convergence_curve]
        
        return best_solution, best_cost, convergence_curve


def rezolva_tsp_ga(
    n: int,
    matrice: List[List[int]],
    num_generations: int = 50,
    sol_per_pop: int = 30,
    mutation_rate: float = 10.0,
    parent_selection_type: str = "tournament",
    seed: int = None
) -> Tuple[List[int], int]:
    
    ga = TSPGeneticAlgorithm(matrice, seed=seed)
    traseu, cost, _ = ga.rezolva(
        num_generations=num_generations,
        sol_per_pop=sol_per_pop,
        mutation_percent_genes=mutation_rate,
        parent_selection_type=parent_selection_type
    )
    return traseu, cost
