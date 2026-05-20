"""TSP Algorithm Implementations with Unified Interface."""

import time
import numpy as np
import random
from typing import List, Dict, Any, Tuple, Optional
from src.interfaces.algorithm_interface import (
    Algorithm, AlgorithmResult, AlgorithmCategory
)


class TSPBacktrackingAlgorithm(Algorithm):
    """Exact backtracking algorithm for TSP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Backtracking (BKT)", AlgorithmCategory.TSP, seed)
        self.timeout = 30  # seconds
        self.max_nodes = 15  # practical limit
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get algorithm parameters specification."""
        return {
            'timeout': {
                'type': 'float',
                'default': 30,
                'description': 'Maximum execution time in seconds',
                'min': 1,
                'max': 300
            },
            'max_nodes': {
                'type': 'int',
                'default': 15,
                'description': 'Maximum number of nodes for practical computation',
                'min': 5,
                'max': 20
            }
        }
    
    def solve(self, problem: List[List[int]], **kwargs) -> AlgorithmResult:
        """Solve TSP using backtracking.
        
        Args:
            problem: Distance matrix (list of lists)
            **kwargs: Algorithm-specific parameters
        
        Returns:
            AlgorithmResult with optimal solution
        """
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        n = len(problem)
        
        # Check if problem is too large
        if n > self.max_nodes:
            return AlgorithmResult(
                algorithm_name=self.name,
                category=self.category,
                solution=list(range(n)),  # dummy solution
                cost=float('inf'),
                execution_time=0,
                metadata={'error': f'Problem size {n} exceeds max_nodes {self.max_nodes}'}
            )
        
        best_cost = float('inf')
        best_path = None
        visited = [False] * n
        current_path = [0]
        visited[0] = True
        
        def backtrack(node, cost, depth):
            nonlocal best_cost, best_path
            
            # Check timeout
            if time.time() - start_time > self.timeout:
                return
            
            # All nodes visited - found a complete path
            if depth == n:
                total_cost = cost + problem[node][0]
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_path = current_path.copy()
                return
            
            # Pruning: if current cost already exceeds best, skip
            if cost >= best_cost:
                return
            
            # Try all unvisited nodes
            for next_node in range(n):
                if not visited[next_node]:
                    visited[next_node] = True
                    current_path.append(next_node)
                    
                    backtrack(next_node, cost + problem[node][next_node], depth + 1)
                    
                    current_path.pop()
                    visited[next_node] = False
        
        backtrack(0, 0, 1)
        
        execution_time = time.time() - start_time
        
        result = AlgorithmResult(
            algorithm_name=self.name,
            category=self.category,
            solution=best_path if best_path else list(range(n)),
            cost=best_cost,
            execution_time=execution_time,
            iterations=1
        )
        
        self.last_result = result
        self.execution_history.append(result)
        return result


class TSPNearestNeighborAlgorithm(Algorithm):
    """Nearest Neighbor heuristic for TSP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Nearest Neighbor (NN)", AlgorithmCategory.TSP, seed)
        self.start_node = 0
        self.num_restarts = 1
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get algorithm parameters specification."""
        return {
            'start_node': {
                'type': 'int',
                'default': 0,
                'description': 'Starting node for the tour',
                'min': 0,
                'max': 100  # max will be adjusted based on problem size
            },
            'num_restarts': {
                'type': 'int',
                'default': 1,
                'description': 'Number of times to restart from different nodes',
                'min': 1,
                'max': 100
            }
        }
    
    def solve(self, problem: List[List[int]], **kwargs) -> AlgorithmResult:
        """Solve TSP using nearest neighbor heuristic."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        n = len(problem)
        best_tour = None
        best_cost = float('inf')
        
        # Try multiple starting nodes if requested
        num_restarts = min(self.num_restarts, n)
        
        for start in range(num_restarts):
            tour = self._nn_single(problem, start)
            cost = self._calculate_tour_cost(problem, tour)
            
            if cost < best_cost:
                best_cost = cost
                best_tour = tour
        
        execution_time = time.time() - start_time
        
        result = AlgorithmResult(
            algorithm_name=self.name,
            category=self.category,
            solution=best_tour,
            cost=best_cost,
            execution_time=execution_time,
            iterations=num_restarts
        )
        
        self.last_result = result
        self.execution_history.append(result)
        return result
    
    def _nn_single(self, problem: List[List[int]], start: int) -> List[int]:
        """Single nearest neighbor run from a starting node."""
        n = len(problem)
        unvisited = set(range(n))
        current = start
        tour = [current]
        unvisited.remove(current)
        
        while unvisited:
            nearest = min(unvisited, key=lambda node: problem[current][node])
            tour.append(nearest)
            unvisited.remove(nearest)
            current = nearest
        
        return tour
    
    def _calculate_tour_cost(self, problem: List[List[int]], tour: List[int]) -> float:
        """Calculate total cost of a tour."""
        cost = 0
        n = len(tour)
        for i in range(n):
            cost += problem[tour[i]][tour[(i + 1) % n]]
        return cost


class TSPHillClimbingAlgorithm(Algorithm):
    """Hill Climbing algorithm for TSP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Hill Climbing (HC)", AlgorithmCategory.TSP, seed)
        self.num_restarts = 10
        self.max_iterations = 5000
        self.neighborhood_type = '2-opt'  # '2-opt' or 'swap'
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get algorithm parameters specification."""
        return {
            'num_restarts': {
                'type': 'int',
                'default': 10,
                'description': 'Number of random restarts',
                'min': 1,
                'max': 100
            },
            'max_iterations': {
                'type': 'int',
                'default': 5000,
                'description': 'Maximum iterations per restart',
                'min': 100,
                'max': 50000
            },
            'neighborhood_type': {
                'type': 'str',
                'default': '2-opt',
                'description': 'Type of neighborhood (2-opt or swap)',
                'choices': ['2-opt', 'swap']
            }
        }
    
    def solve(self, problem: List[List[int]], **kwargs) -> AlgorithmResult:
        """Solve TSP using hill climbing."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        n = len(problem)
        best_tour = None
        best_cost = float('inf')
        convergence_history = []
        
        for restart in range(self.num_restarts):
            tour = list(range(n))
            random.shuffle(tour)
            cost = self._calculate_cost(problem, tour)
            
            for iteration in range(self.max_iterations):
                if self.neighborhood_type == '2-opt':
                    neighbor, neighbor_cost = self._get_best_2opt_neighbor(problem, tour, cost)
                else:
                    neighbor, neighbor_cost = self._get_best_swap_neighbor(problem, tour, cost)
                
                if neighbor_cost < cost:
                    tour = neighbor
                    cost = neighbor_cost
                    convergence_history.append(cost)
                else:
                    break  # Local optimum reached
            
            if cost < best_cost:
                best_cost = cost
                best_tour = tour
        
        execution_time = time.time() - start_time
        
        result = AlgorithmResult(
            algorithm_name=self.name,
            category=self.category,
            solution=best_tour,
            cost=best_cost,
            execution_time=execution_time,
            iterations=self.num_restarts,
            convergence_history=convergence_history
        )
        
        self.last_result = result
        self.execution_history.append(result)
        return result
    
    def _calculate_cost(self, problem: List[List[int]], tour: List[int]) -> float:
        """Calculate tour cost."""
        cost = 0
        n = len(tour)
        for i in range(n):
            cost += problem[tour[i]][tour[(i + 1) % n]]
        return cost
    
    def _get_best_2opt_neighbor(self, problem: List[List[int]], tour: List[int], 
                                current_cost: float) -> Tuple[List[int], float]:
        """Get best 2-opt neighbor."""
        n = len(tour)
        best_neighbor = tour
        best_cost = current_cost
        
        for i in range(n - 1):
            for j in range(i + 2, n):
                if j - i == 1:
                    continue
                
                # Create 2-opt neighbor by reversing segment [i+1:j+1]
                neighbor = tour[:i+1] + tour[i+1:j+1][::-1] + tour[j+1:]
                cost = self._calculate_cost(problem, neighbor)
                
                if cost < best_cost:
                    best_cost = cost
                    best_neighbor = neighbor
        
        return best_neighbor, best_cost
    
    def _get_best_swap_neighbor(self, problem: List[List[int]], tour: List[int],
                               current_cost: float) -> Tuple[List[int], float]:
        """Get best swap neighbor."""
        n = len(tour)
        best_neighbor = tour
        best_cost = current_cost
        
        for i in range(n):
            for j in range(i + 1, n):
                neighbor = tour.copy()
                neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                cost = self._calculate_cost(problem, neighbor)
                
                if cost < best_cost:
                    best_cost = cost
                    best_neighbor = neighbor
        
        return best_neighbor, best_cost


class TSPSimulatedAnnealingAlgorithm(Algorithm):
    """Simulated Annealing algorithm for TSP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Simulated Annealing (SA)", AlgorithmCategory.TSP, seed)
        self.initial_temp = 1000.0
        self.cooling_rate = 0.95
        self.min_temp = 1e-3
        self.max_iterations = 5000
        self.cooling_schedule = 'geometric'  # 'geometric', 'linear', 'logarithmic'
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get algorithm parameters specification."""
        return {
            'initial_temp': {
                'type': 'float',
                'default': 1000.0,
                'description': 'Initial temperature',
                'min': 1.0,
                'max': 10000.0
            },
            'cooling_rate': {
                'type': 'float',
                'default': 0.95,
                'description': 'Cooling rate (geometric schedule)',
                'min': 0.85,
                'max': 0.99
            },
            'min_temp': {
                'type': 'float',
                'default': 1e-3,
                'description': 'Minimum temperature threshold',
                'min': 1e-6,
                'max': 0.1
            },
            'max_iterations': {
                'type': 'int',
                'default': 5000,
                'description': 'Maximum iterations',
                'min': 100,
                'max': 50000
            },
            'cooling_schedule': {
                'type': 'str',
                'default': 'geometric',
                'description': 'Cooling schedule type',
                'choices': ['geometric', 'linear', 'logarithmic']
            }
        }
    
    def solve(self, problem: List[List[int]], **kwargs) -> AlgorithmResult:
        """Solve TSP using simulated annealing."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        n = len(problem)
        
        # Initialize
        current_tour = list(range(n))
        random.shuffle(current_tour)
        current_cost = self._calculate_cost(problem, current_tour)
        
        best_tour = current_tour.copy()
        best_cost = current_cost
        
        temperature = self.initial_temp
        convergence_history = [best_cost]
        
        iteration = 0
        while iteration < self.max_iterations and temperature > self.min_temp:
            # Generate neighbor (random swap)
            neighbor = current_tour.copy()
            i, j = random.sample(range(n), 2)
            neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
            
            neighbor_cost = self._calculate_cost(problem, neighbor)
            delta = neighbor_cost - current_cost
            
            # Metropolis criterion
            if delta < 0 or random.random() < np.exp(-delta / max(temperature, 1e-10)):
                current_tour = neighbor
                current_cost = neighbor_cost
                
                if current_cost < best_cost:
                    best_tour = current_tour.copy()
                    best_cost = current_cost
            
            convergence_history.append(best_cost)
            
            # Update temperature
            if self.cooling_schedule == 'geometric':
                temperature *= self.cooling_rate
            elif self.cooling_schedule == 'linear':
                temperature = self.initial_temp * (1 - iteration / self.max_iterations)
            else:  # logarithmic
                temperature = self.initial_temp / np.log(iteration + 2)
            
            iteration += 1
        
        execution_time = time.time() - start_time
        
        result = AlgorithmResult(
            algorithm_name=self.name,
            category=self.category,
            solution=best_tour,
            cost=best_cost,
            execution_time=execution_time,
            iterations=iteration,
            convergence_history=convergence_history
        )
        
        self.last_result = result
        self.execution_history.append(result)
        return result
    
    def _calculate_cost(self, problem: List[List[int]], tour: List[int]) -> float:
        """Calculate tour cost."""
        cost = 0
        n = len(tour)
        for i in range(n):
            cost += problem[tour[i]][tour[(i + 1) % n]]
        return cost


class TSPGeneticAlgorithm(Algorithm):
    """Genetic Algorithm for TSP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Genetic Algorithm (GA)", AlgorithmCategory.TSP, seed)
        self.population_size = 30
        self.num_generations = 50
        self.mutation_rate = 0.1
        self.crossover_type = 'order'  # 'order' or 'pmx'
        self.selection_type = 'tournament'  # 'tournament' or 'roulette'
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get algorithm parameters specification."""
        return {
            'population_size': {
                'type': 'int',
                'default': 30,
                'description': 'Population size',
                'min': 10,
                'max': 200
            },
            'num_generations': {
                'type': 'int',
                'default': 50,
                'description': 'Number of generations',
                'min': 10,
                'max': 500
            },
            'mutation_rate': {
                'type': 'float',
                'default': 0.1,
                'description': 'Mutation rate',
                'min': 0.01,
                'max': 0.5
            },
            'crossover_type': {
                'type': 'str',
                'default': 'order',
                'description': 'Crossover type',
                'choices': ['order', 'pmx']
            },
            'selection_type': {
                'type': 'str',
                'default': 'tournament',
                'description': 'Selection type',
                'choices': ['tournament', 'roulette']
            }
        }
    
    def solve(self, problem: List[List[int]], **kwargs) -> AlgorithmResult:
        """Solve TSP using genetic algorithm."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        n = len(problem)
        
        # Initialize population
        population = [list(range(n)) for _ in range(self.population_size)]
        for individual in population:
            random.shuffle(individual)
        
        best_individual = min(population, key=lambda x: self._calculate_cost(problem, x))
        best_cost = self._calculate_cost(problem, best_individual)
        convergence_history = [best_cost]
        
        for generation in range(self.num_generations):
            # Evaluate fitness
            fitness = [1.0 / (self._calculate_cost(problem, ind) + 1) for ind in population]
            
            # Selection and reproduction
            if self.selection_type == 'tournament':
                offspring = self._tournament_selection(population, fitness, n)
            else:
                offspring = self._roulette_selection(population, fitness, n)
            
            # Crossover
            new_population = []
            for i in range(0, len(offspring), 2):
                parent1 = offspring[i]
                parent2 = offspring[i + 1] if i + 1 < len(offspring) else offspring[0]
                
                if self.crossover_type == 'order':
                    child1, child2 = self._order_crossover(parent1, parent2)
                else:
                    child1, child2 = self._pmx_crossover(parent1, parent2)
                
                new_population.extend([child1, child2])
            
            population = new_population[:self.population_size]
            
            # Mutation
            for individual in population:
                if random.random() < self.mutation_rate:
                    self._mutate(individual)
            
            # Track best
            current_best = min(population, key=lambda x: self._calculate_cost(problem, x))
            current_best_cost = self._calculate_cost(problem, current_best)
            
            if current_best_cost < best_cost:
                best_cost = current_best_cost
                best_individual = current_best
            
            convergence_history.append(best_cost)
        
        execution_time = time.time() - start_time
        
        result = AlgorithmResult(
            algorithm_name=self.name,
            category=self.category,
            solution=best_individual,
            cost=best_cost,
            execution_time=execution_time,
            iterations=self.num_generations,
            convergence_history=convergence_history
        )
        
        self.last_result = result
        self.execution_history.append(result)
        return result
    
    def _calculate_cost(self, problem: List[List[int]], tour: List[int]) -> float:
        """Calculate tour cost."""
        cost = 0
        n = len(tour)
        for i in range(n):
            cost += problem[tour[i]][tour[(i + 1) % n]]
        return cost
    
    def _tournament_selection(self, population: List[List[int]], 
                             fitness: List[float], tournament_size: int = 3) -> List[List[int]]:
        """Tournament selection."""
        selected = []
        for _ in range(len(population)):
            tournament_idx = random.sample(range(len(population)), min(tournament_size, len(population)))
            winner_idx = max(tournament_idx, key=lambda i: fitness[i])
            selected.append(population[winner_idx].copy())
        return selected
    
    def _roulette_selection(self, population: List[List[int]], 
                           fitness: List[float]) -> List[List[int]]:
        """Roulette wheel selection."""
        total_fitness = sum(fitness)
        selected = []
        
        for _ in range(len(population)):
            pick = random.uniform(0, total_fitness)
            current = 0
            for i, ind_fitness in enumerate(fitness):
                current += ind_fitness
                if current > pick:
                    selected.append(population[i].copy())
                    break
        
        return selected
    
    def _order_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """Order crossover (OX)."""
        n = len(parent1)
        start, end = sorted(random.sample(range(n), 2))
        
        child1 = [-1] * n
        child1[start:end+1] = parent1[start:end+1]
        
        pos = (end + 1) % n
        parent2_idx = (end + 1) % n
        
        while -1 in child1:
            if parent2[parent2_idx] not in child1:
                child1[pos] = parent2[parent2_idx]
                pos = (pos + 1) % n
            parent2_idx = (parent2_idx + 1) % n
        
        child2 = [-1] * n
        child2[start:end+1] = parent2[start:end+1]
        
        pos = (end + 1) % n
        parent1_idx = (end + 1) % n
        
        while -1 in child2:
            if parent1[parent1_idx] not in child2:
                child2[pos] = parent1[parent1_idx]
                pos = (pos + 1) % n
            parent1_idx = (parent1_idx + 1) % n
        
        return child1, child2
    
    def _pmx_crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """Partially Mapped Crossover (PMX)."""
        n = len(parent1)
        start, end = sorted(random.sample(range(n), 2))
        
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # Copy segment from parent2 to child1
        for i in range(start, end + 1):
            child1[i] = parent2[i]
        
        # Fix conflicts
        for i in range(start, end + 1):
            val = parent1[i]
            if val not in child1:
                # Find position of val in parent2
                pos = parent2.index(val)
                # Put child1[pos] in that position
                while child1[pos] in child1[start:end+1]:
                    pos = parent2.index(child1[pos])
                child1[pos] = val
        
        # Copy segment from parent1 to child2
        for i in range(start, end + 1):
            child2[i] = parent1[i]
        
        # Fix conflicts
        for i in range(start, end + 1):
            val = parent2[i]
            if val not in child2:
                pos = parent1.index(val)
                while child2[pos] in child2[start:end+1]:
                    pos = parent1.index(child2[pos])
                child2[pos] = val
        
        return child1, child2
    
    def _mutate(self, individual: List[int]) -> None:
        """Swap mutation."""
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]
