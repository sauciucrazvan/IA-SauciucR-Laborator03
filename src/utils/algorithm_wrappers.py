import time
import numpy as np
from typing import Dict, List, Tuple, Callable
import json
from pathlib import Path


class TSPSolver:
    def __init__(self, distance_matrix: List[List[int]]):
        self.matrix = distance_matrix
        self.n = len(distance_matrix)
        self.results = {}
    
    def solve_backtracking(self):
        from utils.backtracking import rezolva_tsp_backtracking
        start = time.time()
        traseu, cost = rezolva_tsp_backtracking(self.n, self.matrix)
        elapsed = time.time() - start
        self.results['BKT'] = {'traseu': traseu, 'cost': cost, 'time': elapsed}
        return traseu, cost, elapsed
    
    def solve_nearest_neighbor(self, start: int = 0):
        from simulated_annealing import nearest_neighbor
        start_time = time.time()
        traseu = nearest_neighbor(self.matrix, start=start)
        cost = sum(self.matrix[traseu[i]][traseu[(i+1)%self.n]] for i in range(self.n))
        elapsed = time.time() - start_time
        self.results['NN'] = {'traseu': traseu, 'cost': cost, 'time': elapsed}
        return traseu, cost, elapsed
    
    def solve_hill_climbing(self, reporniri: int = 10, iteratii_limita: int = 5000, seed: int = None):
        from hill_climbing_tsp import rezolva_tsp_hc
        start = time.time()
        traseu, cost = rezolva_tsp_hc(self.n, self.matrix, reporniri=reporniri,
                                      iteratii_limita=iteratii_limita, seed=seed)
        elapsed = time.time() - start
        self.results['HC'] = {'traseu': traseu, 'cost': cost, 'time': elapsed}
        return traseu, cost, elapsed
    
    def solve_simulated_annealing(self, T0: float = 1000.0, alpha: float = 0.95,
                                 iteratii_max: int = 5000, start_type: str = "aleator", seed: int = None):
        from simulated_annealing import simulated_annealing
        start = time.time()
        traseu, cost, conv, temps = simulated_annealing(
            self.matrix, T0=T0, alpha=alpha, iteratii_max=iteratii_max,
            start_type=start_type, seed=seed
        )
        elapsed = time.time() - start
        self.results['SA'] = {'traseu': traseu, 'cost': cost, 'time': elapsed, 'convergence': conv}
        return traseu, cost, elapsed, conv
    
    def solve_genetic_algorithm(self, num_generations: int = 50, sol_per_pop: int = 30,
                               mutation_rate: float = 10.0, seed: int = None):
        from genetic_algorithm import TSPGeneticAlgorithm
        start = time.time()
        ga = TSPGeneticAlgorithm(self.matrix, seed=seed)
        traseu, cost, convergence = ga.rezolva(num_generations=num_generations,
                                              sol_per_pop=sol_per_pop,
                                              mutation_percent_genes=mutation_rate)
        elapsed = time.time() - start
        self.results['GA'] = {'traseu': traseu, 'cost': cost, 'time': elapsed, 'convergence': convergence}
        return traseu, cost, elapsed, convergence
    
    def compare_all(self, seed: int = 42) -> Dict[str, Dict]:
        all_results = {}
        
        try:
            _, cost, time_bkt = self.solve_backtracking()
            all_results['BKT'] = {'cost': cost, 'time': time_bkt}
        except:
            all_results['BKT'] = {'cost': None, 'time': None, 'error': 'Timeout or error'}
        
        _, cost, time_nn = self.solve_nearest_neighbor()
        all_results['NN'] = {'cost': cost, 'time': time_nn}
        
        _, cost, time_hc = self.solve_hill_climbing(reporniri=5, iteratii_limita=3000, seed=seed)
        all_results['HC'] = {'cost': cost, 'time': time_hc}
        
        _, cost, time_sa, _ = self.solve_simulated_annealing(T0=1000, alpha=0.95, 
                                                             iteratii_max=3000, seed=seed)
        all_results['SA'] = {'cost': cost, 'time': time_sa}
        
        _, cost, time_ga, _ = self.solve_genetic_algorithm(num_generations=20, sol_per_pop=20, seed=seed)
        all_results['GA'] = {'cost': cost, 'time': time_ga}
        
        return all_results
    
    def get_best_solution(self) -> Tuple[str, int, float]:
        best_algo = None
        best_cost = float('inf')
        best_time = float('inf')
        
        for algo, data in self.results.items():
            if data['cost'] < best_cost:
                best_cost = data['cost']
                best_algo = algo
                best_time = data['time']
        
        return best_algo, best_cost, best_time
    
    def export_results(self, filepath: str):
        export_data = {}
        for algo, data in self.results.items():
            export_data[algo] = {
                'cost': data['cost'],
                'time': data['time'],
                'traseu': data['traseu']
            }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)


class NLPAnalyzer:
    def __init__(self, train_data, test_data, categories):
        self.train = train_data
        self.test = test_data
        self.categories = categories
        self.results = {}
    
    def train_classifier(self, classifier_name: str, ngram_range: Tuple[int, int] = (1, 1),
                        max_features: int = None):
        from utils.nlp_classification import construieste_pipeline, evalueaza_model
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.svm import LinearSVC
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        
        classifiers = {
            'MultinomialNB': MultinomialNB(),
            'LinearSVC': LinearSVC(max_iter=2000, random_state=42),
            'LogisticRegression': LogisticRegression(max_iter=1000, solver='saga', random_state=42),
            'RandomForest': RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42)
        }
        
        if classifier_name not in classifiers:
            raise ValueError(f"Unknown classifier: {classifier_name}")
        
        pipeline = construieste_pipeline(classifiers[classifier_name], 
                                        ngram_range=ngram_range,
                                        max_features=max_features)
        
        accuracy, predictions, duration = evalueaza_model(pipeline, self.train, self.test, verbose=False)
        
        self.results[classifier_name] = {
            'accuracy': accuracy,
            'time': duration,
            'ngram': ngram_range,
            'max_features': max_features,
            'predictions': predictions
        }
        
        return accuracy, duration
    
    def compare_classifiers(self) -> Dict[str, Dict]:
        from utils.nlp_classification import construieste_pipeline, evalueaza_model
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.svm import LinearSVC
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        
        classifiers = {
            'MultinomialNB': MultinomialNB(),
            'LinearSVC': LinearSVC(max_iter=2000, random_state=42),
            'LogisticRegression': LogisticRegression(max_iter=1000, solver='saga', random_state=42),
            'RandomForest': RandomForestClassifier(n_estimators=30, n_jobs=-1, random_state=42)
        }
        
        results = {}
        
        for name, clf in classifiers.items():
            pipeline = construieste_pipeline(clf)
            accuracy, _, duration = evalueaza_model(pipeline, self.train, self.test, verbose=False)
            results[name] = {'accuracy': accuracy, 'time': duration}
        
        return results
    
    def study_ngram_range(self) -> Dict[Tuple[int, int], Dict]:
        from utils.nlp_classification import construieste_pipeline, evalueaza_model
        from sklearn.svm import LinearSVC
        
        ngram_values = [(1, 1), (1, 2), (2, 2), (1, 3)]
        results = {}
        
        for ng in ngram_values:
            pipeline = construieste_pipeline(LinearSVC(max_iter=2000),
                                            ngram_range=ng)
            accuracy, _, duration = evalueaza_model(pipeline, self.train, self.test, verbose=False)
            results[ng] = {'accuracy': accuracy, 'time': duration}
        
        return results
    
    def study_max_features(self) -> Dict[int, Dict]:
        from utils.nlp_classification import construieste_pipeline, evalueaza_model
        from sklearn.svm import LinearSVC
        
        feature_values = [100, 500, 1000, 5000, 10000]
        results = {}
        
        for mf in feature_values:
            pipeline = construieste_pipeline(LinearSVC(max_iter=2000),
                                            max_features=mf)
            accuracy, _, duration = evalueaza_model(pipeline, self.train, self.test, verbose=False)
            results[mf] = {'accuracy': accuracy, 'time': duration}
        
        return results
    
    def get_best_classifier(self) -> Tuple[str, float]:
        best_name = None
        best_acc = 0
        
        for name, data in self.results.items():
            if data['accuracy'] > best_acc:
                best_acc = data['accuracy']
                best_name = name
        
        return best_name, best_acc
