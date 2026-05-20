import time
import numpy as np
from typing import Dict, List, Tuple, Callable
from pathlib import Path
import json
import sys


class BenchmarkSuite:
    def __init__(self, output_dir: str = 'results/benchmarks/'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
    
    def benchmark_tsp_algorithms(self, distance_matrix: List[List[int]], 
                                n_runs: int = 3) -> Dict:
        from utils.algorithm_wrappers import TSPSolver
        
        results = {
            'matrix_size': len(distance_matrix),
            'runs': n_runs,
            'algorithms': {}
        }
        
        for run in range(n_runs):
            solver = TSPSolver(distance_matrix)
            all_results = solver.compare_all(seed=42 + run)
            
            for algo, data in all_results.items():
                if algo not in results['algorithms']:
                    results['algorithms'][algo] = {
                        'costs': [],
                        'times': [],
                        'errors': 0
                    }
                
                if data.get('cost') is not None:
                    results['algorithms'][algo]['costs'].append(data['cost'])
                    results['algorithms'][algo]['times'].append(data['time'])
                else:
                    results['algorithms'][algo]['errors'] += 1
        
        for algo in results['algorithms']:
            if results['algorithms'][algo]['costs']:
                results['algorithms'][algo]['avg_cost'] = np.mean(results['algorithms'][algo]['costs'])
                results['algorithms'][algo]['std_cost'] = np.std(results['algorithms'][algo]['costs'])
                results['algorithms'][algo]['avg_time'] = np.mean(results['algorithms'][algo]['times'])
                results['algorithms'][algo]['std_time'] = np.std(results['algorithms'][algo]['times'])
        
        return results
    
    def benchmark_nlp_classifiers(self, train_data, test_data, categories: List[str],
                                 n_runs: int = 2) -> Dict:
        from utils.algorithm_wrappers import NLPAnalyzer
        
        results = {
            'dataset_size': len(test_data.data),
            'n_categories': len(categories),
            'runs': n_runs,
            'classifiers': {}
        }
        
        for run in range(n_runs):
            analyzer = NLPAnalyzer(train_data, test_data, categories)
            clf_results = analyzer.compare_classifiers()
            
            for clf, data in clf_results.items():
                if clf not in results['classifiers']:
                    results['classifiers'][clf] = {
                        'accuracies': [],
                        'times': []
                    }
                
                results['classifiers'][clf]['accuracies'].append(data['accuracy'])
                results['classifiers'][clf]['times'].append(data['time'])
        
        for clf in results['classifiers']:
            results['classifiers'][clf]['avg_accuracy'] = np.mean(results['classifiers'][clf]['accuracies'])
            results['classifiers'][clf]['std_accuracy'] = np.std(results['classifiers'][clf]['accuracies'])
            results['classifiers'][clf]['avg_time'] = np.mean(results['classifiers'][clf]['times'])
            results['classifiers'][clf]['std_time'] = np.std(results['classifiers'][clf]['times'])
        
        return results
    
    def benchmark_parameter_sensitivity(self, distance_matrix: List[List[int]]) -> Dict:
        from utils.algorithm_wrappers import TSPSolver
        
        results = {
            'sa_temperature': {},
            'sa_cooling_rate': {},
            'ga_population': {},
            'ga_generations': {}
        }
        
        solver = TSPSolver(distance_matrix)
        
        for temp in [100, 500, 1000, 2000]:
            _, cost, time_taken, _ = solver.solve_simulated_annealing(T0=temp, iteratii_max=2000)
            results['sa_temperature'][temp] = {'cost': cost, 'time': time_taken}
        
        for alpha in [0.85, 0.90, 0.95, 0.99]:
            _, cost, time_taken, _ = solver.solve_simulated_annealing(alpha=alpha, iteratii_max=2000)
            results['sa_cooling_rate'][alpha] = {'cost': cost, 'time': time_taken}
        
        for pop_size in [10, 20, 30, 50]:
            _, cost, time_taken, _ = solver.solve_genetic_algorithm(sol_per_pop=pop_size, 
                                                                    num_generations=15)
            results['ga_population'][pop_size] = {'cost': cost, 'time': time_taken}
        
        for gen in [10, 20, 50, 100]:
            _, cost, time_taken, _ = solver.solve_genetic_algorithm(num_generations=gen, 
                                                                    sol_per_pop=20)
            results['ga_generations'][gen] = {'cost': cost, 'time': time_taken}
        
        return results
    
    def export_results(self, filename: str):
        with open(self.output_dir / filename, 'w') as f:
            json.dump(self.results, f, indent=2)
    
    def generate_summary_report(self) -> str:
        report = "Benchmark Summary Report\n"
        report += "=" * 50 + "\n\n"
        
        for test_name, test_results in self.results.items():
            report += f"Test: {test_name}\n"
            report += "-" * 50 + "\n"
            report += json.dumps(test_results, indent=2)
            report += "\n\n"
        
        return report


class PerformanceAnalyzer:
    def __init__(self):
        self.metrics = {}
    
    def analyze_algorithm_scalability(self, sizes: List[int], 
                                     algorithm_func: Callable) -> Dict:
        results = {}
        
        for size in sizes:
            matrix = self.generate_random_tsp(size)
            start = time.time()
            algorithm_func(matrix)
            elapsed = time.time() - start
            
            results[size] = elapsed
        
        return results
    
    def generate_random_tsp(self, n: int, seed: int = 42) -> List[List[int]]:
        np.random.seed(seed)
        matrix = np.random.randint(10, 100, size=(n, n))
        matrix = np.maximum(matrix, matrix.T)
        np.fill_diagonal(matrix, 0)
        return matrix.tolist()
    
    def calculate_solution_quality(self, cost: int, best_known: int) -> float:
        return (best_known / cost) * 100 if cost > 0 else 0
    
    def calculate_efficiency(self, cost: int, time_taken: float, 
                            reference_cost: int = None) -> float:
        quality = cost if reference_cost is None else (reference_cost / cost)
        efficiency = quality / (time_taken + 1e-6)
        return efficiency
    
    def compare_robustness(self, results_dict: Dict[str, List[float]]) -> Dict:
        analysis = {}
        
        for algorithm, results in results_dict.items():
            analysis[algorithm] = {
                'mean': np.mean(results),
                'std': np.std(results),
                'min': np.min(results),
                'max': np.max(results),
                'cv': np.std(results) / (np.mean(results) + 1e-6)
            }
        
        return analysis


class ExperimentRunner:
    def __init__(self, output_dir: str = 'results/experiments/'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def run_algorithm_comparison_experiment(self, distance_matrix: List[List[int]],
                                           experiment_name: str = 'comparison') -> Dict:
        from utils.algorithm_wrappers import TSPSolver
        
        solver = TSPSolver(distance_matrix)
        all_results = solver.compare_all()
        
        results = {
            'experiment': experiment_name,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'matrix_size': len(distance_matrix),
            'algorithms': {}
        }
        
        for algo, data in all_results.items():
            results['algorithms'][algo] = {
                'cost': data.get('cost'),
                'time': data.get('time'),
                'error': data.get('error')
            }
        
        self.export_experiment_results(results, experiment_name)
        return results
    
    def run_dataset_experiment(self, train_data, test_data, categories: List[str],
                              experiment_name: str = 'nlp_experiment') -> Dict:
        from utils.algorithm_wrappers import NLPAnalyzer
        
        analyzer = NLPAnalyzer(train_data, test_data, categories)
        clf_results = analyzer.compare_classifiers()
        
        results = {
            'experiment': experiment_name,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': experiment_name,
            'n_categories': len(categories),
            'classifiers': clf_results
        }
        
        self.export_experiment_results(results, experiment_name)
        return results
    
    def export_experiment_results(self, results: Dict, experiment_name: str):
        filename = f"experiment_{experiment_name}_{int(time.time())}.json"
        filepath = self.output_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def load_latest_experiment(self, experiment_prefix: str = '') -> Dict:
        import glob
        
        pattern = self.output_dir / f"experiment_{experiment_prefix}*.json"
        files = sorted(glob.glob(str(pattern)))
        
        if not files:
            return None
        
        latest_file = files[-1]
        with open(latest_file, 'r') as f:
            return json.load(f)
