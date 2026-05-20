"""Abstract base classes and interfaces for optimization algorithms."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field, asdict
import time
from enum import Enum


class AlgorithmCategory(Enum):
    """Categorization of algorithms."""
    TSP = "TSP"
    NLP = "NLP"
    CONSTRAINT_SATISFACTION = "CSP"


@dataclass
class AlgorithmResult:
    """Unified result structure for algorithm executions."""
    algorithm_name: str
    category: AlgorithmCategory
    solution: Any
    cost: float
    execution_time: float
    iterations: int = 0
    convergence_history: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        result = asdict(self)
        result['category'] = self.category.value
        return result
    
    def __str__(self) -> str:
        """String representation."""
        return (f"{self.algorithm_name}: Cost={self.cost:.2f}, "
                f"Time={self.execution_time:.4f}s, Iterations={self.iterations}")


@dataclass
class ParameterGrid:
    """Represents parameter search space for hyperparameter tuning."""
    parameters: Dict[str, List[Any]]
    
    def generate_combinations(self) -> List[Dict[str, Any]]:
        """Generate all parameter combinations (Cartesian product)."""
        import itertools
        if not self.parameters:
            return [{}]
        
        keys = self.parameters.keys()
        values = self.parameters.values()
        combinations = []
        
        for combo in itertools.product(*values):
            combinations.append(dict(zip(keys, combo)))
        
        return combinations


class Algorithm(ABC):
    """Abstract base class for all algorithms."""
    
    def __init__(self, name: str, category: AlgorithmCategory, 
                 seed: Optional[int] = None):
        """Initialize algorithm.
        
        Args:
            name: Algorithm name
            category: Algorithm category
            seed: Random seed for reproducibility
        """
        self.name = name
        self.category = category
        self.seed = seed
        self._set_seed()
        self.last_result: Optional[AlgorithmResult] = None
        self.execution_history: List[AlgorithmResult] = []
    
    def _set_seed(self) -> None:
        """Set random seed if provided."""
        if self.seed is not None:
            import random
            import numpy as np
            random.seed(self.seed)
            np.random.seed(self.seed)
    
    @abstractmethod
    def solve(self, problem: Any, **kwargs) -> AlgorithmResult:
        """Solve the given problem.
        
        Args:
            problem: Problem instance (matrix for TSP, data for NLP, etc.)
            **kwargs: Algorithm-specific parameters
        
        Returns:
            AlgorithmResult with solution and metrics
        """
        pass
    
    @abstractmethod
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get algorithm parameters specification.
        
        Returns:
            Dict with parameter names as keys and specification dicts as values.
            Specification should include: 'type', 'default', 'description',
            and optionally 'min', 'max', 'choices'
        """
        pass
    
    def set_parameters(self, **kwargs) -> None:
        """Set algorithm parameters.
        
        Args:
            **kwargs: Parameters to set
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")
    
    def get_default_parameters(self) -> Dict[str, Any]:
        """Get default parameters for this algorithm."""
        params = self.get_parameters()
        return {name: spec['default'] for name, spec in params.items()}
    
    def tune_parameters(self, problem: Any, param_grid: ParameterGrid,
                       metric: str = 'cost') -> Tuple[Dict[str, Any], List[AlgorithmResult]]:
        """Tune algorithm parameters using grid search.
        
        Args:
            problem: Problem instance
            param_grid: ParameterGrid with parameter ranges
            metric: Metric to optimize ('cost' for minimization)
        
        Returns:
            Tuple of (best_parameters, all_results)
        """
        combinations = param_grid.generate_combinations()
        results = []
        best_result = None
        best_metric = float('inf') if metric == 'cost' else 0
        best_params = None
        
        for params in combinations:
            try:
                result = self.solve(problem, **params)
                results.append(result)
                
                metric_value = result.cost if metric == 'cost' else getattr(result, metric)
                if (metric == 'cost' and metric_value < best_metric) or \
                   (metric != 'cost' and metric_value > best_metric):
                    best_metric = metric_value
                    best_params = params
                    best_result = result
            except Exception as e:
                print(f"Error with params {params}: {e}")
                continue
        
        return best_params, results
    
    def __repr__(self) -> str:
        return f"{self.name} ({self.category.value})"


class NLPModel(ABC):
    """Abstract base class for NLP models."""
    
    def __init__(self, name: str, model_type: str = 'classifier', 
                 seed: Optional[int] = None):
        """Initialize NLP model.
        
        Args:
            name: Model name
            model_type: Type of model (e.g., 'classifier', 'regressor')
            seed: Random seed
        """
        self.name = name
        self.model_type = model_type
        self.seed = seed
        self._set_seed()
        self.is_trained = False
        self.training_time: float = 0.0
        self.last_predictions: Optional[List[int]] = None
    
    def _set_seed(self) -> None:
        """Set random seed if provided."""
        if self.seed is not None:
            import random
            import numpy as np
            random.seed(self.seed)
            np.random.seed(self.seed)
    
    @abstractmethod
    def train(self, train_data: Any, train_labels: Any, **kwargs) -> None:
        """Train the model.
        
        Args:
            train_data: Training data
            train_labels: Training labels
            **kwargs: Additional training parameters
        """
        pass
    
    @abstractmethod
    def predict(self, test_data: Any) -> List[int]:
        """Make predictions.
        
        Args:
            test_data: Test data
        
        Returns:
            List of predictions
        """
        pass
    
    @abstractmethod
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get model parameters specification."""
        pass
    
    def set_parameters(self, **kwargs) -> None:
        """Set model parameters."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")
    
    def __repr__(self) -> str:
        return f"{self.name} ({self.model_type})"


class ComparisonMetrics:
    """Metrics for comparing algorithm results."""
    
    @staticmethod
    def compare_solutions(results: List[AlgorithmResult]) -> Dict[str, Any]:
        """Compare multiple algorithm results.
        
        Args:
            results: List of AlgorithmResult objects
        
        Returns:
            Dictionary with comparison metrics
        """
        if not results:
            return {}
        
        costs = [r.cost for r in results]
        times = [r.execution_time for r in results]
        
        best_result = min(results, key=lambda r: r.cost)
        worst_result = max(results, key=lambda r: r.cost)
        
        comparison = {
            'num_algorithms': len(results),
            'best_algorithm': best_result.algorithm_name,
            'best_cost': best_result.cost,
            'worst_cost': worst_result.cost,
            'avg_cost': sum(costs) / len(costs),
            'cost_range': worst_result.cost - best_result.cost,
            'fastest_algorithm': min(results, key=lambda r: r.execution_time).algorithm_name,
            'fastest_time': min(times),
            'slowest_time': max(times),
            'avg_time': sum(times) / len(times),
            'results_by_algorithm': {r.algorithm_name: r.to_dict() for r in results}
        }
        
        return comparison
    
    @staticmethod
    def relative_performance(results: List[AlgorithmResult], 
                            reference_algorithm: Optional[str] = None) -> Dict[str, float]:
        """Calculate relative performance compared to best or reference algorithm.
        
        Args:
            results: List of AlgorithmResult objects
            reference_algorithm: Algorithm to compare against (default: best)
        
        Returns:
            Dictionary with relative performance metrics
        """
        best_cost = min(r.cost for r in results)
        
        relative = {}
        for result in results:
            relative[result.algorithm_name] = (result.cost - best_cost) / best_cost * 100
        
        return relative
