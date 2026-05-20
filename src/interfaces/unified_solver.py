"""Unified solver for all algorithms - main entry point."""

from typing import List, Dict, Any, Optional, Tuple
from src.interfaces.algorithm_interface import Algorithm, AlgorithmResult, ParameterGrid
from src.interfaces.tsp_algorithms import (
    TSPBacktrackingAlgorithm,
    TSPNearestNeighborAlgorithm,
    TSPHillClimbingAlgorithm,
    TSPSimulatedAnnealingAlgorithm,
    TSPGeneticAlgorithm
)
from src.interfaces.nlp_classifiers import (
    NLPModel,
    NaiveBayesNLPClassifier,
    SVMNLPClassifier,
    LogisticRegressionNLPClassifier,
    RandomForestNLPClassifier,
    GradientBoostingNLPClassifier,
    NLPClassificationResult
)
from src.interfaces.nlp_datasets import NLPDatasetLoader, TextDataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import time


class UnifiedTSPSolver:
    """Unified solver for TSP problems using all available algorithms."""
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize TSP solver with all algorithms.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.algorithms: Dict[str, Algorithm] = {
            'BKT': TSPBacktrackingAlgorithm(seed),
            'NN': TSPNearestNeighborAlgorithm(seed),
            'HC': TSPHillClimbingAlgorithm(seed),
            'SA': TSPSimulatedAnnealingAlgorithm(seed),
            'GA': TSPGeneticAlgorithm(seed)
        }
        self.results: Dict[str, AlgorithmResult] = {}
    
    def solve_with_algorithm(self, distance_matrix: List[List[int]], 
                            algorithm: str, **kwargs) -> AlgorithmResult:
        """Solve TSP with a specific algorithm.
        
        Args:
            distance_matrix: Distance matrix
            algorithm: Algorithm name ('BKT', 'NN', 'HC', 'SA', 'GA')
            **kwargs: Algorithm-specific parameters
        
        Returns:
            AlgorithmResult
        """
        if algorithm not in self.algorithms:
            raise ValueError(f"Unknown algorithm: {algorithm}. Available: {list(self.algorithms.keys())}")
        
        result = self.algorithms[algorithm].solve(distance_matrix, **kwargs)
        self.results[algorithm] = result
        return result
    
    def solve_all(self, distance_matrix: List[List[int]], **kwargs) -> Dict[str, AlgorithmResult]:
        """Solve TSP with all algorithms.
        
        Args:
            distance_matrix: Distance matrix
            **kwargs: Keyword arguments passed to all algorithms
        
        Returns:
            Dictionary mapping algorithm names to results
        """
        results = {}
        
        # BKT - only for small problems
        if len(distance_matrix) <= 12:
            try:
                results['BKT'] = self.solve_with_algorithm(distance_matrix, 'BKT', **kwargs)
            except Exception as e:
                print(f"BKT failed: {e}")
        
        # Other algorithms
        for algo in ['NN', 'HC', 'SA', 'GA']:
            try:
                results[algo] = self.solve_with_algorithm(distance_matrix, algo, **kwargs)
            except Exception as e:
                print(f"{algo} failed: {e}")
        
        return results
    
    def get_algorithm_parameters(self, algorithm: str) -> Dict[str, Dict[str, Any]]:
        """Get parameters for an algorithm."""
        if algorithm not in self.algorithms:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        return self.algorithms[algorithm].get_parameters()
    
    def get_all_parameters(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Get parameters for all algorithms."""
        return {name: algo.get_parameters() for name, algo in self.algorithms.items()}


class UnifiedNLPClassifier:
    """Unified classifier for NLP tasks using multiple models."""
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize NLP classifier with all models.
        
        Args:
            seed: Random seed
        """
        self.seed = seed
        self.models: Dict[str, NLPModel] = {
            'NB': NaiveBayesNLPClassifier(seed),
            'SVM': SVMNLPClassifier(seed),
            'LR': LogisticRegressionNLPClassifier(seed),
            'RF': RandomForestNLPClassifier(seed),
            'GB': GradientBoostingNLPClassifier(seed)
        }
        self.results: Dict[str, NLPClassificationResult] = {}
    
    def train_model(self, model_name: str, train_texts: List[str], 
                   train_labels: List[int], **kwargs) -> NLPClassificationResult:
        """Train a specific model.
        
        Args:
            model_name: Model name ('NB', 'SVM', 'LR', 'RF', 'GB')
            train_texts: Training texts
            train_labels: Training labels
            **kwargs: Model-specific parameters
        
        Returns:
            NLPClassificationResult
        """
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(self.models.keys())}")
        
        model = self.models[model_name]
        start_time = time.time()
        model.train(train_texts, train_labels, **kwargs)
        training_time = time.time() - start_time
        
        return None  # Return after evaluation
    
    def evaluate_model(self, model_name: str, test_texts: List[str],
                      test_labels: List[int], class_names: List[str],
                      **kwargs) -> NLPClassificationResult:
        """Train and evaluate a model.
        
        Args:
            model_name: Model name
            test_texts: Test texts
            test_labels: Test labels
            class_names: Class names
            **kwargs: Model-specific parameters
        
        Returns:
            NLPClassificationResult
        """
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        
        model = self.models[model_name]
        
        # Train model (assuming train_texts and train_labels are set separately)
        # This method assumes the model is already trained
        predictions = model.predict(test_texts)
        
        accuracy = accuracy_score(test_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels, predictions, average=None, zero_division=0
        )
        cm = confusion_matrix(test_labels, predictions)
        
        result = NLPClassificationResult(
            model_name=model_name,
            accuracy=accuracy,
            precision=list(precision),
            recall=list(recall),
            f1_score=list(f1),
            training_time=model.training_time,
            predictions=list(predictions),
            true_labels=list(test_labels),
            confusion_mat=cm,
            num_classes=len(class_names)
        )
        
        self.results[model_name] = result
        return result
    
    def train_all(self, train_texts: List[str], train_labels: List[int],
                 test_texts: List[str], test_labels: List[int],
                 class_names: List[str], **kwargs) -> Dict[str, NLPClassificationResult]:
        """Train all models.
        
        Args:
            train_texts: Training texts
            train_labels: Training labels
            test_texts: Test texts
            test_labels: Test labels
            class_names: Class names
            **kwargs: Model parameters
        
        Returns:
            Dictionary mapping model names to results
        """
        results = {}
        
        for model_name in self.models:
            try:
                model = self.models[model_name]
                start_time = time.time()
                model.train(train_texts, train_labels, **kwargs)
                training_time = time.time() - start_time
                
                predictions = model.predict(test_texts)
                
                accuracy = accuracy_score(test_labels, predictions)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    test_labels, predictions, average=None, zero_division=0
                )
                cm = confusion_matrix(test_labels, predictions)
                
                result = NLPClassificationResult(
                    model_name=model_name,
                    accuracy=accuracy,
                    precision=list(precision),
                    recall=list(recall),
                    f1_score=list(f1),
                    training_time=training_time,
                    predictions=list(predictions),
                    true_labels=list(test_labels),
                    confusion_mat=cm,
                    num_classes=len(class_names)
                )
                
                results[model_name] = result
                self.results[model_name] = result
                
            except Exception as e:
                print(f"Error training {model_name}: {e}")
        
        return results
    
    def get_model_parameters(self, model_name: str) -> Dict[str, Dict[str, Any]]:
        """Get parameters for a model."""
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        return self.models[model_name].get_parameters()
    
    def get_all_parameters(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Get parameters for all models."""
        return {name: model.get_parameters() for name, model in self.models.items()}


class DatasetManager:
    """Manager for loading and managing NLP datasets."""
    
    @staticmethod
    def get_available_datasets() -> Dict[str, Any]:
        """Get list of available datasets."""
        return NLPDatasetLoader.get_all_available_datasets()
    
    @staticmethod
    def load_dataset(name: str) -> Tuple[Optional[TextDataset], Optional[TextDataset]]:
        """Load a dataset by name.
        
        Args:
            name: Dataset name
        
        Returns:
            Tuple of (train_dataset, test_dataset)
        """
        return NLPDatasetLoader.load_dataset_by_name(name)
    
    @staticmethod
    def list_datasets() -> None:
        """Print list of available datasets."""
        datasets = NLPDatasetLoader.get_all_available_datasets()
        
        print("\n" + "="*70)
        print("AVAILABLE NLP DATASETS")
        print("="*70)
        
        for key, info in datasets.items():
            print(f"\n{key.upper()}")
            print(f"  Name: {info['name']}")
            print(f"  Type: {info['type']}")
            print(f"  Description: {info['description']}")
        
        print("\n" + "="*70 + "\n")


class ExperimentRunner:
    """Runner for comprehensive experiments comparing all algorithms."""
    
    @staticmethod
    def run_tsp_experiment(distance_matrix: List[List[int]], 
                          problem_name: str = "TSP",
                          seed: Optional[int] = None) -> Dict[str, AlgorithmResult]:
        """Run comprehensive TSP experiment.
        
        Args:
            distance_matrix: Distance matrix
            problem_name: Name of the problem
            seed: Random seed
        
        Returns:
            Results dictionary
        """
        from src.interfaces.visualization import ComparisonReporter
        
        solver = UnifiedTSPSolver(seed)
        results = solver.solve_all(distance_matrix)
        
        # Generate report
        reporter = ComparisonReporter()
        report = reporter.generate_tsp_report(
            list(results.values()),
            problem_name=problem_name
        )
        reporter.print_tsp_summary(report)
        
        return results
    
    @staticmethod
    def run_nlp_experiment(dataset_name: str = 'imdb',
                          seed: Optional[int] = None) -> Dict[str, NLPClassificationResult]:
        """Run comprehensive NLP experiment.
        
        Args:
            dataset_name: Name of the dataset
            seed: Random seed
        
        Returns:
            Results dictionary
        """
        from src.interfaces.visualization import ComparisonReporter
        
        # Load dataset
        train_dataset, test_dataset = NLPDatasetLoader.load_dataset_by_name(dataset_name)
        
        if train_dataset is None:
            print(f"Failed to load dataset: {dataset_name}")
            return {}
        
        # Train classifiers
        classifier = UnifiedNLPClassifier(seed)
        results = classifier.train_all(
            train_dataset.texts,
            train_dataset.labels,
            test_dataset.texts,
            test_dataset.labels,
            train_dataset.class_names
        )
        
        # Generate report
        reporter = ComparisonReporter()
        report = reporter.generate_nlp_report(
            list(results.values()),
            dataset_name=dataset_name
        )
        reporter.print_nlp_summary(report)
        
        return results
