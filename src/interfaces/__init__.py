"""Unified algorithm interfaces for TSP, NLP, and optimization problems.

This package provides abstract base classes and concrete implementations
for various optimization and classification algorithms.
"""

from src.interfaces.algorithm_interface import (
    Algorithm,
    AlgorithmResult,
    AlgorithmCategory,
    ParameterGrid,
    NLPModel,
    ComparisonMetrics
)

from src.interfaces.tsp_algorithms import (
    TSPBacktrackingAlgorithm,
    TSPNearestNeighborAlgorithm,
    TSPHillClimbingAlgorithm,
    TSPSimulatedAnnealingAlgorithm,
    TSPGeneticAlgorithm
)

from src.interfaces.nlp_classifiers import (
    NaiveBayesNLPClassifier,
    SVMNLPClassifier,
    LogisticRegressionNLPClassifier,
    RandomForestNLPClassifier,
    GradientBoostingNLPClassifier,
    NLPClassificationResult
)

from src.interfaces.nlp_datasets import (
    NLPDatasetLoader,
    TextDataset
)

from src.interfaces.visualization import (
    AlgorithmVisualizer,
    ComparisonReporter
)

from src.interfaces.unified_solver import (
    UnifiedTSPSolver,
    UnifiedNLPClassifier,
    DatasetManager,
    ExperimentRunner
)

__all__ = [
    # Base classes
    'Algorithm',
    'NLPModel',
    'AlgorithmResult',
    'AlgorithmCategory',
    'ParameterGrid',
    'ComparisonMetrics',
    
    # TSP Algorithms
    'TSPBacktrackingAlgorithm',
    'TSPNearestNeighborAlgorithm',
    'TSPHillClimbingAlgorithm',
    'TSPSimulatedAnnealingAlgorithm',
    'TSPGeneticAlgorithm',
    
    # NLP Classifiers
    'NaiveBayesNLPClassifier',
    'SVMNLPClassifier',
    'LogisticRegressionNLPClassifier',
    'RandomForestNLPClassifier',
    'GradientBoostingNLPClassifier',
    'NLPClassificationResult',
    
    # Datasets
    'NLPDatasetLoader',
    'TextDataset',
    
    # Visualization and Reporting
    'AlgorithmVisualizer',
    'ComparisonReporter',
    
    # Unified Solvers
    'UnifiedTSPSolver',
    'UnifiedNLPClassifier',
    'DatasetManager',
    'ExperimentRunner'
]

__version__ = '1.0.0'
