"""Comprehensive examples demonstrating the unified algorithm interface.

This script showcases:
1. Using individual TSP algorithms
2. Using unified TSP solver
3. Using individual NLP classifiers
4. Using unified NLP classifier
5. Parameter tuning
6. Advanced visualizations
7. Comparison and reporting
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.interfaces import (
    # Base classes
    Algorithm, AlgorithmCategory, ParameterGrid,
    # TSP
    TSPBacktrackingAlgorithm, TSPHillClimbingAlgorithm,
    TSPSimulatedAnnealingAlgorithm, TSPGeneticAlgorithm,
    # NLP
    NaiveBayesNLPClassifier, SVMNLPClassifier, LogisticRegressionNLPClassifier,
    # Unified
    UnifiedTSPSolver, UnifiedNLPClassifier, DatasetManager,
    # Visualization
    AlgorithmVisualizer, ComparisonReporter,
    # Datasets
    NLPDatasetLoader
)
from src.utils.io_utils import citeste_matrice


def example_1_single_tsp_algorithm():
    """Example 1: Using a single TSP algorithm."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Single TSP Algorithm (Hill Climbing)")
    print("="*70 + "\n")
    
    # Load TSP problem
    n, distance_matrix = citeste_matrice("example_tsp_10.txt")
    print(f"Loaded TSP problem with {n} cities")
    
    # Create algorithm
    hc = TSPHillClimbingAlgorithm(seed=42)
    
    # Configure parameters
    hc.set_parameters(num_restarts=20, max_iterations=3000)
    
    # Solve
    result = hc.solve(distance_matrix)
    
    print(f"\nResult:")
    print(f"  Algorithm: {result.algorithm_name}")
    print(f"  Solution Cost: {result.cost:.2f}")
    print(f"  Execution Time: {result.execution_time:.4f}s")
    print(f"  Iterations: {result.iterations}")
    print(f"  Route: {result.solution[:5]}... (showing first 5 cities)")


def example_2_unified_tsp_solver():
    """Example 2: Using unified TSP solver for all algorithms."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Unified TSP Solver (All Algorithms)")
    print("="*70 + "\n")
    
    # Load problem
    n, distance_matrix = citeste_matrice("example_tsp_10.txt")
    
    # Create solver
    solver = UnifiedTSPSolver(seed=42)
    
    # Solve with all algorithms
    print("Solving with all available algorithms...\n")
    results = solver.solve_all(distance_matrix)
    
    # Print results
    print(f"\nResults Summary:")
    print(f"{'Algorithm':<15} {'Cost':>10} {'Time (s)':>12}")
    print("-"*40)
    for algo, result in sorted(results.items(), key=lambda x: x[1].cost):
        print(f"{algo:<15} {result.cost:>10.2f} {result.execution_time:>12.4f}")
    
    # Find best
    best = min(results.values(), key=lambda r: r.cost)
    print(f"\nBest algorithm: {best.algorithm_name} (Cost: {best.cost:.2f})")


def example_3_single_nlp_classifier():
    """Example 3: Using a single NLP classifier."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Single NLP Classifier (SVM)")
    print("="*70 + "\n")
    
    # Load dataset
    print("Loading dataset...")
    train_dataset, test_dataset = NLPDatasetLoader.load_20newsgroups_extended()
    
    # Create classifier
    svm = SVMNLPClassifier(seed=42)
    
    # Configure parameters
    svm.set_parameters(ngram_range=(1, 2), max_features=5000, C=1.0)
    
    # Train
    print(f"Training SVM on {len(train_dataset.texts)} samples...")
    svm.train(train_dataset.texts, train_dataset.labels)
    
    # Predict
    print(f"Predicting on {len(test_dataset.texts)} test samples...")
    predictions = svm.predict(test_dataset.texts)
    
    # Evaluate
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(test_dataset.labels, predictions)
    
    print(f"\nResults:")
    print(f"  Classifier: SVM")
    print(f"  Dataset: 20 Newsgroups")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Training Time: {svm.training_time:.2f}s")


def example_4_unified_nlp_classifier():
    """Example 4: Using unified NLP classifier for all models."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Unified NLP Classifier (All Models)")
    print("="*70 + "\n")
    
    # Load dataset
    print("Loading IMDB dataset...")
    train_dataset, test_dataset = NLPDatasetLoader.load_imdb_sentiment()
    
    if train_dataset is None:
        print("Failed to load dataset")
        return
    
    # Create unified classifier
    classifier = UnifiedNLPClassifier(seed=42)
    
    # Train all models
    print(f"Training all classifiers on {len(train_dataset.texts)} samples...\n")
    results = classifier.train_all(
        train_dataset.texts,
        train_dataset.labels,
        test_dataset.texts,
        test_dataset.labels,
        train_dataset.class_names
    )
    
    # Print results
    print(f"\nResults Summary:")
    print(f"{'Model':<15} {'Accuracy':>10} {'Time (s)':>12}")
    print("-"*40)
    for model, result in sorted(results.items(), key=lambda x: x[1].accuracy, reverse=True):
        print(f"{model:<15} {result.accuracy:>10.4f} {result.training_time:>12.2f}")


def example_5_parameter_tuning():
    """Example 5: Parameter tuning for TSP algorithm."""
    print("\n" + "="*70)
    print("EXAMPLE 5: TSP Parameter Tuning (Simulated Annealing)")
    print("="*70 + "\n")
    
    # Load problem
    n, distance_matrix = citeste_matrice("example_tsp_10.txt")
    
    # Create algorithm
    sa = TSPSimulatedAnnealingAlgorithm(seed=42)
    
    # Define parameter grid
    param_grid = ParameterGrid({
        'initial_temp': [100, 500, 1000],
        'cooling_rate': [0.90, 0.95, 0.99]
    })
    
    print(f"Tuning SA with {len(param_grid.generate_combinations())} combinations...\n")
    
    # Perform tuning
    best_params, all_results = sa.tune_parameters(distance_matrix, param_grid)
    
    # Print results
    print(f"Best parameters: {best_params}")
    print(f"Best cost: {min(r.cost for r in all_results):.2f}")
    
    print(f"\nAll results:")
    print(f"{'T0':>6} {'Alpha':>8} {'Cost':>10}")
    print("-"*25)
    for result in sorted(all_results, key=lambda r: r.cost)[:5]:
        t0 = result.metadata.get('initial_temp', '?')
        alpha = result.metadata.get('cooling_rate', '?')
        print(f"{t0:>6.0f} {alpha:>8.2f} {result.cost:>10.2f}")


def example_6_visualizations():
    """Example 6: Creating visualizations."""
    print("\n" + "="*70)
    print("EXAMPLE 6: Visualizations")
    print("="*70 + "\n")
    
    # Load and solve problem
    n, distance_matrix = citeste_matrice("example_tsp_10.txt")
    
    solver = UnifiedTSPSolver(seed=42)
    results = solver.solve_all(distance_matrix)
    
    # Create visualizer
    visualizer = AlgorithmVisualizer()
    
    # Plot comparisons
    print("Generating comparison visualizations...")
    
    # Cost comparison
    print("  - Cost comparison chart")
    visualizer.plot_algorithm_comparison(list(results.values()), metric='cost')
    
    # Time comparison
    print("  - Execution time chart")
    visualizer.plot_algorithm_comparison(list(results.values()), metric='time')
    
    # Cost vs Time
    print("  - Cost vs Time scatter plot")
    visualizer.plot_cost_vs_time(list(results.values()))
    
    # Convergence curves
    print("  - Convergence curves")
    visualizer.plot_convergence(list(results.values()))


def example_7_comprehensive_reporting():
    """Example 7: Comprehensive reporting."""
    print("\n" + "="*70)
    print("EXAMPLE 7: Comprehensive Reporting")
    print("="*70 + "\n")
    
    # Load and solve
    n, distance_matrix = citeste_matrice("example_tsp_10.txt")
    solver = UnifiedTSPSolver(seed=42)
    results = solver.solve_all(distance_matrix)
    
    # Generate report
    reporter = ComparisonReporter()
    report = reporter.generate_tsp_report(
        list(results.values()),
        problem_name="example_tsp_10"
    )
    
    # Print summary
    reporter.print_tsp_summary(report)
    
    # Save to file
    import json
    report_path = "tsp_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"✓ Report saved to {report_path}")


def example_8_custom_nlp_parameters():
    """Example 8: Custom NLP parameters."""
    print("\n" + "="*70)
    print("EXAMPLE 8: Custom NLP Parameters")
    print("="*70 + "\n")
    
    # Get dataset
    print("Loading AG News dataset...")
    train_dataset, test_dataset = NLPDatasetLoader.load_ag_news_extended()
    
    if train_dataset is None:
        print("Failed to load dataset")
        return
    
    # Create and configure NB classifier
    nb = NaiveBayesNLPClassifier(seed=42)
    
    # Test different parameter combinations
    configs = [
        {'ngram_range': (1, 1), 'alpha': 0.1},
        {'ngram_range': (1, 2), 'alpha': 1.0},
        {'ngram_range': (1, 3), 'alpha': 10.0},
    ]
    
    print(f"\nTesting {len(configs)} configurations:\n")
    print(f"{'Config':<30} {'Accuracy':>10}")
    print("-"*42)
    
    results = []
    for config in configs:
        nb.set_parameters(**config)
        nb.train(train_dataset.texts, train_dataset.labels)
        predictions = nb.predict(test_dataset.texts)
        
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(test_dataset.labels, predictions)
        results.append((config, accuracy))
        
        config_str = f"n={config['ngram_range']}, α={config['alpha']}"
        print(f"{config_str:<30} {accuracy:>10.4f}")
    
    best_config, best_accuracy = max(results, key=lambda x: x[1])
    print(f"\nBest configuration: {best_config} (Accuracy: {best_accuracy:.4f})")


def example_9_dataset_exploration():
    """Example 9: Exploring available datasets."""
    print("\n" + "="*70)
    print("EXAMPLE 9: Available NLP Datasets")
    print("="*70 + "\n")
    
    # Show available datasets
    DatasetManager.list_datasets()
    
    # Load and explore one
    print("\nExploring IMDB dataset:")
    train_dataset, test_dataset = NLPDatasetLoader.load_imdb_sentiment()
    
    if train_dataset:
        print(f"  Training samples: {len(train_dataset.texts)}")
        print(f"  Test samples: {len(test_dataset.texts)}")
        print(f"  Classes: {train_dataset.class_names}")
        print(f"  Sample text: {train_dataset.texts[0][:100]}...")


def example_10_integrated_experiment():
    """Example 10: Integrated TSP and NLP experiment."""
    print("\n" + "="*70)
    print("EXAMPLE 10: Integrated Multi-Algorithm Experiment")
    print("="*70 + "\n")
    
    # TSP Part
    print("Part 1: TSP Optimization\n")
    print("-" * 50)
    
    n, distance_matrix = citeste_matrice("example_tsp_10.txt")
    solver = UnifiedTSPSolver(seed=42)
    
    tsp_results = {}
    for algo in ['NN', 'HC', 'SA', 'GA']:
        try:
            result = solver.solve_with_algorithm(distance_matrix, algo)
            tsp_results[algo] = result
            print(f"✓ {algo}: Cost = {result.cost:.2f}")
        except Exception as e:
            print(f"✗ {algo}: {e}")
    
    # NLP Part
    print("\nPart 2: NLP Classification\n")
    print("-" * 50)
    
    train_dataset, test_dataset = NLPDatasetLoader.load_20newsgroups_extended()
    classifier = UnifiedNLPClassifier(seed=42)
    
    nlp_results = {}
    for model in ['NB', 'SVM', 'LR']:
        try:
            model_obj = classifier.models[model]
            model_obj.train(train_dataset.texts, train_dataset.labels)
            predictions = model_obj.predict(test_dataset.texts)
            
            from sklearn.metrics import accuracy_score
            accuracy = accuracy_score(test_dataset.labels, predictions)
            nlp_results[model] = accuracy
            print(f"✓ {model}: Accuracy = {accuracy:.4f}")
        except Exception as e:
            print(f"✗ {model}: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if tsp_results:
        best_tsp = min(tsp_results.items(), key=lambda x: x[1].cost)
        print(f"\nBest TSP algorithm: {best_tsp[0]} (Cost: {best_tsp[1].cost:.2f})")
    
    if nlp_results:
        best_nlp = max(nlp_results.items(), key=lambda x: x[1])
        print(f"Best NLP classifier: {best_nlp[0]} (Accuracy: {best_nlp[1]:.4f})")


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("COMPREHENSIVE ALGORITHM INTERFACE EXAMPLES")
    print("="*70)
    print("\nThis script demonstrates the new unified algorithm interfaces")
    print("for TSP, NLP, and optimization problems.")
    
    examples = [
        ("Single TSP Algorithm", example_1_single_tsp_algorithm),
        ("Unified TSP Solver", example_2_unified_tsp_solver),
        ("Single NLP Classifier", example_3_single_nlp_classifier),
        ("Unified NLP Classifier", example_4_unified_nlp_classifier),
        ("Parameter Tuning", example_5_parameter_tuning),
        ("Visualizations", example_6_visualizations),
        ("Comprehensive Reporting", example_7_comprehensive_reporting),
        ("Custom NLP Parameters", example_8_custom_nlp_parameters),
        ("Dataset Exploration", example_9_dataset_exploration),
        ("Integrated Experiment", example_10_integrated_experiment),
    ]
    
    # Run examples
    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"\n✗ Error in example: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
