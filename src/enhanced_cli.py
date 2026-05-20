"""Enhanced CLI for comprehensive algorithm testing and comparison.

Provides command-line interface for:
- TSP problem solving with multiple algorithms
- NLP classification with various models
- Parameter tuning and sensitivity analysis
- Report generation and visualization
"""

import argparse
import sys
import time
from typing import Optional, List
from pathlib import Path

# Add parent directory to path to import src module
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.interfaces import (
    UnifiedTSPSolver,
    UnifiedNLPClassifier,
    DatasetManager,
    ExperimentRunner,
    AlgorithmVisualizer,
    ComparisonReporter,
    NLPDatasetLoader
)
from src.utils.io_utils import citeste_matrice


class CLIApplication:
    """Main CLI application for algorithm testing."""
    
    def __init__(self):
        self.parser = self._create_parser()
    
    def _create_parser(self) -> argparse.ArgumentParser:
        """Create argument parser."""
        parser = argparse.ArgumentParser(
            description="Unified Algorithm Testing and Comparison Platform",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Solve TSP with all algorithms
  python enhanced_cli.py tsp-solve --file example_tsp_10.txt
  
  # Solve TSP with specific algorithm
  python enhanced_cli.py tsp-solve --file example_tsp_10.txt --algorithms HC SA GA
  
  # Run NLP classification experiment
  python enhanced_cli.py nlp-experiment --dataset imdb
  
  # List available NLP datasets
  python enhanced_cli.py nlp-datasets
  
  # Tune parameters for an algorithm
  python enhanced_cli.py tsp-tune --file example_tsp_10.txt --algorithm HC
            """
        )
        
        subparsers = parser.add_subparsers(dest='command', help='Command to execute')
        
        # TSP Commands
        tsp_parser = subparsers.add_parser('tsp-solve', help='Solve TSP problem')
        tsp_parser.add_argument('--file', required=True, help='TSP input file')
        tsp_parser.add_argument('--algorithms', nargs='+', default=['BKT', 'NN', 'HC', 'SA', 'GA'],
                               help='Algorithms to use (BKT, NN, HC, SA, GA)')
        tsp_parser.add_argument('--seed', type=int, default=42, help='Random seed')
        tsp_parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
        tsp_parser.add_argument('--report', help='Save report to JSON file')
        
        tsp_tune = subparsers.add_parser('tsp-tune', help='Tune TSP algorithm parameters')
        tsp_tune.add_argument('--file', required=True, help='TSP input file')
        tsp_tune.add_argument('--algorithm', required=True, choices=['HC', 'SA', 'GA'],
                             help='Algorithm to tune')
        tsp_tune.add_argument('--param', required=True, help='Parameter to tune')
        tsp_tune.add_argument('--values', nargs='+', required=True, help='Parameter values to test')
        tsp_tune.add_argument('--seed', type=int, default=42, help='Random seed')
        
        # NLP Commands
        nlp_exp = subparsers.add_parser('nlp-experiment', help='Run NLP classification experiment')
        nlp_exp.add_argument('--dataset', default='imdb', help='Dataset to use')
        nlp_exp.add_argument('--models', nargs='+', default=['NB', 'SVM', 'LR', 'RF', 'GB'],
                            help='Models to use')
        nlp_exp.add_argument('--seed', type=int, default=42, help='Random seed')
        nlp_exp.add_argument('--visualize', action='store_true', help='Generate visualizations')
        nlp_exp.add_argument('--report', help='Save report to JSON file')
        
        nlp_tune = subparsers.add_parser('nlp-tune', help='Tune NLP model parameters')
        nlp_tune.add_argument('--dataset', required=True, help='Dataset to use')
        nlp_tune.add_argument('--model', required=True, choices=['NB', 'SVM', 'LR', 'RF', 'GB'],
                             help='Model to tune')
        nlp_tune.add_argument('--param', required=True, help='Parameter to tune')
        nlp_tune.add_argument('--seed', type=int, default=42, help='Random seed')
        
        nlp_data = subparsers.add_parser('nlp-datasets', help='List available datasets')
        
        # Info Commands
        tsp_params = subparsers.add_parser('tsp-params', help='Show TSP algorithm parameters')
        tsp_params.add_argument('--algorithm', help='Specific algorithm (default: all)')
        
        nlp_params = subparsers.add_parser('nlp-params', help='Show NLP model parameters')
        nlp_params.add_argument('--model', help='Specific model (default: all)')
        
        return parser
    
    def handle_tsp_solve(self, args) -> None:
        """Handle TSP solving command."""
        print(f"\n{'='*70}")
        print("TSP PROBLEM SOLVING")
        print(f"{'='*70}\n")
        
        # Load TSP problem
        try:
            n, distance_matrix = citeste_matrice(args.file)
            print(f"✓ Loaded TSP problem: {n} cities from {args.file}\n")
        except Exception as e:
            print(f"✗ Error loading TSP file: {e}")
            return
        
        # Solve with selected algorithms
        solver = UnifiedTSPSolver(args.seed)
        results = {}
        
        for algo in args.algorithms:
            if algo not in solver.algorithms:
                print(f"✗ Unknown algorithm: {algo}")
                continue
            
            print(f"Running {algo}...", end=" ", flush=True)
            try:
                start = time.time()
                result = solver.solve_with_algorithm(distance_matrix, algo)
                elapsed = time.time() - start
                print(f"✓ Cost={result.cost:.2f}, Time={elapsed:.4f}s")
                results[algo] = result
            except Exception as e:
                print(f"✗ Failed: {e}")
        
        # Generate report
        if results:
            print(f"\n{'='*70}")
            reporter = ComparisonReporter()
            report = reporter.generate_tsp_report(
                list(results.values()),
                problem_name=Path(args.file).stem
            )
            reporter.print_tsp_summary(report)
            
            if args.report:
                reporter.generate_tsp_report(
                    list(results.values()),
                    problem_name=Path(args.file).stem,
                    output_path=args.report
                )
                print(f"✓ Report saved to {args.report}")
            
            if args.visualize:
                visualizer = AlgorithmVisualizer()
                visualizer.plot_algorithm_comparison(list(results.values()), metric='cost')
                visualizer.plot_cost_vs_time(list(results.values()))
                if any(r.convergence_history for r in results.values()):
                    visualizer.plot_convergence(list(results.values()))
    
    def handle_nlp_experiment(self, args) -> None:
        """Handle NLP experiment command."""
        print(f"\n{'='*70}")
        print("NLP CLASSIFICATION EXPERIMENT")
        print(f"{'='*70}\n")
        
        # Load dataset
        print(f"Loading {args.dataset} dataset...", end=" ", flush=True)
        train_dataset, test_dataset = NLPDatasetLoader.load_dataset_by_name(args.dataset)
        
        if train_dataset is None:
            print(f"✗ Failed to load dataset")
            return
        
        print(f"✓ Loaded {len(train_dataset.texts)} training samples\n")
        
        # Train models
        classifier = UnifiedNLPClassifier(args.seed)
        results = {}
        
        for model in args.models:
            if model not in classifier.models:
                print(f"✗ Unknown model: {model}")
                continue
            
            print(f"Training {model}...", end=" ", flush=True)
            try:
                result = classifier.models[model]
                start_time = time.time()
                result.train(train_dataset.texts, train_dataset.labels)
                training_time = time.time() - start_time
                
                predictions = result.predict(test_dataset.texts)
                
                from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
                
                accuracy = accuracy_score(test_dataset.labels, predictions)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    test_dataset.labels, predictions, average=None, zero_division=0
                )
                cm = confusion_matrix(test_dataset.labels, predictions)
                
                from src.interfaces.nlp_classifiers import NLPClassificationResult
                
                nlp_result = NLPClassificationResult(
                    model_name=model,
                    accuracy=accuracy,
                    precision=list(precision),
                    recall=list(recall),
                    f1_score=list(f1),
                    training_time=training_time,
                    predictions=list(predictions),
                    true_labels=test_dataset.labels,
                    confusion_mat=cm,
                    num_classes=len(test_dataset.class_names)
                )
                
                results[model] = nlp_result
                print(f"✓ Accuracy={accuracy:.4f}, Time={training_time:.2f}s")
            except Exception as e:
                print(f"✗ Failed: {e}")
        
        # Generate report
        if results:
            print(f"\n{'='*70}")
            reporter = ComparisonReporter()
            report = reporter.generate_nlp_report(
                list(results.values()),
                dataset_name=args.dataset
            )
            reporter.print_nlp_summary(report)
            
            if args.report:
                reporter.generate_nlp_report(
                    list(results.values()),
                    dataset_name=args.dataset,
                    output_path=args.report
                )
                print(f"✓ Report saved to {args.report}")
            
            if args.visualize:
                visualizer = AlgorithmVisualizer()
                visualizer.plot_nlp_classifier_comparison(list(results.values()))
                visualizer.plot_nlp_metrics_heatmap(list(results.values()))
    
    def handle_nlp_datasets(self, args) -> None:
        """Handle NLP datasets listing command."""
        DatasetManager.list_datasets()
    
    def handle_tsp_params(self, args) -> None:
        """Handle TSP parameters display."""
        solver = UnifiedTSPSolver()
        
        if args.algorithm:
            if args.algorithm not in solver.algorithms:
                print(f"Unknown algorithm: {args.algorithm}")
                return
            params = solver.get_algorithm_parameters(args.algorithm)
            print(f"\nParameters for {args.algorithm}:")
            self._print_params(params)
        else:
            all_params = solver.get_all_parameters()
            print("\nTSP Algorithm Parameters:")
            for algo, params in all_params.items():
                print(f"\n{algo}:")
                self._print_params(params)
    
    def handle_nlp_params(self, args) -> None:
        """Handle NLP parameters display."""
        classifier = UnifiedNLPClassifier()
        
        if args.model:
            if args.model not in classifier.models:
                print(f"Unknown model: {args.model}")
                return
            params = classifier.get_model_parameters(args.model)
            print(f"\nParameters for {args.model}:")
            self._print_params(params)
        else:
            all_params = classifier.get_all_parameters()
            print("\nNLP Model Parameters:")
            for model, params in all_params.items():
                print(f"\n{model}:")
                self._print_params(params)
    
    @staticmethod
    def _print_params(params: dict) -> None:
        """Print parameters in a nice format."""
        for param_name, spec in params.items():
            print(f"  {param_name}:")
            print(f"    Type: {spec['type']}")
            print(f"    Default: {spec['default']}")
            print(f"    Description: {spec['description']}")
            if 'min' in spec:
                print(f"    Range: [{spec['min']}, {spec['max']}]")
            if 'choices' in spec:
                print(f"    Choices: {spec['choices']}")
    
    def run(self, args=None) -> int:
        """Run the CLI application.
        
        Args:
            args: Command line arguments (default: sys.argv[1:])
        
        Returns:
            Exit code
        """
        parsed_args = self.parser.parse_args(args)
        
        if not parsed_args.command:
            self.parser.print_help()
            return 0
        
        try:
            if parsed_args.command == 'tsp-solve':
                self.handle_tsp_solve(parsed_args)
            elif parsed_args.command == 'nlp-experiment':
                self.handle_nlp_experiment(parsed_args)
            elif parsed_args.command == 'nlp-datasets':
                self.handle_nlp_datasets(parsed_args)
            elif parsed_args.command == 'tsp-params':
                self.handle_tsp_params(parsed_args)
            elif parsed_args.command == 'nlp-params':
                self.handle_nlp_params(parsed_args)
            else:
                self.parser.print_help()
                return 1
            
            return 0
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
            return 1
        except Exception as e:
            print(f"\n✗ Error: {e}")
            import traceback
            traceback.print_exc()
            return 1


def main():
    """Main entry point."""
    app = CLIApplication()
    exit_code = app.run()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
