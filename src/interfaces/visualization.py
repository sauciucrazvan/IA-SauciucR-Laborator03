"""Advanced visualization and comparison tools for algorithms."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from src.interfaces.algorithm_interface import AlgorithmResult, ComparisonMetrics
from src.interfaces.nlp_classifiers import NLPClassificationResult
import json
from datetime import datetime


class AlgorithmVisualizer:
    """Visualization utilities for algorithm results."""
    
    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        """Initialize visualizer with chosen style."""
        try:
            plt.style.use(style)
        except:
            pass
        sns.set_palette("husl")
    
    def plot_tsp_route(self, distance_matrix: List[List[int]], 
                       route: List[int], cost: float,
                       algorithm_name: str = "TSP Solution",
                       save_path: Optional[str] = None) -> None:
        """Plot TSP route as a graph visualization.
        
        Args:
            distance_matrix: Distance matrix for the TSP
            route: Route to visualize
            cost: Total cost of the route
            algorithm_name: Name of the algorithm
            save_path: Optional path to save figure
        """
        # Generate random positions for nodes if not available
        n = len(distance_matrix)
        np.random.seed(42)
        positions = np.random.rand(n, 2) * 10
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot nodes
        ax.scatter(positions[:, 0], positions[:, 1], s=300, c='red', zorder=5, edgecolors='black', linewidth=2)
        
        # Label nodes
        for i, (x, y) in enumerate(positions):
            ax.annotate(str(i), (x, y), fontsize=10, ha='center', va='center',
                       fontweight='bold', color='white')
        
        # Plot route
        for i in range(len(route)):
            start = route[i]
            end = route[(i + 1) % len(route)]
            ax.plot([positions[start, 0], positions[end, 0]],
                   [positions[start, 1], positions[end, 1]],
                   'b-', linewidth=2, alpha=0.6)
        
        ax.set_title(f"{algorithm_name}\nTotal Cost: {cost:.2f}", fontsize=14, fontweight='bold')
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_convergence(self, results: List[AlgorithmResult],
                        save_path: Optional[str] = None) -> None:
        """Plot convergence curves for algorithms.
        
        Args:
            results: List of AlgorithmResult objects with convergence history
            save_path: Optional path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for result in results:
            if result.convergence_history:
                ax.plot(result.convergence_history, label=result.algorithm_name, linewidth=2, marker='.')
        
        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel("Best Cost Found", fontsize=12)
        ax.set_title("Algorithm Convergence Comparison", fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_algorithm_comparison(self, results: List[AlgorithmResult],
                                 metric: str = 'cost',
                                 save_path: Optional[str] = None) -> None:
        """Compare algorithms using bar charts.
        
        Args:
            results: List of AlgorithmResult objects
            metric: Metric to compare ('cost' or 'time')
            save_path: Optional path to save figure
        """
        algorithm_names = [r.algorithm_name for r in results]
        
        if metric == 'cost':
            values = [r.cost for r in results]
            ylabel = "Cost"
            title = "Algorithm Cost Comparison"
            color = 'coral'
        else:
            values = [r.execution_time for r in results]
            ylabel = "Execution Time (seconds)"
            title = "Algorithm Execution Time Comparison"
            color = 'skyblue'
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(algorithm_names, values, color=color, edgecolor='black', linewidth=2)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_cost_vs_time(self, results: List[AlgorithmResult],
                         save_path: Optional[str] = None) -> None:
        """Plot cost vs execution time scatter plot.
        
        Args:
            results: List of AlgorithmResult objects
            save_path: Optional path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for result in results:
            ax.scatter(result.execution_time, result.cost, s=300, 
                      label=result.algorithm_name, alpha=0.7, edgecolors='black', linewidth=2)
        
        ax.set_xlabel("Execution Time (seconds)", fontsize=12)
        ax.set_ylabel("Solution Cost", fontsize=12)
        ax.set_title("Solution Quality vs Execution Time", fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_nlp_confusion_matrix(self, true_labels: List[int],
                                 pred_labels: List[int],
                                 class_names: List[str],
                                 model_name: str = "NLP Model",
                                 save_path: Optional[str] = None) -> None:
        """Plot confusion matrix for NLP classification.
        
        Args:
            true_labels: True labels
            pred_labels: Predicted labels
            class_names: Names of classes
            model_name: Name of the model
            save_path: Optional path to save figure
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(true_labels, pred_labels)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names,
                   yticklabels=class_names, ax=ax, cbar_kws={'label': 'Count'})
        
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(f"{model_name} - Confusion Matrix", fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_nlp_classifier_comparison(self, results: List[NLPClassificationResult],
                                      save_path: Optional[str] = None) -> None:
        """Compare NLP classifiers using multiple metrics.
        
        Args:
            results: List of NLPClassificationResult objects
            save_path: Optional path to save figure
        """
        model_names = [r.model_name for r in results]
        accuracies = [r.accuracy for r in results]
        times = [r.training_time for r in results]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy comparison
        colors = ['#FF6B6B' if acc < 0.8 else '#4ECDC4' if acc < 0.9 else '#45B7D1' 
                 for acc in accuracies]
        bars1 = axes[0].bar(model_names, accuracies, color=colors, edgecolor='black', linewidth=2)
        axes[0].set_ylabel("Accuracy", fontsize=12)
        axes[0].set_title("Classifier Accuracy Comparison", fontsize=13, fontweight='bold')
        axes[0].set_ylim(0, 1.0)
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, val in zip(bars1, accuracies):
            axes[0].text(bar.get_x() + bar.get_width()/2., val,
                        f'{val:.3f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Training time comparison
        bars2 = axes[1].bar(model_names, times, color='skyblue', edgecolor='black', linewidth=2)
        axes[1].set_ylabel("Training Time (seconds)", fontsize=12)
        axes[1].set_title("Training Time Comparison", fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, val in zip(bars2, times):
            axes[1].text(bar.get_x() + bar.get_width()/2., val,
                        f'{val:.2f}s',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_nlp_metrics_heatmap(self, results: List[NLPClassificationResult],
                                save_path: Optional[str] = None) -> None:
        """Plot heatmap of precision, recall, F1 for each classifier.
        
        Args:
            results: List of NLPClassificationResult objects
            save_path: Optional path to save figure
        """
        model_names = [r.model_name for r in results]
        metrics_data = []
        
        for result in results:
            metrics_data.append([
                np.mean(result.precision),
                np.mean(result.recall),
                np.mean(result.f1_score)
            ])
        
        metrics_data = np.array(metrics_data)
        
        fig, ax = plt.subplots(figsize=(10, max(6, len(model_names) * 0.5)))
        sns.heatmap(metrics_data, annot=True, fmt='.3f', cmap='RdYlGn',
                   xticklabels=['Precision', 'Recall', 'F1-Score'],
                   yticklabels=model_names, ax=ax, cbar_kws={'label': 'Score'},
                   vmin=0, vmax=1)
        
        ax.set_title("NLP Classifier Performance Metrics (Macro Average)", 
                    fontsize=14, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_parameter_study(self, results_by_param: Dict[str, List[float]],
                            param_name: str,
                            save_path: Optional[str] = None) -> None:
        """Plot parameter sensitivity analysis.
        
        Args:
            results_by_param: Dictionary mapping parameter values to results
            param_name: Name of the parameter
            save_path: Optional path to save figure
        """
        param_values = list(results_by_param.keys())
        costs = list(results_by_param.values())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(param_values, costs, marker='o', linewidth=2, markersize=8, color='#FF6B6B')
        
        ax.set_xlabel(param_name, fontsize=12)
        ax.set_ylabel("Best Cost Found", fontsize=12)
        ax.set_title(f"Parameter Sensitivity Analysis: {param_name}", 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


class ComparisonReporter:
    """Generate comprehensive comparison reports."""
    
    @staticmethod
    def generate_tsp_report(results: List[AlgorithmResult],
                           problem_name: str = "TSP Problem",
                           output_path: Optional[str] = None) -> Dict[str, Any]:
        """Generate comprehensive TSP comparison report.
        
        Args:
            results: List of AlgorithmResult objects
            problem_name: Name of the problem
            output_path: Optional path to save JSON report
        
        Returns:
            Dictionary containing the report
        """
        comparison = ComparisonMetrics.compare_solutions(results)
        relative_perf = ComparisonMetrics.relative_performance(results)
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'problem_name': problem_name,
            'num_algorithms': len(results),
            'comparison_metrics': comparison,
            'relative_performance_percentage': relative_perf,
            'summary': {
                'best_algorithm': comparison['best_algorithm'],
                'best_cost': comparison['best_cost'],
                'worst_cost': comparison['worst_cost'],
                'avg_cost': comparison['avg_cost'],
                'cost_variance': float(np.var([r.cost for r in results])),
                'fastest_algorithm': comparison['fastest_algorithm'],
                'slowest_algorithm': max(results, key=lambda r: r.execution_time).algorithm_name,
                'total_exec_time': sum(r.execution_time for r in results)
            }
        }
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        return report
    
    @staticmethod
    def generate_nlp_report(results: List[NLPClassificationResult],
                           dataset_name: str = "NLP Dataset",
                           output_path: Optional[str] = None) -> Dict[str, Any]:
        """Generate comprehensive NLP comparison report.
        
        Args:
            results: List of NLPClassificationResult objects
            dataset_name: Name of the dataset
            output_path: Optional path to save JSON report
        
        Returns:
            Dictionary containing the report
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'dataset_name': dataset_name,
            'num_classifiers': len(results),
            'classifiers': {},
            'summary': {
                'best_classifier': max(results, key=lambda r: r.accuracy).model_name,
                'best_accuracy': max(r.accuracy for r in results),
                'worst_accuracy': min(r.accuracy for r in results),
                'avg_accuracy': np.mean([r.accuracy for r in results]),
                'accuracy_variance': float(np.var([r.accuracy for r in results])),
                'fastest_training': min(results, key=lambda r: r.training_time).model_name,
                'slowest_training': max(results, key=lambda r: r.training_time).model_name,
                'total_training_time': sum(r.training_time for r in results)
            }
        }
        
        for result in results:
            report['classifiers'][result.model_name] = result.to_dict()
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
        
        return report
    
    @staticmethod
    def print_tsp_summary(report: Dict[str, Any]) -> None:
        """Print TSP report summary to console."""
        summary = report['summary']
        
        print("\n" + "="*70)
        print(f"TSP ALGORITHM COMPARISON REPORT - {report['problem_name']}")
        print("="*70)
        print(f"\nBest Algorithm: {summary['best_algorithm']}")
        print(f"Best Cost: {summary['best_cost']:.2f}")
        print(f"Worst Cost: {summary['worst_cost']:.2f}")
        print(f"Average Cost: {summary['avg_cost']:.2f}")
        print(f"Cost Variance: {summary['cost_variance']:.2f}")
        print(f"\nFastest Algorithm: {summary['fastest_algorithm']}")
        print(f"Total Execution Time: {summary['total_exec_time']:.2f}s")
        print("\nRelative Performance (% above best):")
        for algo, perf in report['relative_performance_percentage'].items():
            print(f"  {algo:20s}: {perf:6.2f}%")
        print("="*70 + "\n")
    
    @staticmethod
    def print_nlp_summary(report: Dict[str, Any]) -> None:
        """Print NLP report summary to console."""
        summary = report['summary']
        
        print("\n" + "="*70)
        print(f"NLP CLASSIFIER COMPARISON REPORT - {report['dataset_name']}")
        print("="*70)
        print(f"\nBest Classifier: {summary['best_classifier']}")
        print(f"Best Accuracy: {summary['best_accuracy']:.4f}")
        print(f"Worst Accuracy: {summary['worst_accuracy']:.4f}")
        print(f"Average Accuracy: {summary['avg_accuracy']:.4f}")
        print(f"Accuracy Variance: {summary['accuracy_variance']:.6f}")
        print(f"\nFastest Training: {summary['fastest_training']}")
        print(f"Slowest Training: {summary['slowest_training']}")
        print(f"Total Training Time: {summary['total_training_time']:.2f}s")
        print("\nDetailed Results:")
        print(f"{'Classifier':<25} {'Accuracy':>10} {'P/R/F1':>20} {'Time':>10}")
        print("-"*70)
        
        for clf_name, metrics in report['classifiers'].items():
            acc = metrics['accuracy']
            p = metrics['macro_precision']
            r = metrics['macro_recall']
            f = metrics['macro_f1']
            t = metrics['training_time']
            print(f"{clf_name:<25} {acc:>10.4f} {p:.3f}/{r:.3f}/{f:.3f}   {t:>10.2f}s")
        
        print("="*70 + "\n")
