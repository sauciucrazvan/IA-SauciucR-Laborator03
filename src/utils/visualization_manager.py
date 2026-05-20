import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import plotly.graph_objects as go
import plotly.express as px


class VisualizationManager:
    
    @staticmethod
    def plot_tsp_routes(positions, routes, costs, titles, figsize=(15, 5)):
        num_routes = len(routes)
        fig, axes = plt.subplots(1, num_routes, figsize=figsize)
        
        if num_routes == 1:
            axes = [axes]
        
        for idx, (route, cost, title) in enumerate(zip(routes, costs, titles)):
            ax = axes[idx]
            
            for i in range(len(route)):
                start = route[i]
                end = route[(i + 1) % len(route)]
                ax.plot([positions[start, 0], positions[end, 0]],
                       [positions[start, 1], positions[end, 1]], 'b-', alpha=0.5, linewidth=2)
            
            ax.scatter(positions[:, 0], positions[:, 1], s=300, c='red', zorder=5, edgecolors='darkred', linewidth=2)
            
            for i, pos in enumerate(positions):
                ax.annotate(str(i), pos, ha='center', va='center', 
                           color='white', fontweight='bold', fontsize=10)
            
            ax.set_title(f'{title}\nCost: {cost}', fontsize=12, fontweight='bold')
            ax.axis('off')
            ax.set_aspect('equal')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_convergence_comparison(convergence_data, titles, figsize=(12, 5)):
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for conv, title, color in zip(convergence_data, titles, colors):
            ax.plot(conv, label=title, linewidth=2, color=color, marker='o', markersize=4)
        
        ax.set_xlabel('Iteration', fontsize=11, fontweight='bold')
        ax.set_ylabel('Best Cost Found', fontsize=11, fontweight='bold')
        ax.set_title('Algorithm Convergence Comparison', fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_algorithm_comparison_bars(results, figsize=(14, 5)):
        algorithms = list(results.keys())
        costs = [results[a].get('cost', 0) for a in algorithms]
        times = [results[a].get('time', 0) for a in algorithms]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(algorithms)]
        
        bars1 = ax1.bar(algorithms, costs, color=colors, edgecolor='black', linewidth=1.5)
        ax1.set_ylabel('Cost', fontsize=11, fontweight='bold')
        ax1.set_title('TSP Solution Quality', fontsize=12, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        for bar, cost in zip(bars1, costs):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(cost)}', ha='center', va='bottom', fontweight='bold')
        
        bars2 = ax2.bar(algorithms, times, color=colors, edgecolor='black', linewidth=1.5)
        ax2.set_ylabel('Time (seconds)', fontsize=11, fontweight='bold')
        ax2.set_title('Algorithm Execution Time', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        for bar, time in zip(bars2, times):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{time:.3f}s', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_classifier_comparison_bars(results, figsize=(14, 5)):
        classifiers = list(results.keys())
        accuracies = [results[c]['accuracy'] for c in classifiers]
        times = [results[c]['time'] for c in classifiers]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(classifiers)]
        
        bars1 = ax1.bar(classifiers, accuracies, color=colors, edgecolor='black', linewidth=1.5)
        ax1.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax1.set_title('Classifier Performance', fontsize=12, fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        
        for bar, acc in zip(bars1, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        bars2 = ax2.bar(classifiers, times, color=colors, edgecolor='black', linewidth=1.5)
        ax2.set_ylabel('Time (seconds)', fontsize=11, fontweight='bold')
        ax2.set_title('Classifier Training Time', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        for bar, time in zip(bars2, times):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{time:.2f}s', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_confusion_matrix_advanced(cm, categories, figsize=(8, 7)):
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(cm, cmap='Blues', aspect='auto')
        
        ax.set_xticks(range(len(categories)))
        ax.set_yticks(range(len(categories)))
        ax.set_xticklabels(categories, rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels(categories, fontsize=10)
        
        max_val = cm.max()
        
        for i in range(len(categories)):
            for j in range(len(categories)):
                text_color = 'white' if cm[i, j] > max_val / 2 else 'black'
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                       color=text_color, fontweight='bold', fontsize=12)
        
        ax.set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=11, fontweight='bold')
        ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count', fontsize=10)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_parameter_study(param_values, accuracies, param_name, figsize=(10, 5)):
        fig, ax = plt.subplots(figsize=figsize)
        
        x_labels = [str(v) for v in param_values]
        
        ax.plot(range(len(param_values)), accuracies, marker='o', markersize=10, 
               linewidth=2.5, color='#1f77b4', label='Accuracy')
        
        ax.fill_between(range(len(param_values)), accuracies, alpha=0.3, color='#1f77b4')
        
        ax.set_xticks(range(len(param_values)))
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_xlabel(param_name, fontsize=11, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title(f'Parameter Study: {param_name}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])
        
        for i, (x, y) in enumerate(zip(range(len(param_values)), accuracies)):
            ax.text(x, y + 0.02, f'{y:.3f}', ha='center', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_heatmap_parameters(ngram_values, feature_values, accuracies_matrix, figsize=(10, 6)):
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(accuracies_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        ax.set_xticks(range(len(feature_values)))
        ax.set_yticks(range(len(ngram_values)))
        ax.set_xticklabels([str(v) for v in feature_values], fontsize=10)
        ax.set_yticklabels([str(v) for v in ngram_values], fontsize=10)
        
        ax.set_xlabel('max_features', fontsize=11, fontweight='bold')
        ax.set_ylabel('ngram_range', fontsize=11, fontweight='bold')
        ax.set_title('Parameter Heatmap - Accuracy', fontsize=12, fontweight='bold')
        
        for i in range(len(ngram_values)):
            for j in range(len(feature_values)):
                text_color = 'white' if accuracies_matrix[i, j] > 0.5 else 'black'
                ax.text(j, i, f'{accuracies_matrix[i, j]:.3f}', ha='center', va='center',
                       color=text_color, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Accuracy', fontsize=10)
        
        plt.tight_layout()
        return fig


class ReportGenerator:
    @staticmethod
    def generate_tsp_report(solver_results, output_dir='results/'):
        import json
        from pathlib import Path
        
        Path(output_dir).mkdir(exist_ok=True)
        
        report = {
            'type': 'TSP Performance Report',
            'timestamp': __import__('time').strftime('%Y-%m-%d %H:%M:%S'),
            'algorithms': {}
        }
        
        for algo, data in solver_results.items():
            report['algorithms'][algo] = {
                'cost': int(data.get('cost', 0)),
                'time': float(data.get('time', 0)),
                'solution': data.get('traseu', [])
            }
        
        with open(Path(output_dir) / 'tsp_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        return report
    
    @staticmethod
    def generate_nlp_report(classifier_results, output_dir='results/'):
        import json
        from pathlib import Path
        
        Path(output_dir).mkdir(exist_ok=True)
        
        report = {
            'type': 'NLP Classification Report',
            'timestamp': __import__('time').strftime('%Y-%m-%d %H:%M:%S'),
            'classifiers': {}
        }
        
        for clf, data in classifier_results.items():
            report['classifiers'][clf] = {
                'accuracy': float(data.get('accuracy', 0)),
                'time': float(data.get('time', 0))
            }
        
        with open(Path(output_dir) / 'nlp_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        return report
