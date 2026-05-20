# AI Lab - Comprehensive Algorithm Solver

Interactive Tkinter application for solving TSP and NLP classification problems with multiple algorithms, parametrization, and advanced visualizations.

## Features

### TSP Algorithms
- **Backtracking (BKT)**: Exact exponential solution
- **Nearest Neighbor (NN)**: Greedy heuristic
- **Hill Climbing (HC)**: Local search with random restarts
- **Simulated Annealing (SA)**: Metaheuristic with temperature control
- **Genetic Algorithm (GA)**: Population-based metaheuristic

### NLP Classification
- **Multiple Datasets**: 20 Newsgroups, IMDB Reviews, AG News, Yelp Sentiment
- **Classifiers**: Naive Bayes, SVM, Logistic Regression, Random Forest
- **Parameter Tuning**: ngram_range, max_features
- **Metrics**: Accuracy, confusion matrix, classification reports

### Visualizations
- TSP route visualization with cost display
- Algorithm comparison charts (cost vs time)
- Classifier performance analysis
- Convergence curves for iterative algorithms
- Confusion matrices with color-coded cells
- Parameter study heatmaps

### Analysis Tools
- Compare all algorithms on same problem
- Performance benchmarking
- Report generation (JSON export)
- Parameter sensitivity analysis

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Launch GUI Application
```bash
python launch_gui.py
```

### Command Line Interface
```bash
python src/run_experiments.py
```

### Use as Python Module
```python
from src.utils.algorithm_wrappers import TSPSolver, NLPAnalyzer

solver = TSPSolver(distance_matrix)
routes_results = solver.compare_all()
```

## File Structure

```
src/
├── gui_application.py           # Main Tkinter GUI
├── simulated_annealing.py       # SA algorithm
├── genetic_algorithm.py         # GA algorithm
├── hill_climbing_tsp.py         # HC algorithm
├── run_experiments.py           # CLI interface
└── utils/
    ├── backtracking.py          # BKT algorithm
    ├── nlp_classification.py    # NLP classifiers
    ├── nlp_datasets.py          # Dataset loaders
    ├── algorithm_wrappers.py    # Solver classes
    ├── visualization_manager.py # Plotting utilities
    ├── io_utils.py              # File I/O
    └── performance.py           # Performance metrics

results/
├── lab_08_sa/                   # SA results
├── lab_09_ga/                   # GA results
└── lab_10_nlp/                  # NLP results
```

## Example TSP File Format

```
n
dist[0][0] dist[0][1] ... dist[0][n-1]
dist[1][0] dist[1][1] ... dist[1][n-1]
...
dist[n-1][0] dist[n-1][1] ... dist[n-1][n-1]
```

See `example_tsp_10.txt` for a complete example.

## GUI Features

### TSP Tab
1. Load distance matrix from file
2. Select algorithm and configure parameters
3. Real-time visualization of solution
4. Compare all algorithms side-by-side

### NLP Tab
1. Choose from multiple datasets
2. Select classifier and parameters
3. Train and evaluate
4. View confusion matrix and metrics
5. Compare classifier performance

### Analysis Tab
1. Generate comprehensive reports
2. Compare algorithms across metrics
3. Parameter sensitivity analysis
4. Export results to JSON

## Supported Datasets (NLP)

| Dataset | Classes | Size | Type |
|---------|---------|------|------|
| 20 Newsgroups | 4 | 3000+ | Text classification |
| IMDB Reviews | 2 | 25000+ | Sentiment analysis |
| AG News | 4 | 5000+ | News categorization |
| Yelp Polarity | 2 | 3000+ | Sentiment classification |

## Algorithm Parameters

### SA Parameters
- Temperature (T₀): Initial temperature (10-2000)
- Cooling Rate (α): Geometric reduction (0.85-0.99)

### GA Parameters
- Population Size: Number of individuals (5-100)
- Generations: Number of iterations (5-100)
- Mutation Rate: Percentage of mutations (1-30%)

### NLP Parameters
- ngram_range: (1,1), (1,2), (2,2), (1,3)
- max_features: 100, 500, 1000, 5000, 10000

## Performance

Typical execution times on example problems:
- BKT (10 cities): ~2s
- NN (10 cities): <0.01s
- HC (10 cities): ~0.5s
- SA (10 cities): ~0.3s
- GA (10 cities): ~1.5s

## Requirements

See `requirements.txt` for full dependencies.

Core packages:
- tkinter (Python built-in)
- numpy, pandas
- scikit-learn
- matplotlib
- pygad
- datasets (Hugging Face)

## Author Notes

This application demonstrates:
- Multiple optimization algorithms applied to TSP
- Various NLP classification approaches
- Interactive GUI design with Tkinter
- Algorithm parametrization and benchmarking
- Scientific visualization techniques
