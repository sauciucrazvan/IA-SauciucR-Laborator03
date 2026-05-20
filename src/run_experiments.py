import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from simulated_annealing import (
    simulated_annealing, calculeaza_distanta_traseu,
    nearest_neighbor, genereaza_start_aleator
)
from genetic_algorithm import TSPGeneticAlgorithm
from utils.io_utils import citeste_matrice
from utils.nlp_classification import (
    incarca_date, construieste_pipeline, evalueaza_model
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


RESULTS_DIR = Path(__file__).parent.parent / "results"
LAB_08_DIR = RESULTS_DIR / "lab_08_sa"
LAB_09_DIR = RESULTS_DIR / "lab_09_ga"
LAB_10_DIR = RESULTS_DIR / "lab_10_nlp"


def load_distance_matrix(filepath):
    n, matrice = citeste_matrice(filepath)
    return n, matrice


def run_lab_08_sa():
    print("\n" + "="*80)
    print("LAB 08 - SIMULATED ANNEALING")
    print("="*80)
    
    n, matrice = load_distance_matrix(str(Path(__file__).parent.parent / "orase.txt"))
    print(f"Loaded {n} cities")
    
    results_sa = {}
    
    print("\n[Task 1] Random start vs Nearest Neighbor start")
    print("-" * 60)
    
    traseu_random, cost_random, conv_random, temp_random = simulated_annealing(
        matrice, T0=1000, alpha=0.95, iteratii_max=5000,
        start_type="aleator", cooling_schedule="geometric", seed=42
    )
    results_sa["random_start"] = {
        "traseu": traseu_random,
        "cost": int(cost_random),
        "convergence": [float(c) for c in conv_random[:20]]
    }
    print(f"Random start: Cost = {cost_random}")
    
    traseu_nn, cost_nn, conv_nn, temp_nn = simulated_annealing(
        matrice, T0=1000, alpha=0.95, iteratii_max=5000,
        start_type="nearest_neighbor", cooling_schedule="geometric", seed=42
    )
    results_sa["nn_start"] = {
        "traseu": traseu_nn,
        "cost": int(cost_nn),
        "convergence": [float(c) for c in conv_nn[:20]]
    }
    print(f"NN start: Cost = {cost_nn}")
    
    print("\n[Task 2] Cooling schedules comparison")
    print("-" * 60)
    
    for schedule in ["geometric", "linear", "logarithmic"]:
        traseu, cost, conv, temps = simulated_annealing(
            matrice, T0=1000, alpha=0.95, iteratii_max=5000,
            start_type="aleator", cooling_schedule=schedule, seed=42
        )
        results_sa[f"schedule_{schedule}"] = {
            "traseu": traseu,
            "cost": int(cost),
            "convergence": [float(c) for c in conv[:20]]
        }
        print(f"{schedule.capitalize()}: Cost = {cost}")
    
    print("\n[Task 3] Temperature parameter studies")
    print("-" * 60)
    
    for T0 in [100, 500, 1000, 5000]:
        traseu, cost, conv, temps = simulated_annealing(
            matrice, T0=T0, alpha=0.95, iteratii_max=5000,
            start_type="aleator", cooling_schedule="geometric", seed=42
        )
        results_sa[f"T0_{T0}"] = {
            "traseu": traseu,
            "cost": int(cost)
        }
        print(f"T0={T0}: Cost = {cost}")
    
    print("\n[Task 4] Cooling rate (alpha) studies")
    print("-" * 60)
    
    for alpha in [0.85, 0.90, 0.95, 0.99]:
        traseu, cost, conv, temps = simulated_annealing(
            matrice, T0=1000, alpha=alpha, iteratii_max=5000,
            start_type="aleator", cooling_schedule="geometric", seed=42
        )
        results_sa[f"alpha_{alpha}"] = {
            "traseu": traseu,
            "cost": int(cost)
        }
        print(f"alpha={alpha}: Cost = {cost}")
    
    with open(LAB_08_DIR / "results_sa.json", "w") as f:
        json.dump(results_sa, f, indent=2)
    print(f"\nResults saved to {LAB_08_DIR / 'results_sa.json'}")


def run_lab_09_ga():
    print("\n" + "="*80)
    print("LAB 09 - GENETIC ALGORITHMS")
    print("="*80)
    
    n, matrice = load_distance_matrix(str(Path(__file__).parent.parent / "orase.txt"))
    print(f"Loaded {n} cities")
    
    results_ga = {}
    ga = TSPGeneticAlgorithm(matrice, seed=42)
    
    print("\n[Task 1] Population size study")
    print("-" * 60)
    
    for pop_size in [10, 20, 30, 50]:
        print(f"Population size: {pop_size}")
        traseu, cost, convergence = ga.rezolva(
            num_generations=30,
            sol_per_pop=pop_size,
            mutation_percent_genes=10.0
        )
        results_ga[f"pop_{pop_size}"] = {
            "traseu": traseu,
            "cost": int(cost),
            "convergence": [float(c) for c in convergence[:10]]
        }
        print(f"  -> Cost = {cost}")
    
    print("\n[Task 2] Mutation rate study")
    print("-" * 60)
    
    for mutation_rate in [5.0, 10.0, 15.0, 20.0]:
        print(f"Mutation rate: {mutation_rate}%")
        traseu, cost, convergence = ga.rezolva(
            num_generations=30,
            sol_per_pop=30,
            mutation_percent_genes=mutation_rate
        )
        results_ga[f"mutation_{mutation_rate}"] = {
            "traseu": traseu,
            "cost": int(cost),
            "convergence": [float(c) for c in convergence[:10]]
        }
        print(f"  -> Cost = {cost}")
    
    print("\n[Task 3] Parent selection type study")
    print("-" * 60)
    
    for selection_type in ["tournament", "roulette", "random"]:
        print(f"Selection type: {selection_type}")
        traseu, cost, convergence = ga.rezolva(
            num_generations=30,
            sol_per_pop=30,
            mutation_percent_genes=10.0,
            parent_selection_type=selection_type
        )
        results_ga[f"selection_{selection_type}"] = {
            "traseu": traseu,
            "cost": int(cost),
            "convergence": [float(c) for c in convergence[:10]]
        }
        print(f"  -> Cost = {cost}")
    
    print("\n[Task 4] Generations study")
    print("-" * 60)
    
    for num_gen in [10, 30, 50, 100]:
        print(f"Generations: {num_gen}")
        traseu, cost, convergence = ga.rezolva(
            num_generations=num_gen,
            sol_per_pop=30,
            mutation_percent_genes=10.0
        )
        results_ga[f"gen_{num_gen}"] = {
            "traseu": traseu,
            "cost": int(cost),
            "convergence": [float(c) for c in convergence[:min(10, len(convergence))]]
        }
        print(f"  -> Cost = {cost}")
    
    with open(LAB_09_DIR / "results_ga.json", "w") as f:
        json.dump(results_ga, f, indent=2)
    print(f"\nResults saved to {LAB_09_DIR / 'results_ga.json'}")


def run_lab_10_nlp():
    print("\n" + "="*80)
    print("LAB 10 - NLP TEXT CLASSIFICATION")
    print("="*80)
    
    print("Loading 20 Newsgroups dataset...")
    train, test = incarca_date()
    print(f"Train: {len(train.data)} documents | Test: {len(test.data)} documents")
    
    results_nlp = {}
    
    print("\n[Task 1] Basic classification (Naive Bayes)")
    print("-" * 60)
    
    pipeline = construieste_pipeline(MultinomialNB())
    acc, _, durata = evalueaza_model(pipeline, train, test, verbose=False)
    results_nlp["naive_bayes_basic"] = {"accuracy": float(acc), "time": float(durata)}
    print(f"Naive Bayes: Accuracy = {acc:.4f}, Time = {durata:.2f}s")
    
    print("\n[Task 2] Classifier comparison")
    print("-" * 60)
    
    classifiers = {
        "MultinomialNB": MultinomialNB(),
        "LinearSVC": LinearSVC(max_iter=2000, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, solver='saga', random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42),
    }
    
    for name, clf in classifiers.items():
        pipeline = construieste_pipeline(clf)
        acc, _, durata = evalueaza_model(pipeline, train, test, verbose=False)
        results_nlp[f"classifier_{name}"] = {"accuracy": float(acc), "time": float(durata)}
        print(f"{name}: Accuracy = {acc:.4f}, Time = {durata:.2f}s")
    
    print("\n[Task 3] ngram_range parameter study")
    print("-" * 60)
    
    for ngram in [(1, 1), (1, 2), (2, 2), (1, 3)]:
        pipeline = construieste_pipeline(LinearSVC(max_iter=2000), ngram_range=ngram)
        acc, _, durata = evalueaza_model(pipeline, train, test, verbose=False)
        results_nlp[f"ngram_{ngram}"] = {"accuracy": float(acc), "time": float(durata)}
        print(f"ngram_range={ngram}: Accuracy = {acc:.4f}, Time = {durata:.2f}s")
    
    print("\n[Task 4] max_features parameter study")
    print("-" * 60)
    
    for max_feat in [100, 500, 1000, 5000, 10000]:
        pipeline = construieste_pipeline(LinearSVC(max_iter=2000), max_features=max_feat)
        acc, _, durata = evalueaza_model(pipeline, train, test, verbose=False)
        results_nlp[f"max_features_{max_feat}"] = {"accuracy": float(acc), "time": float(durata)}
        print(f"max_features={max_feat}: Accuracy = {acc:.4f}, Time = {durata:.2f}s")
    
    with open(LAB_10_DIR / "results_nlp.json", "w") as f:
        json.dump(results_nlp, f, indent=2)
    print(f"\nResults saved to {LAB_10_DIR / 'results_nlp.json'}")


if __name__ == "__main__":
    try:
        run_lab_08_sa()
    except Exception as e:
        print(f"Error in Lab 08: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        run_lab_09_ga()
    except Exception as e:
        print(f"Error in Lab 09: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        run_lab_10_nlp()
    except Exception as e:
        print(f"Error in Lab 10: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETED")
    print("="*80)
