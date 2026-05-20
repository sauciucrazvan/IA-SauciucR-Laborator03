import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import time
import threading
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from utils.io_utils import citeste_matrice
from hill_climbing_tsp import rezolva_tsp_hc
from utils.backtracking import rezolva_tsp_backtracking
from simulated_annealing import simulated_annealing
from genetic_algorithm import TSPGeneticAlgorithm
from utils.nlp_classification import construieste_pipeline, evalueaza_model
from utils.nlp_datasets import NLPDatasets
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report


class AILabApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Lab - TSP & NLP Solver")
        self.geometry("1400x800")
        self.configure(bg="#f0f0f0")
        
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('TFrame', background='#f0f0f0')
        self.style.configure('TLabel', background='#f0f0f0')
        self.style.configure('TButton', font=('Helvetica', 9))
        self.style.configure('Title.TLabel', font=('Helvetica', 14, 'bold'))
        
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.tsp_frame = ttk.Frame(self.notebook)
        self.nlp_frame = ttk.Frame(self.notebook)
        self.comparison_frame = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tsp_frame, text="TSP Algorithms")
        self.notebook.add(self.nlp_frame, text="NLP Classification")
        self.notebook.add(self.comparison_frame, text="Performance Analysis")
        
        self.setup_tsp_interface()
        self.setup_nlp_interface()
        self.setup_comparison_interface()
        
        self.results = {}
        self.current_matrix = None
        self.current_nlp_data = None
    
    def setup_tsp_interface(self):
        main_frame = ttk.Frame(self.tsp_frame)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        left_panel = ttk.Frame(main_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        ttk.Label(left_panel, text="TSP Problem Solver", style="Title.TLabel").pack(pady=10)
        
        file_frame = ttk.LabelFrame(left_panel, text="Load Distance Matrix", padding=10)
        file_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(file_frame, text="Load File", 
                  command=self.load_tsp_file).pack(side=tk.LEFT, padx=5)
        self.file_label = ttk.Label(file_frame, text="No file loaded", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=5)
        
        algo_frame = ttk.LabelFrame(left_panel, text="Select Algorithm", padding=10)
        algo_frame.pack(fill=tk.X, pady=5)
        
        self.algo_var = tk.StringVar(value="HC")
        algorithms = [
            ("Backtracking (BKT)", "BKT"),
            ("Nearest Neighbor (NN)", "NN"),
            ("Hill Climbing (HC)", "HC"),
            ("Simulated Annealing (SA)", "SA"),
            ("Genetic Algorithm (GA)", "GA"),
        ]
        
        for text, val in algorithms:
            ttk.Radiobutton(algo_frame, text=text, variable=self.algo_var, 
                           value=val).pack(anchor=tk.W)
        
        params_frame = ttk.LabelFrame(left_panel, text="Parameters", padding=10)
        params_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(params_frame, text="Temperature (SA):").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.sa_temp = ttk.Scale(params_frame, from_=10, to=2000, orient=tk.HORIZONTAL)
        self.sa_temp.set(1000)
        self.sa_temp.grid(row=0, column=1, sticky=tk.EW)
        self.sa_temp_label = ttk.Label(params_frame, text="1000")
        self.sa_temp_label.grid(row=0, column=2, padx=5)
        self.sa_temp.config(command=lambda v: self.sa_temp_label.config(text=f"{int(float(v))}"))
        
        ttk.Label(params_frame, text="Cooling Rate (SA):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.sa_alpha = ttk.Scale(params_frame, from_=0.85, to=0.99, orient=tk.HORIZONTAL)
        self.sa_alpha.set(0.95)
        self.sa_alpha.grid(row=1, column=1, sticky=tk.EW)
        self.sa_alpha_label = ttk.Label(params_frame, text="0.95")
        self.sa_alpha_label.grid(row=1, column=2, padx=5)
        self.sa_alpha.config(command=lambda v: self.sa_alpha_label.config(text=f"{float(v):.2f}"))
        
        ttk.Label(params_frame, text="Population (GA):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.ga_pop = ttk.Scale(params_frame, from_=5, to=100, orient=tk.HORIZONTAL)
        self.ga_pop.set(30)
        self.ga_pop.grid(row=2, column=1, sticky=tk.EW)
        self.ga_pop_label = ttk.Label(params_frame, text="30")
        self.ga_pop_label.grid(row=2, column=2, padx=5)
        self.ga_pop.config(command=lambda v: self.ga_pop_label.config(text=f"{int(float(v))}"))
        
        ttk.Label(params_frame, text="Generations (GA):").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.ga_gen = ttk.Scale(params_frame, from_=5, to=100, orient=tk.HORIZONTAL)
        self.ga_gen.set(30)
        self.ga_gen.grid(row=3, column=1, sticky=tk.EW)
        self.ga_gen_label = ttk.Label(params_frame, text="30")
        self.ga_gen_label.grid(row=3, column=2, padx=5)
        self.ga_gen.config(command=lambda v: self.ga_gen_label.config(text=f"{int(float(v))}"))
        
        params_frame.columnconfigure(1, weight=1)
        
        button_frame = ttk.Frame(left_panel)
        button_frame.pack(fill=tk.X, pady=10)
        
        self.solve_btn = ttk.Button(button_frame, text="Solve", command=self.solve_tsp)
        self.solve_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Compare All", 
                  command=self.compare_all_tsp).pack(side=tk.LEFT, padx=5)
        
        self.status_label = ttk.Label(left_panel, text="", foreground="blue")
        self.status_label.pack(pady=5)
        
        self.results_text = tk.Text(left_panel, height=10, width=40, 
                                    bg="white", foreground="black", font=("Courier", 9))
        self.results_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        scrollbar = ttk.Scrollbar(left_panel, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        ttk.Label(right_panel, text="Visualization", style="Title.TLabel").pack(pady=10)
        
        self.canvas_frame = ttk.Frame(right_panel)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)
    
    def setup_nlp_interface(self):
        main_frame = ttk.Frame(self.nlp_frame)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        left_panel = ttk.Frame(main_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        ttk.Label(left_panel, text="NLP Text Classification", style="Title.TLabel").pack(pady=10)
        
        dataset_frame = ttk.LabelFrame(left_panel, text="Select Dataset", padding=10)
        dataset_frame.pack(fill=tk.X, pady=5)
        
        self.dataset_var = tk.StringVar(value="20 Newsgroups (4 cat.)")
        self.dataset_combo = ttk.Combobox(dataset_frame, textvariable=self.dataset_var,
                                         values=list(NLPDatasets.get_all_datasets().keys()),
                                         state="readonly", width=30)
        self.dataset_combo.pack(fill=tk.X, pady=5)
        self.dataset_combo.bind('<<ComboboxSelected>>', lambda e: self.load_nlp_dataset())
        
        classifier_frame = ttk.LabelFrame(left_panel, text="Select Classifier", padding=10)
        classifier_frame.pack(fill=tk.X, pady=5)
        
        self.classifier_var = tk.StringVar(value="LinearSVC")
        classifiers = [
            ("Multinomial Naive Bayes", "MultinomialNB"),
            ("Linear SVM", "LinearSVC"),
            ("Logistic Regression", "LogisticRegression"),
            ("Random Forest", "RandomForest"),
        ]
        
        for text, val in classifiers:
            ttk.Radiobutton(classifier_frame, text=text, variable=self.classifier_var,
                           value=val).pack(anchor=tk.W)
        
        params_frame = ttk.LabelFrame(left_panel, text="Parameters", padding=10)
        params_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(params_frame, text="ngram_range:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.ngram_var = tk.StringVar(value="(1,1)")
        ngram_combo = ttk.Combobox(params_frame, textvariable=self.ngram_var,
                                  values=["(1,1)", "(1,2)", "(2,2)", "(1,3)"],
                                  state="readonly", width=15)
        ngram_combo.grid(row=0, column=1, sticky=tk.EW, pady=5)
        
        ttk.Label(params_frame, text="max_features:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.max_feat_var = tk.StringVar(value="5000")
        max_feat_combo = ttk.Combobox(params_frame, textvariable=self.max_feat_var,
                                     values=["None", "1000", "5000", "10000"],
                                     state="readonly", width=15)
        max_feat_combo.grid(row=1, column=1, sticky=tk.EW, pady=5)
        
        params_frame.columnconfigure(1, weight=1)
        
        button_frame = ttk.Frame(left_panel)
        button_frame.pack(fill=tk.X, pady=10)
        
        self.train_btn = ttk.Button(button_frame, text="Train & Evaluate", 
                                    command=self.train_nlp_classifier)
        self.train_btn.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Compare Classifiers",
                  command=self.compare_classifiers).pack(side=tk.LEFT, padx=5)
        
        self.nlp_status_label = ttk.Label(left_panel, text="", foreground="blue")
        self.nlp_status_label.pack(pady=5)
        
        self.nlp_results_text = tk.Text(left_panel, height=12, width=40,
                                        bg="white", foreground="black", font=("Courier", 8))
        self.nlp_results_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        scrollbar = ttk.Scrollbar(left_panel, command=self.nlp_results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.nlp_results_text.config(yscrollcommand=scrollbar.set)
        
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        ttk.Label(right_panel, text="Classification Results", style="Title.TLabel").pack(pady=10)
        
        self.nlp_canvas_frame = ttk.Frame(right_panel)
        self.nlp_canvas_frame.pack(fill=tk.BOTH, expand=True)
    
    def setup_comparison_interface(self):
        main_frame = ttk.Frame(self.comparison_frame)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        ttk.Label(main_frame, text="Performance Analysis & Comparisons", 
                 style="Title.TLabel").pack(pady=10)
        
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(button_frame, text="TSP: Compare Algorithms",
                  command=self.show_tsp_comparison).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="NLP: Parameter Study",
                  command=self.show_nlp_parameter_study).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Generate Report",
                  command=self.generate_report).pack(side=tk.LEFT, padx=5)
        
        self.comp_canvas_frame = ttk.Frame(main_frame)
        self.comp_canvas_frame.pack(fill=tk.BOTH, expand=True, pady=10)
    
    def load_tsp_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if filename:
            try:
                n, matrice = citeste_matrice(filename)
                self.current_matrix = matrice
                self.file_label.config(text=f"Loaded: {Path(filename).name} ({n} cities)")
                self.results_text.delete(1.0, tk.END)
                self.results_text.insert(tk.END, f"Matrix loaded: {n}x{n}\n")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load file: {e}")
    
    def load_nlp_dataset(self):
        self.nlp_status_label.config(text="Loading dataset...")
        self.update()
        
        dataset_name = self.dataset_var.get()
        datasets = NLPDatasets.get_all_datasets()
        
        if dataset_name in datasets:
            loader = datasets[dataset_name][1]
            train, test, categories = loader()
            
            if train is not None:
                self.current_nlp_data = (train, test, categories)
                self.nlp_status_label.config(text=f"Dataset loaded: {len(train.data)} train, {len(test.data)} test")
                self.nlp_results_text.delete(1.0, tk.END)
                self.nlp_results_text.insert(tk.END, f"Dataset: {dataset_name}\n")
                self.nlp_results_text.insert(tk.END, f"Categories: {', '.join(categories)}\n\n")
            else:
                messagebox.showerror("Error", "Failed to load dataset")
    
    def solve_tsp(self):
        if self.current_matrix is None:
            messagebox.showwarning("Warning", "Please load a distance matrix first")
            return
        
        def solve_thread():
            try:
                self.solve_btn.config(state=tk.DISABLED)
                algo = self.algo_var.get()
                n = len(self.current_matrix)
                
                self.results_text.delete(1.0, tk.END)
                self.results_text.insert(tk.END, f"Solving with {algo}...\n\n")
                self.update()
                
                start = time.time()
                
                if algo == "BKT":
                    traseu, cost = rezolva_tsp_backtracking(n, self.current_matrix)
                elif algo == "NN":
                    from simulated_annealing import nearest_neighbor
                    traseu = nearest_neighbor(self.current_matrix)
                    cost = sum(self.current_matrix[traseu[i]][traseu[(i+1)%n]] for i in range(n))
                elif algo == "HC":
                    traseu, cost = rezolva_tsp_hc(n, self.current_matrix, reporniri=10, 
                                                  iteratii_limita=5000, seed=42)
                elif algo == "SA":
                    temp = int(float(self.sa_temp.get()))
                    alpha = float(self.sa_alpha.get())
                    traseu, cost, _, _ = simulated_annealing(self.current_matrix, T0=temp, 
                                                            alpha=alpha, iteratii_max=5000, seed=42)
                elif algo == "GA":
                    pop = int(float(self.ga_pop.get()))
                    gen = int(float(self.ga_gen.get()))
                    ga = TSPGeneticAlgorithm(self.current_matrix, seed=42)
                    traseu, cost, _ = ga.rezolva(num_generations=gen, sol_per_pop=pop)
                
                elapsed = time.time() - start
                
                self.results_text.insert(tk.END, f"Algorithm: {algo}\n")
                self.results_text.insert(tk.END, f"Best Cost: {cost}\n")
                self.results_text.insert(tk.END, f"Time: {elapsed:.2f}s\n\n")
                self.results_text.insert(tk.END, f"Route: {' -> '.join(map(str, traseu))}\n")
                
                self.results[algo] = {'traseu': traseu, 'cost': cost, 'time': elapsed}
                
                self.plot_tsp_solution(traseu, self.current_matrix)
                
                self.status_label.config(text=f"Solved with {algo}: Cost={cost}, Time={elapsed:.2f}s")
                
            except Exception as e:
                messagebox.showerror("Error", str(e))
            finally:
                self.solve_btn.config(state=tk.NORMAL)
        
        thread = threading.Thread(target=solve_thread)
        thread.daemon = True
        thread.start()
    
    def compare_all_tsp(self):
        if self.current_matrix is None:
            messagebox.showwarning("Warning", "Please load a distance matrix first")
            return
        
        def compare_thread():
            try:
                self.solve_btn.config(state=tk.DISABLED)
                n = len(self.current_matrix)
                
                self.results_text.delete(1.0, tk.END)
                self.results_text.insert(tk.END, "Comparing all algorithms...\n\n")
                self.update()
                
                results = {}
                
                for algo, params in [
                    ("NN", None),
                    ("HC", None),
                    ("SA", {'temp': 1000, 'alpha': 0.95}),
                    ("GA", {'pop': 20, 'gen': 20})
                ]:
                    start = time.time()
                    
                    try:
                        if algo == "NN":
                            from simulated_annealing import nearest_neighbor
                            traseu = nearest_neighbor(self.current_matrix)
                            cost = sum(self.current_matrix[traseu[i]][traseu[(i+1)%n]] for i in range(n))
                        elif algo == "HC":
                            traseu, cost = rezolva_tsp_hc(n, self.current_matrix, reporniri=5,
                                                          iteratii_limita=3000, seed=42)
                        elif algo == "SA":
                            traseu, cost, _, _ = simulated_annealing(self.current_matrix, 
                                                                     T0=params['temp'],
                                                                     alpha=params['alpha'],
                                                                     iteratii_max=3000, seed=42)
                        elif algo == "GA":
                            ga = TSPGeneticAlgorithm(self.current_matrix, seed=42)
                            traseu, cost, _ = ga.rezolva(num_generations=params['gen'],
                                                         sol_per_pop=params['pop'])
                        
                        elapsed = time.time() - start
                        results[algo] = {'cost': cost, 'time': elapsed}
                        
                        self.results_text.insert(tk.END, f"{algo:10} Cost: {cost:6} Time: {elapsed:7.3f}s\n")
                        self.update()
                    except Exception as e:
                        self.results_text.insert(tk.END, f"{algo:10} ERROR: {str(e)}\n")
                
                self.plot_comparison(results)
                
            except Exception as e:
                messagebox.showerror("Error", str(e))
            finally:
                self.solve_btn.config(state=tk.NORMAL)
        
        thread = threading.Thread(target=compare_thread)
        thread.daemon = True
        thread.start()
    
    def train_nlp_classifier(self):
        if self.current_nlp_data is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        def train_thread():
            try:
                self.train_btn.config(state=tk.DISABLED)
                train, test, categories = self.current_nlp_data
                
                classifier_name = self.classifier_var.get()
                ngram_str = self.ngram_var.get()
                max_feat_str = self.max_feat_var.get()
                
                ngram_range = tuple(map(int, ngram_str.strip('()').split(',')))
                max_features = None if max_feat_str == "None" else int(max_feat_str)
                
                classifiers = {
                    'MultinomialNB': MultinomialNB(),
                    'LinearSVC': LinearSVC(max_iter=2000, random_state=42),
                    'LogisticRegression': LogisticRegression(max_iter=1000, solver='saga', random_state=42),
                    'RandomForest': RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42)
                }
                
                self.nlp_status_label.config(text="Training...")
                self.update()
                
                clf = classifiers[classifier_name]
                pipeline = construieste_pipeline(clf, ngram_range=ngram_range, max_features=max_features)
                acc, pred, durata = evalueaza_model(pipeline, train, test, verbose=False)
                
                self.nlp_results_text.delete(1.0, tk.END)
                self.nlp_results_text.insert(tk.END, f"Classifier: {classifier_name}\n")
                self.nlp_results_text.insert(tk.END, f"ngram: {ngram_str}, max_feat: {max_feat_str}\n\n")
                self.nlp_results_text.insert(tk.END, f"Accuracy: {acc:.4f}\n")
                self.nlp_results_text.insert(tk.END, f"Time: {durata:.2f}s\n\n")
                self.nlp_results_text.insert(tk.END, classification_report(test.target, pred, 
                                                                          target_names=categories))
                
                cm = confusion_matrix(test.target, pred)
                self.plot_confusion_matrix(cm, categories)
                
                self.nlp_status_label.config(text=f"Trained: {classifier_name} (Acc: {acc:.4f})")
                
            except Exception as e:
                messagebox.showerror("Error", str(e))
            finally:
                self.train_btn.config(state=tk.NORMAL)
        
        thread = threading.Thread(target=train_thread)
        thread.daemon = True
        thread.start()
    
    def compare_classifiers(self):
        if self.current_nlp_data is None:
            messagebox.showwarning("Warning", "Please load a dataset first")
            return
        
        def compare_thread():
            try:
                self.train_btn.config(state=tk.DISABLED)
                train, test, categories = self.current_nlp_data
                
                self.nlp_status_label.config(text="Comparing classifiers...")
                self.update()
                
                classifiers = {
                    'MultinomialNB': MultinomialNB(),
                    'LinearSVC': LinearSVC(max_iter=2000, random_state=42),
                    'LogisticRegression': LogisticRegression(max_iter=1000, solver='saga', random_state=42),
                    'RandomForest': RandomForestClassifier(n_estimators=30, n_jobs=-1, random_state=42)
                }
                
                results = {}
                
                self.nlp_results_text.delete(1.0, tk.END)
                self.nlp_results_text.insert(tk.END, "Classifier Comparison:\n")
                self.nlp_results_text.insert(tk.END, "-" * 40 + "\n")
                
                for name, clf in classifiers.items():
                    pipeline = construieste_pipeline(clf)
                    acc, _, durata = evalueaza_model(pipeline, train, test, verbose=False)
                    results[name] = {'accuracy': acc, 'time': durata}
                    
                    self.nlp_results_text.insert(tk.END, f"{name:18} Acc: {acc:.4f}  Time: {durata:6.2f}s\n")
                
                self.plot_classifier_comparison(results)
                self.nlp_status_label.config(text="Comparison complete")
                
            except Exception as e:
                messagebox.showerror("Error", str(e))
            finally:
                self.train_btn.config(state=tk.NORMAL)
        
        thread = threading.Thread(target=compare_thread)
        thread.daemon = True
        thread.start()
    
    def plot_tsp_solution(self, traseu, matrice):
        try:
            for widget in self.canvas_frame.winfo_children():
                widget.destroy()
            
            n = len(matrice)
            if n <= 10:
                angles = np.linspace(0, 2*np.pi, n, endpoint=False)
                positions = np.array([[np.cos(a), np.sin(a)] for a in angles])
            else:
                from sklearn.decomposition import PCA
                from sklearn.manifold import MDS
                mds = MDS(n_components=2, random_state=42)
                positions = mds.fit_transform(matrice)
            
            fig, ax = plt.subplots(figsize=(6, 6))
            
            for i in range(len(traseu)):
                start = traseu[i]
                end = traseu[(i + 1) % len(traseu)]
                ax.plot([positions[start, 0], positions[end, 0]],
                       [positions[start, 1], positions[end, 1]], 'b-', alpha=0.5)
            
            ax.scatter(positions[:, 0], positions[:, 1], s=300, c='red', zorder=5)
            
            for i, pos in enumerate(positions):
                ax.annotate(str(i), pos, ha='center', va='center', color='white', fontweight='bold')
            
            cost = sum(matrice[traseu[i]][traseu[(i+1)%len(traseu)]] for i in range(len(traseu)))
            ax.set_title(f'TSP Solution (Cost: {cost})')
            ax.axis('off')
            
            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        except Exception as e:
            messagebox.showerror("Plot Error", str(e))
    
    def plot_comparison(self, results):
        try:
            for widget in self.canvas_frame.winfo_children():
                widget.destroy()
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            names = list(results.keys())
            costs = [results[n]['cost'] for n in names]
            times = [results[n]['time'] for n in names]
            
            ax1.bar(names, costs, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
            ax1.set_ylabel('Cost')
            ax1.set_title('Algorithm Comparison - Cost')
            ax1.grid(axis='y', alpha=0.3)
            
            ax2.bar(names, times, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
            ax2.set_ylabel('Time (s)')
            ax2.set_title('Algorithm Comparison - Execution Time')
            ax2.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            
            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        except Exception as e:
            messagebox.showerror("Plot Error", str(e))
    
    def plot_confusion_matrix(self, cm, categories):
        try:
            for widget in self.nlp_canvas_frame.winfo_children():
                widget.destroy()
            
            fig, ax = plt.subplots(figsize=(8, 6))
            
            im = ax.imshow(cm, cmap='Blues', aspect='auto')
            
            ax.set_xticks(range(len(categories)))
            ax.set_yticks(range(len(categories)))
            ax.set_xticklabels(categories, rotation=45, ha='right')
            ax.set_yticklabels(categories)
            
            for i in range(len(categories)):
                for j in range(len(categories)):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                           color='white' if cm[i, j] > cm.max() / 2 else 'black')
            
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            ax.set_title('Confusion Matrix')
            
            plt.colorbar(im, ax=ax)
            plt.tight_layout()
            
            canvas = FigureCanvasTkAgg(fig, master=self.nlp_canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        except Exception as e:
            messagebox.showerror("Plot Error", str(e))
    
    def plot_classifier_comparison(self, results):
        try:
            for widget in self.nlp_canvas_frame.winfo_children():
                widget.destroy()
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            names = list(results.keys())
            accuracies = [results[n]['accuracy'] for n in names]
            times = [results[n]['time'] for n in names]
            
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            
            ax1.bar(names, accuracies, color=colors)
            ax1.set_ylabel('Accuracy')
            ax1.set_title('Classifier Comparison - Accuracy')
            ax1.set_ylim([0, 1])
            ax1.grid(axis='y', alpha=0.3)
            ax1.tick_params(axis='x', rotation=45)
            
            ax2.bar(names, times, color=colors)
            ax2.set_ylabel('Time (s)')
            ax2.set_title('Classifier Comparison - Training Time')
            ax2.grid(axis='y', alpha=0.3)
            ax2.tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            
            canvas = FigureCanvasTkAgg(fig, master=self.nlp_canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        except Exception as e:
            messagebox.showerror("Plot Error", str(e))
    
    def show_tsp_comparison(self):
        messagebox.showinfo("TSP Comparison", "Use 'Compare All' button in TSP tab")
    
    def show_nlp_parameter_study(self):
        messagebox.showinfo("NLP Parameter Study", "Adjust parameters and compare in NLP tab")
    
    def generate_report(self):
        messagebox.showinfo("Report", "Report generation feature coming soon")


if __name__ == "__main__":
    app = AILabApp()
    app.mainloop()
