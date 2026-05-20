"""NLP Classification Models with Unified Interface."""

import time
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from src.interfaces.algorithm_interface import NLPModel


class NLPClassificationResult:
    """Result of NLP classification training and evaluation."""
    
    def __init__(self, model_name: str, accuracy: float, precision: List[float],
                 recall: List[float], f1_score: List[float], training_time: float,
                 predictions: List[int], true_labels: List[int],
                 confusion_mat: np.ndarray, num_classes: int):
        self.model_name = model_name
        self.accuracy = accuracy
        self.precision = precision
        self.recall = recall
        self.f1_score = f1_score
        self.training_time = training_time
        self.predictions = predictions
        self.true_labels = true_labels
        self.confusion_matrix = confusion_mat
        self.num_classes = num_classes
    
    def __str__(self) -> str:
        return (f"{self.model_name}: Accuracy={self.accuracy:.4f}, "
                f"Precision={np.mean(self.precision):.4f}, "
                f"F1={np.mean(self.f1_score):.4f}, Time={self.training_time:.2f}s")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            'model_name': self.model_name,
            'accuracy': self.accuracy,
            'precision': [float(p) for p in self.precision],
            'recall': [float(r) for r in self.recall],
            'f1_score': [float(f) for f in self.f1_score],
            'macro_precision': float(np.mean(self.precision)),
            'macro_recall': float(np.mean(self.recall)),
            'macro_f1': float(np.mean(self.f1_score)),
            'training_time': self.training_time
        }


class NaiveBayesNLPClassifier(NLPModel):
    """Multinomial Naive Bayes classifier for NLP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Naive Bayes (NB)", "classifier", seed)
        self.ngram_range = (1, 1)
        self.max_features = None
        self.vectorizer_type = 'tfidf'  # 'tfidf' or 'count'
        self.alpha = 1.0  # Laplace smoothing
        self.pipeline = None
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get model parameters specification."""
        return {
            'ngram_range': {
                'type': 'tuple',
                'default': (1, 1),
                'description': 'N-gram range for feature extraction',
                'choices': [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3)]
            },
            'max_features': {
                'type': 'int_or_none',
                'default': None,
                'description': 'Maximum number of features',
                'choices': [None, 100, 500, 1000, 5000, 10000]
            },
            'vectorizer_type': {
                'type': 'str',
                'default': 'tfidf',
                'description': 'Vectorizer type',
                'choices': ['tfidf', 'count']
            },
            'alpha': {
                'type': 'float',
                'default': 1.0,
                'description': 'Laplace smoothing parameter',
                'min': 0.0,
                'max': 10.0
            }
        }
    
    def train(self, train_data: List[str], train_labels: List[int], **kwargs) -> None:
        """Train the model."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        
        # Create vectorizer
        if self.vectorizer_type == 'tfidf':
            vectorizer = TfidfVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english',
                sublinear_tf=True
            )
        else:
            vectorizer = CountVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english'
            )
        
        # Create and fit pipeline
        self.pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('clf', MultinomialNB(alpha=self.alpha))
        ])
        
        self.pipeline.fit(train_data, train_labels)
        self.is_trained = True
        self.training_time = time.time() - start_time
    
    def predict(self, test_data: List[str]) -> List[int]:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        self.last_predictions = self.pipeline.predict(test_data)
        return self.last_predictions


class SVMNLPClassifier(NLPModel):
    """Support Vector Machine classifier for NLP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("SVM (Support Vector Machine)", "classifier", seed)
        self.ngram_range = (1, 1)
        self.max_features = None
        self.vectorizer_type = 'tfidf'
        self.C = 1.0  # Regularization parameter
        self.max_iter = 2000
        self.pipeline = None
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get model parameters specification."""
        return {
            'ngram_range': {
                'type': 'tuple',
                'default': (1, 1),
                'description': 'N-gram range',
                'choices': [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3)]
            },
            'max_features': {
                'type': 'int_or_none',
                'default': None,
                'description': 'Maximum features',
                'choices': [None, 100, 500, 1000, 5000, 10000]
            },
            'vectorizer_type': {
                'type': 'str',
                'default': 'tfidf',
                'description': 'Vectorizer type',
                'choices': ['tfidf', 'count']
            },
            'C': {
                'type': 'float',
                'default': 1.0,
                'description': 'Regularization strength',
                'min': 0.01,
                'max': 100.0
            }
        }
    
    def train(self, train_data: List[str], train_labels: List[int], **kwargs) -> None:
        """Train the model."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        
        if self.vectorizer_type == 'tfidf':
            vectorizer = TfidfVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english'
            )
        else:
            vectorizer = CountVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english'
            )
        
        self.pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('clf', LinearSVC(C=self.C, max_iter=self.max_iter, random_state=self.seed))
        ])
        
        self.pipeline.fit(train_data, train_labels)
        self.is_trained = True
        self.training_time = time.time() - start_time
    
    def predict(self, test_data: List[str]) -> List[int]:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        self.last_predictions = self.pipeline.predict(test_data)
        return self.last_predictions


class LogisticRegressionNLPClassifier(NLPModel):
    """Logistic Regression classifier for NLP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Logistic Regression (LR)", "classifier", seed)
        self.ngram_range = (1, 1)
        self.max_features = None
        self.vectorizer_type = 'tfidf'
        self.C = 1.0
        self.solver = 'saga'
        self.max_iter = 1000
        self.pipeline = None
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get model parameters specification."""
        return {
            'ngram_range': {
                'type': 'tuple',
                'default': (1, 1),
                'description': 'N-gram range',
                'choices': [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3)]
            },
            'max_features': {
                'type': 'int_or_none',
                'default': None,
                'description': 'Maximum features',
                'choices': [None, 100, 500, 1000, 5000, 10000]
            },
            'C': {
                'type': 'float',
                'default': 1.0,
                'description': 'Inverse regularization strength',
                'min': 0.01,
                'max': 100.0
            }
        }
    
    def train(self, train_data: List[str], train_labels: List[int], **kwargs) -> None:
        """Train the model."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        
        if self.vectorizer_type == 'tfidf':
            vectorizer = TfidfVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english'
            )
        else:
            vectorizer = CountVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english'
            )
        
        self.pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('clf', LogisticRegression(
                C=self.C,
                solver=self.solver,
                max_iter=self.max_iter,
                random_state=self.seed
            ))
        ])
        
        self.pipeline.fit(train_data, train_labels)
        self.is_trained = True
        self.training_time = time.time() - start_time
    
    def predict(self, test_data: List[str]) -> List[int]:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        self.last_predictions = self.pipeline.predict(test_data)
        return self.last_predictions


class RandomForestNLPClassifier(NLPModel):
    """Random Forest classifier for NLP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Random Forest (RF)", "classifier", seed)
        self.ngram_range = (1, 1)
        self.max_features = 1000
        self.vectorizer_type = 'tfidf'
        self.n_estimators = 100
        self.max_depth = None
        self.pipeline = None
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get model parameters specification."""
        return {
            'ngram_range': {
                'type': 'tuple',
                'default': (1, 1),
                'description': 'N-gram range',
                'choices': [(1, 1), (1, 2), (2, 2)]
            },
            'max_features': {
                'type': 'int',
                'default': 1000,
                'description': 'Maximum features',
                'min': 100,
                'max': 10000
            },
            'n_estimators': {
                'type': 'int',
                'default': 100,
                'description': 'Number of trees',
                'min': 10,
                'max': 500
            }
        }
    
    def train(self, train_data: List[str], train_labels: List[int], **kwargs) -> None:
        """Train the model."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        
        if self.vectorizer_type == 'tfidf':
            vectorizer = TfidfVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english',
                sublinear_tf=True
            )
        else:
            vectorizer = CountVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english'
            )
        
        self.pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('clf', RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.seed,
                n_jobs=-1
            ))
        ])
        
        self.pipeline.fit(train_data, train_labels)
        self.is_trained = True
        self.training_time = time.time() - start_time
    
    def predict(self, test_data: List[str]) -> List[int]:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        self.last_predictions = self.pipeline.predict(test_data)
        return self.last_predictions


class GradientBoostingNLPClassifier(NLPModel):
    """Gradient Boosting classifier for NLP."""
    
    def __init__(self, seed: Optional[int] = None):
        super().__init__("Gradient Boosting (GB)", "classifier", seed)
        self.ngram_range = (1, 1)
        self.max_features = 1000
        self.vectorizer_type = 'tfidf'
        self.n_estimators = 100
        self.learning_rate = 0.1
        self.max_depth = 5
        self.pipeline = None
    
    def get_parameters(self) -> Dict[str, Dict[str, Any]]:
        """Get model parameters specification."""
        return {
            'ngram_range': {
                'type': 'tuple',
                'default': (1, 1),
                'description': 'N-gram range',
                'choices': [(1, 1), (1, 2), (2, 2)]
            },
            'n_estimators': {
                'type': 'int',
                'default': 100,
                'description': 'Number of boosting stages',
                'min': 10,
                'max': 500
            },
            'learning_rate': {
                'type': 'float',
                'default': 0.1,
                'description': 'Learning rate',
                'min': 0.01,
                'max': 1.0
            }
        }
    
    def train(self, train_data: List[str], train_labels: List[int], **kwargs) -> None:
        """Train the model."""
        self.set_parameters(**kwargs)
        
        start_time = time.time()
        
        if self.vectorizer_type == 'tfidf':
            vectorizer = TfidfVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english',
                sublinear_tf=True
            )
        else:
            vectorizer = CountVectorizer(
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                stop_words='english'
            )
        
        self.pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('clf', GradientBoostingClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                random_state=self.seed
            ))
        ])
        
        self.pipeline.fit(train_data, train_labels)
        self.is_trained = True
        self.training_time = time.time() - start_time
    
    def predict(self, test_data: List[str]) -> List[int]:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        self.last_predictions = self.pipeline.predict(test_data)
        return self.last_predictions
