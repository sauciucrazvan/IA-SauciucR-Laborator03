"""Extended NLP Datasets with multiple options for classification."""

import numpy as np
from typing import Tuple, List, Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class TextDataset:
    """Standard text dataset format."""
    texts: List[str]
    labels: List[int]
    class_names: List[str]
    name: str
    description: str
    num_classes: int
    num_samples: int
    
    def __post_init__(self):
        self.num_samples = len(self.texts)
        self.num_classes = len(set(self.labels))


class NLPDatasetLoader:
    """Loader for various NLP datasets."""
    
    @staticmethod
    def load_20newsgroups_extended(categories: Optional[List[str]] = None) -> Tuple[TextDataset, TextDataset]:
        """Load 20 Newsgroups dataset - one of the most popular text classification benchmarks.
        
        Contains posts from 20 different newsgroups. Great for multi-class text categorization.
        """
        from sklearn.datasets import fetch_20newsgroups
        
        if categories is None:
            categories = [
                'alt.atheism',
                'soc.religion.christian',
                'comp.graphics',
                'sci.med',
                'sci.space',
                'talk.politics.guns',
                'talk.religion.misc',
                'comp.windows.x'
            ]
        
        train = fetch_20newsgroups(
            subset='train',
            categories=categories,
            remove=('headers', 'footers', 'quotes'),
            download_if_missing=True
        )
        
        test = fetch_20newsgroups(
            subset='test',
            categories=categories,
            remove=('headers', 'footers', 'quotes'),
            download_if_missing=True
        )
        
        train_dataset = TextDataset(
            texts=train.data,
            labels=train.target.tolist(),
            class_names=train.target_names,
            name="20 Newsgroups (Extended)",
            description="Multi-class text classification with 8 newsgroup categories",
            num_classes=len(categories),
            num_samples=len(train.data)
        )
        
        test_dataset = TextDataset(
            texts=test.data,
            labels=test.target.tolist(),
            class_names=test.target_names,
            name="20 Newsgroups Test",
            description="Test set for 20 Newsgroups",
            num_classes=len(categories),
            num_samples=len(test.data)
        )
        
        return train_dataset, test_dataset
    
    @staticmethod
    def load_imdb_sentiment() -> Tuple[TextDataset, TextDataset]:
        """Load IMDB Movie Reviews dataset - large-scale binary sentiment classification.
        
        Contains 100K movie reviews (50K for training, 50K for testing).
        Excellent for sentiment analysis tasks.
        """
        try:
            from datasets import load_dataset
            
            dataset = load_dataset('imdb', trust_remote_code=True)
            
            # Take full dataset - very large!
            train_data = dataset['train']
            test_data = dataset['test']
            
            train_dataset = TextDataset(
                texts=[d['text'] for d in train_data],
                labels=[d['label'] for d in train_data],
                class_names=['Negative', 'Positive'],
                name="IMDB Movie Reviews",
                description="100K movie reviews for binary sentiment classification",
                num_classes=2,
                num_samples=len(train_data)
            )
            
            test_dataset = TextDataset(
                texts=[d['text'] for d in test_data],
                labels=[d['label'] for d in test_data],
                class_names=['Negative', 'Positive'],
                name="IMDB Test",
                description="Test set for IMDB reviews",
                num_classes=2,
                num_samples=len(test_data)
            )
            
            return train_dataset, test_dataset
        except Exception as e:
            print(f"Error loading IMDB: {e}")
            return None, None
    
    @staticmethod
    def load_ag_news_extended() -> Tuple[TextDataset, TextDataset]:
        """Load AG News dataset - large-scale news categorization.
        
        Contains news articles from 4 categories: World, Business, Sports, Technology.
        120K training + 7.6K test samples.
        """
        try:
            from datasets import load_dataset
            
            dataset = load_dataset('ag_news', trust_remote_code=True)
            
            # Use larger subset
            train_size = min(len(dataset['train']), 25000)  # Up to 25K training samples
            test_size = min(len(dataset['test']), 7600)
            
            train_data = dataset['train'].select(range(train_size))
            test_data = dataset['test'].select(range(test_size))
            
            class_names = ['World', 'Sports', 'Business', 'Technology']
            
            train_dataset = TextDataset(
                texts=[d['text'] for d in train_data],
                labels=[d['label'] for d in train_data],
                class_names=class_names,
                name="AG News (Extended)",
                description="News categorization with 25K training samples",
                num_classes=4,
                num_samples=len(train_data)
            )
            
            test_dataset = TextDataset(
                texts=[d['text'] for d in test_data],
                labels=[d['label'] for d in test_data],
                class_names=class_names,
                name="AG News Test",
                description="Test set for AG News",
                num_classes=4,
                num_samples=len(test_data)
            )
            
            return train_dataset, test_dataset
        except Exception as e:
            print(f"Error loading AG News: {e}")
            return None, None
    
    @staticmethod
    def load_dbpedia_classification() -> Tuple[TextDataset, TextDataset]:
        """Load DBpedia Classification dataset - 14-class topic classification.
        
        Uses Wikipedia abstracts. 560K training, 70K test samples across 14 categories.
        Categories: Company, Educational Institution, Artist, Athlete, Office Holder,
        Mean of Transportation, Building, Natural Place, Village, Animal, Plant, Album,
        Film, Written Work.
        """
        try:
            from datasets import load_dataset
            
            dataset = load_dataset('dbpedia_14', trust_remote_code=True)
            
            # Use substantial sample
            train_size = min(len(dataset['train']), 20000)
            test_size = min(len(dataset['test']), 5000)
            
            train_data = dataset['train'].select(range(train_size))
            test_data = dataset['test'].select(range(test_size))
            
            class_names = [
                'Company', 'Educational Institution', 'Artist', 'Athlete',
                'Office Holder', 'Mean of Transportation', 'Building',
                'Natural Place', 'Village', 'Animal', 'Plant', 'Album', 'Film', 'Written Work'
            ]
            
            train_dataset = TextDataset(
                texts=[d['content'] for d in train_data],
                labels=[d['label'] for d in train_data],
                class_names=class_names,
                name="DBpedia Classification",
                description="14-class topic classification from Wikipedia abstracts",
                num_classes=14,
                num_samples=len(train_data)
            )
            
            test_dataset = TextDataset(
                texts=[d['content'] for d in test_data],
                labels=[d['label'] for d in test_data],
                class_names=class_names,
                name="DBpedia Test",
                description="Test set for DBpedia classification",
                num_classes=14,
                num_samples=len(test_data)
            )
            
            return train_dataset, test_dataset
        except Exception as e:
            print(f"Error loading DBpedia: {e}")
            return None, None
    
    @staticmethod
    def load_yelp_polarity() -> Tuple[TextDataset, TextDataset]:
        """Load Yelp Polarity dataset - binary sentiment classification.
        
        Contains 560K training and 38K test reviews from Yelp.
        1-2 stars = negative, 4-5 stars = positive.
        """
        try:
            from datasets import load_dataset
            
            dataset = load_dataset('yelp_polarity', trust_remote_code=True)
            
            train_size = min(len(dataset['train']), 20000)
            test_size = min(len(dataset['test']), 5000)
            
            train_data = dataset['train'].select(range(train_size))
            test_data = dataset['test'].select(range(test_size))
            
            train_dataset = TextDataset(
                texts=[d['text'] for d in train_data],
                labels=[d['label'] for d in train_data],
                class_names=['Negative', 'Positive'],
                name="Yelp Polarity",
                description="Binary sentiment classification from Yelp reviews",
                num_classes=2,
                num_samples=len(train_data)
            )
            
            test_dataset = TextDataset(
                texts=[d['text'] for d in test_data],
                labels=[d['label'] for d in test_data],
                class_names=['Negative', 'Positive'],
                name="Yelp Polarity Test",
                description="Test set for Yelp sentiment classification",
                num_classes=2,
                num_samples=len(test_data)
            )
            
            return train_dataset, test_dataset
        except Exception as e:
            print(f"Error loading Yelp Polarity: {e}")
            return None, None
    
    @staticmethod
    def load_amazon_reviews_polarity() -> Tuple[TextDataset, TextDataset]:
        """Load Amazon Reviews dataset - binary sentiment classification.
        
        Contains Amazon product reviews. 3.6M+ training samples available.
        """
        try:
            from datasets import load_dataset
            
            dataset = load_dataset('amazon_polarity', trust_remote_code=True)
            
            train_size = min(len(dataset['train']), 15000)
            test_size = min(len(dataset['test']), 4000)
            
            train_data = dataset['train'].select(range(train_size))
            test_data = dataset['test'].select(range(test_size))
            
            train_dataset = TextDataset(
                texts=[d['content'] for d in train_data],
                labels=[d['label'] - 1 for d in train_data],  # Convert 1,2 to 0,1
                class_names=['Negative', 'Positive'],
                name="Amazon Reviews Polarity",
                description="Binary sentiment classification from Amazon product reviews",
                num_classes=2,
                num_samples=len(train_data)
            )
            
            test_dataset = TextDataset(
                texts=[d['content'] for d in test_data],
                labels=[d['label'] - 1 for d in test_data],
                class_names=['Negative', 'Positive'],
                name="Amazon Reviews Test",
                description="Test set for Amazon reviews",
                num_classes=2,
                num_samples=len(test_data)
            )
            
            return train_dataset, test_dataset
        except Exception as e:
            print(f"Error loading Amazon Reviews: {e}")
            return None, None
    
    @staticmethod
    def load_customer_reviews_synthetic() -> Tuple[TextDataset, TextDataset]:
        """Load synthetic customer reviews dataset - 3-class sentiment.
        
        Synthetically generated but realistic customer reviews.
        """
        try:
            from datasets import load_dataset
            
            dataset = load_dataset('SetFit/SentEval-CR', trust_remote_code=True)
            
            # Use whatever is available
            if 'train' in dataset:
                train_data = dataset['train']
                train_texts = [d['text'] for d in train_data]
                train_labels = [d['label'] for d in train_data]
                
                test_data = dataset['test'] if 'test' in dataset else dataset['validation']
                test_texts = [d['text'] for d in test_data]
                test_labels = [d['label'] for d in test_data]
                
                # Determine number of classes
                num_classes = len(set(train_labels))
                class_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
                class_names_list = [class_names.get(i, f'Class{i}') for i in range(num_classes)]
                
                train_dataset = TextDataset(
                    texts=train_texts,
                    labels=train_labels,
                    class_names=class_names_list,
                    name="Customer Reviews",
                    description="Multi-class customer review sentiment analysis",
                    num_classes=num_classes,
                    num_samples=len(train_texts)
                )
                
                test_dataset = TextDataset(
                    texts=test_texts,
                    labels=test_labels,
                    class_names=class_names_list,
                    name="Customer Reviews Test",
                    description="Test set for customer reviews",
                    num_classes=num_classes,
                    num_samples=len(test_texts)
                )
                
                return train_dataset, test_dataset
        except:
            pass
        
        return None, None
    
    @staticmethod
    def get_all_available_datasets() -> Dict[str, Any]:
        """Get all available datasets with their loaders."""
        return {
            '20newsgroups': {
                'loader': NLPDatasetLoader.load_20newsgroups_extended,
                'name': '20 Newsgroups',
                'description': 'Multi-class newsgroup classification (8 categories, ~5.5K posts)',
                'type': 'multiclass'
            },
            'imdb': {
                'loader': NLPDatasetLoader.load_imdb_sentiment,
                'name': 'IMDB Reviews',
                'description': 'Binary sentiment classification (100K movie reviews)',
                'type': 'binary'
            },
            'ag_news': {
                'loader': NLPDatasetLoader.load_ag_news_extended,
                'name': 'AG News',
                'description': 'News categorization (4 categories, 25K+ articles)',
                'type': 'multiclass'
            },
            'dbpedia': {
                'loader': NLPDatasetLoader.load_dbpedia_classification,
                'name': 'DBpedia',
                'description': 'Topic classification (14 categories, 20K+ samples)',
                'type': 'multiclass'
            },
            'yelp_polarity': {
                'loader': NLPDatasetLoader.load_yelp_polarity,
                'name': 'Yelp Polarity',
                'description': 'Binary sentiment from Yelp reviews (20K+ samples)',
                'type': 'binary'
            },
            'amazon_polarity': {
                'loader': NLPDatasetLoader.load_amazon_reviews_polarity,
                'name': 'Amazon Reviews',
                'description': 'Binary sentiment from Amazon reviews (15K+ samples)',
                'type': 'binary'
            }
        }
    
    @staticmethod
    def load_dataset_by_name(name: str) -> Tuple[Optional[TextDataset], Optional[TextDataset]]:
        """Load a dataset by name."""
        datasets = NLPDatasetLoader.get_all_available_datasets()
        
        if name not in datasets:
            print(f"Unknown dataset: {name}")
            print(f"Available datasets: {list(datasets.keys())}")
            return None, None
        
        loader = datasets[name]['loader']
        return loader()
