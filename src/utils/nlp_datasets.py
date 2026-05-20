import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class NLPDatasets:
    
    @staticmethod
    def load_20newsgroups_small():
        categories = ['sci.space', 'rec.sport.hockey', 'talk.politics.guns', 'comp.graphics']
        train = fetch_20newsgroups(
            subset='train', categories=categories,
            remove=('headers', 'footers', 'quotes'),
        )
        test = fetch_20newsgroups(
            subset='test', categories=categories,
            remove=('headers', 'footers', 'quotes'),
        )
        return train, test, categories
    
    @staticmethod
    def load_movie_reviews():
        try:
            from datasets import load_dataset
            dataset = load_dataset('imdb')
            
            train_data = dataset['train']
            test_data = dataset['test']
            
            train_texts = [d['text'] for d in train_data]
            train_labels = [d['label'] for d in train_data]
            
            test_texts = [d['text'] for d in test_data]
            test_labels = [d['label'] for d in test_data]
            
            class SimpleDataset:
                def __init__(self, texts, labels, names):
                    self.data = texts
                    self.target = np.array(labels)
                    self.target_names = names
            
            train = SimpleDataset(train_texts, train_labels, ['Negative', 'Positive'])
            test = SimpleDataset(test_texts, test_labels, ['Negative', 'Positive'])
            
            return train, test, ['Negative', 'Positive']
        except Exception as e:
            print(f"Error loading movie reviews: {e}")
            return None, None, None
    
    @staticmethod
    def load_ag_news():
        try:
            from datasets import load_dataset
            dataset = load_dataset('ag_news')
            
            train_data = dataset['train'].select(range(min(5000, len(dataset['train']))))
            test_data = dataset['test'].select(range(min(2000, len(dataset['test']))))
            
            train_texts = [d['text'] for d in train_data]
            train_labels = [d['label'] for d in train_data]
            
            test_texts = [d['text'] for d in test_data]
            test_labels = [d['label'] for d in test_data]
            
            class SimpleDataset:
                def __init__(self, texts, labels, names):
                    self.data = texts
                    self.target = np.array(labels)
                    self.target_names = names
            
            names = ['World', 'Sports', 'Business', 'Technology']
            train = SimpleDataset(train_texts, train_labels, names)
            test = SimpleDataset(test_texts, test_labels, names)
            
            return train, test, names
        except Exception as e:
            print(f"Error loading AG News: {e}")
            return None, None, None
    
    @staticmethod
    def load_custom_sentiment():
        try:
            from datasets import load_dataset
            dataset = load_dataset('yelp_polarity')
            
            train_data = dataset['train'].select(range(min(3000, len(dataset['train']))))
            test_data = dataset['test'].select(range(min(1000, len(dataset['test']))))
            
            train_texts = [d['text'] for d in train_data]
            train_labels = [d['label'] for d in train_data]
            
            test_texts = [d['text'] for d in test_data]
            test_labels = [d['label'] for d in test_data]
            
            class SimpleDataset:
                def __init__(self, texts, labels, names):
                    self.data = texts
                    self.target = np.array(labels)
                    self.target_names = names
            
            train = SimpleDataset(train_texts, train_labels, ['Negative', 'Positive'])
            test = SimpleDataset(test_texts, test_labels, ['Negative', 'Positive'])
            
            return train, test, ['Negative', 'Positive']
        except Exception as e:
            print(f"Error loading Yelp Polarity: {e}")
            return None, None, None
    
    @staticmethod
    def get_all_datasets():
        datasets = {
            '20 Newsgroups (4 cat.)': ('20newsgroups', NLPDatasets.load_20newsgroups_small),
            'Movie Reviews (IMDB)': ('imdb', NLPDatasets.load_movie_reviews),
            'AG News (4 cat.)': ('ag_news', NLPDatasets.load_ag_news),
            'Yelp Sentiment': ('yelp', NLPDatasets.load_custom_sentiment),
        }
        return datasets
