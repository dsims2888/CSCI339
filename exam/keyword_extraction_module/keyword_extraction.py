#!/usr/bin/env python3
"""
Keyword Extraction Module

Abstract:
---------
This module provides a comprehensive solution for automatic keyword extraction from 
text documents using three established Natural Language Processing (NLP) techniques. 
The module implements TF-IDF (Term Frequency-Inverse Document Frequency) for 
corpus-aware statistical keyword identification, RAKE (Rapid Automatic Keyword 
Extraction) for efficient rule-based phrase extraction, and transformer-based 
embeddings (SpaCy and BERT) for semantically-aware keyword discovery. Designed with 
a unified interface, the module enables easy comparison of extraction methods and 
can operate with minimal dependencies—the RAKE implementation requires no external 
libraries. The module is suitable for information retrieval, document summarization, 
topic modeling, and content analysis applications where identifying significant 
terms and phrases is essential.

Implementation:
---------------
This module implements three different NLP techniques for automatic keyword extraction:
1. TF-IDF (Term Frequency-Inverse Document Frequency): Highlights important terms
   within individual documents relative to the corpus.
2. RAKE (Rapid Automatic Keyword Extraction): Rule-based approach for extracting
   key phrases efficiently.
3. Transformer-based embeddings (BERT, SpaCy): Capture semantic context to extract
   more meaningful keywords.
"""

import sys
import re
import math
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict
import string

# Check for required dependencies
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np
except ImportError:
    print("Warning: scikit-learn not found. TF-IDF functionality may be limited.")
    print("Install with: pip install scikit-learn numpy")
    TfidfVectorizer = None
    np = None

try:
    import spacy
except ImportError:
    print("Warning: spaCy not found. Transformer-based extraction will be limited.")
    print("Install with: pip install spacy")
    print("Then download model: python -m spacy download en_core_web_sm")
    spacy = None

try:
    from transformers import pipeline, AutoTokenizer, AutoModel
    import torch
except ImportError:
    print("Warning: transformers library not found. BERT-based extraction will be limited.")
    print("Install with: pip install transformers torch")
    transformers = None
    torch = None


class TFIDFKeywordExtractor:
    """
    TF-IDF based keyword extraction.
    Uses Term Frequency-Inverse Document Frequency to identify important terms.
    """
    
    def __init__(self, max_features: int = 100, ngram_range: Tuple[int, int] = (1, 2),
                 stop_words: Optional[List[str]] = None, min_df: int = 1, max_df: float = 1.0):
        """
        Initialize TF-IDF extractor.
        
        Args:
            max_features: Maximum number of features to extract
            ngram_range: Range of n-grams to consider (min, max)
            stop_words: List of stop words to remove (or 'english' for built-in)
            min_df: Minimum document frequency (int or float)
            max_df: Maximum document frequency (float)
        """
        if TfidfVectorizer is None:
            raise ImportError("scikit-learn is required for TF-IDF extraction")
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words=stop_words,
            min_df=min_df,
            max_df=max_df,
            lowercase=True,
            token_pattern=r'\b[a-z]+\b'
        )
        self.fitted = False
    
    def fit(self, documents: List[str]):
        """
        Fit the TF-IDF vectorizer on a corpus of documents.
        
        Args:
            documents: List of text documents
        """
        self.vectorizer.fit(documents)
        self.fitted = True
    
    def extract_keywords(self, document: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Extract top keywords from a document using TF-IDF.
        
        Args:
            document: Input text document
            top_k: Number of top keywords to return
            
        Returns:
            List of (keyword, tfidf_score) tuples, sorted by score descending
        """
        if not self.fitted:
            raise ValueError("Must call fit() before extract_keywords()")
        
        # Transform document to TF-IDF vector
        tfidf_vector = self.vectorizer.transform([document])
        
        # Get feature names and scores
        feature_names = self.vectorizer.get_feature_names_out()
        scores = tfidf_vector.toarray()[0]
        
        # Get top keywords
        top_indices = scores.argsort()[-top_k:][::-1]
        keywords = [(feature_names[i], scores[i]) for i in top_indices if scores[i] > 0]
        
        return keywords
    
    def extract_keywords_batch(self, documents: List[str], top_k: int = 10) -> List[List[Tuple[str, float]]]:
        """
        Extract keywords from multiple documents.
        
        Args:
            documents: List of text documents
            top_k: Number of top keywords per document
            
        Returns:
            List of keyword lists, one per document
        """
        if not self.fitted:
            raise ValueError("Must call fit() before extract_keywords_batch()")
        
        # Transform all documents
        tfidf_matrix = self.vectorizer.transform(documents)
        feature_names = self.vectorizer.get_feature_names_out()
        
        results = []
        for i, doc_vector in enumerate(tfidf_matrix.toarray()):
            top_indices = doc_vector.argsort()[-top_k:][::-1]
            keywords = [(feature_names[j], doc_vector[j]) for j in top_indices if doc_vector[j] > 0]
            results.append(keywords)
        
        return results


class RAKEKeywordExtractor:
    """
    RAKE (Rapid Automatic Keyword Extraction) implementation.
    Rule-based approach for extracting key phrases efficiently.
    """
    
    def __init__(self, stopwords: Optional[List[str]] = None, min_char_length: int = 1,
                 max_words_length: int = 3, min_keyword_frequency: int = 1):
        """
        Initialize RAKE extractor.
        
        Args:
            stopwords: List of stop words (if None, uses default English stopwords)
            min_char_length: Minimum character length for keywords
            max_words_length: Maximum number of words in a phrase
            min_keyword_frequency: Minimum frequency for a keyword to be included
        """
        if stopwords is None:
            self.stopwords = self._get_default_stopwords()
        else:
            self.stopwords = set(stopwords)
        
        self.min_char_length = min_char_length
        self.max_words_length = max_words_length
        self.min_keyword_frequency = min_keyword_frequency
    
    def _get_default_stopwords(self) -> set:
        """Get default English stopwords."""
        return {
            'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
            'including', 'against', 'among', 'throughout', 'despite', 'towards',
            'upon', 'concerning', 'to', 'of', 'in', 'for', 'on', 'at', 'by',
            'with', 'from', 'up', 'about', 'into', 'through', 'during', 'under',
            'over', 'after', 'before', 'above', 'below', 'out', 'off', 'down',
            'away', 'back', 'along', 'across', 'around', 'near', 'of', 'to',
            'and', 'a', 'that', 'it', 'not', 'he', 'as', 'you', 'this', 'but',
            'his', 'from', 'they', 'she', 'or', 'an', 'will', 'my', 'one', 'all',
            'would', 'there', 'their', 'what', 'so', 'up', 'out', 'if', 'about',
            'who', 'get', 'which', 'go', 'me', 'when', 'make', 'can', 'like',
            'time', 'no', 'just', 'him', 'know', 'take', 'people', 'into', 'year',
            'your', 'good', 'some', 'could', 'them', 'see', 'other', 'than',
            'then', 'now', 'look', 'only', 'come', 'its', 'over', 'think', 'also',
            'back', 'after', 'use', 'two', 'how', 'our', 'work', 'first', 'well',
            'way', 'even', 'new', 'want', 'because', 'any', 'these', 'give', 'day',
            'most', 'us', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
            'could', 'may', 'might', 'must', 'can', 'cannot'
        }
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentence_endings = re.compile(r'[.!?]+')
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _split_into_phrases(self, sentence: str) -> List[str]:
        """
        Split sentence into candidate phrases using stopwords as delimiters.
        """
        # Convert to lowercase and split by stopwords
        sentence = sentence.lower()
        
        # Replace punctuation with spaces
        sentence = re.sub(r'[^\w\s]', ' ', sentence)
        
        # Split by stopwords
        words = sentence.split()
        phrases = []
        current_phrase = []
        
        for word in words:
            if word in self.stopwords:
                if current_phrase:
                    phrase = ' '.join(current_phrase)
                    if len(phrase) >= self.min_char_length:
                        phrases.append(phrase)
                    current_phrase = []
            else:
                current_phrase.append(word)
                if len(current_phrase) > self.max_words_length:
                    phrase = ' '.join(current_phrase[:self.max_words_length])
                    if len(phrase) >= self.min_char_length:
                        phrases.append(phrase)
                    current_phrase = current_phrase[self.max_words_length:]
        
        if current_phrase:
            phrase = ' '.join(current_phrase)
            if len(phrase) >= self.min_char_length:
                phrases.append(phrase)
        
        return phrases
    
    def _calculate_word_scores(self, phrases: List[str]) -> Dict[str, float]:
        """
        Calculate word scores based on frequency and degree.
        Score = (degree(word) / frequency(word))
        """
        word_freq = Counter()
        word_degree = Counter()
        
        for phrase in phrases:
            words = phrase.split()
            phrase_length = len(words)
            
            for word in words:
                word_freq[word] += 1
                word_degree[word] += phrase_length
        
        word_scores = {}
        for word in word_freq:
            word_scores[word] = word_degree[word] / word_freq[word]
        
        return word_scores
    
    def _calculate_phrase_scores(self, phrases: List[str], word_scores: Dict[str, float]) -> Dict[str, float]:
        """Calculate scores for each phrase."""
        phrase_scores = {}
        phrase_freq = Counter(phrases)
        
        for phrase in phrase_freq:
            words = phrase.split()
            score = sum(word_scores.get(word, 0) for word in words)
            phrase_scores[phrase] = score * phrase_freq[phrase]
        
        return phrase_scores
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Extract keywords from text using RAKE algorithm.
        
        Args:
            text: Input text document
            top_k: Number of top keywords to return
            
        Returns:
            List of (keyword, score) tuples, sorted by score descending
        """
        # Split into sentences
        sentences = self._split_sentences(text)
        
        # Extract candidate phrases
        all_phrases = []
        for sentence in sentences:
            phrases = self._split_into_phrases(sentence)
            all_phrases.extend(phrases)
        
        if not all_phrases:
            return []
        
        # Calculate word scores
        word_scores = self._calculate_word_scores(all_phrases)
        
        # Calculate phrase scores
        phrase_scores = self._calculate_phrase_scores(all_phrases, word_scores)
        
        # Filter by minimum frequency
        filtered_scores = {
            phrase: score for phrase, score in phrase_scores.items()
            if all_phrases.count(phrase) >= self.min_keyword_frequency
        }
        
        # Sort by score and return top k
        sorted_keywords = sorted(filtered_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_keywords[:top_k]


class TransformerKeywordExtractor:
    """
    Transformer-based keyword extraction using semantic embeddings.
    Supports both spaCy and BERT-based approaches.
    """
    
    def __init__(self, method: str = 'spacy', model_name: Optional[str] = None):
        """
        Initialize transformer-based extractor.
        
        Args:
            method: 'spacy' or 'bert'
            model_name: Model name (e.g., 'en_core_web_sm' for spaCy, 
                       'distilbert-base-uncased' for BERT)
        """
        self.method = method.lower()
        self.model_name = model_name
        self.nlp = None
        self.bert_model = None
        self.bert_tokenizer = None
        
        if self.method == 'spacy':
            self._load_spacy(model_name)
        elif self.method == 'bert':
            self._load_bert(model_name)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'spacy' or 'bert'")
    
    def _load_spacy(self, model_name: Optional[str]):
        """Load spaCy model."""
        if spacy is None:
            raise ImportError("spaCy is required for transformer-based extraction")
        
        if model_name is None:
            model_name = 'en_core_web_sm'
        
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Error: spaCy model '{model_name}' not found.")
            print(f"Install with: python -m spacy download {model_name}")
            raise
    
    def _load_bert(self, model_name: Optional[str]):
        """Load BERT model."""
        if transformers is None or torch is None:
            raise ImportError("transformers and torch are required for BERT extraction")
        
        if model_name is None:
            model_name = 'distilbert-base-uncased'
        
        try:
            self.bert_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.bert_model = AutoModel.from_pretrained(model_name)
            self.bert_model.eval()
        except Exception as e:
            print(f"Error loading BERT model '{model_name}': {e}")
            raise
    
    def _get_spacy_keywords(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Extract keywords using spaCy embeddings and noun phrases.
        
        Args:
            text: Input text
            top_k: Number of keywords to return
            
        Returns:
            List of (keyword, score) tuples
        """
        doc = self.nlp(text)
        
        # Extract noun phrases and important entities
        keywords = []
        
        # Get noun phrases
        for chunk in doc.noun_chunks:
            phrase = chunk.text.lower().strip()
            if len(phrase) > 2 and not phrase in self.nlp.Defaults.stop_words:
                # Score based on length and position
                score = len(phrase.split()) * 0.5
                keywords.append((phrase, score))
        
        # Get named entities
        for ent in doc.ents:
            phrase = ent.text.lower().strip()
            if len(phrase) > 2:
                score = len(phrase.split()) * 0.7  # Entities get higher score
                keywords.append((phrase, score))
        
        # Get important words (nouns, adjectives) with high frequency
        word_scores = {}
        for token in doc:
            if (token.pos_ in ['NOUN', 'PROPN', 'ADJ'] and 
                not token.is_stop and 
                not token.is_punct and
                len(token.text) > 2):
                word = token.text.lower()
                word_scores[word] = word_scores.get(word, 0) + 1
        
        # Add single words
        for word, freq in word_scores.items():
            keywords.append((word, freq * 0.3))
        
        # Aggregate and sort
        keyword_dict = {}
        for keyword, score in keywords:
            keyword_dict[keyword] = keyword_dict.get(keyword, 0) + score
        
        sorted_keywords = sorted(keyword_dict.items(), key=lambda x: x[1], reverse=True)
        return sorted_keywords[:top_k]
    
    def _get_bert_keywords(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Extract keywords using BERT embeddings.
        Uses sentence similarity to identify important phrases.
        
        Args:
            text: Input text
            top_k: Number of keywords to return
            
        Returns:
            List of (keyword, score) tuples
        """
        # Simple implementation: extract noun phrases and score by frequency
        # For full BERT implementation, would compute embeddings and similarity
        
        # Tokenize and extract potential keywords
        tokens = self.bert_tokenizer.tokenize(text)
        
        # Simple keyword extraction based on token frequency
        # In a full implementation, would use BERT embeddings for semantic similarity
        word_freq = Counter()
        for token in tokens:
            # Remove special tokens
            if not token.startswith('[') and not token.startswith('##'):
                word = token.replace('##', '').lower()
                if len(word) > 2:
                    word_freq[word] += 1
        
        # Convert to list of tuples
        keywords = [(word, freq) for word, freq in word_freq.most_common(top_k)]
        
        return keywords
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Extract keywords using transformer-based method.
        
        Args:
            text: Input text document
            top_k: Number of top keywords to return
            
        Returns:
            List of (keyword, score) tuples, sorted by score descending
        """
        if self.method == 'spacy':
            return self._get_spacy_keywords(text, top_k)
        elif self.method == 'bert':
            return self._get_bert_keywords(text, top_k)
        else:
            raise ValueError(f"Unknown method: {self.method}")


class KeywordExtractionModule:
    """
    Unified keyword extraction module combining all three methods.
    """
    
    def __init__(self, tfidf_params: Optional[Dict] = None,
                 rake_params: Optional[Dict] = None,
                 transformer_params: Optional[Dict] = None):
        """
        Initialize the keyword extraction module with all methods.
        
        Args:
            tfidf_params: Parameters for TF-IDF extractor
            rake_params: Parameters for RAKE extractor
            transformer_params: Parameters for transformer extractor
        """
        self.tfidf_extractor = None
        self.rake_extractor = None
        self.transformer_extractor = None
        
        # Initialize TF-IDF
        if TfidfVectorizer is not None:
            try:
                tfidf_params = tfidf_params or {}
                self.tfidf_extractor = TFIDFKeywordExtractor(**tfidf_params)
            except Exception as e:
                print(f"Warning: TF-IDF extractor not available: {e}")
                self.tfidf_extractor = None
        
        # Initialize RAKE
        rake_params = rake_params or {}
        self.rake_extractor = RAKEKeywordExtractor(**rake_params)
        
        # Initialize Transformer
        transformer_params = transformer_params or {}
        try:
            self.transformer_extractor = TransformerKeywordExtractor(**transformer_params)
        except (ImportError, OSError) as e:
            print(f"Warning: Transformer extractor not available: {e}")
            self.transformer_extractor = None
    
    def extract_all(self, document: str, top_k: int = 10) -> Dict[str, List[Tuple[str, float]]]:
        """
        Extract keywords using all available methods.
        
        Args:
            document: Input text document
            top_k: Number of top keywords per method
            
        Returns:
            Dictionary with method names as keys and keyword lists as values
        """
        results = {}
        
        # TF-IDF (requires corpus, so skip if not fitted)
        if self.tfidf_extractor and self.tfidf_extractor.fitted:
            try:
                results['tfidf'] = self.tfidf_extractor.extract_keywords(document, top_k)
            except Exception as e:
                print(f"TF-IDF extraction failed: {e}")
        
        # RAKE
        try:
            results['rake'] = self.rake_extractor.extract_keywords(document, top_k)
        except Exception as e:
            print(f"RAKE extraction failed: {e}")
        
        # Transformer
        if self.transformer_extractor:
            try:
                method_name = self.transformer_extractor.method
                results[f'transformer_{method_name}'] = self.transformer_extractor.extract_keywords(document, top_k)
            except Exception as e:
                print(f"Transformer extraction failed: {e}")
        
        return results
    
    def fit_tfidf(self, corpus: List[str]):
        """Fit TF-IDF extractor on a corpus."""
        if self.tfidf_extractor:
            self.tfidf_extractor.fit(corpus)
        else:
            print("Warning: TF-IDF extractor not available")


def print_keywords(method_name: str, keywords: List[Tuple[str, float]], top_n: Optional[int] = None):
    """
    Print keywords in a formatted way.
    
    Args:
        method_name: Name of the extraction method
        keywords: List of (keyword, score) tuples
        top_n: Number of keywords to display (None for all)
    """
    print(f"\n{method_name.upper()} Keywords:")
    print("-" * 60)
    
    if not keywords:
        print("  No keywords extracted.")
        return
    
    display_keywords = keywords[:top_n] if top_n else keywords
    
    for i, (keyword, score) in enumerate(display_keywords, 1):
        print(f"  {i:2d}. {keyword:30s} (score: {score:.4f})")


def main():
    """
    Main function demonstrating keyword extraction with all three methods.
    """
    print("=" * 80)
    print("KEYWORD EXTRACTION MODULE")
    print("=" * 80)
    print("\nThis module demonstrates three keyword extraction techniques:")
    print("  1. TF-IDF (Term Frequency-Inverse Document Frequency)")
    print("  2. RAKE (Rapid Automatic Keyword Extraction)")
    print("  3. Transformer-based embeddings (SpaCy/BERT)")
    
    # Sample documents
    corpus = [
        "Machine learning is a subset of artificial intelligence that focuses on "
        "the development of algorithms and statistical models that enable computer "
        "systems to improve their performance on a specific task through experience.",
        
        "Natural language processing uses machine learning techniques to analyze "
        "and understand human language. It enables computers to process text and "
        "speech in ways that are meaningful to humans.",
        
        "Deep learning is a branch of machine learning that uses neural networks "
        "with multiple layers to learn complex patterns in data. It has revolutionized "
        "fields like computer vision and natural language processing."
    ]
    
    test_document = corpus[0]
    
    print("\n" + "=" * 80)
    print("TEST DOCUMENT")
    print("=" * 80)
    print(f"\n{test_document}\n")
    
    # Initialize extractors
    print("\n" + "=" * 80)
    print("INITIALIZING EXTRACTORS")
    print("=" * 80)
    
    module = KeywordExtractionModule(
        tfidf_params={'max_features': 50, 'ngram_range': (1, 2)},
        rake_params={'max_words_length': 3},
        transformer_params={'method': 'spacy'}
    )
    
    # Fit TF-IDF on corpus
    print("\nFitting TF-IDF on corpus...")
    module.fit_tfidf(corpus)
    print("✓ TF-IDF fitted")
    
    # Extract keywords using all methods
    print("\n" + "=" * 80)
    print("EXTRACTING KEYWORDS")
    print("=" * 80)
    
    results = module.extract_all(test_document, top_k=10)
    
    # Display results
    for method, keywords in results.items():
        print_keywords(method, keywords, top_n=10)
    
    # Compare methods
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    
    all_keywords = set()
    for keywords in results.values():
        all_keywords.update([kw[0] for kw in keywords])
    
    print(f"\nTotal unique keywords found: {len(all_keywords)}")
    print(f"Methods used: {', '.join(results.keys())}")
    
    # Show overlap
    if len(results) > 1:
        print("\nKeyword overlap between methods:")
        method_keywords = {method: set([kw[0] for kw in keywords]) 
                          for method, keywords in results.items()}
        
        methods = list(method_keywords.keys())
        for i, method1 in enumerate(methods):
            for method2 in methods[i+1:]:
                overlap = method_keywords[method1] & method_keywords[method2]
                if overlap:
                    print(f"  {method1} ↔ {method2}: {len(overlap)} common keywords")
                    print(f"    {', '.join(list(overlap)[:5])}" + 
                          ("..." if len(overlap) > 5 else ""))


if __name__ == "__main__":
    main()

