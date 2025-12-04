"""
Keyword Extraction Module

A comprehensive Python module for automatic keyword extraction using three NLP techniques:
1. TF-IDF (Term Frequency-Inverse Document Frequency)
2. RAKE (Rapid Automatic Keyword Extraction)
3. Transformer-based embeddings (BERT, SpaCy)
"""

from .keyword_extraction import (
    KeywordExtractionModule,
    TFIDFKeywordExtractor,
    RAKEKeywordExtractor,
    TransformerKeywordExtractor,
    print_keywords
)

__all__ = [
    'KeywordExtractionModule',
    'TFIDFKeywordExtractor',
    'RAKEKeywordExtractor',
    'TransformerKeywordExtractor',
    'print_keywords'
]

__version__ = '1.0.0'

