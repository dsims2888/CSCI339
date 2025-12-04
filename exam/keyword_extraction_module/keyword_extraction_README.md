# Keyword Extraction Module

## Abstract

This module provides a comprehensive solution for automatic keyword extraction from text documents using three established Natural Language Processing (NLP) techniques. The module implements TF-IDF (Term Frequency-Inverse Document Frequency) for corpus-aware statistical keyword identification, RAKE (Rapid Automatic Keyword Extraction) for efficient rule-based phrase extraction, and transformer-based embeddings (SpaCy and BERT) for semantically-aware keyword discovery. Designed with a unified interface, the module enables easy comparison of extraction methods and can operate with minimal dependencies—the RAKE implementation requires no external libraries. The module is suitable for information retrieval, document summarization, topic modeling, and content analysis applications where identifying significant terms and phrases is essential.

## Overview

A comprehensive Python module for automatic keyword extraction using three established NLP techniques:

1. **TF-IDF (Term Frequency-Inverse Document Frequency)**: Highlights important terms within individual documents relative to the corpus
2. **RAKE (Rapid Automatic Keyword Extraction)**: Rule-based approach for extracting key phrases efficiently
3. **Transformer-based embeddings (BERT, SpaCy)**: Captures semantic context to extract more meaningful keywords

## Features

- **TF-IDF Extraction**: Uses scikit-learn's TfidfVectorizer for efficient TF-IDF computation
- **RAKE Algorithm**: Pure Python implementation with customizable stopwords and phrase length
- **Transformer-based**: Supports both SpaCy (for semantic analysis) and BERT (for deep semantic understanding)
- **Unified Interface**: Single module that combines all three methods for easy comparison

## Installation

### Basic Installation (RAKE only - no dependencies)

The RAKE extractor works without any external dependencies. For full functionality:

```bash
pip install scikit-learn numpy spacy transformers torch
python -m spacy download en_core_web_sm
```

Or use the requirements file:

```bash
pip install -r keyword_extraction_requirements.txt
python -m spacy download en_core_web_sm
```

## Usage

### Basic Usage

```python
# If running from within the keyword_extraction_module folder:
from keyword_extraction import KeywordExtractionModule

# Or if running from the exam folder:
from keyword_extraction_module.keyword_extraction import KeywordExtractionModule

# Or using the package:
from keyword_extraction_module import KeywordExtractionModule

# Initialize the module
module = KeywordExtractionModule()

# Prepare a corpus (for TF-IDF)
corpus = [
    "Machine learning is a subset of artificial intelligence...",
    "Natural language processing uses machine learning...",
    "Deep learning uses neural networks..."
]

# Fit TF-IDF on corpus
module.fit_tfidf(corpus)

# Extract keywords from a document
document = "Machine learning algorithms can learn from data..."
results = module.extract_all(document, top_k=10)

# Access results by method
tfidf_keywords = results.get('tfidf', [])
rake_keywords = results.get('rake', [])
spacy_keywords = results.get('transformer_spacy', [])
```

### Individual Extractors

#### TF-IDF Extractor

```python
from keyword_extraction_module import TFIDFKeywordExtractor
# Or: from keyword_extraction_module.keyword_extraction import TFIDFKeywordExtractor

# Initialize with custom parameters
extractor = TFIDFKeywordExtractor(
    max_features=100,
    ngram_range=(1, 2),  # unigrams and bigrams
    stop_words='english',
    min_df=1,
    max_df=0.95
)

# Fit on corpus
corpus = ["document 1", "document 2", "document 3"]
extractor.fit(corpus)

# Extract keywords
keywords = extractor.extract_keywords("Your document text here", top_k=10)
for keyword, score in keywords:
    print(f"{keyword}: {score}")
```

#### RAKE Extractor

```python
from keyword_extraction_module import RAKEKeywordExtractor
# Or: from keyword_extraction_module.keyword_extraction import RAKEKeywordExtractor

# Initialize with custom parameters
extractor = RAKEKeywordExtractor(
    stopwords=None,  # Uses default English stopwords
    min_char_length=1,
    max_words_length=3,  # Maximum 3 words per phrase
    min_keyword_frequency=1
)

# Extract keywords (no fitting required)
keywords = extractor.extract_keywords("Your document text here", top_k=10)
for keyword, score in keywords:
    print(f"{keyword}: {score}")
```

#### Transformer-based Extractor

```python
from keyword_extraction_module import TransformerKeywordExtractor
# Or: from keyword_extraction_module.keyword_extraction import TransformerKeywordExtractor

# Using SpaCy
extractor = TransformerKeywordExtractor(
    method='spacy',
    model_name='en_core_web_sm'  # or None for default
)

keywords = extractor.extract_keywords("Your document text here", top_k=10)

# Using BERT (requires transformers library)
extractor_bert = TransformerKeywordExtractor(
    method='bert',
    model_name='distilbert-base-uncased'  # or None for default
)

keywords_bert = extractor_bert.extract_keywords("Your document text here", top_k=10)
```

## Example Output

```
TF-IDF Keywords:
------------------------------------------------------------
   1. machine learning              (score: 0.4523)
   2. artificial intelligence      (score: 0.3891)
   3. algorithms                   (score: 0.3124)
   4. statistical models           (score: 0.2876)
   5. computer systems             (score: 0.2456)

RAKE Keywords:
------------------------------------------------------------
   1. enable computer systems       (score: 9.0000)
   2. machine learning              (score: 4.0000)
   3. artificial intelligence      (score: 4.0000)
   4. statistical models           (score: 4.0000)
   5. specific task                (score: 4.0000)

TRANSFORMER_SPACY Keywords:
------------------------------------------------------------
   1. machine learning              (score: 1.0000)
   2. artificial intelligence      (score: 1.4000)
   3. algorithms                   (score: 0.3000)
   4. statistical models           (score: 1.0000)
   5. computer systems             (score: 1.0000)
```

## Method Comparison

| Method | Strengths | Best For |
|--------|-----------|----------|
| **TF-IDF** | Fast, corpus-aware, handles large datasets | Document collections, information retrieval |
| **RAKE** | No training needed, extracts phrases, language-agnostic | Single documents, quick extraction |
| **Transformer** | Semantic understanding, context-aware | Semantic analysis, domain-specific terms |

## Parameters

### TFIDFKeywordExtractor

- `max_features`: Maximum number of features to extract (default: 100)
- `ngram_range`: Tuple of (min, max) n-gram range (default: (1, 2))
- `stop_words`: List of stopwords or 'english' (default: None)
- `min_df`: Minimum document frequency (default: 1)
- `max_df`: Maximum document frequency (default: 1.0)

### RAKEKeywordExtractor

- `stopwords`: List of stopwords (default: None, uses built-in English stopwords)
- `min_char_length`: Minimum character length for keywords (default: 1)
- `max_words_length`: Maximum words per phrase (default: 3)
- `min_keyword_frequency`: Minimum frequency threshold (default: 1)

### TransformerKeywordExtractor

- `method`: 'spacy' or 'bert' (default: 'spacy')
- `model_name`: Model name (default: 'en_core_web_sm' for spaCy, 'distilbert-base-uncased' for BERT)

## Running the Demo

```bash
# From the exam folder:
python keyword_extraction_module/keyword_extraction.py

# Or from within the keyword_extraction_module folder:
cd exam/keyword_extraction_module
python keyword_extraction.py
```

This will run a demonstration with sample documents showing all three extraction methods.

## Notes

- **TF-IDF** requires a corpus to fit on before extracting keywords from individual documents
- **RAKE** works independently on single documents without any training
- **Transformer methods** require model downloads (spaCy models or BERT checkpoints)
- The module gracefully handles missing dependencies and will use available methods

## License

This module is provided as educational material for NLP keyword extraction techniques.

