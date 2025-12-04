#!/usr/bin/env python3
"""
Example usage of the Keyword Extraction Module

This script demonstrates how to use the keyword extraction module
with different methods and configurations.
"""

from keyword_extraction import (
    KeywordExtractionModule,
    TFIDFKeywordExtractor,
    RAKEKeywordExtractor,
    TransformerKeywordExtractor,
    print_keywords
)


def example_basic_usage():
    """Basic usage example with the unified module."""
    print("=" * 80)
    print("EXAMPLE 1: Basic Usage with Unified Module")
    print("=" * 80)
    
    # Sample corpus
    corpus = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "Machine learning algorithms use Python libraries like scikit-learn and TensorFlow.",
        "Natural language processing in Python involves tokenization and text analysis.",
        "Data science with Python includes pandas for data manipulation and NumPy for numerical computing."
    ]
    
    # Test document
    test_doc = corpus[0]
    
    # Initialize module
    module = KeywordExtractionModule()
    
    # Fit TF-IDF if available
    try:
        module.fit_tfidf(corpus)
        print("✓ TF-IDF fitted successfully")
    except Exception as e:
        print(f"⚠ TF-IDF not available: {e}")
    
    # Extract keywords
    results = module.extract_all(test_doc, top_k=5)
    
    # Display results
    for method, keywords in results.items():
        print_keywords(method, keywords, top_n=5)


def example_rake_only():
    """Example using only RAKE (no dependencies required)."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: RAKE Extractor (No Dependencies Required)")
    print("=" * 80)
    
    text = """
    Artificial intelligence is transforming industries across the globe.
    Machine learning algorithms can process vast amounts of data to identify patterns.
    Deep learning neural networks enable computers to recognize images and understand language.
    Natural language processing allows machines to comprehend human communication.
    """
    
    extractor = RAKEKeywordExtractor(
        max_words_length=3,
        min_keyword_frequency=1
    )
    
    keywords = extractor.extract_keywords(text, top_k=10)
    print_keywords("RAKE", keywords)


def example_custom_stopwords():
    """Example with custom stopwords for RAKE."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: RAKE with Custom Stopwords")
    print("=" * 80)
    
    # Custom stopwords for a specific domain
    custom_stopwords = [
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them'
    ]
    
    text = """
    The Python programming language is widely used in data science.
    Python libraries provide powerful tools for machine learning.
    Data scientists use Python for statistical analysis and visualization.
    """
    
    extractor = RAKEKeywordExtractor(
        stopwords=custom_stopwords,
        max_words_length=2
    )
    
    keywords = extractor.extract_keywords(text, top_k=8)
    print_keywords("RAKE (Custom Stopwords)", keywords)


def example_tfidf_advanced():
    """Advanced TF-IDF example with custom parameters."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Advanced TF-IDF Configuration")
    print("=" * 80)
    
    try:
        corpus = [
            "Machine learning is revolutionizing healthcare through predictive analytics.",
            "Deep learning neural networks excel at image recognition tasks.",
            "Natural language processing enables chatbots to understand human queries.",
            "Reinforcement learning algorithms learn through trial and error.",
            "Computer vision systems can identify objects in real-time video streams."
        ]
        
        extractor = TFIDFKeywordExtractor(
            max_features=50,
            ngram_range=(1, 3),  # unigrams, bigrams, and trigrams
            stop_words='english',
            min_df=1,
            max_df=0.8  # Ignore terms that appear in more than 80% of documents
        )
        
        extractor.fit(corpus)
        
        test_doc = corpus[0]
        keywords = extractor.extract_keywords(test_doc, top_k=8)
        print_keywords("TF-IDF (Advanced)", keywords)
        
    except ImportError:
        print("⚠ TF-IDF not available (scikit-learn not installed)")


def example_transformer_spacy():
    """Example using SpaCy transformer-based extraction."""
    print("\n" + "=" * 80)
    print("EXAMPLE 5: Transformer-based Extraction (SpaCy)")
    print("=" * 80)
    
    try:
        text = """
        Quantum computing represents a paradigm shift in computational power.
        Quantum algorithms leverage superposition and entanglement principles.
        Quantum computers can solve certain problems exponentially faster than classical computers.
        Major technology companies are investing heavily in quantum computing research.
        """
        
        extractor = TransformerKeywordExtractor(
            method='spacy',
            model_name='en_core_web_sm'
        )
        
        keywords = extractor.extract_keywords(text, top_k=10)
        print_keywords("Transformer (SpaCy)", keywords)
        
    except (ImportError, OSError) as e:
        print(f"⚠ SpaCy extraction not available: {e}")
        print("   Install with: pip install spacy")
        print("   Download model: python -m spacy download en_core_web_sm")


def example_comparison():
    """Compare all available methods on the same document."""
    print("\n" + "=" * 80)
    print("EXAMPLE 6: Method Comparison")
    print("=" * 80)
    
    document = """
    Climate change is one of the most pressing challenges facing humanity today.
    Rising global temperatures are causing sea levels to rise and weather patterns to shift.
    Renewable energy sources like solar and wind power offer sustainable alternatives.
    International cooperation is essential for addressing climate change effectively.
    """
    
    corpus = [
        document,
        "Environmental protection requires global action.",
        "Sustainable energy solutions are crucial for the future.",
        "Climate science provides evidence for urgent policy changes."
    ]
    
    module = KeywordExtractionModule()
    
    # Fit TF-IDF
    try:
        module.fit_tfidf(corpus)
    except Exception:
        pass
    
    # Extract with all methods
    results = module.extract_all(document, top_k=8)
    
    print(f"\nComparing {len(results)} methods on the same document:\n")
    for method, keywords in results.items():
        print_keywords(method, keywords, top_n=8)
    
    # Show overlap
    if len(results) > 1:
        print("\n" + "-" * 80)
        print("Keyword Overlap Analysis:")
        print("-" * 80)
        
        method_keywords = {method: set([kw[0].lower() for kw in keywords]) 
                          for method, keywords in results.items()}
        
        methods = list(method_keywords.keys())
        for i, method1 in enumerate(methods):
            for method2 in methods[i+1:]:
                overlap = method_keywords[method1] & method_keywords[method2]
                if overlap:
                    print(f"\n{method1} ↔ {method2}:")
                    print(f"  {len(overlap)} common keywords: {', '.join(list(overlap)[:5])}")


def main():
    """Run all examples."""
    print("KEYWORD EXTRACTION MODULE - USAGE EXAMPLES")
    print("=" * 80)
    
    # Run examples
    example_basic_usage()
    example_rake_only()
    example_custom_stopwords()
    example_tfidf_advanced()
    example_transformer_spacy()
    example_comparison()
    
    print("\n" + "=" * 80)
    print("EXAMPLES COMPLETE")
    print("=" * 80)
    print("\nNote: Some examples may show warnings if optional dependencies")
    print("are not installed. RAKE extraction works without any dependencies.")


if __name__ == "__main__":
    main()

