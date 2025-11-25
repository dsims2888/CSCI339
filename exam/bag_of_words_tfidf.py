#!/usr/bin/env python3
"""
Bag-of-Words and TF-IDF Extraction Program

This program extracts bag-of-words and TF-IDF features from a collection of documents.
It can process documents from files or from a list of text strings.
"""

import os
import re
from collections import Counter
from typing import List, Dict, Tuple
import math


def preprocess_text(text: str) -> List[str]:
    """
    Preprocess text by:
    1. Converting to lowercase
    2. Removing punctuation and special characters
    3. Tokenizing (splitting into words)
    4. Removing empty tokens
    
    Args:
        text: Input text string
        
    Returns:
        List of preprocessed tokens
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation and special characters, keep only alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Split into tokens (words)
    tokens = text.split()
    
    # Remove empty tokens
    tokens = [token for token in tokens if token.strip()]
    
    return tokens


def build_vocabulary(documents: List[List[str]]) -> List[str]:
    """
    Build vocabulary from a collection of tokenized documents.
    
    Args:
        documents: List of documents, where each document is a list of tokens
        
    Returns:
        Sorted list of unique words (vocabulary)
    """
    vocabulary = set()
    for doc in documents:
        vocabulary.update(doc)
    
    return sorted(list(vocabulary))


def extract_bag_of_words(documents: List[List[str]], vocabulary: List[str] = None) -> Tuple[List[Dict[str, int]], List[str]]:
    """
    Extract bag-of-words representation from documents.
    
    Args:
        documents: List of documents, where each document is a list of tokens
        vocabulary: Optional vocabulary list. If None, will be built from documents.
        
    Returns:
        Tuple of (bag_of_words_list, vocabulary)
        - bag_of_words_list: List of dictionaries, one per document
        - vocabulary: List of all unique words
    """
    if vocabulary is None:
        vocabulary = build_vocabulary(documents)
    
    bag_of_words_list = []
    
    for doc in documents:
        # Count word frequencies in this document
        word_counts = Counter(doc)
        
        # Create a dictionary with all vocabulary words (0 if not present)
        bow_dict = {word: word_counts.get(word, 0) for word in vocabulary}
        
        bag_of_words_list.append(bow_dict)
    
    return bag_of_words_list, vocabulary


def calculate_tf(term: str, document: List[str]) -> float:
    """
    Calculate Term Frequency (TF) for a term in a document.
    
    Args:
        term: The term to calculate TF for
        document: List of tokens in the document
        
    Returns:
        TF score (term count / total terms)
    """
    if len(document) == 0:
        return 0.0
    
    term_count = document.count(term)
    return term_count / len(document)


def calculate_idf(term: str, documents: List[List[str]]) -> float:
    """
    Calculate Inverse Document Frequency (IDF) for a term across all documents.
    
    Args:
        term: The term to calculate IDF for
        documents: List of documents, where each document is a list of tokens
        
    Returns:
        IDF score: log(total_docs / docs_containing_term)
    """
    total_docs = len(documents)
    if total_docs == 0:
        return 0.0
    
    docs_with_term = sum(1 for doc in documents if term in doc)
    
    if docs_with_term == 0:
        return 0.0
    
    # Add 1 to avoid division by zero and log(0)
    idf = math.log(total_docs / docs_with_term)
    return idf


def extract_tfidf(documents: List[List[str]], vocabulary: List[str] = None) -> Tuple[List[Dict[str, float]], List[str]]:
    """
    Extract TF-IDF representation from documents.
    
    Args:
        documents: List of documents, where each document is a list of tokens
        vocabulary: Optional vocabulary list. If None, will be built from documents.
        
    Returns:
        Tuple of (tfidf_list, vocabulary)
        - tfidf_list: List of dictionaries, one per document, with TF-IDF scores
        - vocabulary: List of all unique words
    """
    if vocabulary is None:
        vocabulary = build_vocabulary(documents)
    
    # Calculate IDF for all terms in vocabulary
    idf_scores = {term: calculate_idf(term, documents) for term in vocabulary}
    
    tfidf_list = []
    
    for doc in documents:
        tfidf_dict = {}
        for term in vocabulary:
            tf = calculate_tf(term, doc)
            idf = idf_scores[term]
            tfidf_dict[term] = tf * idf
        
        tfidf_list.append(tfidf_dict)
    
    return tfidf_list, vocabulary


def load_documents_from_files(file_paths: List[str]) -> List[List[str]]:
    """
    Load and preprocess documents from file paths.
    
    Args:
        file_paths: List of file paths to read
        
    Returns:
        List of preprocessed documents (each is a list of tokens)
    """
    documents = []
    
    for file_path in file_paths:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
                tokens = preprocess_text(text)
                documents.append(tokens)
        except FileNotFoundError:
            print(f"Warning: File not found: {file_path}")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
    
    return documents


def print_bag_of_words(bow_list: List[Dict[str, int]], vocabulary: List[str], doc_names: List[str] = None):
    """
    Print bag-of-words representation in a readable format.
    
    Args:
        bow_list: List of bag-of-words dictionaries
        vocabulary: List of vocabulary words
        doc_names: Optional list of document names for labeling
    """
    print("\n" + "="*80)
    print("BAG-OF-WORDS REPRESENTATION")
    print("="*80)
    
    for i, bow_dict in enumerate(bow_list):
        doc_name = doc_names[i] if doc_names else f"Document {i+1}"
        print(f"\n{doc_name}:")
        print("-" * 80)
        
        # Show only non-zero counts
        non_zero = {word: count for word, count in bow_dict.items() if count > 0}
        if non_zero:
            for word in sorted(non_zero.keys()):
                print(f"  {word:20} : {non_zero[word]}")
        else:
            print("  (empty document)")
        
        # Show total word count
        total = sum(bow_dict.values())
        print(f"  Total words: {total}")


def print_tfidf(tfidf_list: List[Dict[str, float]], vocabulary: List[str], doc_names: List[str] = None, top_n: int = 10):
    """
    Print TF-IDF representation in a readable format.
    
    Args:
        tfidf_list: List of TF-IDF dictionaries
        vocabulary: List of vocabulary words
        doc_names: Optional list of document names for labeling
        top_n: Number of top TF-IDF terms to show per document
    """
    print("\n" + "="*80)
    print("TF-IDF REPRESENTATION")
    print("="*80)
    
    for i, tfidf_dict in enumerate(tfidf_list):
        doc_name = doc_names[i] if doc_names else f"Document {i+1}"
        print(f"\n{doc_name}:")
        print("-" * 80)
        
        # Sort by TF-IDF score (descending) and show top N
        sorted_terms = sorted(tfidf_dict.items(), key=lambda x: x[1], reverse=True)
        top_terms = [(term, score) for term, score in sorted_terms if score > 0][:top_n]
        
        if top_terms:
            for word, score in top_terms:
                print(f"  {word:20} : {score:.4f}")
        else:
            print("  (no terms with TF-IDF > 0)")
        
        # Show statistics
        non_zero_scores = [score for score in tfidf_dict.values() if score > 0]
        if non_zero_scores:
            print(f"  Non-zero terms: {len(non_zero_scores)}")
            print(f"  Max TF-IDF: {max(non_zero_scores):.4f}")
            print(f"  Average TF-IDF: {sum(non_zero_scores)/len(non_zero_scores):.4f}")


def main():
    """
    Main function demonstrating bag-of-words and TF-IDF extraction.
    """
    print("Bag-of-Words and TF-IDF Extraction Program")
    print("="*80)
    
    # Example documents (you can replace these with file paths)
    example_documents = [
        "The cat sat on the mat. The cat was happy.",
        "The dog sat on the mat. The dog was happy.",
        "Machine learning is a subset of artificial intelligence.",
        "Natural language processing uses machine learning techniques.",
        "The quick brown fox jumps over the lazy dog."
    ]
    
    print("\nExample Documents:")
    for i, doc in enumerate(example_documents):
        print(f"  Doc {i+1}: {doc}")
    
    # Preprocess documents
    print("\nPreprocessing documents...")
    processed_docs = [preprocess_text(doc) for doc in example_documents]
    
    print("\nPreprocessed Documents (first 3):")
    for i, doc in enumerate(processed_docs[:3]):
        print(f"  Doc {i+1}: {doc[:20]}...")  # Show first 20 tokens
    
    # Extract bag-of-words
    print("\nExtracting bag-of-words...")
    bow_list, vocabulary = extract_bag_of_words(processed_docs)
    
    print(f"\nVocabulary size: {len(vocabulary)}")
    print(f"Vocabulary (first 20): {vocabulary[:20]}")
    
    # Print bag-of-words
    doc_names = [f"Doc {i+1}" for i in range(len(example_documents))]
    print_bag_of_words(bow_list, vocabulary, doc_names)
    
    # Extract TF-IDF
    print("\nExtracting TF-IDF...")
    tfidf_list, _ = extract_tfidf(processed_docs, vocabulary)
    
    # Print TF-IDF
    print_tfidf(tfidf_list, vocabulary, doc_names, top_n=10)
    
    # Demonstrate with file loading (if files exist)
    print("\n" + "="*80)
    print("FILE-BASED EXAMPLE")
    print("="*80)
    print("\nTo use with files, call load_documents_from_files() with file paths.")
    print("Example:")
    print("  file_paths = ['doc1.txt', 'doc2.txt', 'doc3.txt']")
    print("  documents = load_documents_from_files(file_paths)")
    print("  bow_list, vocab = extract_bag_of_words(documents)")
    print("  tfidf_list, vocab = extract_tfidf(documents, vocab)")


if __name__ == "__main__":
    main()

