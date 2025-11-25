#!/usr/bin/env python3
"""
Bag-of-Words Model Implementation
Following the DataCamp tutorial: https://www.datacamp.com/tutorial/python-bag-of-words-model

This program implements the bag-of-words model using sklearn's CountVectorizer
to convert text documents into numerical feature vectors based on word frequency.
"""

import sys

# Check for required dependencies
try:
    from sklearn.feature_extraction.text import CountVectorizer
    import numpy as np
except ImportError as e:
    print("Error: Required dependencies not found!")
    print("Please install scikit-learn and numpy:")
    print("  pip install scikit-learn numpy")
    sys.exit(1)


def step1_import_libraries():
    """
    Step 1: Import Necessary Libraries
    Import CountVectorizer from sklearn.feature_extraction.text
    """
    print("=" * 80)
    print("STEP 1: Import Necessary Libraries")
    print("=" * 80)
    print("Importing CountVectorizer from sklearn.feature_extraction.text")
    print("Importing numpy for array operations")
    print("✓ Libraries imported successfully\n")


def step2_prepare_text_data():
    """
    Step 2: Prepare Your Text Data
    Create a list of text documents (corpus)
    """
    print("=" * 80)
    print("STEP 2: Prepare Your Text Data")
    print("=" * 80)
    
    corpus = [
        "Python is amazing and fun.",
        "Python is not just fun but also powerful.",
        "Learning Python is fun!"
    ]
    
    print("Created corpus with 3 documents:")
    for i, doc in enumerate(corpus, 1):
        print(f"  Document {i}: {doc}")
    print()
    
    return corpus


def step3_initialize_fit_vectorizer(corpus):
    """
    Step 3: Initialize and Fit the CountVectorizer
    Create an instance of CountVectorizer and fit it to the corpus
    """
    print("=" * 80)
    print("STEP 3: Initialize and Fit the CountVectorizer")
    print("=" * 80)
    
    # Create an instance of CountVectorizer
    vectorizer = CountVectorizer()
    print("Created CountVectorizer instance")
    
    # Fit the vectorizer to the corpus and transform the documents
    X = vectorizer.fit_transform(corpus)
    print("Fitted vectorizer to corpus and transformed documents")
    print(f"Result is a sparse matrix with shape: {X.shape}")
    print(f"  - Rows (documents): {X.shape[0]}")
    print(f"  - Columns (features/words): {X.shape[1]}")
    print()
    
    return vectorizer, X


def step4_convert_to_array(X):
    """
    Step 4: Convert the BoW Representation to an Array
    Convert the sparse matrix to a dense array for easier interpretation
    """
    print("=" * 80)
    print("STEP 4: Convert the BoW Representation to an Array")
    print("=" * 80)
    
    # Convert sparse matrix to dense array
    bow_array = X.toarray()
    print("Converted sparse matrix to dense array")
    print(f"Array shape: {bow_array.shape}")
    print()
    
    return bow_array


def step5_retrieve_vocabulary(vectorizer):
    """
    Step 5: Retrieve the Vocabulary
    Get the list of unique words (features) identified by the vectorizer
    """
    print("=" * 80)
    print("STEP 5: Retrieve the Vocabulary")
    print("=" * 80)
    
    # Get feature names (vocabulary)
    vocabulary = vectorizer.get_feature_names_out()
    print(f"Vocabulary size: {len(vocabulary)} words")
    print(f"Vocabulary: {list(vocabulary)}")
    print()
    
    return vocabulary


def step6_display_results(bow_array, vocabulary, corpus):
    """
    Step 6: Display the Results
    Print the vocabulary and the BoW array to understand the representation
    """
    print("=" * 80)
    print("STEP 6: Display the Results")
    print("=" * 80)
    
    print("\nVocabulary (feature names):")
    print(f"  {list(vocabulary)}")
    
    print("\nBag-of-Words Representation:")
    print("  Each row represents a document")
    print("  Each column represents a word from the vocabulary")
    print("  Values indicate the frequency of each word in the respective document\n")
    
    print("BoW Matrix:")
    print(bow_array)
    
    print("\nDetailed Breakdown:")
    print("-" * 80)
    for i, doc in enumerate(corpus):
        print(f"\nDocument {i+1}: \"{doc}\"")
        print("  Word frequencies:")
        for j, word in enumerate(vocabulary):
            count = bow_array[i, j]
            if count > 0:
                print(f"    '{word}': {count}")


def demonstrate_additional_features():
    """
    Demonstrate additional features and options of CountVectorizer
    """
    print("\n" + "=" * 80)
    print("ADDITIONAL FEATURES")
    print("=" * 80)
    
    # Example with custom parameters
    print("\n1. Custom Parameters Example:")
    print("-" * 80)
    
    corpus2 = [
        "I love Python programming!",
        "Python is great for data science.",
        "Machine learning with Python is awesome."
    ]
    
    # Create vectorizer with custom parameters
    vectorizer_custom = CountVectorizer(
        lowercase=True,      # Convert to lowercase (default: True)
        stop_words='english', # Remove English stop words
        max_features=10,     # Limit to top 10 most frequent words
        ngram_range=(1, 2)   # Include unigrams and bigrams
    )
    
    X_custom = vectorizer_custom.fit_transform(corpus2)
    vocab_custom = vectorizer_custom.get_feature_names_out()
    bow_custom = X_custom.toarray()
    
    print("Corpus:")
    for i, doc in enumerate(corpus2, 1):
        print(f"  Doc {i}: {doc}")
    
    print(f"\nVocabulary (with stop words removed, max 10 features, unigrams+bigrams):")
    print(f"  {list(vocab_custom)}")
    print(f"\nBoW Matrix:")
    print(bow_custom)
    
    # Example with different ngram ranges
    print("\n2. N-gram Examples:")
    print("-" * 80)
    
    for ngram_range in [(1, 1), (1, 2), (2, 2)]:
        vectorizer_ngram = CountVectorizer(ngram_range=ngram_range)
        X_ngram = vectorizer_ngram.fit_transform(corpus2)
        vocab_ngram = vectorizer_ngram.get_feature_names_out()
        
        print(f"\nN-gram range {ngram_range}:")
        print(f"  Vocabulary size: {len(vocab_ngram)}")
        print(f"  First 10 features: {list(vocab_ngram[:10])}")


def main():
    """
    Main function that runs through all tutorial steps
    """
    print("Bag-of-Words Model Implementation")
    print("Following DataCamp Tutorial")
    print("=" * 80)
    print()
    
    # Step 1: Import libraries
    step1_import_libraries()
    
    # Step 2: Prepare text data
    corpus = step2_prepare_text_data()
    
    # Step 3: Initialize and fit vectorizer
    vectorizer, X = step3_initialize_fit_vectorizer(corpus)
    
    # Step 4: Convert to array
    bow_array = step4_convert_to_array(X)
    
    # Step 5: Retrieve vocabulary
    vocabulary = step5_retrieve_vocabulary(vectorizer)
    
    # Step 6: Display results
    step6_display_results(bow_array, vocabulary, corpus)
    
    # Demonstrate additional features
    demonstrate_additional_features()
    
    print("\n" + "=" * 80)
    print("TUTORIAL COMPLETE")
    print("=" * 80)
    print("\nSummary:")
    print("  ✓ Imported CountVectorizer from sklearn")
    print("  ✓ Prepared text corpus")
    print("  ✓ Initialized and fitted CountVectorizer")
    print("  ✓ Converted sparse matrix to dense array")
    print("  ✓ Retrieved vocabulary")
    print("  ✓ Displayed bag-of-words representation")
    print("\nThe bag-of-words model successfully converts text into numerical")
    print("feature vectors based on word frequency!")


if __name__ == "__main__":
    main()

