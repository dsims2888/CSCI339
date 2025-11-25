#!/usr/bin/env python3
"""
SpaCy Exercise: Complete NLP Analysis
This script demonstrates various SpaCy functionalities including tokenization,
POS tagging, named entity recognition, lemmatization, similarity analysis, and text preprocessing.
"""

import spacy
from spacy import displacy
import string

# Load the English language model
print("Loading SpaCy English model...")
nlp = spacy.load("en_core_web_sm")
print("Model loaded successfully!\n")

# Define the test sentences
sentences = {
    'a': "Asheville is my most favorite place to live in.",
    'b': "There are 31 days in the month of January.",
    'c': "What are your plans for the summer?",
    'd': "I plan to go to Hawaii for a short trip."
}

print("=" * 80)
print("1. TOKENIZATION")
print("=" * 80)

# 1. Tokenize the sentences
for key, sentence in sentences.items():
    doc = nlp(sentence)
    tokens = [token.text for token in doc]
    print(f"Sentence {key}: {sentence}")
    print(f"Tokens: {tokens}")
    print(f"Number of tokens: {len(tokens)}\n")

print("=" * 80)
print("2. POS TAGGING (Fine-grained and Coarse-grained)")
print("=" * 80)

# 2. POS Tagging
for key, sentence in sentences.items():
    doc = nlp(sentence)
    print(f"Sentence {key}: {sentence}")
    print("Token\t\tFine-grained POS\tCoarse-grained POS")
    print("-" * 60)
    for token in doc:
        print(f"{token.text:<15}\t{token.pos_:<15}\t{token.tag_}")
    print()

print("=" * 80)
print("3. NAMED ENTITY RECOGNITION")
print("=" * 80)

# 3. Named Entity Recognition
for key, sentence in sentences.items():
    doc = nlp(sentence)
    print(f"Sentence {key}: {sentence}")
    entities = [(ent.text, ent.label_, ent.start_char, ent.end_char) for ent in doc.ents]
    if entities:
        print("Named Entities:")
        for text, label, start, end in entities:
            print(f"  '{text}' - {label} (position {start}-{end})")
    else:
        print("  No named entities found")
    print()

print("=" * 80)
print("4. LEMMATIZATION")
print("=" * 80)

# 4. Lemmatization
for key, sentence in sentences.items():
    doc = nlp(sentence)
    print(f"Sentence {key}: {sentence}")
    lemmas = [token.lemma_ for token in doc]
    print(f"Lemmatized: {' '.join(lemmas)}")
    print()

print("=" * 80)
print("5. SIMILARITY ANALYSIS")
print("=" * 80)

# 5. Similarity between sentences (a) and (d)
doc_a = nlp(sentences['a'])
doc_d = nlp(sentences['d'])

similarity = doc_a.similarity(doc_d)
print(f"Sentence (a): {sentences['a']}")
print(f"Sentence (d): {sentences['d']}")
print(f"Similarity score: {similarity:.4f}")
print(f"Interpretation: {'High' if similarity > 0.7 else 'Medium' if similarity > 0.4 else 'Low'} similarity")
print()

print("=" * 80)
print("6. TEXT PREPROCESSOR")
print("=" * 80)

def text_preprocessor(text):
    """
    Preprocess text by:
    1. Lowercasing
    2. Lemmatizing each token
    3. Removing punctuation
    4. Removing stop words
    """
    # Process with SpaCy
    doc = nlp(text)
    
    # Apply preprocessing steps
    processed_tokens = []
    for token in doc:
        # Skip if it's punctuation or stop word
        if not token.is_punct and not token.is_stop:
            # Add lemmatized, lowercased token
            processed_tokens.append(token.lemma_.lower())
    
    return ' '.join(processed_tokens)

# Test the preprocessor on all sentences
print("Original sentences vs. Preprocessed sentences:")
print("-" * 50)
for key, sentence in sentences.items():
    preprocessed = text_preprocessor(sentence)
    print(f"Sentence {key}:")
    print(f"  Original: {sentence}")
    print(f"  Preprocessed: {preprocessed}")
    print()

# Test with additional custom text
custom_text = "The quick brown foxes are jumping over the lazy dogs! They're having a wonderful time."
print("Custom text example:")
print(f"  Original: {custom_text}")
print(f"  Preprocessed: {text_preprocessor(custom_text)}")
print()

print("=" * 80)
print("ADDITIONAL ANALYSIS: Detailed Token Information")
print("=" * 80)

# Additional detailed analysis for sentence (a)
print("Detailed analysis for sentence (a):")
doc_a = nlp(sentences['a'])
print(f"Text: {sentences['a']}")
print()
print("Token\t\tLemma\t\tPOS\t\tTag\t\tStop\tPunct\tAlpha")
print("-" * 80)
for token in doc_a:
    print(f"{token.text:<15}\t{token.lemma_:<15}\t{token.pos_:<15}\t{token.tag_:<15}\t{token.is_stop}\t{token.is_punct}\t{token.is_alpha}")

print("\n" + "=" * 80)
print("EXERCISE COMPLETED SUCCESSFULLY!")
print("=" * 80)
