#!/usr/bin/env python3
"""
SpaCy Exercise Simplified: Using NLTK for NLP tasks
This script demonstrates NLP functionalities using NLTK for tokenization, 
POS tagging, lemmatization, and text preprocessing.
"""

import nltk
import string
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.corpus import wordnet
import re

# Download required NLTK data
print("Downloading NLTK data...")
try:
    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('stopwords', quiet=True)
    print("NLTK data downloaded successfully!\n")
except Exception as e:
    print(f"Error downloading NLTK data: {e}\n")

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# Get stop words
stop_words = set(stopwords.words('english'))

# Define the test sentences
sentences = {
    'a': "Asheville is my most favorite place to live in.",
    'b': "There are 31 days in the month of January.",
    'c': "What are your plans for the summer?",
    'd': "I plan to go to Hawaii for a short trip."
}

def get_wordnet_pos(treebank_tag):
    """Convert treebank POS tags to wordnet POS tags for lemmatization"""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def simple_ner(text):
    """Simple named entity recognition using pattern matching"""
    entities = []
    
    # Common patterns for named entities
    patterns = {
        'PERSON': r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # First Last names
        'LOCATION': r'\b[A-Z][a-z]+\b',  # Capitalized words (cities, countries)
        'NUMBER': r'\b\d+\b',  # Numbers
        'DATE': r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\b'
    }
    
    for entity_type, pattern in patterns.items():
        matches = re.findall(pattern, text)
        for match in matches:
            entities.append((match, entity_type))
    
    return entities

print("=" * 80)
print("1. TOKENIZATION")
print("=" * 80)

# 1. Tokenize the sentences
for key, sentence in sentences.items():
    tokens = word_tokenize(sentence)
    print(f"Sentence {key}: {sentence}")
    print(f"Tokens: {tokens}")
    print(f"Number of tokens: {len(tokens)}\n")

print("=" * 80)
print("2. POS TAGGING (Fine-grained and Coarse-grained)")
print("=" * 80)

# 2. POS Tagging
for key, sentence in sentences.items():
    tokens = word_tokenize(sentence)
    pos_tags = pos_tag(tokens)
    print(f"Sentence {key}: {sentence}")
    print("Token\t\tFine-grained POS\tCoarse-grained POS")
    print("-" * 60)
    for token, pos in pos_tags:
        # Map fine-grained to coarse-grained
        coarse_pos = pos[0] if pos else 'X'
        print(f"{token:<15}\t{pos:<15}\t{coarse_pos}")
    print()

print("=" * 80)
print("3. NAMED ENTITY RECOGNITION")
print("=" * 80)

# 3. Named Entity Recognition using simple pattern matching
for key, sentence in sentences.items():
    entities = simple_ner(sentence)
    print(f"Sentence {key}: {sentence}")
    if entities:
        print("Named Entities:")
        for entity, entity_type in entities:
            print(f"  '{entity}' - {entity_type}")
    else:
        print("  No named entities found")
    print()

print("=" * 80)
print("4. LEMMATIZATION")
print("=" * 80)

# 4. Lemmatization
for key, sentence in sentences.items():
    tokens = word_tokenize(sentence)
    pos_tags = pos_tag(tokens)
    lemmas = []
    for token, pos in pos_tags:
        wordnet_pos = get_wordnet_pos(pos)
        lemma = lemmatizer.lemmatize(token, pos=wordnet_pos)
        lemmas.append(lemma)
    print(f"Sentence {key}: {sentence}")
    print(f"Lemmatized: {' '.join(lemmas)}")
    print()

print("=" * 80)
print("5. SIMILARITY ANALYSIS")
print("=" * 80)

# 5. Simple similarity analysis using word overlap
def simple_similarity(sent1, sent2):
    """Calculate simple similarity based on word overlap"""
    words1 = set(word_tokenize(sent1.lower()))
    words2 = set(word_tokenize(sent2.lower()))
    
    # Remove punctuation
    words1 = {word for word in words1 if word.isalpha()}
    words2 = {word for word in words2 if word.isalpha()}
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union) if union else 0.0

similarity = simple_similarity(sentences['a'], sentences['d'])
print(f"Sentence (a): {sentences['a']}")
print(f"Sentence (d): {sentences['d']}")
print(f"Similarity score (Jaccard): {similarity:.4f}")
print(f"Interpretation: {'High' if similarity > 0.3 else 'Medium' if similarity > 0.1 else 'Low'} similarity")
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
    # Tokenize
    tokens = word_tokenize(text)
    
    # Apply preprocessing steps
    processed_tokens = []
    for token in tokens:
        # Skip if it's punctuation
        if token.isalpha():
            # Convert to lowercase
            token_lower = token.lower()
            # Skip if it's a stop word
            if token_lower not in stop_words:
                # Lemmatize
                pos_tags = pos_tag([token])
                wordnet_pos = get_wordnet_pos(pos_tags[0][1])
                lemma = lemmatizer.lemmatize(token_lower, pos=wordnet_pos)
                processed_tokens.append(lemma)
    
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
tokens = word_tokenize(sentences['a'])
pos_tags = pos_tag(tokens)
print(f"Text: {sentences['a']}")
print()
print("Token\t\tPOS\t\tStop\tAlpha\tLemma")
print("-" * 50)
for token, pos in pos_tags:
    is_stop = token.lower() in stop_words
    is_alpha = token.isalpha()
    wordnet_pos = get_wordnet_pos(pos)
    lemma = lemmatizer.lemmatize(token.lower(), pos=wordnet_pos)
    print(f"{token:<15}\t{pos:<15}\t{is_stop}\t{is_alpha}\t{lemma}")

print("\n" + "=" * 80)
print("EXERCISE COMPLETED SUCCESSFULLY!")
print("=" * 80)
