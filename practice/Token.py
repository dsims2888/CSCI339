import re
import string
from collections import Counter

def tokenize_and_clean():
    # Stop words set for fast membership checks
    stop_words = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
    }
    
    # Get text file path
    text_file = input("Enter text file path: ")
    
    # Read text file
    with open(text_file, 'r') as f:
        text = f.read()
    
    # Tokenize using regex: allow letters with optional apostrophes
    tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
    # Normalize by removing apostrophes
    words = [t.replace("'", "") for t in tokens]
    # Remove stop words
    clean_words = [w for w in words if w and w not in stop_words]
    
    print(f"Original words: {len(words)}")
    print(f"After removing stop words: {len(clean_words)}")
    print("Clean words:", clean_words[:20])  # Show first 20
    
    # Save to file
    with open('clean_words.txt', 'w') as f:
        for word in clean_words:
            f.write(word + '\n')
    print("Saved to clean_words.txt")

if __name__ == "__main__":
    tokenize_and_clean()
