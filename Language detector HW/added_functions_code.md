# Added Source Code for create_model() and predict() Functions

## create_model(path) - Added Code

### 1. Trigram Data Structure (Added after line 31)
```python
## trigrams will return 0 if the key doesn't exist
trigrams = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(int)))
```

### 2. Trigram Counting Logic (Added in token processing loop)
```python
# Count trigrams (triples of consecutive characters)
for i in range(len(token) - 2):
    char1 = token[i]
    char2 = token[i + 1]
    char3 = token[i + 2]
    trigrams[char1][char2][char3] += 1
```

### 3. Vocabulary Size Fix (Modified line 69)
```python
# ORIGINAL:
vocab_size = 26 #or len(unigrams)

# MODIFIED:
vocab_size = len(unigrams)  # Use actual vocabulary size instead of hardcoded 26
```

### 4. Trigram Probability Calculation (Modified lines 72-81)
```python
# ORIGINAL:
prob = collections.defaultdict(lambda: collections.defaultdict(int))
for c1 in all_chars:
    for c2 in all_chars:
        prob[c1][c2] = np.log( (bigrams[c2][c1]+1)/(unigrams[c2] + vocab_size) )

# MODIFIED:
prob = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(int)))
for c1 in all_chars:
    for c2 in all_chars:
        for c3 in all_chars:
            prob[c1][c2][c3] = np.log( (trigrams[c1][c2][c3]+1)/(bigrams[c1][c2] + vocab_size) )
```

## predict(file, model_en, model_es) - Added Code

### 1. Helper Function (Added after line 92)
```python
def calculate_text_probability(tokens, model):
    """Calculate the log probability of a sequence of tokens given a trigram model."""
    total_log_prob = 0.0
    
    for token in tokens:
        # Calculate probability for each trigram in the token
        for i in range(len(token) - 2):
            char1 = token[i]
            char2 = token[i + 1]
            char3 = token[i + 2]
            
            # Get the log probability from the model
            if char1 in model and char2 in model[char1] and char3 in model[char1][char2]:
                total_log_prob += model[char1][char2][char3]
            else:
                # If trigram not seen, use a very small probability (log of small number)
                total_log_prob += -20.0  # log(2e-9) ≈ -20
    
    return total_log_prob
```

### 2. Prediction Implementation (Added in predict function)
```python
# Process the file and calculate probabilities
all_tokens = []
for line in f.readlines():
    tokens = preprocess(line)
    if len(tokens) > 0:
        all_tokens.extend(tokens)

f.close()

# Calculate log probabilities for both models
prob_en = calculate_text_probability(all_tokens, model_en)
prob_es = calculate_text_probability(all_tokens, model_es)
```

## Summary

**create_model() changes:**
- Added trigram data structure
- Added trigram counting logic
- Fixed vocabulary size calculation
- Updated probability calculation for trigrams

**predict() changes:**
- Added helper function for trigram probability calculation
- Implemented complete prediction logic using trigram models

**Key Formula Used:**
```
P(c3|c1,c2) = (count(c1,c2,c3) + 1) / (count(c1,c2) + vocab_size)
```
