import spacy
import string
nlp = spacy.load("en_core_web_lg")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")
for token in doc:
    print(token.text)
    
for token in doc:
    print(token.text, token.lemma_, token.pos_, token.tag_, token.dep_,
            token.shape_, token.is_alpha, token.is_stop)
    
    
sentences = [
    "Asheville is my most favorite place to live in.",
    "There are 31 days in the month of January.",
    "What are your plans for the summer?",
    "I plan to go to Hawaii for a short trip."
]

for sent in sentences:
    doc = nlp(sent)
    print(f"\nSentence: {sent}")
    print("Tokens:", [token.text for token in doc])

for sent in sentences:
    doc = nlp(sent)
    print(f"\nSentence: {sent}")
    for token in doc:
        print(f"{token.text:<15} POS: {token.pos_:<8} Fine-grained: {token.tag_}")

for sent in sentences:
    doc = nlp(sent)
    print(f"\nSentence: {sent}")
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    if entities:
        for text, label in entities:
            print(f"Entity: {text:<15} Label: {label}")
    else:
        print("No named entities found")

for sent in sentences:
    doc = nlp(sent)
    print(f"\nSentence: {sent}")
    print("Lemmas:", [token.lemma_ for token in doc])

doc_a = nlp(sentences[0])  # Asheville sentence
doc_d = nlp(sentences[3])  # Hawaii sentence

similarity = doc_a.similarity(doc_d)
print(f"\nSimilarity between (a) and (d): {similarity:.3f}")

def preprocess(text):
    doc = nlp(text)
    tokens = []
    for token in doc:
        if not token.is_stop and not token.is_punct:
            tokens.append(token.lemma_.lower())
    return tokens

sample_text = "SpaCy is really, REALLY useful for cleaning text!!"
print("Preprocessed:", preprocess(sample_text))

print("\nPreprocessing all sentences:")
for i, sent in enumerate(sentences):
    preprocessed = preprocess(sent)
    print(f"Sentence {chr(97+i)}: {' '.join(preprocessed)}")