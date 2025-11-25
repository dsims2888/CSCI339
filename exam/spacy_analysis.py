#!/usr/bin/env python3
from __future__ import annotations
import spacy
from typing import List, Tuple

CORPUS = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, "
    "and of having nothing to do: once or twice she had peeped into the book her sister was reading, "
    "but it had no pictures or conversations in it, and what is the use of a book,thought Alice, without pictures or conversations?"
)


def main() -> None:
    # Load spaCy model (assuming en_core_web_sm is available)
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("Error: spaCy model 'en_core_web_sm' not found.")
        print("Install with: python -m spacy download en_core_web_sm")
        return

    # Process the corpus
    doc = nlp(CORPUS)

    # a) Tokenize the text
    print("a) Tokenization:")
    tokens = [token.text for token in doc]
    print(f"Tokens: {tokens}")
    print(f"Total tokens: {len(tokens)}")

    # b) Add POS tags to each word
    print("\nb) POS Tags:")
    pos_tags = [(token.text, token.pos_, token.tag_) for token in doc]
    for token, pos, tag in pos_tags:
        print(f"{token:15} {pos:8} {tag}")

    # c) Find named entities
    print("\nc) Named Entities:")
    entities = [(ent.text, ent.label_, ent.start_char, ent.end_char) for ent in doc.ents]
    if entities:
        for text, label, start, end in entities:
            print(f"{text:15} {label:8} ({start}-{end})")
    else:
        print("No named entities found.")


if __name__ == "__main__":
    main()
