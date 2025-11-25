#!/usr/bin/env python3
from __future__ import annotations
import re
from collections import Counter
from typing import List, Tuple

CORPUS = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, "
    "and of having nothing to do: once or twice she had peeped into the book her sister was reading, "
    "but it had no pictures or conversations in it, and what is the use of a book,thought Alice, without pictures or conversations?"
)


def tokenize(text: str) -> List[str]:
    # normalize: lowercase and split into word tokens (letters+digits, allow internal apostrophes)
    text = text.replace("_", " ").lower()
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text)
    return tokens


def bigrams(tokens: List[str]) -> List[Tuple[str, str]]:
    return [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]


def main() -> None:
    tokens = tokenize(CORPUS)
    unigram_counts = Counter(tokens)
    bigram_counts = Counter(bigrams(tokens))
    N = sum(unigram_counts.values())

    # P(the) as MLE: count(the)/N
    p_the = unigram_counts.get("the", 0) / N if N else 0.0

    # Conditional bigram probabilities: P(y|x) = count(x,y) / count(x)
    def p_cond(x: str, y: str) -> float:
        cx = unigram_counts.get(x, 0)
        if cx == 0:
            return 0.0
        return bigram_counts.get((x, y), 0) / cx

    p_the_given_into = p_cond("into", "the")
    p_the_given_to = p_cond("to", "the")

    print(f"Token count (N): {N}")
    print(f"Count('the'): {unigram_counts.get('the', 0)}")
    print(f"P(the) = {p_the:.6f}")

    print(f"\nCount(('into','the')): {bigram_counts.get(('into','the'), 0)}")
    print(f"Count('into'): {unigram_counts.get('into', 0)}")
    print(f"P(the|into) = {p_the_given_into:.6f}")

    print(f"\nCount(('to','the')): {bigram_counts.get(('to','the'), 0)}")
    print(f"Count('to'): {unigram_counts.get('to', 0)}")
    print(f"P(the|to) = {p_the_given_to:.6f}")


if __name__ == "__main__":
    main()
