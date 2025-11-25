#!/usr/bin/env python3
from __future__ import annotations
from collections import Counter
from typing import List, Tuple, Dict

SENTENCES = [
    ["<s>", "I", "am", "Sam", "</s>"],
    ["<s>", "Sam", "I", "am", "</s>"],
    ["<s>", "I", "do", "not", "like", "green", "eggs", "and", "ham", "</s>"]
]


def build_counts(sentences: List[List[str]]) -> Tuple[Counter, Counter]:
    unigrams: Counter = Counter()
    bigrams: Counter = Counter()
    for sent in sentences:
        unigrams.update(sent)
        bigrams.update((sent[i], sent[i + 1]) for i in range(len(sent) - 1))
    return unigrams, bigrams


def prob_sequence(tokens: List[str], unigrams: Counter, bigrams: Counter) -> float:
    p = 1.0
    for i in range(len(tokens) - 1):
        x, y = tokens[i], tokens[i + 1]
        cx = unigrams.get(x, 0)
        cxy = bigrams.get((x, y), 0)
        if cx == 0 or cxy == 0:
            return 0.0
        p *= cxy / cx
    return p


def prob_sequence_add_one(tokens: List[str], unigrams: Counter, bigrams: Counter, vocab: Dict[str, int]) -> float:
    V = len(vocab)
    p = 1.0
    for i in range(len(tokens) - 1):
        x, y = tokens[i], tokens[i + 1]
        cx = unigrams.get(x, 0)
        cxy = bigrams.get((x, y), 0)
        p *= (cxy + 1) / (cx + V)
    return p


def main() -> None:
    unigrams, bigrams = build_counts(SENTENCES)
    vocab = {w: 1 for w in unigrams.keys()}

    seq_a = ["<s>", "I", "like", "pink", "<s>"]
    seq_b = ["<s>", "I", "like", "pink", "eggs", "and", "cheese", "<s>"]
    seq_c = ["<s>", "I", "I", "like", "pink", "eggs", "and", "cheese", "<s>"]

    pa = prob_sequence(seq_a, unigrams, bigrams)
    pb = prob_sequence(seq_b, unigrams, bigrams)
    pc = prob_sequence_add_one(seq_c, unigrams, bigrams, vocab)

    print("Unigram counts:", dict(unigrams))
    print("Bigram counts:", dict(bigrams))

    print("\n(a) P(<s> I like pink <s>) (no smoothing) =", pa)
    print("(b) P(<s> I like pink eggs and cheese <s>) (no smoothing) =", pb)
    print("(c) P(<s> I I like pink eggs and cheese <s>) (add-one) =", pc)


if __name__ == "__main__":
    main()
