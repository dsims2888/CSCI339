#!/usr/bin/env python3
from __future__ import annotations
import re
from typing import Iterable, List, Tuple

LOREM = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
    "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. "
    "Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. "
    "Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum."
)


def tokenize(text: str) -> List[str]:
    # Lowercase, remove punctuation (keep internal apostrophes/digits if any), split on non-word
    # Word characters: letters, digits, underscore. Replace underscores with spaces first so they split.
    text = text.replace("_", " ").lower()
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text)
    return tokens


def unigrams(tokens: Iterable[str]) -> List[str]:
    return list(tokens)


def bigrams(tokens: Iterable[str]) -> List[Tuple[str, str]]:
    t = list(tokens)
    return [(t[i], t[i + 1]) for i in range(len(t) - 1)]


def main() -> None:
    tokens = tokenize(LOREM)
    uni = unigrams(tokens)
    bi = bigrams(tokens)

    print("Unigrams (first 50):")
    print(uni[:50])
    print(f"Total unigrams: {len(uni)}")

    print("\nBigrams (first 50):")
    print(bi[:50])
    print(f"Total bigrams: {len(bi)}")


if __name__ == "__main__":
    main()
