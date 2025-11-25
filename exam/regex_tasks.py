#!/usr/bin/env python3
import re
from typing import Pattern

# a) sequences of lowercase letters joined with an underscore (e.g., aab_cbbbc)
LOWER_UNDERSCORE_LOWER: Pattern[str] = re.compile(r"^[a-z]+_[a-z]+$")

# b) only letters, digits, and underscores (e.g., Python_Exercises_1)
ALNUM_UNDERSCORE_ONLY: Pattern[str] = re.compile(r"^[A-Za-z0-9_]+$")

# c) US SSN format XXX-XX-XXXX (digits only)
US_SSN: Pattern[str] = re.compile(r"^(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}$")

# d) C primitive variable declaration (int|char|float) with valid identifier and trailing semicolon
#    - identifier: starts with letter or underscore, then letters/digits/underscores
#    - excludes starting with a digit
C_DECLARATION: Pattern[str] = re.compile(r"^(?:int|char|float)\s+[A-Za-z_][A-Za-z0-9_]*\s*;\s*$")

# e) US ZIP codes with state prefix (2 letters) and either:
#    - space or hyphen, then 5 digits (e.g., TX-76201 or TX 76201)
#    - optional +4 as -dddd (e.g., TX 76201-1234)
US_STATE_ZIP: Pattern[str] = re.compile(r"^[A-Z]{2}[ -]\d{5}(?:-\d{4})?$")


def test_examples() -> None:
    print("a)")
    print(bool(LOWER_UNDERSCORE_LOWER.fullmatch("aab_cbbbc")))  # True
    print(bool(LOWER_UNDERSCORE_LOWER.fullmatch("aab_Abbbc")))  # False

    print("b)")
    print(bool(ALNUM_UNDERSCORE_ONLY.fullmatch("Python_Exercises_1")))  # True
    print(bool(ALNUM_UNDERSCORE_ONLY.fullmatch("Hello everyone!")))      # False

    print("c)")
    print(bool(US_SSN.fullmatch("123-45-6789")))  # True
    print(bool(US_SSN.fullmatch("000-00-0000")))  # False

    print("d)")
    print(bool(C_DECLARATION.fullmatch("int myVariable;")))  # True
    print(bool(C_DECLARATION.fullmatch("float 1stFloat:")))  # False

    print("e)")
    print(bool(US_STATE_ZIP.fullmatch("TX-76201")))        # True
    print(bool(US_STATE_ZIP.fullmatch("TX 76201")))        # True
    print(bool(US_STATE_ZIP.fullmatch("TX 76201-1234")))   # True


if __name__ == "__main__":
    test_examples()
