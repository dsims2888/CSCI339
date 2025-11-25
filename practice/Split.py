import re

def split_sentence_into_words(sentence):
    words = re.findall(r"\b[a-zA-Z']+\b", sentence)
    return [word for word in words if word.strip()]

test_sentence = "Tom cried: 'What is going on?'. Then he left the room."

word_array = split_sentence_into_words(test_sentence)

print("Original sentence:")
print(f'"{test_sentence}"')
print("\nWords array:")
print(word_array)
print(f"\nNumber of words: {len(word_array)}")
