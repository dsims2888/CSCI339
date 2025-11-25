import re

def find_phone_numbers(text):
    """
    Find all US phone numbers in a given text string using regular expressions.
    
    Phone regex pattern explanation:
    - (?:\+1\s*|1\s*[-.\s]?)? : Optional country code - matches "+1 ", "1", "1-", "1.", or "1 "
    - (?:\(\d{3}\)|\d{3}) : Area code - matches "(555)" or "555"
    - [-.\s]? : Optional separator - matches "-", ".", or space
    - \d{3} : First 3 digits of phone number
    - [-.\s]? : Optional separator - matches "-", ".", or space
    - \d{4} : Last 4 digits of phone number
 
    """
    pattern = r'(?:\+1\s*|1\s*[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}'
    
    matches = re.findall(pattern, text)
    return matches

def main():
    """Simple program to find phone numbers in text."""
    print("US Phone Number Finder")
    print("=" * 25)
    
    # Test with examples
    test_examples = [
        "Call me at (555) 123-4567 or 555-987-6543 for more info.",
        "My office is 555.123.4567 and cell is 555 987 6543",
        "International: +1 (555) 123-4567 or dial 1-555-123-4567",
        "Emergency: 5551234567 or visit our website",
        "Contact support at (888) 555-0199 or sales at 800.555.0123",
        "For help: 1 (555) 123-4567 ext 100 or email us"
    ]
    
    for i, test_text in enumerate(test_examples, 1):
        print(f"\nTest {i}: {test_text}")
        phone_numbers = find_phone_numbers(test_text)
        
        if phone_numbers:
            print("Found phone numbers:")
            for number in phone_numbers:
                print(f"  - {number}")
        else:
            print("No phone numbers found.")

if __name__ == "__main__":
    main()
