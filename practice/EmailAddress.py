import re

def find_email_addresses(text):
    """
    Find all email addresses in a given text string using regular expressions.
    
    Email regex pattern explanation:
    - ^[a-zA-Z0-9._%+-]+ : Local part (before @) - letters, numbers, dots, underscores, percent, plus, hyphens
    - @ : Required @ symbol
    - [a-zA-Z0-9.-]+ : Domain name - letters, numbers, dots, hyphens
    - \\. : Required dot before TLD
    - [a-zA-Z]{2,} : Top-level domain - at least 2 letters
    
    """

    email_pattern = r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b'
    
    email_addresses = re.findall(email_pattern, text)
    
    return email_addresses

def main():
    """
    Main function to demonstrate email address detection.
    """
    # Sample text containing various email addresses
    sample_text = """
    Please contact us at support@example.com for assistance.
    You can also reach John at john.doe@company.org or 
    jane_smith123@university.edu for more information.
    Invalid formats: notanemail, @missinglocal.com, missing@domain, test@.com
    Valid but edge cases: user+tag@domain.co.uk, test.email@sub.domain.com
    """
    
    print("Sample text:")
    print(sample_text)
    print("\n" + "="*50)
    
    # Find email addresses
    found_emails = find_email_addresses(sample_text)
    
    print(f"\nFound {len(found_emails)} email address(es):")
    for i, email in enumerate(found_emails, 1):
        print(f"{i}. {email}")
    


if __name__ == "__main__":
    main()