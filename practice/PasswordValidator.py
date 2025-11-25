import re

def validate_password(password):
    """
    Password regex pattern explanation:
     - ^ : Start of string anchor
     - (?=.*[a-z]) : Must contain at least one lowercase letter
     - (?=.*[A-Z]) : Must contain at least one uppercase letter  
     - (?=.*\d) : Must contain at least one digit
     - (?=.*[!@#$%^&*()_+\-=\[\]{}|;:,.<>?]) : Must contain special character
     - [^\s]{8,} : Match 8 or more characters that are NOT whitespace
     - $ : End of string anchor
    """
    pattern = r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[!@#$%^&*()_+\-=\[\]{}|;:,.<>?])[^\s]{8,}$'
    return bool(re.match(pattern, password))

def check_password_rules(password):
    """Check individual password rules and return results"""
    rules = {
        "Has digit": bool(re.search(r'\d', password)),
        "Has uppercase": bool(re.search(r'[A-Z]', password)),
        "Has lowercase": bool(re.search(r'[a-z]', password)),
        "Has special char": bool(re.search(r'[!@#$%^&*()_+\-=\[\]{}|;:,.<>?]', password)),
        "Min 8 characters": bool(re.search(r'^.{8,}$', password)),
        "No spaces": bool(re.match(r'^\S*$', password))
    }
    return rules

def main():
    """Simple password validator"""
    print("Password Validator")
    print("=" * 20)
    
    password = input("Enter password: ")
    
    # Check if password is valid
    is_valid = validate_password(password)
    
    # Show individual rule results
    rules = check_password_rules(password)
    print(f"\nPassword: '{password}'")
    print("-" * 30)
    
    for rule, passed in rules.items():
        status = "✓" if passed else "✗"
        print(f"{status} {rule}")
    
    # Overall result
    if is_valid:
        print("\n Password is STRONG and meets all requirements!")
    else:
        print("\n Password is WEAK. Please strengthen it.")
        print("\nRequirements:")
        print("- At least 8 characters")
        print("- Contains uppercase letter (A-Z)")
        print("- Contains lowercase letter (a-z)")
        print("- Contains digit (0-9)")
        print("- Contains special character (!@#$%^&*)")
        print("- No spaces allowed")

if __name__ == "__main__":
    main()