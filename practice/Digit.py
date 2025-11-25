import re

def has_digit(password):
    return bool(re.search(r'\d', password))

def main():
    print("Password Digit Checker")
    print("=" * 25)
    
    password = input("Enter a password: ")
    
    if has_digit(password):
        print(f"✓ Password '{password}' contains at least one digit")
    else:
        print(f"✗ Password '{password}' does not contain any digits")

if __name__ == "__main__":
    main()
