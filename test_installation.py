"""
Test Installation Script

Quick test to verify all essential packages are installed correctly.
"""

import sys

print("=" * 70)
print("TESTING INSTALLATION")
print("=" * 70)
print()

# Test core packages
tests_passed = 0
tests_failed = 0

def test_import(package_name, import_name=None):
    """Test if a package can be imported."""
    global tests_passed, tests_failed
    
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"✓ {package_name:20s} - OK")
        tests_passed += 1
        return True
    except ImportError as e:
        print(f"✗ {package_name:20s} - MISSING")
        tests_failed += 1
        return False

# Essential packages
print("ESSENTIAL PACKAGES:")
print("-" * 70)
test_import("numpy")
test_import("pandas")
test_import("scikit-learn", "sklearn")
test_import("tensorflow")
test_import("keras")
print()

# Data packages
print("DATA PACKAGES:")
print("-" * 70)
test_import("yfinance")
test_import("requests")
test_import("beautifulsoup4", "bs4")
print()

# Visualization
print("VISUALIZATION:")
print("-" * 70)
test_import("matplotlib")
test_import("seaborn")
test_import("plotly")
print()

# Analysis
print("ANALYSIS:")
print("-" * 70)
test_import("pandas-ta", "pandas_ta")
test_import("statsmodels")
print()

# Utilities
print("UTILITIES:")
print("-" * 70)
test_import("yaml")
test_import("tqdm")
test_import("joblib")
print()

# Optional packages
print("OPTIONAL (for advanced features):")
print("-" * 70)
has_torch = test_import("torch")
has_transformers = test_import("transformers")
print()

# Summary
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Tests Passed: {tests_passed}")
print(f"Tests Failed: {tests_failed}")
print()

if tests_failed == 0:
    print("✓ ALL ESSENTIAL PACKAGES INSTALLED!")
    print()
    print("You can now run:")
    print("  python quick_start.py")
    print()
elif tests_failed <= 3:
    print("⚠ SOME PACKAGES MISSING")
    print()
    print("You can still run with limited functionality.")
    print("Install missing packages with:")
    print("  pip install <package-name>")
    print()
else:
    print("✗ MANY PACKAGES MISSING")
    print()
    print("Please run the installation script:")
    print("  install.bat")
    print()
    print("Or install manually:")
    print("  pip install -r requirements-minimal.txt")
    print()

# Check if FinBERT is available
if has_torch and has_transformers:
    print("✓ FinBERT sentiment analysis available")
else:
    print("ℹ FinBERT not available (using simple sentiment)")
    print("  To enable: pip install torch transformers")

print()
print("=" * 70)
