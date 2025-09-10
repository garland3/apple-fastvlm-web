#!/usr/bin/env python3
"""
Test script to verify the modular structure works correctly
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")
    
    try:
        from model_handler import FastVLMHandler, model_handler
        print("✓ model_handler imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import model_handler: {e}")
        return False
    
    try:
        import main
        print("✓ main (FastAPI app) imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import main: {e}")
        return False
    
    try:
        import inference
        print("✓ inference script imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import inference: {e}")
        return False
    
    return True

def test_model_handler():
    """Test the model handler functionality"""
    print("\nTesting model handler...")
    
    try:
        from model_handler import FastVLMHandler
        
        # Create handler
        handler = FastVLMHandler()
        print("✓ Model handler created")
        
        # Test model info before loading
        info = handler.get_model_info()
        print(f"✓ Model info retrieved: {info['model_id']}")
        
        # Test that model is not loaded initially
        if not handler.is_loaded:
            print("✓ Model not loaded initially (as expected)")
        else:
            print("! Model already loaded")
        
        return True
        
    except Exception as e:
        print(f"✗ Model handler test failed: {e}")
        return False

def test_file_structure():
    """Test that all required files exist"""
    print("\nTesting file structure...")
    
    required_files = [
        "main.py",
        "model_handler.py", 
        "inference.py",
        "download_and_test.py",
        "requirements.txt",
        "pyproject.toml",
        "start.sh",
        "setup_uv.sh",
        "templates/index.html",
        "README.md"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
        else:
            print(f"✓ {file_path} exists")
    
    if missing_files:
        print(f"✗ Missing files: {missing_files}")
        return False
    
    return True

def main():
    """Run all tests"""
    print("=" * 50)
    print("MODULAR STRUCTURE TEST")
    print("=" * 50)
    
    tests = [
        ("File Structure", test_file_structure),
        ("Imports", test_imports),
        ("Model Handler", test_model_handler),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        print(f"\n--- {test_name} Test ---")
        try:
            if test_func():
                print(f"✓ {test_name} test PASSED")
                passed += 1
            else:
                print(f"✗ {test_name} test FAILED")
                failed += 1
        except Exception as e:
            print(f"✗ {test_name} test ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 50)
    
    if failed == 0:
        print("🎉 All tests passed! The modular structure is working correctly.")
        print("\nNext steps:")
        print("1. Setup with uv (recommended): ./setup_uv.sh")
        print("2. Or run setup: python download_and_test.py")
        print("3. Start app: ./start.sh (uses uv)")
        print("4. Or run directly: uv run python main.py")
        print("5. Open: http://localhost:8000")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
