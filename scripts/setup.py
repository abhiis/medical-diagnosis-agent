"""
Setup script for Human-in-the-Loop Medical Diagnosis System
"""

import os
import sys
from pathlib import Path

def setup_environment():
    """Set up the development environment"""
    print("🏥 Setting up Medical Diagnosis System Environment...")
    
    # Create necessary directories
    directories = [
        "data/raw",
        "data/processed", 
        "data/medical_knowledge",
        "logs",
        "notebooks",
        "tests"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    # Create .env file if it doesn't exist
    if not Path(".env").exists():
        if Path("env.example").exists():
            import shutil
            shutil.copy("env.example", ".env")
            print("✅ Created .env file from env.example")
            print("⚠️  Please edit .env file with your API keys and configuration")
        else:
            print("❌ env.example file not found")
    
    # Check Python version
    if sys.version_info < (3, 9):
        print("❌ Python 3.9 or higher is required")
        sys.exit(1)
    else:
        print(f"✅ Python version: {sys.version}")
    
    print("\n🎉 Environment setup completed!")
    print("\nNext steps:")
    print("1. Edit .env file with your OpenAI API key")
    print("2. Install dependencies: pip install -r requirements.txt")
    print("3. Run simple demo: python simple_demo.py")
    print("4. Launch UI: streamlit run ui/streamlit_app.py")

if __name__ == "__main__":
    setup_environment()
