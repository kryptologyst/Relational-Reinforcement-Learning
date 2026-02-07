#!/usr/bin/env python3
"""Setup script for Relational Reinforcement Learning project."""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"   Error: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("❌ Python 3.10+ is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def main():
    """Main setup function."""
    print("🕸️ Relational Reinforcement Learning Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Check if we're in the right directory
    if not Path("requirements.txt").exists():
        print("❌ requirements.txt not found. Please run this script from the project root.")
        sys.exit(1)
    
    print("✅ Project structure looks good")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("💡 Try running: pip install --upgrade pip")
        sys.exit(1)
    
    # Verify installation
    print("\n🔍 Verifying installation...")
    
    try:
        import torch
        import torch_geometric
        import gymnasium
        import networkx
        import matplotlib
        import streamlit
        print("✅ All core dependencies imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Try reinstalling dependencies: pip install -r requirements.txt")
        sys.exit(1)
    
    # Check PyTorch version
    torch_version = torch.__version__
    print(f"✅ PyTorch version: {torch_version}")
    
    # Check device availability
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name()}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("✅ MPS (Apple Silicon) available")
    else:
        print("ℹ️ Using CPU (CUDA/MPS not available)")
    
    # Run basic test
    print("\n🧪 Running basic test...")
    if run_command("python -c \"from src.envs import RelationalGraphEnv, GraphConfig; print('Environment test passed')\"", "Testing environment import"):
        print("✅ Basic functionality test passed")
    else:
        print("❌ Basic test failed")
        sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the simple demo: python demo.py")
    print("2. Launch interactive demo: streamlit run demo/app.py")
    print("3. Train an agent: python scripts/train.py")
    print("4. Compare algorithms: python scripts/train.py --compare")
    print("\nFor more information, see README.md")


if __name__ == "__main__":
    main()
