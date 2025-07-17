"""Basic tests for HCGNet-PyG installation and functionality."""
import torch
import json
import sys
import os

# Add the package to path for testing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from hcgnet.device import get_device
        from hcgnet.models.hcgnet import HCGNet
        from hcgnet.losses.site import ProteinSegLoss
        from hcgnet.losses.search import DefaultLoss
        from hcgnet.data.transforms import Center, RandomRotation, RandomScale
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_device():
    """Test device detection."""
    print("Testing device detection...")
    
    try:
        from hcgnet.device import get_device
        device = get_device()
        print(f"✓ Detected device: {device}")
        return True
    except Exception as e:
        print(f"✗ Device detection failed: {e}")
        return False

def test_model_creation():
    """Test model creation with baseline config."""
    print("Testing model creation...")
    
    try:
        from hcgnet.models.hcgnet import HCGNet
        
        # Simple baseline config
        config = {
            "backbone": "baseline",
            "atom": {"linear": [64, 128]},
            "fcn": {"mlp": [256, 128, 64]}
        }
        
        model = HCGNet(config)
        print(f"✓ Model created successfully")
        print(f"  - Backbone: {config['backbone']}")
        print(f"  - Output dimension: {model.out_dim}")
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def test_transforms():
    """Test data transforms."""
    print("Testing data transforms...")
    
    try:
        from hcgnet.data.transforms import Center, RandomRotation, RandomScale
        
        # Create dummy PDB data
        pdb_data = {
            'atom': {'xyz': torch.randn(100, 3)},
            'surface': {'xyz': torch.randn(200, 3)}
        }
        
        # Test transforms
        center = Center()
        rotation = RandomRotation()
        scale = RandomScale()
        
        pdb_data = center(pdb_data)
        pdb_data = rotation(pdb_data)
        pdb_data = scale(pdb_data)
        
        print("✓ All transforms working")
        return True
    except Exception as e:
        print(f"✗ Transform test failed: {e}")
        return False

def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("HCGNet-PyG Installation Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_device, 
        test_model_creation,
        test_transforms
    ]
    
    results = []
    for test in tests:
        result = test()
        results.append(result)
        print()
    
    print("=" * 50)
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"🎉 All tests passed ({passed}/{total})")
        print("HCGNet-PyG is ready to use!")
    else:
        print(f"⚠️  {passed}/{total} tests passed")
        print("Some issues detected. Check the output above.")
    
    return passed == total

if __name__ == "__main__":
    run_all_tests()
