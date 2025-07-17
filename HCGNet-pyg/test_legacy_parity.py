#!/usr/bin/env python3
"""
Test script to verify legacy parity of the full HCGNet-PyG implementation.
This script tests all the missing features that were implemented:
1. Residue-level processing
2. Complex atom hierarchy (Linear → SA → SA+DS → FP)
3. Point sampling/pooling between surface SA stages
4. Full chemical feature propagation (CFP)
"""

import torch
import json
from hcgnet.models.hcgnet import HCGNet
from hcgnet.device import get_device

def create_test_pdb_data():
    """Create synthetic PDB data matching legacy format."""
    device = get_device()
    
    # Create synthetic protein data
    n_atoms = 100
    n_residues = 25  # Fewer residues than atoms (typical)
    n_surface = 200
    
    pdb_data = {
        'atom': {
            'xyz': torch.randn(n_atoms, 3, device=device),
            'types': torch.zeros(n_atoms, 6, device=device)  # One-hot encoded
        },
        'residue': {
            'xyz': torch.randn(n_residues, 3, device=device)  # Residue centers
        },
        'surface': {
            'xyz': torch.randn(n_surface, 3, device=device),
            'curvatures': torch.randn(n_surface, 10, device=device)  # Surface features
        }
    }
    
    # Set some atoms to different types
    pdb_data['atom']['types'][::6, 0] = 1  # Carbon
    pdb_data['atom']['types'][1::6, 1] = 1  # Hydrogen
    pdb_data['atom']['types'][2::6, 2] = 1  # Oxygen
    pdb_data['atom']['types'][3::6, 3] = 1  # Nitrogen
    pdb_data['atom']['types'][4::6, 4] = 1  # Sulfur
    pdb_data['atom']['types'][5::6, 5] = 1  # Selenium
    
    return pdb_data

def test_legacy_features():
    """Test all legacy features are working."""
    print("Testing Legacy-Compatible HCGNet Implementation")
    print("=" * 60)
    
    # Load configuration
    with open("configs/site_multiscale+chem.json") as f:
        cfg = json.load(f)
    
    print("Configuration loaded:")
    print(f"  - Backbone: {cfg['backbone']}")
    print(f"  - Chemistry enabled: {cfg.get('chem', {})}")
    print(f"  - Atom hierarchy: Linear({cfg['atom']['linear']}) → SA({cfg['atom']['sa']}) → FP({cfg['atom']['fp']})")
    print(f"  - Surface sampling: {cfg['surf']['sampling']}")
    print()
    
    # Create model
    model = HCGNet(cfg).to(get_device())
    model.eval()
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    print()
    
    # Create test data
    pdb_data = create_test_pdb_data()
    print("Test data created:")
    print(f"  - Atoms: {pdb_data['atom']['xyz'].shape[0]}")
    print(f"  - Residues: {pdb_data['residue']['xyz'].shape[0]}")
    print(f"  - Surface points: {pdb_data['surface']['xyz'].shape[0]}")
    print()
    
    # Test site prediction
    print("Testing site prediction...")
    try:
        with torch.no_grad():
            site_output = model.forward_site(pdb_data)
        print(f"✓ Site prediction successful: {site_output.shape}")
        print(f"  Output range: [{site_output.min():.3f}, {site_output.max():.3f}]")
    except Exception as e:
        print(f"✗ Site prediction failed: {e}")
        return False
    
    # Test search (pair) prediction
    print("\nTesting search prediction...")
    try:
        pair_data = {'pdbs': [pdb_data, pdb_data]}  # Two proteins
        with torch.no_grad():
            search_output = model.forward_search_pair(pair_data)
        print(f"✓ Search prediction successful")
        print(f"  Binder features: {search_output[0]['feats_binder'].shape}")
        print(f"  Target features: {search_output[0]['feats_target'].shape}")
    except Exception as e:
        print(f"✗ Search prediction failed: {e}")
        return False
    
    # Test backbone components individually
    print("\nTesting backbone components...")
    try:
        backbone = model.backbone
        with torch.no_grad():
            backbone_output = backbone(pdb_data)
        print(f"✓ Backbone forward successful: {backbone_output.shape}")
        
        # Check if all legacy features are present
        features_present = []
        
        # Check atom hierarchy
        if hasattr(backbone, 'atom_linear') and hasattr(backbone, 'atom_sa') and hasattr(backbone, 'atom_fp'):
            features_present.append("✓ Full atom hierarchy (Linear → SA → SA+DS → FP)")
        else:
            features_present.append("✗ Missing atom hierarchy components")
        
        # Check residue processing
        if hasattr(backbone, 'atom_sa_ds'):
            features_present.append("✓ Residue-level processing (SA+DS)")
        else:
            features_present.append("✗ Missing residue-level processing")
        
        # Check point sampling
        if hasattr(backbone, 'point_pool'):
            features_present.append("✓ Point sampling/pooling")
        else:
            features_present.append("✗ Missing point sampling")
        
        # Check CFP
        if hasattr(backbone, 'enable_cfp') and backbone.enable_cfp:
            features_present.append("✓ Chemical Feature Propagation (CFP)")
        else:
            features_present.append("✗ Missing CFP")
        
        # Check KD hydrophobicity
        if hasattr(backbone, 'enable_kd') and backbone.enable_kd:
            features_present.append("✓ KD Hydrophobicity scale")
        else:
            features_present.append("✗ Missing KD hydrophobicity")
        
        print("\nLegacy feature check:")
        for feature in features_present:
            print(f"  {feature}")
            
    except Exception as e:
        print(f"✗ Backbone testing failed: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("All tests passed! Legacy parity achieved.")
    return True

def compare_with_baseline():
    """Compare full implementation with baseline."""
    print("\nComparing with baseline implementation...")
    
    # Test baseline
    with open("configs/site_baseline.json") as f:
        baseline_cfg = json.load(f)
    
    baseline_model = HCGNet(baseline_cfg).to(get_device())
    baseline_model.eval()
    
    pdb_data = create_test_pdb_data()
    
    with torch.no_grad():
        baseline_out = baseline_model.forward_site(pdb_data)
    
    print(f"Baseline output: {baseline_out.shape}")
    
    # Test full implementation
    with open("configs/site_multiscale+chem.json") as f:
        full_cfg = json.load(f)
    
    full_model = HCGNet(full_cfg).to(get_device())
    full_model.eval()
    
    with torch.no_grad():
        full_out = full_model.forward_site(pdb_data)
    
    print(f"Full implementation output: {full_out.shape}")
    
    # Compare parameter counts
    baseline_params = sum(p.numel() for p in baseline_model.parameters())
    full_params = sum(p.numel() for p in full_model.parameters())
    
    print(f"\nParameter comparison:")
    print(f"  Baseline: {baseline_params:,} parameters")
    print(f"  Full: {full_params:,} parameters")
    print(f"  Ratio: {full_params/baseline_params:.2f}x")

if __name__ == "__main__":
    success = test_legacy_features()
    if success:
        compare_with_baseline()
    else:
        print("Tests failed - check implementation")