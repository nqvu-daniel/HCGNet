#!/usr/bin/env python3
"""
Generate synthetic protein data for HCGNet-PyG testing
Creates dummy protein structures when real dMaSIF data is not available
"""

import os
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm

def generate_synthetic_protein(protein_id: str, n_atoms: int = 100, n_surface: int = 200):
    """Generate a synthetic protein structure."""
    
    # Generate random atom positions in a roughly spherical distribution
    atom_coords = np.random.randn(n_atoms, 3) * 5.0  # 5 Angstrom radius
    
    # Generate atom types (one-hot encoded for C, H, O, N, S, SE)
    atom_types = np.zeros((n_atoms, 6))
    type_indices = np.random.choice(6, n_atoms, p=[0.4, 0.3, 0.15, 0.1, 0.04, 0.01])
    atom_types[np.arange(n_atoms), type_indices] = 1.0
    
    # Generate residue centers (fewer than atoms)
    n_residues = max(1, n_atoms // 4)
    residue_coords = np.random.randn(n_residues, 3) * 4.0
    
    # Generate surface points (on the protein surface)
    # Create points roughly on a sphere around the protein
    theta = np.random.uniform(0, 2*np.pi, n_surface)
    phi = np.random.uniform(0, np.pi, n_surface)
    radius = 6.0 + np.random.normal(0, 0.5, n_surface)  # Slightly outside atoms
    
    surface_coords = np.column_stack([
        radius * np.sin(phi) * np.cos(theta),
        radius * np.sin(phi) * np.sin(theta),
        radius * np.cos(phi)
    ])
    
    # Generate surface features
    surface_curvatures = np.random.randn(n_surface, 10).astype(np.float32)
    
    # Generate interface labels (binding sites)
    # Make some regions more likely to be binding sites
    distances_to_center = np.linalg.norm(surface_coords, axis=1)
    binding_prob = 1.0 / (1.0 + np.exp(-(distances_to_center - 6.0)))  # Sigmoid
    surface_iface = (np.random.random(n_surface) < binding_prob * 0.3).astype(np.float32)
    
    return {
        'id': protein_id,
        'atom': {
            'xyz': atom_coords.astype(np.float32),
            'types': atom_types.astype(np.float32)
        },
        'residue': {
            'xyz': residue_coords.astype(np.float32)
        },
        'surface': {
            'xyz': surface_coords.astype(np.float32),
            'curvatures': surface_curvatures,
            'iface': surface_iface
        }
    }

def generate_site_dataset(n_train: int = 50, n_test: int = 20):
    """Generate synthetic dataset for site prediction."""
    
    print(f"Generating synthetic site dataset: {n_train} train, {n_test} test")
    
    # Generate training data
    train_data = []
    for i in tqdm(range(n_train), desc="Training proteins"):
        protein_id = f"SYNTH_TRAIN_{i:03d}"
        protein = generate_synthetic_protein(protein_id)
        train_data.append(protein)
    
    # Generate test data
    test_data = []
    for i in tqdm(range(n_test), desc="Test proteins"):
        protein_id = f"SYNTH_TEST_{i:03d}"
        protein = generate_synthetic_protein(protein_id)
        test_data.append(protein)
    
    # Save data
    os.makedirs('data/site_processed', exist_ok=True)
    
    with open('data/site_processed/train.pickle', 'wb') as f:
        pickle.dump(train_data, f)
    
    with open('data/site_processed/test.pickle', 'wb') as f:
        pickle.dump(test_data, f)
    
    print(f"✅ Site dataset saved: {len(train_data)} train, {len(test_data)} test")
    return train_data, test_data

def generate_search_dataset(n_train_pairs: int = 30, n_test_pairs: int = 10):
    """Generate synthetic dataset for search task."""
    
    print(f"Generating synthetic search dataset: {n_train_pairs} train pairs, {n_test_pairs} test pairs")
    
    # Generate training pairs
    train_pairs = []
    for i in tqdm(range(n_train_pairs), desc="Training pairs"):
        protein1 = generate_synthetic_protein(f"SYNTH_PAIR_TRAIN_{i:03d}_A")
        protein2 = generate_synthetic_protein(f"SYNTH_PAIR_TRAIN_{i:03d}_B")
        
        # Random label (0 = no interaction, 1 = interaction)
        label = np.random.choice([0, 1], p=[0.6, 0.4])
        
        pair_data = {
            'pdbs': [protein1, protein2],
            'label': label
        }
        train_pairs.append(pair_data)
    
    # Generate test pairs
    test_pairs = []
    for i in tqdm(range(n_test_pairs), desc="Test pairs"):
        protein1 = generate_synthetic_protein(f"SYNTH_PAIR_TEST_{i:03d}_A")
        protein2 = generate_synthetic_protein(f"SYNTH_PAIR_TEST_{i:03d}_B")
        
        label = np.random.choice([0, 1], p=[0.6, 0.4])
        
        pair_data = {
            'pdbs': [protein1, protein2],
            'label': label
        }
        test_pairs.append(pair_data)
    
    # Save data
    os.makedirs('data/search_processed', exist_ok=True)
    
    with open('data/search_processed/train.pickle', 'wb') as f:
        pickle.dump(train_pairs, f)
    
    with open('data/search_processed/test.pickle', 'wb') as f:
        pickle.dump(test_pairs, f)
    
    print(f"✅ Search dataset saved: {len(train_pairs)} train pairs, {len(test_pairs)} test pairs")
    return train_pairs, test_pairs

def verify_synthetic_data():
    """Verify the generated synthetic data."""
    
    print("\n🔍 Verifying synthetic data...")
    
    # Load and check site data
    try:
        with open('data/site_processed/train.pickle', 'rb') as f:
            train_site = pickle.load(f)
        
        sample = train_site[0]
        print(f"✅ Site training data: {len(train_site)} samples")
        print(f"   Sample structure: {list(sample.keys())}")
        print(f"   Atoms: {sample['atom']['xyz'].shape}")
        print(f"   Residues: {sample['residue']['xyz'].shape}")
        print(f"   Surface: {sample['surface']['xyz'].shape}")
        print(f"   Binding sites: {sample['surface']['iface'].sum():.0f}/{len(sample['surface']['iface'])}")
        
    except Exception as e:
        print(f"❌ Site data verification failed: {e}")
    
    # Load and check search data
    try:
        with open('data/search_processed/train.pickle', 'rb') as f:
            train_search = pickle.load(f)
        
        pair = train_search[0]
        print(f"✅ Search training data: {len(train_search)} pairs")
        print(f"   Pair structure: {list(pair.keys())}")
        print(f"   Protein 1 atoms: {pair['pdbs'][0]['atom']['xyz'].shape}")
        print(f"   Protein 2 atoms: {pair['pdbs'][1]['atom']['xyz'].shape}")
        print(f"   Label: {pair['label']}")
        
    except Exception as e:
        print(f"❌ Search data verification failed: {e}")

def main():
    """Generate synthetic datasets for testing."""
    
    print("🧪 HCGNet-PyG Synthetic Data Generation")
    print("=" * 45)
    print("This creates dummy protein data for testing when real dMaSIF data is unavailable.")
    print()
    
    # Generate datasets
    generate_site_dataset(n_train=50, n_test=20)
    generate_search_dataset(n_train_pairs=30, n_test_pairs=10)
    
    # Verify results
    verify_synthetic_data()
    
    print("\n🎉 Synthetic data generation completed!")
    print("\n📝 Note: This is synthetic data for testing only.")
    print("For real benchmarks, use the actual dMaSIF dataset.")
    print("\nNext steps:")
    print("  python scripts/train_site.py     # Train on synthetic site data")
    print("  python scripts/train_search.py   # Train on synthetic search data")

if __name__ == "__main__":
    main()