#!/usr/bin/env python3
"""
Data processing script for HCGNet-PyG
Converts raw dMaSIF data to HCGNet-PyG format
"""

import os
import sys
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import pickle
import json

# Add the package to path
sys.path.append('.')

try:
    from Bio import PDB
    from plyfile import PlyData
except ImportError:
    print("Missing dependencies. Install with:")
    print("pip install biopython plyfile")
    sys.exit(1)

# Element mapping (from legacy code)
ELE2NUM = {'C': 0, 'H': 1, 'O': 2, 'N': 3, 'S': 4, 'SE': 5}

# KD hydrophobicity scale
KD_SCALE_DICT = {
    'ILE': 4.5, 'VAL': 4.2, 'LEU': 3.8, 'PHE': 2.8, 'CYS': 2.5,
    'MET': 1.9, 'ALA': 1.8, 'GLY': -0.4, 'THR': -0.7, 'SER': -0.8,
    'TRP': -0.9, 'TYR': -1.3, 'PRO': -1.6, 'HIS': -3.2, 'GLU': -3.5,
    'GLN': -3.5, 'ASP': -3.5, 'ASN': -3.5, 'LYS': -3.9, 'ARG': -4.5
}

def load_pdb_atoms(pdb_path):
    """Load atom information from PDB file."""
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_path)
    
    atoms = []
    residues = []
    residue_centers = {}
    
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.get_id()[0] == ' ':  # Standard residue
                    res_atoms = []
                    res_coords = []
                    
                    for atom in residue:
                        element = atom.element.upper()
                        if element in ELE2NUM:
                            coord = atom.get_coord()
                            atoms.append({
                                'coord': coord,
                                'element': element,
                                'residue': residue.get_resname()
                            })
                            res_atoms.append(coord)
                            res_coords.append(coord)
                    
                    # Calculate residue center
                    if res_coords:
                        res_center = np.mean(res_coords, axis=0)
                        res_name = residue.get_resname()
                        residue_centers[len(residues)] = {
                            'coord': res_center,
                            'name': res_name,
                            'kd_scale': KD_SCALE_DICT.get(res_name, 0.0)
                        }
                        residues.append(res_center)
    
    # Convert to arrays
    atom_coords = np.array([a['coord'] for a in atoms])
    atom_elements = [a['element'] for a in atoms]
    
    # One-hot encode elements
    atom_types = np.zeros((len(atoms), 6))
    for i, element in enumerate(atom_elements):
        if element in ELE2NUM:
            atom_types[i, ELE2NUM[element]] = 1.0
    
    residue_coords = np.array(residues) if residues else np.zeros((0, 3))
    
    return {
        'atom': {
            'xyz': atom_coords.astype(np.float32),
            'types': atom_types.astype(np.float32)
        },
        'residue': {
            'xyz': residue_coords.astype(np.float32)
        }
    }

def load_ply_surface(ply_path):
    """Load surface mesh from PLY file."""
    plydata = PlyData.read(ply_path)
    
    # Extract coordinates
    vertices = plydata['vertex']
    coords = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    
    # Extract interface labels if available
    if 'iface' in vertices.dtype.names:
        iface_labels = vertices['iface']
    else:
        # Default to no interface
        iface_labels = np.zeros(len(coords))
    
    # Create dummy curvature features (10D as expected by HCGNet)
    # In practice, these would be computed from the surface geometry
    curvatures = np.random.randn(len(coords), 10).astype(np.float32)
    
    return {
        'xyz': coords.astype(np.float32),
        'iface': iface_labels.astype(np.float32),
        'curvatures': curvatures
    }

def process_single_protein(pdb_id, data_root):
    """Process a single protein structure."""
    
    pdb_path = os.path.join(data_root, '01-benchmark_pdbs', f'{pdb_id}.pdb')
    ply_path = os.path.join(data_root, '01-benchmark_surfaces', f'{pdb_id}.ply')
    
    if not os.path.exists(pdb_path):
        raise FileNotFoundError(f"PDB file not found: {pdb_path}")
    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"PLY file not found: {ply_path}")
    
    # Load atom and residue data
    atom_data = load_pdb_atoms(pdb_path)
    
    # Load surface data
    surface_data = load_ply_surface(ply_path)
    
    # Combine into final structure
    protein_data = {
        'id': pdb_id,
        'atom': atom_data['atom'],
        'residue': atom_data['residue'], 
        'surface': surface_data
    }
    
    return protein_data

def load_split_ids(split_file):
    """Load PDB IDs from split file."""
    if not os.path.exists(split_file):
        print(f"Warning: Split file not found: {split_file}")
        return []
    
    with open(split_file, 'r') as f:
        ids = [line.strip() for line in f if line.strip()]
    return ids

def process_site_data():
    """Process data for site prediction task."""
    
    print("Processing site prediction data...")
    
    # Load train/test splits
    train_ids = load_split_ids('HCGNet-legacy/tasks/pdb_site/lists/train.txt')
    test_ids = load_split_ids('HCGNet-legacy/tasks/pdb_site/lists/test.txt')
    
    if not train_ids and not test_ids:
        print("No split files found. Creating dummy splits...")
        # Create some dummy IDs for testing
        all_ids = ['1A0G_A', '1A0G_B', '2FV2_C', '3DDM_B']
        train_ids = all_ids[:2]
        test_ids = all_ids[2:]
    
    data_root = 'data/raw'
    
    # Process training data
    train_data = []
    print(f"Processing {len(train_ids)} training proteins...")
    for pdb_id in tqdm(train_ids):
        try:
            protein_data = process_single_protein(pdb_id, data_root)
            train_data.append(protein_data)
        except Exception as e:
            print(f"Failed to process {pdb_id}: {e}")
    
    # Process test data
    test_data = []
    print(f"Processing {len(test_ids)} test proteins...")
    for pdb_id in tqdm(test_ids):
        try:
            protein_data = process_single_protein(pdb_id, data_root)
            test_data.append(protein_data)
        except Exception as e:
            print(f"Failed to process {pdb_id}: {e}")
    
    # Save processed data
    os.makedirs('data/site_processed', exist_ok=True)
    
    with open('data/site_processed/train.pickle', 'wb') as f:
        pickle.dump(train_data, f)
    
    with open('data/site_processed/test.pickle', 'wb') as f:
        pickle.dump(test_data, f)
    
    print(f"✅ Site data processed: {len(train_data)} train, {len(test_data)} test")

def process_search_data():
    """Process data for search task."""
    
    print("Processing search data...")
    
    # For search task, we need protein pairs
    # This is a simplified version - the actual implementation would be more complex
    
    # Load some protein data
    data_root = 'data/raw'
    
    # Get available PDB files
    pdb_dir = os.path.join(data_root, '01-benchmark_pdbs')
    if not os.path.exists(pdb_dir):
        print(f"PDB directory not found: {pdb_dir}")
        return
    
    pdb_files = [f[:-4] for f in os.listdir(pdb_dir) if f.endswith('.pdb')]
    pdb_files = pdb_files[:10]  # Limit for demo
    
    # Create pairs (simplified)
    pairs = []
    print(f"Creating protein pairs from {len(pdb_files)} proteins...")
    
    for i in range(0, len(pdb_files), 2):
        if i + 1 < len(pdb_files):
            try:
                pdb1 = process_single_protein(pdb_files[i], data_root)
                pdb2 = process_single_protein(pdb_files[i+1], data_root)
                
                pair_data = {
                    'pdbs': [pdb1, pdb2],
                    'label': 1  # Dummy label
                }
                pairs.append(pair_data)
                
            except Exception as e:
                print(f"Failed to create pair {pdb_files[i]}-{pdb_files[i+1]}: {e}")
    
    # Split into train/test
    split_idx = int(0.8 * len(pairs))
    train_pairs = pairs[:split_idx]
    test_pairs = pairs[split_idx:]
    
    # Save processed data
    os.makedirs('data/search_processed', exist_ok=True)
    
    with open('data/search_processed/train.pickle', 'wb') as f:
        pickle.dump(train_pairs, f)
    
    with open('data/search_processed/test.pickle', 'wb') as f:
        pickle.dump(test_pairs, f)
    
    print(f"✅ Search data processed: {len(train_pairs)} train pairs, {len(test_pairs)} test pairs")

def verify_processed_data():
    """Verify that processed data is valid."""
    
    print("\n🔍 Verifying processed data...")
    
    # Check site data
    site_files = ['data/site_processed/train.pickle', 'data/site_processed/test.pickle']
    for file_path in site_files:
        if os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            print(f"✅ {file_path}: {len(data)} samples")
            
            # Check first sample structure
            if data:
                sample = data[0]
                print(f"   Sample keys: {list(sample.keys())}")
                print(f"   Atoms: {sample['atom']['xyz'].shape}")
                print(f"   Surface: {sample['surface']['xyz'].shape}")
        else:
            print(f"❌ {file_path}: Not found")
    
    # Check search data
    search_files = ['data/search_processed/train.pickle', 'data/search_processed/test.pickle']
    for file_path in search_files:
        if os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            print(f"✅ {file_path}: {len(data)} pairs")
        else:
            print(f"❌ {file_path}: Not found")

def main():
    """Main data processing workflow."""
    
    print("🔄 HCGNet-PyG Data Processing")
    print("=" * 40)
    
    # Check if raw data exists
    if not os.path.exists('data/raw/01-benchmark_pdbs'):
        print("❌ Raw data not found!")
        print("Please run: python scripts/download_data.py")
        return
    
    try:
        # Process site prediction data
        process_site_data()
        
        # Process search data
        process_search_data()
        
        # Verify results
        verify_processed_data()
        
        print("\n🎉 Data processing completed!")
        print("\nNext steps:")
        print("  python scripts/train_site.py     # Train site model")
        print("  python scripts/train_search.py   # Train search model")
        
    except Exception as e:
        print(f"❌ Data processing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()