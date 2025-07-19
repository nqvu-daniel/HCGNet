#!/usr/bin/env python3
"""
Data download script for HCGNet-PyG
Downloads and prepares the dMaSIF dataset for training/testing
"""

import os
import sys
import requests
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm

def download_file(url: str, filepath: str, description: str = "Downloading"):
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filepath, 'wb') as file, tqdm(
        desc=description,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                file.write(chunk)
                pbar.update(len(chunk))

def setup_directories():
    """Create necessary data directories."""
    dirs = [
        "data/raw/01-benchmark_pdbs",
        "data/raw/01-benchmark_surfaces", 
        "data/site_processed",
        "data/search_processed"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")

def download_dmasif_data():
    """
    Download dMaSIF dataset.
    
    Note: You may need to update these URLs based on the actual dMaSIF repository.
    Check https://github.com/FreyrS/dMaSIF for the latest download links.
    """
    
    print("🔍 Checking for dMaSIF dataset download links...")
    
    # These are placeholder URLs - you'll need to find the actual download links
    # from the dMaSIF repository or paper supplementary materials
    
    potential_sources = [
        "https://zenodo.org/record/[RECORD_ID]/files/dmasif_benchmark.zip",
        "https://drive.google.com/[DRIVE_ID]/dmasif_data.tar.gz",
        # Add actual URLs when found
    ]
    
    print("❌ Automatic download not yet implemented.")
    print("\n📋 Manual Download Instructions:")
    print("1. Visit: https://github.com/FreyrS/dMaSIF")
    print("2. Look for dataset download links in:")
    print("   - README.md")
    print("   - data.py file")
    print("   - Issues/Discussions")
    print("3. Download the benchmark dataset")
    print("4. Extract PDB files to: data/raw/01-benchmark_pdbs/")
    print("5. Extract PLY files to: data/raw/01-benchmark_surfaces/")
    print("\n🔧 Then run: python scripts/process_data.py")
    
    return False

def verify_data():
    """Verify that required data files exist."""
    
    # Read the required PDB IDs from the legacy lists
    required_files = []
    
    # Site prediction files
    site_lists = [
        "HCGNet-legacy/tasks/pdb_site/lists/train.txt",
        "HCGNet-legacy/tasks/pdb_site/lists/test.txt"
    ]
    
    for list_file in site_lists:
        if os.path.exists(list_file):
            with open(list_file, 'r') as f:
                pdb_ids = [line.strip() for line in f if line.strip()]
                required_files.extend(pdb_ids)
    
    # Check if files exist
    missing_pdbs = []
    missing_plys = []
    
    for pdb_id in required_files:
        pdb_path = f"data/raw/01-benchmark_pdbs/{pdb_id}.pdb"
        ply_path = f"data/raw/01-benchmark_surfaces/{pdb_id}.ply"
        
        if not os.path.exists(pdb_path):
            missing_pdbs.append(pdb_id)
        if not os.path.exists(ply_path):
            missing_plys.append(pdb_id)
    
    print(f"\n📊 Data Verification Results:")
    print(f"Required files: {len(required_files)}")
    print(f"Missing PDB files: {len(missing_pdbs)}")
    print(f"Missing PLY files: {len(missing_plys)}")
    
    if missing_pdbs or missing_plys:
        print(f"\n❌ Missing files detected!")
        if missing_pdbs:
            print(f"Missing PDB files: {missing_pdbs[:5]}{'...' if len(missing_pdbs) > 5 else ''}")
        if missing_plys:
            print(f"Missing PLY files: {missing_plys[:5]}{'...' if len(missing_plys) > 5 else ''}")
        return False
    else:
        print(f"✅ All required files found!")
        return True

def create_synthetic_data():
    """Create synthetic data for testing purposes."""
    
    print("🧪 Creating synthetic data for testing...")
    
    # This would create dummy PDB and PLY files for development
    # Implementation would go here
    
    print("❌ Synthetic data generation not yet implemented.")
    print("This would create dummy protein structures for testing.")

def main():
    """Main data preparation workflow."""
    
    print("🚀 HCGNet-PyG Data Preparation")
    print("=" * 40)
    
    # Setup directories
    print("\n1. Setting up directories...")
    setup_directories()
    
    # Check if data already exists
    print("\n2. Checking existing data...")
    if verify_data():
        print("✅ Data already prepared!")
        return
    
    # Try to download data
    print("\n3. Downloading dMaSIF dataset...")
    if not download_dmasif_data():
        print("\n⚠️  Automatic download failed.")
        
        choice = input("\nCreate synthetic data for testing? (y/N): ")
        if choice.lower() == 'y':
            create_synthetic_data()
        else:
            print("\n📖 Please follow the manual download instructions above.")
            return
    
    # Verify final setup
    print("\n4. Final verification...")
    if verify_data():
        print("🎉 Data preparation completed successfully!")
        print("\nNext steps:")
        print("  python scripts/process_data.py    # Process raw data")
        print("  python scripts/train_site.py     # Train site model")
        print("  python scripts/train_search.py   # Train search model")
    else:
        print("❌ Data preparation incomplete.")

if __name__ == "__main__":
    main()