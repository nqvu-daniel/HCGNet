"""
Demo script showing how to use HCGNet-PyG for inference.
"""
import torch
import json
from hcgnet.models.hcgnet import HCGNet
from hcgnet.device import get_device

def create_dummy_pdb_data():
    """Create dummy PDB data for demonstration."""
    device = get_device()
    
    # Dummy atom data
    n_atoms = 1000
    atom_xyz = torch.randn(n_atoms, 3, device=device) * 10
    atom_types = torch.zeros(n_atoms, 6, device=device)
    atom_types[:, 0] = 1  # All carbon for simplicity
    
    # Dummy surface data  
    n_surface = 2000
    surf_xyz = torch.randn(n_surface, 3, device=device) * 15
    surf_curvatures = torch.randn(n_surface, 10, device=device)
    
    # Dummy residue data
    n_residues = 200
    res_xyz = torch.randn(n_residues, 3, device=device) * 12
    
    return {
        'atom': {
            'xyz': atom_xyz,
            'types': atom_types
        },
        'surface': {
            'xyz': surf_xyz, 
            'curvatures': surf_curvatures
        },
        'residue': {
            'xyz': res_xyz
        }
    }

def demo_site_prediction():
    """Demonstrate site prediction."""
    print("=== HCGNet-PyG Site Prediction Demo ===")
    
    # Load configuration
    with open('configs/site_multiscale+chem.json', 'r') as f:
        config = json.load(f)
    
    # Create model
    model = HCGNet(config).to(get_device())
    model.eval()
    
    # Create dummy data
    pdb_data = create_dummy_pdb_data()
    
    # Forward pass
    with torch.no_grad():
        site_predictions = model.forward_site(pdb_data)
    
    print(f"Input surface points: {pdb_data['surface']['xyz'].shape[0]}")
    print(f"Site predictions shape: {site_predictions.shape}")
    print(f"Prediction range: [{site_predictions.min():.3f}, {site_predictions.max():.3f}]")
    
    # Apply sigmoid for probabilities
    site_probs = torch.sigmoid(site_predictions)
    print(f"Site probabilities range: [{site_probs.min():.3f}, {site_probs.max():.3f}]")
    
    return site_predictions

def demo_search():
    """Demonstrate protein-protein search."""
    print("\\n=== HCGNet-PyG Protein Search Demo ===")
    
    # Load configuration  
    with open('configs/search_multiscale+chem.json', 'r') as f:
        config = json.load(f)
    
    # Create model
    model = HCGNet(config).to(get_device())
    model.eval()
    
    # Create dummy pair data
    pdb1 = create_dummy_pdb_data()
    pdb2 = create_dummy_pdb_data()
    
    pair_data = {'pdbs': [pdb1, pdb2]}
    
    # Forward pass
    with torch.no_grad():
        search_results = model.forward_search_pair(pair_data)
    
    print(f"Number of proteins in pair: {len(pair_data['pdbs'])}")
    print(f"Binder features shape: {search_results[0]['feats_binder'].shape}")
    print(f"Target features shape: {search_results[0]['feats_target'].shape}")
    
    # Compute similarity matrix
    feat_b = search_results[0]['feats_binder']
    feat_t = search_results[1]['feats_target']
    similarity = torch.mm(feat_b, feat_t.t())
    
    print(f"Similarity matrix shape: {similarity.shape}")
    print(f"Similarity range: [{similarity.min():.3f}, {similarity.max():.3f}]")
    
    return search_results

if __name__ == "__main__":
    print(f"Using device: {get_device()}")
    
    # Run demos
    site_preds = demo_site_prediction()
    search_results = demo_search()
    
    print("\\n=== Demo completed successfully! ===")
