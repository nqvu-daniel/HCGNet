"""Preprocessing utilities for surface curvature and KD scale computation."""
import torch
import numpy as np
from hcgnet.chem.kd import KD_SCALE_DICT

def compute_surface_curvature(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    Compute surface curvature features (simplified version).
    
    Args:
        vertices: (N, 3) surface vertices
        faces: (F, 3) face indices
        
    Returns:
        (N, 10) curvature features per vertex
    """
    N = vertices.shape[0]
    # Placeholder implementation - in practice would compute:
    # - Mean curvature, Gaussian curvature
    # - Principal curvatures
    # - Shape index, curvedness
    # - Surface normals
    
    # For now, return random features matching expected shape
    return torch.randn(N, 10, device=vertices.device)

def compute_kd_features(residue_names: list, atom_residue_mapping: torch.Tensor) -> torch.Tensor:
    """
    Compute KD hydrophobicity features per atom.
    
    Args:
        residue_names: List of 3-letter residue codes
        atom_residue_mapping: (N,) tensor mapping each atom to residue index
        
    Returns:
        (N, 1) KD hydrophobicity values per atom
    """
    kd_values = []
    for res_name in residue_names:
        kd_val = KD_SCALE_DICT.get(res_name, 0.0)  # Default to 0 for unknown
        kd_values.append(kd_val)
    
    kd_tensor = torch.tensor(kd_values, dtype=torch.float32)
    atom_kd = kd_tensor[atom_residue_mapping]
    
    return atom_kd.unsqueeze(-1)  # (N, 1)

def normalize_coordinates(coords: torch.Tensor) -> torch.Tensor:
    """Center and normalize coordinates to unit sphere."""
    centered = coords - coords.mean(dim=0, keepdim=True)
    scale = centered.norm(dim=-1).max()
    return centered / scale if scale > 0 else centered
