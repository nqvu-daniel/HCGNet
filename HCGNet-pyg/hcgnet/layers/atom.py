from __future__ import annotations
import torch, math
from torch import nn
from torch_geometric.nn import knn_graph
# torch_scatter not needed - using pure PyTorch operations

class AtomLinear(nn.Module):
    """Atom linear layer matching legacy implementation with KD hydrophobicity support."""
    def __init__(self, channels: list[int], enable_kd: bool = True):
        super().__init__()
        self.enable_kd = enable_kd
        
        # Build MLP layers matching legacy (Conv1d + BatchNorm + LeakyReLU)
        mlp_list = []
        for i in range(len(channels) - 1):
            mlp_list += [
                nn.Conv1d(channels[i], channels[i + 1], 1, bias=True),
                nn.BatchNorm1d(channels[i + 1]),
                nn.LeakyReLU(negative_slope=0.2, inplace=True)
            ]
        self.conv = nn.Sequential(*mlp_list)
        
        # KD hydrophobicity scale (matching legacy)
        if self.enable_kd:
            from hcgnet.chem.kd import KD_SCALE_DICT
            self.kd_scale = KD_SCALE_DICT
    
    def forward(self, atom_feats: torch.Tensor, residue_names: list = None):
        """
        Forward pass matching legacy Atom_Linear.
        atom_feats: (B, C, N) - atom type features
        residue_names: list of residue names for KD hydrophobicity (optional)
        """
        # Apply conv layers
        new_feats = self.conv(atom_feats)
        
        # Add KD hydrophobicity if enabled and residue names provided
        if self.enable_kd and residue_names is not None:
            B, C, N = new_feats.shape
            device = new_feats.device
            
            # Create KD features
            kd_feats = torch.zeros(B, 1, N, device=device)
            for i, res_name in enumerate(residue_names):
                if i < N and res_name in self.kd_scale:
                    kd_feats[0, 0, i] = self.kd_scale[res_name]
            
            # Concatenate KD features
            new_feats = torch.cat([new_feats, kd_feats], dim=1)
        
        return new_feats

class AtomQuery(nn.Module):
    """Enhanced atom-to-surface feature interpolation matching legacy implementation."""
    def __init__(self, feat_dim: int, k: int = 16):
        super().__init__()
        self.k = k
        
        # Three-stage convolution matching legacy Atom_Query
        self.conv1 = nn.Sequential(
            nn.Conv2d(feat_dim + 1, feat_dim, 1, bias=True),
            nn.BatchNorm2d(feat_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, 1, bias=True),
            nn.BatchNorm2d(feat_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(feat_dim * 2, feat_dim, 1, bias=True),
            nn.BatchNorm1d(feat_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
    
    def forward(self, atom_f: torch.Tensor, atom_xyz: torch.Tensor, surf_xyz: torch.Tensor):
        """
        Interpolate atom features to surface points using KNN + distance weighting.
        
        Args:
            atom_f: (B, C, N) atom features
            atom_xyz: (B, N, 3) atom coordinates  
            surf_xyz: (B, M, 3) surface coordinates
            
        Returns:
            surf_feats: (B, C, M) interpolated surface features
        """
        B, C, N = atom_f.shape
        M = surf_xyz.shape[1]
        
        results = []
        for b in range(B):
            # KNN to find nearest atoms for each surface point
            k_actual = min(self.k, N)
            edge_index = knn_graph(atom_xyz[b], k=k_actual, batch=None, y=surf_xyz[b])
            surf_idx, atom_idx = edge_index  # surface points, corresponding atoms
            
            # Compute distances
            distances = (atom_xyz[b][atom_idx] - surf_xyz[b][surf_idx]).norm(dim=-1, keepdim=True)
            
            # Group features by surface point
            neighbor_feats = atom_f[b, :, atom_idx]  # (C, E) where E = M * k
            neighbor_dists = distances.t()  # (1, E)
            
            # Reshape to (C+1, M, k) format
            neighbor_feats_with_dist = torch.cat([neighbor_feats, neighbor_dists], dim=0)  # (C+1, E)
            
            # Reshape to group by surface points
            grouped_feats = torch.zeros(C+1, M, k_actual, device=atom_f.device)
            for i in range(len(surf_idx)):
                surf_pt = surf_idx[i]
                k_idx = i % k_actual
                grouped_feats[:, surf_pt, k_idx] = neighbor_feats_with_dist[:, i]
            
            # Apply conv1 => sum pooling
            conv1_out = self.conv1(grouped_feats)  # (C, M, k)
            surf_feats_1 = conv1_out.sum(dim=-1)  # (C, M)
            
            # Apply conv2 => sum pooling  
            conv2_out = self.conv2(conv1_out)  # (C, M, k)
            surf_feats_2 = conv2_out.sum(dim=-1)  # (C, M)
            
            # Concatenate and apply final conv
            combined_feats = torch.cat([surf_feats_1, surf_feats_2], dim=0)  # (2C, M)
            final_feats = self.conv3(combined_feats)  # (C, M)
            
            results.append(final_feats)
        
        return torch.stack(results, dim=0)  # (B, C, M)
