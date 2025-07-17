"""Enhanced PointNet++ SA/FP blocks with full legacy parity."""
import torch
from torch import nn
from torch_geometric.nn import PointNetConv, fps, radius, knn_interpolate, knn_graph
# torch_scatter not needed - using pure PyTorch operations

class SAModule(nn.Module):
    def __init__(self, ratio: float, r: float, mlp_ch: list[int]):
        super().__init__()
        self.ratio, self.r = ratio, r
        self.conv = PointNetConv(local_nn=nn.Sequential(
            nn.Linear(mlp_ch[0], mlp_ch[1]), nn.SiLU(),
            nn.Linear(mlp_ch[1], mlp_ch[2]), nn.SiLU(),
            nn.Linear(mlp_ch[2], mlp_ch[3])
        ), add_self_loops=False)
    def forward(self, x, pos, batch):
        idx = fps(pos, batch, ratio=self.ratio)
        row, col = radius(pos, pos[idx], self.r, batch, batch[idx], max_num_neighbors=64)
        edge_index = torch.stack([col,row],0)
        x_dst = x[idx] if x is not None else None
        x = self.conv((x,x_dst), (pos,pos[idx]), edge_index)
        return x, pos[idx], batch[idx]

class SAModule_res(nn.Module):
    """Residual SA module matching legacy implementation exactly."""
    def __init__(self, radius: float, nsample: int, channels: list[int]):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        
        # Two-layer MLP with residual connection (matching legacy)
        self.mlp1 = nn.Sequential(
            nn.Conv2d(channels[0], channels[1], 1, bias=True),
            nn.BatchNorm2d(channels[1]),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        self.mlp2 = nn.Sequential(
            nn.Conv2d(channels[1], channels[2], 1, bias=True),
            nn.BatchNorm2d(channels[2]),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        
    def forward(self, features, xyz, new_xyz=None):
        """
        Legacy-compatible SA operation with optional downsampling.
        features: (B, C, N)
        xyz: (B, N, 3) - input coordinates
        new_xyz: (B, M, 3) - output coordinates (for SA+DS), None for regular SA
        """
        B, C, N = features.shape
        device = features.device
        
        if new_xyz is None:
            new_xyz = xyz  # Regular SA (no downsampling)
        
        M = new_xyz.shape[1]
        
        # Ball query to find neighbors for each output point
        batch_xyz = torch.zeros(N, dtype=torch.long, device=device)
        batch_new = torch.zeros(M, dtype=torch.long, device=device)
        
        edge_index = radius(xyz.squeeze(0), new_xyz.squeeze(0), self.radius, 
                           batch_xyz, batch_new, max_num_neighbors=self.nsample)
        
        if edge_index.shape[1] == 0:
            # Fallback to KNN if no neighbors found
            edge_index = knn_graph(xyz.squeeze(0), k=min(self.nsample, N), 
                                 batch=batch_xyz, y=new_xyz.squeeze(0))
        
        # Group features by neighborhoods
        row, col = edge_index  # row: new_xyz indices, col: xyz indices
        
        # Initialize grouped features
        grouped_features = torch.zeros(B, C, M, self.nsample, device=device)
        
        # Fill grouped features (handle variable neighborhood sizes)
        for i in range(M):
            mask = (row == i)
            neighbors = col[mask]
            n_neighbors = min(len(neighbors), self.nsample)
            if n_neighbors > 0:
                grouped_features[:, :, i, :n_neighbors] = features[:, :, neighbors[:n_neighbors]]
        
        # Apply MLPs with residual connection
        x = self.mlp1(grouped_features)  # (B, C1, M, K)
        residual = x
        x = self.mlp2(x)  # (B, C2, M, K)
        x = x + residual  # Residual connection
        
        # Max pooling over neighbors
        x = torch.max(x, dim=-1)[0]  # (B, C2, M)
        
        return x, new_xyz

class FPModule(nn.Module):
    def __init__(self, *args):
        super().__init__()
        
        # Handle both calling conventions:
        # FPModule([in_c, out_c]) or FPModule(in_c, out_c)
        if len(args) == 1 and isinstance(args[0], list):
            mlp_channels = args[0]
        elif len(args) == 2:
            mlp_channels = [args[0], args[1]]
        else:
            raise ValueError(f"FPModule expects either a list or two integers, got {args}")
        
        layers = []
        for i in range(len(mlp_channels) - 1):
            layers.extend([
                nn.Conv1d(mlp_channels[i], mlp_channels[i+1], 1, bias=True),
                nn.BatchNorm1d(mlp_channels[i+1]),
                nn.LeakyReLU(negative_slope=0.2, inplace=True)
            ])
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, xyz1, xyz2, points1, points2):
        """
        Feature propagation from xyz2 to xyz1
        xyz1: (B, N1, 3) - target points
        xyz2: (B, N2, 3) - source points  
        points1: (B, C1, N1) - target features
        points2: (B, C2, N2) - source features
        """
        B, N1, _ = xyz1.shape
        B, N2, _ = xyz2.shape
        
        if N2 == 1:
            # Global feature case
            interpolated_points = points2.repeat(1, 1, N1)
        else:
            # KNN interpolation
            batch1 = torch.zeros(N1, dtype=torch.long, device=xyz1.device)
            batch2 = torch.zeros(N2, dtype=torch.long, device=xyz2.device)
            interpolated_points = knn_interpolate(points2.squeeze(0).T, xyz2.squeeze(0), 
                                                xyz1.squeeze(0), batch2, batch1, k=3)
            interpolated_points = interpolated_points.T.unsqueeze(0)
        
        if points1 is not None:
            new_points = torch.cat([interpolated_points, points1], dim=1)
        else:
            new_points = interpolated_points
            
        new_points = self.mlp(new_points)
        return new_points

class PointSampling(nn.Module):
    """Point sampling/pooling module for downsampling."""
    def __init__(self, ratio: float = 0.5):
        super().__init__()
        self.ratio = ratio
        
    def forward(self, features, xyz):
        """
        features: (B, C, N)
        xyz: (B, N, 3)
        """
        B, C, N = features.shape
        device = features.device
        
        if self.ratio >= 1.0:
            return features, xyz
            
        # Use FPS for sampling
        batch = torch.zeros(N, dtype=torch.long, device=device)
        idx = fps(xyz.squeeze(0), batch, ratio=self.ratio)
        
        sampled_xyz = xyz[:, idx, :]
        sampled_features = features[:, :, idx]
        
        return sampled_features, sampled_xyz

class MultiInputSequential(nn.Sequential):
    """Sequential module that passes multiple inputs through each layer."""
    def forward(self, *inputs):
        for module in self:
            inputs = module(*inputs)
        return inputs
