from __future__ import annotations
import torch, math
from torch import nn
from torch_geometric.nn import knn_graph
from torch_scatter import scatter_mean

class AtomLinear(nn.Module):
    """Simple MLP for per‑atom features (one‑hot + optional scalar)."""
    def __init__(self, channels: list[int]):
        super().__init__()
        layers = []
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            layers += [nn.Linear(c_in, c_out), nn.BatchNorm1d(c_out), nn.SiLU()]
        self.net = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor):  # (B,N,F)
        b, n, f = x.shape
        x = x.reshape(b*n, f)
        x = self.net(x)
        return x.reshape(b, n, -1).transpose(1,2)  # (B,C,N)

class AtomQuery(nn.Module):
    """Pure‑torch KNN interpolation of atom features onto surface points."""
    def __init__(self, feat_dim: int, k: int = 16):
        super().__init__()
        self.k = k
        self.phi = nn.Sequential(
            nn.Conv2d(feat_dim+1, feat_dim, 1), nn.BatchNorm2d(feat_dim), nn.SiLU(),
            nn.Conv2d(feat_dim, feat_dim, 1),   nn.BatchNorm2d(feat_dim), nn.SiLU()
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(feat_dim*2, feat_dim, 1), nn.BatchNorm1d(feat_dim), nn.SiLU()
        )
    def forward(self, atom_f: torch.Tensor, atom_xyz: torch.Tensor, surf_xyz: torch.Tensor):
        """atom_f (B,C,N), atom_xyz (B,N,3), surf_xyz (B,M,3) → (B,C,M)"""
        B, C, N = atom_f.shape
        M = surf_xyz.shape[1]
        outs = []
        for b in range(B):
            edge = knn_graph(atom_xyz[b], k=min(self.k,N), batch=None, y=surf_xyz[b])
            y_idx, x_idx = edge  # surf, atom indices
            dist = (atom_xyz[b][x_idx] - surf_xyz[b][y_idx]).norm(dim=-1,keepdim=True)
            feats = torch.cat([atom_f[b,:,x_idx], dist.t()], 0)  # (C+1,E)
            k_act = feats.shape[1] // M  # ~k
            grid = torch.zeros(C+1, M, k_act, device=feats.device)
            col = y_idx
            row = torch.arange(k_act, device=feats.device).repeat(M)[:len(col)]
            grid[:, col, row] = feats
            grid = self.phi(grid)
            agg = torch.cat([grid.sum(-1), grid.mean(-1)],0)
            outs.append(self.fuse(agg))
        return torch.stack(outs,0)
