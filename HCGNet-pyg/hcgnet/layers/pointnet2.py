"""Minimal PointNet++ SA/FP blocks built from PyG ops."""
import torch
from torch import nn
from torch_geometric.nn import PointNetConv, fps, radius, knn_interpolate

class SAModule(nn.Module):
    def __init__(self, ratio: float, r: float, mlp_ch: list[int]):
        super().__init__()
        self.ratio, self.r = ratio, r
        self.conv = PointNetConv(nn=nn.Sequential(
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

class FPModule(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_c, out_c, 1), nn.BatchNorm1d(out_c), nn.SiLU(),
            nn.Conv1d(out_c, out_c, 1), nn.BatchNorm1d(out_c), nn.SiLU()
        )
    def forward(self, high, low):
        xh, ph, bh = high
        xl, pl, bl = low
        x_interp = knn_interpolate(xh, ph, pl, bh, bl, k=3)
        x_cat = torch.cat([x_interp, xl],1)
        return self.block(x_cat.unsqueeze(-1)).squeeze(-1), pl, bl
