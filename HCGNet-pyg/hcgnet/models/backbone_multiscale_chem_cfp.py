# ---------------------------------------------------------------------------
# HCGNet ‑ Multiscale + Chemistry backbone **with Chemical‑Feature Propagation**
# ---------------------------------------------------------------------------
# Drop‑in replacement for the previous `MultiscaleChemBackbone` – keeps exactly
# the same public API but injects CFP blocks that fuse **near‑atom** and
# **far‑residue** features into every surface SA stage.  This brings parity with
# the original J‑BHI implementation while staying pure‑PyTorch / PyG.
# ---------------------------------------------------------------------------
from __future__ import annotations
import torch
from torch import nn
from torch_geometric.nn import knn_graph
from hcgnet.layers.atom import AtomLinear, AtomQuery
from hcgnet.layers.pointnet2 import SAModule, FPModule, PointSampling

# ---------------------------
# Helper – CFP fusion module
# ---------------------------
class _CFPFuse(nn.Module):
    """Small MLP that concatenates [geom, near, far] channels and mixes them."""
    def __init__(self, geom_c:int, chem_c:int):
        super().__init__()
        in_c = geom_c + chem_c*2  # geom + near + far
        hid = max(geom_c//2, 32)
        self.mlp = nn.Sequential(
            nn.Conv1d(in_c, hid, 1), nn.BatchNorm1d(hid), nn.SiLU(),
            nn.Conv1d(hid, geom_c, 1), nn.BatchNorm1d(geom_c), nn.SiLU()
        )
    def forward(self, geom:torch.Tensor, near:torch.Tensor, far:torch.Tensor):
        # inputs: (B,C,N) each
        fused = torch.cat([geom, near, far], 1)
        return self.mlp(fused)

# ---------------------------------------------
# Main backbone
# ---------------------------------------------
class MultiscaleChemCFPBackbone(nn.Module):
    """
    Restores **full chemical hierarchy + CFP**. Differences vs earlier version:
    • Two AtomQuery instances per SA stage  → near‑atom (k=16) & far‑residue (k=8).
    • A _CFPFuse block merges them with geometric features before every SA op.
    Config additions expected under `cfg['cfp'] = {'near_k':16,'far_k':8}`.
    """
    def __init__(self, cfg:dict):
        super().__init__()
        self.cfg = cfg
        # ---------- atom pathway (unchanged) ----------
        atom_c_last = cfg['atom']['linear'][-1]
        self.atom_linear = AtomLinear([6]+cfg['atom']['linear'])
        self.atom_sa    = SAModule(1.0, cfg['atom']['radius'], [atom_c_last+3, atom_c_last, atom_c_last, atom_c_last])
        self.atom_sa_ds = SAModule(1.0, cfg['atom']['radius']*2, [atom_c_last+3, atom_c_last, atom_c_last, atom_c_last])
        self.atom_fp    = FPModule([atom_c_last*2 + atom_c_last, atom_c_last, atom_c_last])

        # ---------- surface pathway ----------
        surf_in = 10 + atom_c_last  # curvatures (10) + near atom features at head
        base_r = cfg['surf']['radius']
        self.head = SAModule(1.0, base_r, [surf_in+3, 64, 64, 128])
        self.cfp_fuse_head = _CFPFuse(128, atom_c_last)  # fuse after first SA

        # Build multiscale chain
        self.sa_ms = nn.ModuleList()
        self.cfp_fuse_ms = nn.ModuleList()
        geo_c = 128
        for i, sa_cfg in enumerate(cfg['surf']['sa']):
            r = base_r * (2**(i+1))
            out_c = sa_cfg['mlp'][-1]
            self.sa_ms.append(SAModule(1.0, r, [geo_c+atom_c_last+3, sa_cfg['mlp'][0], sa_cfg['mlp'][1], out_c]))
            self.cfp_fuse_ms.append(_CFPFuse(out_c, atom_c_last))
            geo_c = out_c

        # FP decoder chain
        self.fp_layers = nn.ModuleList()
        for fp_cfg in cfg['surf']['fp']:
            self.fp_layers.append(FPModule([geo_c + fp_cfg[0]] + fp_cfg))
            geo_c = fp_cfg[-1]

        # Queries (share weights across scales to save mem)
        self.query_near = AtomQuery(atom_c_last, k=cfg.get('cfp',{}).get('near_k',16))
        self.query_far  = AtomQuery(atom_c_last, k=cfg.get('cfp',{}).get('far_k',8))
        # Also reuse for final FCN fusion
        self.fcn_query = AtomQuery(atom_c_last)

        self.out_c = geo_c + atom_c_last  # final geom + chem concat

        # Optional point‑pool between SA scales
        self.pool = PointSampling(ratio=cfg['surf'].get('sampling',1.0))

    # -------------------------------------------------
    def _apply_cfp(self, geom_feats, geom_xyz, atom_fp, atom_xyz, res_xyz, fuse_block):
        """Utility to run near+far queries then fuse."""
        near   = self.query_near(atom_fp, atom_xyz, geom_xyz)  # (B,C,N)
        far    = self.query_far (atom_fp, res_xyz,  geom_xyz)  # (B,C,N)
        fused  = fuse_block(geom_feats, near, far)
        return fused

    # -------------------------------------------------
    def forward(self, pdb:dict):
        # ------------ unpack / move to device ------------
        device = pdb['atom']['xyz'].device
        batch0 = pdb['atom']['xyz'].new_zeros(pdb['atom']['xyz'].shape[0], dtype=torch.long)

        # ------------ atom pathway ------------
        atom_f1 = self.atom_linear(pdb['atom']['types'].unsqueeze(0)).squeeze(0)  # (C,N)
        atom_f2,_pos,_ = self.atom_sa(atom_f1.T.unsqueeze(0), pdb['atom']['xyz'].unsqueeze(0), batch0.unsqueeze(0))
        atom_f2 = atom_f2.squeeze(0).T
        res_pos = pdb['residue']['xyz'] if 'residue' in pdb else pdb['atom']['xyz']
        atom_f3,_pos,_ = self.atom_sa_ds(atom_f2.T.unsqueeze(0), pdb['atom']['xyz'].unsqueeze(0), res_pos.unsqueeze(0), batch0.unsqueeze(0))
        atom_f3 = atom_f3.squeeze(0).T
        atom_fp,_ ,_ = self.atom_fp(pdb['atom']['xyz'].unsqueeze(0), res_pos.unsqueeze(0), torch.cat([atom_f2, atom_f1],0).unsqueeze(0), atom_f3.T.unsqueeze(0))
        atom_fp = atom_fp.squeeze(0)  # (C,Nres)

        # ------------ surface pathway ------------
        surf_xyz = pdb['surface']['xyz']
        batch_s  = surf_xyz.new_zeros(surf_xyz.shape[0], dtype=torch.long)
        surf_curv = pdb['surface']['curvatures'].T  # (10,M)

        # Head SA with initial chem (near atoms)
        near_head = self.query_near(atom_fp.unsqueeze(0), res_pos.unsqueeze(0), surf_xyz.unsqueeze(0)).squeeze(0)
        surf_f0 = torch.cat([surf_curv, near_head], 0)
        l_feats, l_xyz, l_batch = self.head(surf_f0, surf_xyz, batch_s)
        l_feats = self.cfp_fuse_head(l_feats, *[self.query_near(atom_fp.unsqueeze(0), res_pos.unsqueeze(0), l_xyz.unsqueeze(0)).squeeze(0),
                                               self.query_far(atom_fp.unsqueeze(0), res_pos.unsqueeze(0), l_xyz.unsqueeze(0)).squeeze(0)])

        feats_stack = [(l_feats, l_xyz, l_batch, surf_f0)]  # store for skip connections

        # Multiscale SA chain with CFP
        for sa, fuse in zip(self.sa_ms, self.cfp_fuse_ms):
            # Optional downsample
            l_feats, l_xyz = self.pool(l_feats, l_xyz)
            l_feats, l_xyz, _ = sa(l_feats, l_xyz, l_batch)
            l_feats = self._apply_cfp(l_feats, l_xyz, atom_fp.unsqueeze(0), res_pos.unsqueeze(0), res_pos.unsqueeze(0), fuse)
            feats_stack.append((l_feats, l_xyz, l_batch, None))

        # FP chain (decoder)
        geom = l_feats
        for fp, (skip_feats, skip_xyz, _ , _skip_raw) in zip(self.fp_layers, reversed(feats_stack[:-1])):
            geom, *_ = fp((geom, l_xyz, l_batch), (skip_feats, skip_xyz, l_batch))
            l_xyz = skip_xyz  # update current xyz for next FP

        # Final fusion for FCN head
        atom_on_surf = self.fcn_query(atom_fp.unsqueeze(0), res_pos.unsqueeze(0), surf_xyz.unsqueeze(0)).squeeze(0)
        final_feats = torch.cat([geom, atom_on_surf], 0)
        return final_feats.T  # (M,C)
