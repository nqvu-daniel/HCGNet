from __future__ import annotations
import torch, json
from torch import nn
from hcgnet.device import get_device
from hcgnet.models.backbone import PointNetBaseline         
from hcgnet.models.backbone_multiscale_chem_cfp import MultiscaleChemCFPBackbone
from hcgnet.layers.atom import AtomLinear, AtomQuery

class HCGNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        if cfg['backbone'] == 'baseline':
            self.backbone = PointNetBaseline(10 + cfg['atom']['linear'][-1])
            self.atom_linear = AtomLinear([6]+cfg['atom']['linear'])
            self.atom_query = AtomQuery(cfg['atom']['linear'][-1])
            self.out_dim = self.backbone.out_c
            self.query_for_fcn = self.atom_query
        else:
            # full multiscale + chem + CFP
            self.backbone = MultiscaleChemCFPBackbone(cfg)
            self.out_dim = self.backbone.out_c
        # Heads
        self.site_head = nn.Sequential(nn.Conv1d(self.out_dim,128,1), nn.SiLU(), nn.Conv1d(128,1,1))
        fcn_ch = [self.out_dim]+cfg['fcn']['mlp']
        self.b_head = self._make_mlp(fcn_ch)
        self.t_head = self._make_mlp(fcn_ch)
    @staticmethod
    def _make_mlp(ch):
        layers=[]
        for i in range(len(ch)-1):
            layers += [nn.Conv1d(ch[i], ch[i+1],1), nn.BatchNorm1d(ch[i+1]), nn.SiLU()]
        return nn.Sequential(*layers)
    # ---- public API ----
    def forward_surface(self, pdb_dict):
        if hasattr(self.backbone,'atom_linear'):
            # baseline path (needs AtomLinear + Query) – build surf_x like earlier minimal port
            atom_feat = self.backbone.atom_linear(pdb_dict['atom']['types'].unsqueeze(0)).squeeze(0)
            atom_feat_surf = self.backbone.atom_query(atom_feat.unsqueeze(0), pdb_dict['atom']['xyz'].unsqueeze(0), pdb_dict['surface']['xyz'].unsqueeze(0)).squeeze(0)
            surf_x = torch.cat([pdb_dict['surface']['curvatures'].T, atom_feat_surf],0).T
            out = self.backbone(surf_x.T, pdb_dict['surface']['xyz'], torch.zeros(len(surf_x), dtype=torch.long, device=surf_x.device))
            return out.T.unsqueeze(0)  # (1,C,M)
        else:
            return self.backbone(pdb_dict).T.unsqueeze(0)
    def forward_site(self, pdb_dict):
        feats = self.forward_surface(pdb_dict)
        return self.site_head(feats)[0].T
    def forward_search_pair(self, pair_dict):
        outs=[]
        for pdb in pair_dict['pdbs']:
            f = self.forward_surface(pdb)
            outs.append({
                'feats_binder': self.b_head(f)[0].T,
                'feats_target': self.t_head(f)[0].T
            })
        return outs
