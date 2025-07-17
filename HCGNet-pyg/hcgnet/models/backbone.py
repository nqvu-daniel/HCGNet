from __future__ import annotations
import torch
from torch import nn
from hcgnet.layers.atom import AtomLinear, AtomQuery
from hcgnet.layers.pointnet2 import SAModule, FPModule

class PointNetBaseline(nn.Module):
    """Single‑radius backbone (identical to earlier minimal port)."""
    def __init__(self, surf_in: int):
        super().__init__()
        self.sa1 = SAModule(0.5,0.2,[surf_in+3,64,64,128])
        self.sa2 = SAModule(0.25,0.4,[128+3,128,128,256])
        self.sa3 = SAModule(0.125,0.8,[256+3,256,256,512])
        self.fp2 = FPModule(512+256,256)
        self.fp1 = FPModule(256+surf_in,128)
        self.out_c = 128
    def forward(self, x,pos,batch):
        l0 = (x,pos,batch)
        l1 = self.sa1(*l0)
        l2 = self.sa2(*l1)
        l3 = self.sa3(*l2)
        fp2,_pos,_b = self.fp2(l3,l2)
        fp1,_pos,_b = self.fp1((fp2,_pos,_b),l1)
        return fp1

class MultiscaleChemBackbone(nn.Module):
    """Restores the legacy multiscale + chem hierarchy but with PyG ops."""
    def __init__(self, cfg):
        super().__init__()
        atom_c = cfg['atom']['linear'][-1]
        self.atom_linear = AtomLinear([6]+cfg['atom']['linear'])
        self.atom_sa   = SAModule(1.0, cfg['atom']['radius'], [atom_c+3,atom_c,atom_c,atom_c])
        self.atom_sa_ds= SAModule(1.0, cfg['atom']['radius']*2,[atom_c+3,atom_c,atom_c,atom_c])
        self.atom_fp   = FPModule(atom_c*2+atom_c, atom_c)
        # Surface branch
        surf_in = 10 + atom_c
        self.head = SAModule(1.0, cfg['surf']['radius'], [surf_in+3,64,64,128])
        self.sa_ms = nn.ModuleList()
        r = cfg['surf']['radius']
        ch = 128
        for i in range(len(cfg['surf']['sa'])):
            self.sa_ms.append(SAModule(1.0, r*2**(i+1), [ch+atom_c+3, ch,ch, ch]))
            ch = cfg['surf']['sa'][i]['mlp'][-1]
        # FP: upsample back to original resolution
        fp_layers = []
        for fp_cfg in cfg['surf']['fp']:
            fp_layers.append(FPModule(ch+fp_cfg[0], fp_cfg[-1]))
            ch = fp_cfg[-1]
        self.fp_layers = nn.ModuleList(fp_layers)
        self.query = AtomQuery(atom_c)
        self.out_c = ch + atom_c
        self.fcn_query = AtomQuery(atom_c)
    def forward(self, pdb):
        dev = pdb['atom']['xyz'].device
        B = 1
        # Atom pipeline
        atom_f0 = self.atom_linear(pdb['atom']['types'].unsqueeze(0)).squeeze(0)  # (C,N)
        # Fake batch dim handling: single protein during inference/training loops
        posA = pdb['atom']['xyz']; batchA = posA.new_zeros(posA.shape[0],dtype=torch.long)
        # SA
        atom_f1,_,_ = self.atom_sa(atom_f0.T.unsqueeze(0), posA.unsqueeze(0), batchA.unsqueeze(0))
        atom_f1 = atom_f1.squeeze(0).T
        # SA+DS using residue coords if provided else atom coords again
        res_pos = pdb.get('residue', {}).get('xyz', posA)
        atom_f2,_,_ = self.atom_sa_ds(atom_f1.T.unsqueeze(0), res_pos.unsqueeze(0), batchA.unsqueeze(0))
        atom_f2 = atom_f2.squeeze(0).T
        atom_feat_ms = torch.cat([atom_f1, atom_f2],0)  # placeholder fusion
        # FP (upsample to residue)
        atom_fp,_pos,_b = self.atom_fp(((atom_feat_ms).unsqueeze(0), res_pos.unsqueeze(0), batchA.unsqueeze(0)), (atom_f2.T.unsqueeze(0), res_pos.unsqueeze(0), batchA.unsqueeze(0)))
        atom_fp = atom_fp.squeeze(0)
        # Surface branch
        surf_pos = pdb['surface']['xyz']; surf_batch=surf_pos.new_zeros(surf_pos.shape[0],dtype=torch.long)
        atom_on_surf = self.query(atom_fp.unsqueeze(0), res_pos.unsqueeze(0), surf_pos.unsqueeze(0)).squeeze(0)
        surf_f0 = torch.cat([pdb['surface']['curvatures'].T, atom_on_surf],0)  # (F,M)
        # Head SA
        l = (surf_f0, surf_pos, surf_batch)
        l = self.head(*l)
        # Multiscale SA chain
        for sa in self.sa_ms:
            l = sa(*l)
        # FP chain (reverse)
        for fp in self.fp_layers:
            l = fp(l,(surf_f0, surf_pos, surf_batch))
        surf_feat = l[0]
        # Final fusion with atom query for FCN
        atom_for_fcn = self.fcn_query(atom_fp.unsqueeze(0), res_pos.unsqueeze(0), surf_pos.unsqueeze(0)).squeeze(0)
        return torch.cat([surf_feat, atom_for_fcn],0).T  # (M,C)
