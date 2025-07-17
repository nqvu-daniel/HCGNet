import torch, math, random
class Center(object):
    def __call__(self,pdb):
        c = pdb['atom']['xyz'].mean(0,keepdim=True)
        for k in pdb.keys():
            if k in ['atom','surface','mesh','residue'] and 'xyz' in pdb[k]:
                pdb[k]['xyz'] -= c
        return pdb
class RandomRotation(object):
    def __call__(self,pdb):
        R = torch.randn(3,3, device=pdb['atom']['xyz'].device)
        R,_ = torch.linalg.qr(R)  # random orthogonal
        for k in ['atom','surface','mesh','residue']:
            if k in pdb: pdb[k]['xyz'] = pdb[k]['xyz']@R
        return pdb
class RandomScale(object):
    def __init__(self,low=0.8,high=1.2): self.low,self.high=low,high
    def __call__(self,pdb):
        s = torch.empty(1,device=pdb['atom']['xyz'].device).uniform_(self.low,self.high)
        for k in ['atom','surface','mesh','residue']:
            if k in pdb: pdb[k]['xyz'] *= s
        return pdb
