import torch, random
from torch import nn
from torch.nn import functional as F

class DefaultLoss(nn.Module):
    def __init__(self, neg_sample:int=100, dist_thresh: float=1.0):
        super().__init__()
        self.neg_sample, self.dist_thresh = neg_sample, dist_thresh
    def forward(self, data_pair, out_pair):
        # Compute positive feat sims within threshold
        pos_preds, neg_preds = [], []
        # precompute distance matrix for speed
        xyz0=data_pair['pdbs'][0]['surface']['xyz']; xyz1=data_pair['pdbs'][1]['surface']['xyz']
        dmat = torch.cdist(xyz0, xyz1)
        mask = dmat < self.dist_thresh
        for i,(pdb,out) in enumerate(zip(data_pair['pdbs'], out_pair)):
            j=1-i
            pos_xyz_i = xyz0 if i==0 else xyz1
            binder_i = out['feats_binder'] if i==0 else out['feats_binder']
            target_j = out_pair[j]['feats_target']
            # positive sims
            sim = (binder_i @ target_j.T)[mask if i==0 else mask.T]
            pos_preds.append(sim)
            # negative sample
            all_neg = (binder_i @ target_j.T).flatten()
            idx = torch.randperm(len(all_neg), device=all_neg.device)[:self.neg_sample]
            neg_preds.append(all_neg[idx])
        preds = torch.cat(pos_preds+neg_preds)
        labels = torch.cat([torch.ones_like(torch.cat(pos_preds)), torch.zeros_like(torch.cat(neg_preds))])
        return F.binary_cross_entropy_with_logits(preds, labels)
