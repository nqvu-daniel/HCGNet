import torch
from torch import nn
from torch.nn import functional as F

class ProteinSegLoss(nn.Module):
    def __init__(self, pos_w:float=5.0, gamma:float=0.5):
        super().__init__()
        self.pos_w, self.gamma = pos_w, gamma
    def forward(self, logits, labels):
        bce = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none')
        weights = torch.ones_like(labels)*1.0
        weights[labels==1] = self.pos_w
        bce = (bce*weights).mean()
        # dice
        probs = torch.sigmoid(logits)
        inter = (probs*labels).sum(); union = probs.pow(2).sum() + labels.pow(2).sum()
        dice = 1 - (2*inter+1)/(union+1)
        return self.gamma*bce+(1-self.gamma)*dice
