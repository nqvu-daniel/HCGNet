import sys
import os
sys.path.append('.')

import torch, tqdm, json
from torch.utils.data import DataLoader
from hcgnet.models.hcgnet import HCGNet
from hcgnet.data.pdb_site_dataset import PDBSiteDataset
from hcgnet.losses.site import ProteinSegLoss
from hcgnet.data.transforms import Center, RandomRotation, RandomScale
from hcgnet.device import get_device
from torch.cuda.amp import autocast, GradScaler

CONFIG_PATH = "configs/site_multiscale+chem.json"
DATA_PICKLE = "data/site_processed/train.pickle"

with open(CONFIG_PATH) as f: cfg=json.load(f)
model=HCGNet(cfg).to(get_device())
loss_fn=ProteinSegLoss()
optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
scaler=GradScaler()
trfs=[Center(),RandomRotation(),RandomScale()]

def transfer(p):
    for t in trfs: p=t(p); return p
loader=DataLoader(PDBSiteDataset(DATA_PICKLE),batch_size=4,shuffle=True,collate_fn=PDBSiteDataset.collate)
for epoch in range(100):
    model.train(); pbar=tqdm.tqdm(loader,desc=f"ep{epoch}")
    for batch in pbar:
        optim.zero_grad()
        loss_total=0
        for pdb_data in batch:
            pdb_data=transfer(pdb_data)
            for cat in pdb_data:
                if cat in ['id','labels']:continue
                for tag in pdb_data[cat]: pdb_data[cat][tag]=pdb_data[cat][tag].to(get_device())
            with autocast(enabled=True):
                preds=model.forward_site(pdb_data)
                loss=loss_fn(preds, pdb_data['labels'].to(get_device()))
            scaler.scale(loss).backward()
            loss_total+=loss.item()
        scaler.step(optim); scaler.update(); pbar.set_postfix(loss=loss_total/len(batch))
