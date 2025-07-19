import torch, tqdm, json, itertools
from torch.utils.data import DataLoader
from hcgnet.models.hcgnet import HCGNet
from hcgnet.data.pdb_pair_dataset import PDBPairDataset
from hcgnet.losses.search import DefaultLoss
from hcgnet.data.transforms import Center, RandomRotation, RandomScale
from hcgnet.device import get_device
from torch.cuda.amp import autocast, GradScaler

CONFIG_PATH = "configs/search_multiscale+chem.json"
DATA_PICKLE = "data/search_pickle/train.pickle"

with open(CONFIG_PATH) as f: cfg=json.load(f)
model=HCGNet(cfg).to(get_device())
loss_fn=DefaultLoss()
optim=torch.optim.AdamW(model.parameters(),lr=1e-3)
scaler=GradScaler()
trfs=[Center(),RandomRotation(),RandomScale()]

def transfer(p):
    for t in trfs: p=t(p); return p
loader=DataLoader(PDBPairDataset(DATA_PICKLE),batch_size=4,shuffle=True,collate_fn=PDBPairDataset.collate)
for epoch in range(100):
    model.train(); pbar=tqdm.tqdm(loader,desc=f"ep{epoch}")
    for batch in pbar:
        optim.zero_grad()
        loss_total=0
        for pair in batch:
            pair=transfer(pair)
            for pdb in pair['pdbs']:
                for cat in pdb:
                    if cat=='id':continue
                    for tag in pdb[cat]: pdb[cat][tag]=pdb[cat][tag].to(get_device())
            with autocast(enabled=True):
                outs=model.forward_search_pair(pair)
                loss=loss_fn(pair,outs)
            scaler.scale(loss).backward()
            loss_total+=loss.item()
        scaler.step(optim); scaler.update(); pbar.set_postfix(loss=loss_total/len(batch))
