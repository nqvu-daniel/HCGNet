import torch, pickle
from torch.utils.data import Dataset

class PDBPairDataset(Dataset):
    """Dataset for protein-protein binding site search task."""
    def __init__(self, pickle_path: str):
        with open(pickle_path, 'rb') as f:
            self.data = pickle.load(f)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    @staticmethod
    def collate(batch):
        """Simple collate function - return list of pairs as-is."""
        return batch
