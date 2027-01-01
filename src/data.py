"""Load data, convert into torch Dataset object, and define DataLoader"""

import numpy as np
import os
import torch
from torch.utils.data import DataLoader, Dataset

class EDFDataset(Dataset):

    def __init__(self,
                 path: str,
                 batch_size: int = 64,
                 seed: int = 42,
                 shuffle_train: bool = True):
        self.path = path
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle_train

        self.x: torch.Tensor
        self.y: torch.Tensor
        self.t: torch.Tensor
        self.label: torch.Tensor
        self.id: torch.Tensor

        self._load()


    def __len__(self):
        return self.x.shape[0]


    def __getitem__(self, idx: int):
        return {
            "x": self.x[idx],
            "y": self.y[idx],
            "t": self.t[idx],
            "label": self.label[idx],
            "id": self.id[idx],
        }


    def _load(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)

        self.x = payload["x"]  # (N, 18, L)
        self.y = payload["y"]  # (N, 18, H)
        self.t = payload["t"]  # (N, 2)
        self.label = payload["label"]  # (N,)
        self.id = payload["file_id"]  # (N,)


    def create(self):
        """Build a reproducible DataLoader around this Dataset."""
        generator = torch.Generator()
        generator.manual_seed(self.seed)

        return DataLoader(
            self,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
            generator=generator
        )



if __name__ == "__main__":
    train_data = EDFDataset("data/processed/chb03/train.pt", seed=42, shuffle_train=True, batch_size=64)
    train_loader = train_data.create()

    batch = next(iter(train_loader))
    for k, v in batch.items():
        print(f"{k}:\t shape={tuple(v.shape)},\t dtype={v.dtype}")
