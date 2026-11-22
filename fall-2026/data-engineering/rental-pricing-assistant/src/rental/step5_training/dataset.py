"""Dataset and DataLoader over the arrays in work/training/<run>/<set>/.

The arrays are opened memory-mapped: the operating system reads from disk only the rows a
batch needs, so memory holds one batch, not the whole set. The DataLoader asks for whole
batches of indices (BatchSampler), which turns thousands of small reads into one per batch.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class NightsDataset(Dataset):
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.X = np.load(self.folder / "X.npy", mmap_mode="r")
        self.p = np.load(self.folder / "p.npy", mmap_mode="r")
        self.y = np.load(self.folder / "y.npy", mmap_mode="r")
        assert len(self.X) == len(self.p) == len(self.y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        """idx is a list of row numbers (a whole batch)."""
        idx = np.sort(np.asarray(idx))                 # sorted reads are faster on disk
        return (torch.from_numpy(np.ascontiguousarray(self.X[idx])),
                torch.from_numpy(np.ascontiguousarray(self.p[idx])),
                torch.from_numpy(np.ascontiguousarray(self.y[idx])))


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, generator: torch.Generator | None = None,
                num_workers: int = 0) -> DataLoader:
    sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=BatchSampler(sampler, batch_size=batch_size, drop_last=False),
                      batch_size=None, num_workers=num_workers)
