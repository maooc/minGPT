import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional

def create_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    if shuffle:
        sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=int(1e10))
        shuffle = False
    else:
        sampler = None

    return DataLoader(
        dataset,
        sampler=sampler,
        shuffle=shuffle,
        pin_memory=pin_memory,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=drop_last,
    )
