# src/data/collate.py

import torch
from src.utils.audio_utils import load_mel
def collate_triplet(batch):
    xs = []
    ys = []

    for x1, x2, x3, spk in batch:
        xs.extend([x1, x2, x3])
        ys.extend([spk, spk, spk])

    # load audio here (reuse your mel logic)
    xs = [load_mel(x) for x in xs]

    return torch.stack(xs), torch.tensor(ys)